"""Verify online pose support and score the same original Deblur-NeRF held-outs."""

from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_eth3d_sampled_lm import write_comparison
from audit_colmap_matched_mapping import normalize_config
from audit_frozen_map_shutter_five import result_path
from audit_synthetic_camera_calibration_cv import audit, center_score, load_pose
from audit_synthetic_nominal_pose_factor import rgb
from romo_gs.deblurnerf import estimate_similarity, official_split
from romo_gs.render import render
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_frozen_map_pose_support import ROOT, SCENES, read
from verify_factory_reference_depth import depth_image


V = ROOT.parent
STANDARD = {0, 8, 16, 24, 32}
PAIRS = V / 'synthetic-five-paired-exposure'


def series(directory):
    cfg = read(directory / 'config.json')
    seq = Sequence.manifest(Path(cfg['manifest']))
    state = torch.load(directory / 'map.pt', map_location='cuda', weights_only=True)
    assert bool(state['settings'].get('native_sh0')) == bool(cfg.get('native_sh0'))
    metrics = read(directory / 'summary.json')
    assert metrics['gaussians'] == len(state['theta'])
    return cfg, seq, state['theta'], metrics


def draw(params, camera, config):
    view = replace(camera, antialias=config['antialias'])
    return render(params, view, 'sharp', backend=config['backend'],
                  native_sh0=config.get('native_sh0', False), color_transfer=config['color_transfer']).rgb.clamp(0,1)


def archive_difference(scores, saved, options):
    differences = {key: abs(value-saved[key]) for key,value in scores.items()}
    legacy = 'native_sh0' not in options
    for key, value in differences.items():
        tolerance = .02 if key == 'psnr' and legacy else .002
        assert value <= tolerance, (key, value, scores, saved)
    return differences


def alignment(trajectory, truth):
    scale, rotation, center, _ = estimate_similarity(trajectory, truth, 'robust_orientation')
    return scale, rotation, center


def transform(c2w, similarity):
    scale, rotation, center = similarity
    result = c2w.copy()
    result[:3, :3] = rotation @ result[:3, :3]
    result[:3, 3] = scale * (rotation @ result[:3, 3]) + center
    return result


def stable_world(teacher, nominal, name, index, K):
    if name == 'blurfactory':
        depth = depth_image(index)
    else:
        depth = cv2.imread(str(V / 'tanabata-blender-depth' / f'depth_{index:04d}.exr'),
                           cv2.IMREAD_UNCHANGED)
        depth = depth if depth.ndim == 2 else depth[..., 0]
    depth = np.where((depth > .05) & (depth < 25) & np.isfinite(depth), depth, 0)
    kernel = np.ones((7, 7), np.uint8)
    stable = (depth > .05) & (cv2.dilate(depth, kernel) - cv2.erode(depth, kernel) < .06 * depth)
    stable[:30] = stable[-30:] = stable[:, :45] = stable[:, -45:] = False
    ys, xs = np.nonzero(stable)
    ids = np.random.default_rng(614 + index).choice(len(xs), 1400, replace=False)
    pixels = np.column_stack((xs[ids], ys[ids]))
    xyz = np.column_stack(((pixels - K[2:]) / K[:2], np.ones(len(pixels)))) * depth[ys[ids], xs[ids], None]
    xyz = xyz @ nominal[:3, :3].T + nominal[:3, 3]
    local = (xyz - teacher[:3, 3]) @ teacher[:3, :3]
    return xyz, local[:, :2] * K[:2] / local[:, 2:] + K[2:]


def physical_audit(name, models):
    """Use the independent clean-pair reference for verification after all training."""
    if name not in ('blurfactory', 'blurtanabata'):
        return None
    _, truth, K, _, _, held = official_split(Path('data/deblurnerf') / name)
    K = np.asarray(K)
    pair_manifest = read(PAIRS / name / 'sweep_midpoint.json')
    info = pair_manifest['held_out_pose_alignment']
    pair_transform = (info['scale'], np.asarray(info['rotation']), np.asarray(info['translation']))
    pair_poses = {r['dataset_index']: transform(np.asarray(r['c2w']), pair_transform)
                  for r in pair_manifest['frames'] if r['split'] == 'train'}
    event0 = None
    result = {}
    for tag, directory in models.items():
        rows = [json.loads(x) for x in (directory / 'history.jsonl').read_text().splitlines()]
        indices = [r['dataset_index'] for r in rows]
        if event0 is None:
            event0 = indices
        assert indices == event0 and not set(indices) & held
        t1, initial = load_pose(directory / 'input.tum')
        t2, final = load_pose(directory / 'refined.tum')
        np.testing.assert_allclose(t1, t2, atol=1e-10)
        fixed_to_world = alignment(initial, truth[indices])
        adjusted_to_world = alignment(final, truth[indices])
        posed = initial.copy()
        for diagnostic in ('feature-pose-audit.json', 'pose-support.json', 'frozen_map_motion_fit.json'):
            path = directory / diagnostic
            if not path.exists():
                continue
            timestamps = {row['timestamp']:row for row in read(path)['frames']}
            for i, record in enumerate(rows):
                decision = timestamps.get(record['timestamp'])
                if not decision or not decision['accepted']:
                    continue
                if 'applied_initial_center' in decision:
                    posed[i,:3,3] = decision['applied_initial_center']
                    posed[i,:3,:3] = decision['applied_initial_rotation']
                else:
                    d = decision['candidate_pose_offset']
                    posed[i,:3,3] += initial[i,:3,:3] @ d[:3]
                    posed[i,:3,:3] = initial[i,:3,:3] @ Rotation.from_rotvec(d[3:]).as_matrix()
            break
        by_frame = []
        for i, j in enumerate(indices):
            if i < 8:
                continue
            xyz, pixel_target = stable_world(pair_poses[j], truth[j], name, j, K)
            data = {}
            for label, pose, sim in [('before', initial[i], fixed_to_world),
                                     ('image_prefit', posed[i], fixed_to_world),
                                     ('after', final[i], fixed_to_world),
                                     ('after_alignment', final[i], adjusted_to_world)]:
                fitted = transform(pose, sim)
                local = (xyz - fitted[:3, 3]) @ fitted[:3, :3]
                pixel_expected = local[:, :2] * K[:2] / local[:, 2:].clip(.01) + K[2:]
                data[label] = float(np.median(np.linalg.norm(pixel_expected - pixel_target, axis=1)))
            by_frame.append(dict(dataset_index=j, **data))
        result[tag] = dict(per_frame=by_frame, median_frame_reprojection_error_px={
            key: float(np.median([r[key] for r in by_frame]))
            for key in ('before', 'image_prefit', 'after', 'after_alignment')})
    return result


def verify_protocol(mods, scene, split):
    cfg_old, seq_old, _, _ = mods['baseline']
    asserted = []
    for name, (cfg, seq, _, _) in mods.items():
        assert normalize_config(Path(cfg['output'])) == normalize_config(Path(cfg_old['output'])), (name,scene)
        assert not cfg['reference_dir'] and not cfg['densify_after_optimization']
        assert seq.records == seq_old.records and np.array_equal(seq.timestamps, seq_old.timestamps)
        assert all(not r.get('reference') for r in seq.records if r['split'] == 'train')
        if name in ('gated', 'bounded'):
            out = Path(cfg['output'])
            doc = read(out / 'pose-support.json')
            events = doc['frames']
            selection = [i for i,r in enumerate(seq.records) if r['split']=='train']
            assert [r['manifest_index'] for r in events] == selection[cfg['bootstrap_frames']:]
            assert [r['refers_to_previous_map_frames'] for r in events] == list(range(cfg['bootstrap_frames'],len(selection)))
            for row in events:
                if row.get('pose_validation', {}).get('accepted'):
                    proof = row['pose_validation']
                    assert proof['with_pose'] < .98*proof['motion_only'] and proof['supporting_quadrants'] >= 3
                    assert (name=='bounded') == ('projection_bound' in row)
                if row.get('projection_bound'):
                    assert row['projection_bound']['final_displacement_px'] <= doc['radius_px']*1.02
            asserted.append((name, doc))
    assert {seq_old.records[i]['dataset_index'] for i in split} == STANDARD
    return dict(asserted)


def audit_global_gauge(directory, name, metric, model, split):
    cfg, seq, theta, _ = model
    _, nominal, K, _, _, held = official_split(Path('data/deblurnerf') / name)
    records = [json.loads(row) for row in (directory / 'history.jsonl').read_text().splitlines()]
    indices = np.array([r['dataset_index'] for r in records])
    assert not set(indices) & held
    _, initial = load_pose(directory / 'input.tum')
    _, optimized = load_pose(directory / 'refined.tum')
    ready = cfg['bootstrap_frames']
    n = len(indices)
    all_poses = np.ones(n, dtype=bool)
    methods = {'input': (initial, all_poses), 'refined': (optimized, all_poses),
               'refined_after_bootstrap': (optimized, np.arange(n) >= ready)}

    def world_to_map(src, selected, target):
        scale, rotate, origin = alignment(src[selected], nominal[indices[selected]])
        inverse_scale = 1 / scale
        return transform(target, (inverse_scale, rotate.T, -rotate.T @ origin * inverse_scale))

    statistics = {}
    for tag, (pose, selected) in methods.items():
        errors = []
        for i, record in enumerate(records):
            obs = seq.records[record['index']]
            pts = np.load(seq.root / obs['landmarks'])[:, :3]
            fit = selected & (np.arange(n) != i)
            candidate = world_to_map(pose, fit, nominal[indices[i]])
            error = center_score(candidate, optimized[i], pts, K[0], K[1])
            if error is not None:
                errors.append(error)
        statistics[tag] = dict(training_loo_px=float(np.mean(errors)), held_out=[])
        for i in split:
            obs = seq.load(i, 0, 'cuda')
            j = seq.records[i]['dataset_index']
            candidate = world_to_map(pose, selected, nominal[j])
            camera = replace(obs.camera, rotation=theta.new_tensor(candidate[:3,:3]),
                             center=theta.new_tensor(candidate[:3,3]))
            score = metric.measure(draw(theta, camera, cfg), obs.reference)
            statistics[tag]['held_out'].append(dict(dataset_index=j, **score))
        values = [{k:v for k,v in r.items() if k!='dataset_index'} for r in statistics[tag]['held_out']]
        statistics[tag]['mean'] = average(values)
    chosen = min(statistics, key=lambda tag: statistics[tag]['training_loo_px'])
    return dict(chosen_on_training=chosen, mean=statistics[chosen]['mean'], methods=statistics)


@torch.inference_mode()
def sift_check(metrics):
    result = {}
    for name in SCENES[:2]:
        directories = {'baseline': result_path('causal-sift', name),
                       'bounded': ROOT / 'causal-sift' / 'bounded' / name}
        models = {tag: series(directory) for tag, directory in directories.items()}
        seq = models['baseline'][1]
        split = [i for i, row in enumerate(seq.records) if row['split'] == 'test']
        evidence = verify_protocol(models, name, split)
        direct = {}
        calibration = {}
        for tag, (cfg, _, theta, logged) in models.items():
            samples = []
            for i in split:
                j = seq.records[i]['dataset_index']
                obs = seq.load(i, 0, 'cuda')
                score = metrics.measure(draw(theta, obs.camera, cfg), obs.reference)
                archived = next(r for r in logged['per_view'] if r['dataset_index'] == j)
                archive_difference(score, archived, cfg)
                samples.append(score)
            direct[tag] = average(samples)
            calibration[tag] = audit(directories[tag], name, metrics)['held_out_mean']['chosen_on_training_poses']
        result[name] = dict(direct=direct, calibration=calibration, support=evidence,
                            pose=physical_audit(name, directories))
    return result


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    metrics = Metrics(True, 'cuda')
    scores = {}
    panels, captions = [], []
    for name in SCENES:
        directories = {'baseline': V / 'huber-ssim-lm' / name,
                       'motion_prefit': result_path('orb', name),
                       'bounded': ROOT / 'orb' / 'bounded' / name}
        if name in SCENES[:2]:
            directories['gated'] = ROOT / 'orb' / 'gated' / name
        if name == SCENES[0]:
            directories['repeat'] = ROOT / 'orb' / 'repeat' / name
        models = {tag: series(directory) for tag, directory in directories.items()}
        seq = models['baseline'][1]
        cases = {tag: [] for tag in directories}
        archive_agreement = {tag: [] for tag in directories}
        split = [i for i,row in enumerate(seq.records) if row['split']=='test']
        protocol = verify_protocol(models, name, split)
        for i in split:
            idx = seq.records[i]['dataset_index']
            obs = seq.load(i, 0, 'cuda')
            predictions = {'reference': obs.reference}
            for tag,(options,_,params,score) in models.items():
                image = draw(params, obs.camera, options)
                values = metrics.measure(image, obs.reference)
                check = next(r for r in score['per_view'] if r['dataset_index']==idx)
                archive_agreement[tag].append(dict(dataset_index=idx, **archive_difference(values, check, options)))
                cases[tag].append(dict(dataset_index=idx, **values))
                predictions[tag] = image
            if idx==8:
                panels.append([cv2.resize(rgb(predictions[variant]),(300,200),interpolation=cv2.INTER_AREA)
                               for variant in ('reference','baseline','motion_prefit','bounded')])
                captions.append([f'{name.removeprefix("blur")} / clean frame 8','Local ORB baseline',
                                 'Historical-map prefit','Bounded pose updates'])
        view_result = {tag:average([{k:v for k,v in r.items() if k!='dataset_index'} for r in result])
                       for tag,result in cases.items()}
        calibration = {tag:audit(directory,name,metrics) for tag,directory in directories.items()}
        physical = physical_audit(name,directories)
        gauge = {tag:audit_global_gauge(directories[tag],name,metrics,models[tag],split)
                 for tag in ('baseline','motion_prefit','bounded')}
        scores[name] = dict(direct=view_result, per_view=cases, calibration=calibration,
                            support=protocol, physical_pose=physical, global_gauge=gauge,
                            archived_score_abs_difference=archive_agreement)
        print(name, view_result, physical and {k:v['median_frame_reprojection_error_px'] for k,v in physical.items()},flush=True)
    direct = {tag:average([r['direct'][tag] for r in scores.values()])
              for tag in ('baseline','motion_prefit','bounded')}
    calibr = {tag:average([r['calibration'][tag]['held_out_mean']['chosen_on_training_poses'] for r in scores.values()])
              for tag in direct}
    global_gauge = {tag:average([r['global_gauge'][tag]['mean'] for r in scores.values()]) for tag in direct}
    summary = dict(direct_five_scene=direct, calibrated_five_scene=calibr, per_scene=scores,
                   global_gauge_five_scene=global_gauge, causal_sift_first_two=sift_check(metrics))
    write_comparison(panels,ROOT/'pose-support-heldout.png',captions)
    (ROOT/'matched-pose-support.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(direct,calibr,flush=True)


if __name__=='__main__':
    main()
