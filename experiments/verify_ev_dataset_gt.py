"""Decode EvBlender's per-image camera file independently and score frozen camera controls."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.linalg import polar
from scipy.spatial.transform import Rotation, Slerp
from plyfile import PlyData

from audit_public_coverage_bound import linear_model, sharp_linear
from audit_synthetic_public_backend import load_model, render_model
from review_ev_iteration_budget import B, GAUGES
from review_evblender_public_metadata import DATA, SCENES
from romo_gs.color import encode_display
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence

ROOT = Path('/home/gao/Documents/RoMo-GS/runs/validation/evblender-dataset-gt-pose-audit')
HOLD = [0, 8, 16, 24, 32]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def cv_poses(path):
    raw = np.load(path)
    matrix = raw[:, :15].reshape(-1, 3, 5)
    out = np.tile(np.eye(4), (len(raw), 1, 1))
    for i, item in enumerate(matrix):
        basis = np.column_stack((item[:, 1], item[:, 0], -item[:, 2]))
        out[i, :3, :3], _ = polar(basis)
    out[:, :3, 3] = matrix[:, :, 3]
    np.testing.assert_allclose(np.linalg.det(out[:, :3, :3]), 1, atol=1e-13)
    return out, raw[:, -2:]


def raw_reference(scene):
    location = DATA / scene
    files = ['poses_bounds.npy', 'all_poses_bounds.npy', 'all_timestamps.npy', 'images_1/timestamps.npz']
    by_image, bounds = cv_poses(location / files[0])
    dense, _ = cv_poses(location / files[1])
    stamps = np.load(location / files[2]).astype(np.float64) / 1.e6
    with np.load(location / files[3]) as timing:
        opens, closes = [timing[k].astype(np.float64) / 1.e6 for k in ('timestamps_start','timestamps_end')]
    middle = .5 * (opens + closes)
    assert np.all(np.diff(stamps) > 0) and middle.min() >= stamps.min() and middle.max() <= stamps.max()
    np.testing.assert_array_equal(np.flatnonzero(opens == closes), HOLD)
    interpolation = Slerp(stamps, Rotation.from_matrix(dense[:, :3, :3]))(middle)
    angle = np.rad2deg((interpolation.inv() * Rotation.from_matrix(by_image[:, :3, :3])).magnitude())
    position = np.stack([np.interp(middle, stamps, dense[:, j, 3]) for j in range(3)], axis=1)
    difference = np.linalg.norm(position - by_image[:, :3, 3], axis=1)
    assert max(angle) < 1.e-9 and max(difference) < 1.e-10
    normal = by_image.copy()
    train = opens < closes
    normal[:, :3, 3] = (by_image[:, :3, 3] - by_image[np.flatnonzero(train)[0], :3, 3]) / np.median(bounds[train, 0])
    gauge = read(GAUGES[scene])['fitted']
    rot, size, trans = np.array(gauge['rotation']), gauge['scale'], np.array(gauge['translation'])
    in_map = normal.copy()
    in_map[:, :3, :3] = rot.T @ normal[:, :3, :3]
    in_map[:, :3, 3] = (normal[:, :3, 3] - trans) @ rot / size
    # Compose back into the native image coordinate system as an independent consistency check.
    np.testing.assert_allclose(rot @ in_map[:, :3, :3], normal[:, :3, :3], rtol=0, atol=2e-12)
    np.testing.assert_allclose(size * in_map[:, :3, 3] @ rot.T + trans, normal[:, :3, 3], rtol=0, atol=2e-12)
    trace = dict(source=str(location / files[0]), compared_frames=len(normal), dense_samples=len(stamps),
                 max_angular_difference_deg=float(max(angle)), max_position_difference_native_units=float(max(difference)),
                 file_sha256={f: sha(location / f) for f in files}, training_pixel_gauge_sha256=sha(GAUGES[scene]))
    return in_map, closes - opens, trace


def original_manifest(scene):
    return Path(read(B / scene / 'map/control.json')['manifest'])


def resolve(manifest, rec, key):
    return (manifest.parent / rec[key]).resolve()


def validate_input(scene, mode, manifest, targets, times):
    original = original_manifest(scene)
    source, current = read(original), read(manifest)
    assert current['intrinsics'] == source['intrinsics']
    ids = [v['dataset_index'] for v in current['frames']]
    assert ids == [v['dataset_index'] for v in source['frames']] and len(ids) == len(set(ids))
    checked, npoints, worst = [], 0, 0.
    for old, new in zip(source['frames'], current['frames'], strict=True):
        j = old['dataset_index']
        assert old['split'] == new['split']
        real_rgb = (DATA / scene / 'images_1' / f'{j:02d}.png').resolve()
        assert resolve(original, old, 'rgb') == resolve(manifest, new, 'rgb') == real_rgb
        if j in HOLD:
            assert new['split'] == 'test' and resolve(manifest, new, 'reference') == real_rgb
            continue
        assert new['split'] == 'train' and 'depth' not in new and 'reference' not in new
        assert abs(times[j] - new['exposure']) < 1.e-12
        for k in ['velocity', 'angular', 'timestamp', 'exposure']:
            np.testing.assert_array_equal(old[k], new[k])
        before = np.asarray(old['c2w'])
        after = np.asarray(new['c2w'])
        np.testing.assert_allclose(after, targets[j] if mode == 'gt' else before, rtol=0, atol=2.e-8)
        a = np.load(resolve(original, old, 'landmarks'))
        b = np.load(resolve(manifest, new, 'landmarks'))
        np.testing.assert_array_equal(a[:, 3:], b[:, 3:])
        x = (a[:, :3].astype(float) - before[:3, 3]) @ before[:3, :3]
        y = (b[:, :3].astype(float) - after[:3, 3]) @ after[:3, :3]
        np.testing.assert_allclose(x, y, rtol=3e-6, atol=5e-6)
        if len(a):
            worst=max(worst, float(np.max(np.abs(x-y))))
        checked.append(j)
        npoints += len(a)
    return dict(training_ids=checked, heldout_ids=HOLD, sparse_rows=npoints,
                max_local_xyz_difference=worst, original_manifest_sha256=sha(original),
                initial_velocity_source='original blurred ORB input values, per training frame')


def values(rows):
    return average([{k: row[k] for k in ('psnr','ssim','lpips')} for row in rows])


@torch.inference_mode()
def evaluate(scene, mode, budget, run):
    reference, times, provenance = raw_reference(scene)
    ctrl = read(run/'control.json')
    manifest = Path(ctrl['manifest'])
    validated = validate_input(scene,mode,manifest,reference,times)
    seq = Sequence.manifest(manifest)
    params = yaml.safe_load((run/'config.yaml').read_text())
    assert params['Mapper']['optimization_iters'] == budget and params['Mapper']['post_refinement']['max_steps'] == 0
    assert ctrl['analytic'] and ctrl['refine_motion'] and ctrl['full_lm'] and ctrl['skip_held_out_evaluation']
    trace = read(run/'adam-budget-trace.json')['optimization_windows']
    counts = [row['gaussian_update_calls'] for row in trace]
    assert counts == [20 if j==8 else budget for j in range(len(validated['training_ids']))]
    assert not params['Mapper']['CameraOptimizer']['use_camera_opt']
    assert ctrl['motion_adam']=='per-camera'
    # Native MODP dispatches step even with its SE3 optimizer disabled. In that case
    # the method has no optimizer and no parameters; inspect the actual exported poses below.
    camera_dispatches=sum(row['camera_step_calls'] for row in trace)
    native = read(run/'tracked_info.json')['cameras']
    motion = {v['dataset_index']:v for v in read(run/'camera_motion.json')}
    assert set(motion) == set(validated['training_ids'])
    trained = {v['uid']:v for v in native}
    assert [seq.records[c['uid']]['dataset_index'] for c in native] == validated['training_ids']
    max_drift = 0.
    for uid,camera in trained.items():
        max_drift = max(max_drift, float(np.max(np.abs(np.array(camera['raw_pose']) - camera['pose']))))
        np.testing.assert_allclose(np.linalg.inv(camera['pose']), seq.records[uid]['c2w'], rtol=0,atol=1.e-5)
    assert max_drift == 0
    fields = PlyData.read(run/'point_cloud.ply')['vertex'].data
    assert all(np.isfinite(fields[key]).all() for key in fields.dtype.names)
    model = load_model(run, 'cuda')
    transfer = ctrl['color_transfer']
    sharp_model = linear_model(model,transfer)
    metrics = Metrics(True, 'cuda')
    aa = params['Model']['use_anti_aliasing']
    folder = ROOT/scene/f'{budget}-{mode}'
    folder.mkdir(exist_ok=True,parents=True)
    held, blurred = [], []
    for uid, row in enumerate(seq.records):
        j=row['dataset_index']
        obs=seq.load(uid,0,'cuda')
        assert obs.rgb.shape==(400,600,3)
        if row['split']=='test':
            pose=reference[j]
            cam=replace(obs.camera,rotation=obs.rgb.new_tensor(pose[:3,:3]),center=obs.rgb.new_tensor(pose[:3,3]),antialias=aa)
            assert cam.exposure==0 and torch.equal(obs.rgb,obs.reference)
            predicted=encode_display(sharp_linear(sharp_model,cam).rgb,transfer).clamp(0,1)
            held.append(dict(id=j,**metrics.measure(predicted,obs.reference)))
            pixels=(predicted.cpu().numpy()*255).round().astype('uint8')
            Image.fromarray(pixels).save(folder/f'{j:03d}.png')
        else:
            p=np.linalg.inv(trained[uid]['pose'])
            st=motion[j];assert abs(times[j]-st['exposure_seconds'])<1.e-12
            cam=replace(obs.camera,rotation=obs.rgb.new_tensor(p[:3,:3]),center=obs.rgb.new_tensor(p[:3,3]),
                        velocity=obs.rgb.new_tensor(st['velocity']),angular=obs.rgb.new_tensor(st['angular']),
                        exposure=times[j],antialias=aa)
            predicted=render_model(model,cam,transfer).clamp(0,1)
            blurred.append(dict(id=j,**metrics.measure(predicted,obs.rgb)))
    assert [v['id'] for v in held]==HOLD
    result=dict(scene=scene,mode=mode,steps=budget,source=provenance,training_input=validated,run=str(run.resolve()),
        ply_sha256=sha(run/'point_cloud.ply'),gaussians=len(fields),calls=sum(counts),max_frozen_w2c_element_change=max_drift,
        noop_camera_step_dispatches=camera_dispatches,
        heldout=dict(mean=values(held),views=held),blurred_training=dict(mean=values(blurred),views=blurred))
    save(folder/'verified.json',result)
    print(scene,mode,budget,result['heldout']['mean'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',choices=SCENES)
    parser.add_argument('--mode',choices=('orb','gt'))
    parser.add_argument('--steps',type=int,choices=(100,1000))
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.run is None:
        check={s:raw_reference(s)[2] for s in SCENES}
        save(ROOT/'dataset-camera-files.json',check)
    else:
        assert args.scene and args.mode and args.steps
        torch.set_num_threads(2)
        evaluate(args.scene,args.mode,args.steps,args.run)
