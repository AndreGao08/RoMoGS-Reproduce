"""Audit timing on ETH3D and score the reliably identified Figure 6 crop."""

from dataclasses import replace
import json
from statistics import mean

import cv2
import numpy as np
import torch

from audit_eth3d_figure6 import FIG
from audit_synthetic_camera_calibration_cv import load_pose
from romo_gs.render import render
from romo_gs.run import Metrics
from romo_gs.sequence import Sequence
from run_eth3d_sampled_lm import MANIFEST, MODES, OUT, archived_schedule, read


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def png(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop(bounds, shape, target):
    x0, y0, x1, y1 = bounds
    h, w = target
    xx, yy = np.meshgrid(x0 + (np.arange(w)+.5)*(x1-x0)/w-.5,
                         y0 + (np.arange(h)+.5)*(y1-y0)/h-.5)

    def pick(image):
        before = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_LINEAR)
        return cv2.remap(before, xx.astype(np.float32), yy.astype(np.float32), cv2.INTER_LINEAR)

    return pick


def score(metrics, target, image):
    return metrics.measure(torch.as_tensor(image, device='cuda', dtype=torch.float32) / 255,
                           torch.as_tensor(target, device='cuda', dtype=torch.float32) / 255)


def write_comparison(images, filepath, titles):
    from PIL import Image, ImageDraw

    nrow, ncol = len(images), len(images[0])
    height, width = images[0][0].shape[:2]
    caption = 28
    canvas = Image.new('RGB', (ncol * width, nrow * (height + caption)), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, columns in enumerate(images):
        for col, picture in enumerate(columns):
            x, y = col * width, row * (height + caption)
            array = np.clip(picture, 0, 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array), (x, y + caption))
            draw.text((x + 8, y + 8), titles[row][col], fill='black')
    canvas.save(filepath)


@torch.inference_mode()
def measure_run(name, sequence, chosen, history_keyframes, ref, select, metrics):
    output = OUT / name
    config = read(output / 'config.json')
    summary = read(output / 'summary.json')
    assert config['mode'] == MODES[name][0] and config['samples'] == MODES[name][1]
    assert config['lm_solver'] == 'full' and config['prune_ratio'] == 0
    assert config['exposure_ms'] == 20 and config['native_sh0']
    history = [json.loads(row) for row in (output/'history.jsonl').read_text().splitlines()]
    assert len(sequence.records) == len(history) == 218
    selected = [row['index'] for row in history if row['keyframe']]
    assert selected == history_keyframes
    assert len(selected) == summary['keyframes'] == 83
    assert all(o['dataset_index'] == row['dataset_index'] and o['timestamp'] == row['timestamp']
               for o, row in zip(sequence.records, history))
    assert sum(row['added'] - row['pruned'] for row in history) == summary['gaussians']
    assert sum(row['lm_accepted'] for row in history) == summary['lm_accepted'] > 0
    assert sum(row['seconds'] for row in history) == summary['mapping_seconds']

    time, refined = load_pose(output / 'refined.tum')
    input_time, input_poses = load_pose(output / 'input.tum')
    assert np.allclose(time, sequence.timestamps, atol=2e-9, rtol=0)
    assert np.array_equal(time, input_time)
    assert np.allclose(input_poses, [r['c2w'] for r in sequence.records], atol=2e-8, rtol=0)
    pose_delta = refined[chosen]
    splats = torch.load(output / 'map.pt', map_location='cuda', weights_only=True)
    theta = splats['theta']
    assert len(theta) == summary['gaussians'] and splats['settings']['native_sh0']
    obs = sequence.load(chosen, config['width'], 'cuda')
    input_camera = replace(obs.camera, antialias=config['antialias'], exposure=0)
    refined_camera = replace(input_camera, center=theta.new_tensor(pose_delta[:3,3]),
                             rotation=theta.new_tensor(pose_delta[:3,:3]))
    scores = {}
    crops = {}
    for label, view in (('common_input_pose', input_camera), ('refined_pose', refined_camera)):
        rgb = render(theta, view, 'sharp', backend='cuda', native_sh0=True,
                     color_transfer=config['color_transfer']).rgb
        crop_rgb = select(rgb.cpu().numpy() * 255)
        scores[label] = score(metrics, ref, crop_rgb)
        crops[label] = crop_rgb
    rotation = refined_camera.rotation @ input_camera.rotation.T
    scores['pose_offset_rotation_degrees'] = float(torch.rad2deg(((rotation.trace() - 1) / 2).clamp(-1,1).acos()))
    scores['pose_offset_center'] = float((refined_camera.center - input_camera.center).norm())
    scores['mapping_seconds'] = summary['mapping_seconds']
    scores['tracked_frames_per_second'] = len(history) / summary['mapping_seconds']
    scores['keyframes_per_second'] = summary['mapping_keyframes_per_second']
    scores['gaussians'] = summary['gaussians']
    scores['lm_accepted'] = summary['lm_accepted']
    scores['gaussian_count_at_ref_frame'] = history[chosen]['count']
    scores['keyframe_median_seconds'] = float(np.median([r['seconds'] for r in history if r['keyframe']]))
    return scores, crops


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    metadata, keyframes = archived_schedule()
    seq = Sequence.manifest(MANIFEST, exposure=.02)
    registered = read(OUT / 'figure6-reference-registration.json')
    first, second = registered
    assert first['nearest_raw_frames'][0]['dataset_index'] == 98
    assert first['nearest_raw_frames'][0]['grayscale_ssim'] - first['nearest_raw_frames'][1]['grayscale_ssim'] > .14
    assert second['nearest_raw_frames'][0]['grayscale_ssim'] < .45
    matched_uid = next(i for i, row in enumerate(metadata) if row['dataset_index'] == 98)
    assert matched_uid in keyframes
    image = png(FIG / 'row1-reference.png')
    select = crop(first['reference_crop_xyxy'], image.shape[:2], (192,310))
    reference = select(image)
    raw = select(png(seq.root / seq.records[matched_uid]['rgb']))
    metrics = Metrics(True,'cuda')
    label_order = ('sharp','samples5','samples10','analytic')
    published_panels = {name: png(FIG / f'row1-{name}.png') for name in label_order}
    paper_scores = {name: score(metrics, reference, pic) for name,pic in published_panels.items()}
    raw_score = score(metrics, reference, raw)
    previous = OUT.parent / 'eth3d-figure4-reference'
    modp_scores = {label: score(metrics, reference, select(png(previous / f'camera-shake-1-bright-{label}-098.png')))
                   for label in ('native', 'analytic')}
    measurements, crops_by_mode = {}, {}
    common = read(OUT / 'analytic' / 'config.json')
    for name in MODES:
        actual = read(OUT / name / 'config.json')
        for field in common.keys() | actual.keys():
            if field not in ('output', 'samples', 'mode'):
                assert common.get(field) == actual.get(field), field
        measurements[name], crops_by_mode[name] = measure_run(name, seq, matched_uid, keyframes, reference, select, metrics)
    names = ['No blur', '5 samples', '10 samples', 'Exposure integrated']
    write_comparison([
        [reference, *[published_panels[k] for k in label_order]],
        [raw, *[crops_by_mode[k]['common_input_pose'] for k in label_order]],
        [raw, *[crops_by_mode[k]['refined_pose'] for k in label_order]],
    ], OUT / 'figure6-crop-comparison.png', [
        ['Paper reference', *[f'Paper - {n}' for n in names]],
        ['Input frame 98', *[f'ORB pose - {n}' for n in names]],
        ['Input frame 98', *[f'Refined pose - {n}' for n in names]],
    ])
    report = {'reference_frame': 98, 'reference_manifest_index': matched_uid,
              'raw_crop_score': raw_score, 'original_paper_panels': paper_scores,
              'archived_public_modp_crop_scores': modp_scores,
              'same_input_and_keyframes': True, 'measurements': measurements,
              'reference_registration': registered}
    write(OUT / 'matched-audit.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
