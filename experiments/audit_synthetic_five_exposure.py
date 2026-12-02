"""Compare adjacent motion with exposure motion on spatially held-out training pixels."""

from argparse import ArgumentParser
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from fit_factory_shutter_from_training_pairs import (
    NODES, corrected_linear, fit_response, fit_sweeps, lut, tensor, validate_forward,
)
from fit_pool_blur_pairs import ARCHIVE
from romo_gs.deblurnerf import official_split
from romo_gs.sequence import Sequence, rgb_image
from run_synthetic_nominal_pose_factor import ROOT as NOMINAL, SCENES, load, train
from scripts.audit_training_views import archive_image, reference_provenance
from scripts.refine_shutter_from_map import camera_at, camera_points, sharp_map, warp
from verify_factory_reference_depth import depth_image


ROOT = Path('runs/validation/synthetic-five-paired-exposure')
VALIDATION = ROOT.parent
FIT_COUNT = 2400
CHECK_COUNT = 3000
CASES = ('no_exposure', 'adjacent', 'adjacent_rescaled', 'sweep', 'sweep_midpoint')


def mean_squared(prediction, target):
    return (prediction - target).square().mean(dim=(-1, -2))


def stable_pixels(depth, eligible, seed):
    """Hold out 16-pixel blocks and discard the one-pixel seams between them."""
    h, w = depth.shape
    kernel = np.ones((7, 7), dtype=np.uint8)
    z = np.where(eligible, depth, 0).astype(np.float32)
    zmin, zmax = cv2.erode(z, kernel), cv2.dilate(z, kernel)
    stable = (zmin > .05) & (zmax < 1.08 * zmin)
    stable[:26] = stable[-26:] = stable[:, :36] = stable[:, -36:] = False
    y, x = np.indices((h, w))
    stable &= (x % 16 > 0) & (x % 16 < 15) & (y % 16 > 0) & (y % 16 < 15)
    held = (x // 16 + 3 * (y // 16)) % 4 == 0
    rng = np.random.default_rng(seed)
    groups = []
    for mask, count in ((stable & ~held, FIT_COUNT), (stable & held, CHECK_COUNT)):
        ys, xs = np.nonzero(mask)
        minimum = FIT_COUNT if not groups else 2000
        if len(xs) < minimum:
            raise ValueError(f'Only {len(xs)} stable pixels for axis depth on frame {seed - 1700}')
        subset = rng.choice(len(xs), min(count, len(xs)), replace=False)
        groups.append(np.column_stack((xs[subset], ys[subset])))
    return np.concatenate(groups), z, int(stable.sum())


def scene_depth(name, idx, theta, camera, config, scale):
    if name == 'blurfactory':
        depth = depth_image(idx) / scale
        return depth, (depth > .05) & (depth < 18)
    if name == 'blurtanabata':
        source = VALIDATION / 'tanabata-blender-depth' / f'depth_{idx:04d}.exr'
        depth = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        depth = (depth if depth.ndim == 2 else depth[..., 0]) / scale
        return depth, np.isfinite(depth) & (depth > .05) & (depth < 18)
    with torch.no_grad():
        pred = sharp_map(theta, camera, config['color_transfer'], native_sh0=config['native_sh0'])
        depth = pred.expected_depth.cpu().numpy()
        valid = ((pred.coverage > .91) & (pred.expected_depth > .05)
                 & torch.isfinite(pred.expected_depth)).cpu().numpy()
    return depth, valid


def cases_fit(ref, points, target, camera, informed_seed=None):
    """Fit independent magnitudes, directions and exposure centers on fit pixels only."""
    K = camera.intrinsics
    old = torch.cat((camera.velocity, camera.angular)) * camera.exposure
    zero = torch.zeros_like(old)
    depth_unit = points[:, 2].median().item()
    units = old.new_tensor([.035 * depth_unit] * 3 + [.035] * 3)
    starts = old.new_tensor([
        [0, 0, 0, 0, 0, 0], [.4, 0, 0, 0, 0, 0], [0, .4, 0, 0, 0, 0],
        [0, 0, .4, 0, 0, 0], [0, 0, 0, .45, .45, 0],
        [0, 0, 0, .45, -.45, 0], [0, 0, 0, 0, .45, .45],
        [0, 0, 0, .45, 0, -.45],
    ])
    starts = torch.cat(((old / units).clamp(-3, 3)[None], starts))
    if informed_seed is not None:
        starts = torch.cat(((informed_seed / units).clamp(-3, 3)[None], starts))

    def error(sweep, shift, subset):
        prediction = warp(ref, points[subset], sweep, shift, K, 'gamma22')
        return mean_squared(prediction, target[subset])

    fit = slice(0, FIT_COUNT)
    check = slice(FIT_COUNT, None)
    with torch.no_grad():
        scales = torch.cat((torch.zeros_like(old[:1]), torch.logspace(-2, 1, 97, device=old.device)))
        scale_err = torch.cat([error(group[:, None] * old, zero.expand(len(group), -1), fit)
                               for group in scales.split(24)])
        scale = scales[scale_err.argmin()]

    def optimize(initial, with_shift):
        weight = torch.nn.Parameter(initial.clone())
        bias = torch.nn.Parameter(torch.zeros_like(weight), requires_grad=with_shift)
        optimizer = torch.optim.Adam((weight, bias), lr=.065)
        for step in range(125):
            if step == 82:
                optimizer.param_groups[0]['lr'] = .022
            optimizer.zero_grad(set_to_none=True)
            sweep = weight.clamp(-3.2, 3.2) * units
            shift = bias.clamp(-.8, .8) * units
            score = error(sweep, shift, fit)
            regularizer = 1e-6 * weight.square().sum(-1) + 4e-6 * bias.square().sum(-1)
            (score + regularizer).sum().backward()
            optimizer.step()
        with torch.no_grad():
            sweep = weight.clamp(-3.2, 3.2) * units
            shift = bias.clamp(-.8, .8) * units
            score = error(sweep, shift, fit)
            choice = score.argmin()
            return sweep[choice], shift[choice]

    sweep, _ = optimize(starts, False)
    precise, midpoint = optimize(torch.cat((sweep[None] / units, starts[:3])), True)
    velocities = torch.stack((zero, old, old * scale, sweep, precise))
    offsets = torch.stack((zero, zero, zero, zero, midpoint))
    with torch.no_grad():
        fitting = -10 * error(velocities, offsets, fit).log10()
        checking = -10 * error(velocities, offsets, check).log10()
        points_check = points[check]
        x, y, z = points_check.unbind(-1)
        delta = torch.linalg.cross(velocities[:, None, 3:].expand(-1, len(z), -1),
                                   points_check[None].expand(len(velocities), -1, -1))
        delta += velocities[:, None, :3]
        motion = (delta[..., :2] - delta[..., 2:] * points_check[:, :2] / z[:, None])
        motion = motion * K[:2] / z[:, None]
        lengths = torch.linalg.vector_norm(motion, dim=-1).median(dim=1).values
        one, two = motion[1].flatten(), motion[-1].flatten()
        direction = abs(torch.nn.functional.cosine_similarity(one, two, dim=0).item())
    return ({case: dict(fit_psnr=float(fitting[i]), check_psnr=float(checking[i]),
                       sweep=velocities[i].tolist(), offset=offsets[i].tolist(),
                       median_motion_px=float(lengths[i])) for i, case in enumerate(CASES)},
            float(scale), direction)


def factory_color(frames, lens):
    """Fit a common monotone response solely on fitting-side blurred pixels."""
    rgba = torch.as_tensor(np.stack([f[2] for f in frames]), device='cuda').long()
    response = torch.nn.Parameter(tensor([[-6., 5.] + [0.] * (NODES - 1)] * 3))
    sharp_nchw = rgba.permute(0, 3, 1, 2).contiguous()
    coords, target = map(torch.stack, zip(*[(f[1], f[3]) for f in frames], strict=True))
    zero = coords.new_zeros(len(frames), 6)
    fit_response(response, sharp_nchw, target, coords, zero, lens, 65)
    sweep = torch.stack([torch.cat((f[4].velocity, f[4].angular)) * f[4].exposure
                         for f in frames])
    for stage, (sweep_steps, response_steps) in enumerate(((100, 65), (75, 55))):
        with torch.no_grad():
            colors = corrected_linear(rgba, lut(response))
        sweep = fit_sweeps(coords, target, colors, lens, sweep, sweep_steps, expanded=stage == 0)
        fit_response(response, sharp_nchw, target, coords, sweep, lens, response_steps)
    with torch.no_grad():
        return corrected_linear(rgba, lut(response)).detach(), lut(response).tolist(), sweep


def fit_scene(name):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    run = NOMINAL / name / 'nominal'
    cfg = load(run / 'config.json')
    path = Path(cfg['manifest'])
    original = load(path)
    seq = Sequence.manifest(path, cfg['exposure_ms'] / 1000)
    theta = (None if name in ('blurfactory', 'blurtanabata') else
             torch.load(run / 'map.pt', map_location='cuda', weights_only=True)['theta'])
    scene = Path('data/deblurnerf') / name
    images, _, K, h, w, held = official_split(scene)
    lens = (tensor(K[:2]), tensor(K[2:]), tensor([w - 1, h - 1]))
    validate_forward(lens)
    assert {r['dataset_index'] for r in seq.records if r['split'] == 'test'} == held
    scale = original['held_out_pose_alignment']['scale']
    frames = []
    hashes = {}
    with ZipFile(ARCHIVE) as archive:
        local_clear = name in ('blurfactory', 'blurtanabata')
        if not local_clear:
            assert reference_provenance(archive, scene, images, held)['all_holdout_images_match']
        for j, r in enumerate(seq.records):
            idx = r['dataset_index']
            if idx in held:
                continue
            assert r['split'] == 'train' and not r.get('reference') and not r.get('depth')
            obs = seq.load(j, cfg['width'], 'cuda')
            camera = replace(obs.camera, antialias=cfg['antialias'])
            if local_clear:
                rgb = rgb_image(VALIDATION / 'deblurnerf-official-clear' / name / f'{idx:03d}.png')
            else:
                rgb = archive_image(archive, f'bad-nerf-gtK-colmap-nvs/{name}/images_test/{idx:03d}.png')
            assert obs.rgb.shape == rgb.shape == (h, w, 3)
            hashes[idx] = hashlib.sha256(rgb.tobytes()).hexdigest()
            depth, valid = scene_depth(name, idx, theta, camera, cfg, scale)
            pixels, z, support = stable_pixels(depth, valid, 1700 + idx)
            x, y = pixels.T
            points = camera_points(tensor(pixels), tensor(z[y, x]), camera.intrinsics)
            target = obs.rgb[y, x]
            frames.append((idx, points, rgb, target, camera, support))

    if name == 'blurfactory':
        colors, response, source_sweeps = factory_color(frames, lens)
    else:
        colors, response, source_sweeps = None, None, None
    records = []
    for j, (idx, points, rgb, target, cam, support) in enumerate(frames):
        ref = colors[j] if colors is not None else tensor(rgb).permute(2, 0, 1).div(255).pow(2.2)
        cases, best_scale, direction = cases_fit(
            ref[None], points, target, cam, None if source_sweeps is None else source_sweeps[j]
        )
        records.append(dict(dataset_index=idx, good_pixels=support, check_pixel_count=len(points)-FIT_COUNT,
                            scale=best_scale,
                            adjacent_free_direction_abs_cos=direction, cases=cases))
        print(name, idx, {case: round(vals['check_psnr'], 2) for case, vals in cases.items()},
              'scale', round(best_scale, 3), 'cos', round(direction, 3), flush=True)
    depth_source = ('original Blender camera-axis Z' if theta is None
                    else 'frozen nominal-training-pose Gaussian map coverage-filtered expected depth')
    means = {case: float(np.mean([r['cases'][case]['check_psnr'] for r in records])) for case in CASES}
    report = dict(scene=name, means=means, frames=records, spatial_fit_pixels=FIT_COUNT,
                  spatial_check_max_pixels=CHECK_COUNT, held_out_frames=sorted(held), source_run=str(run),
                  clear_training_rgb_sha256=hashes, depth_source=depth_source, factory_response=response)
    (out / 'pixel-audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(name, 'spatial check means', means, flush=True)


def map_scene(name, variant):
    run = NOMINAL / name / 'nominal'
    cfg = load(run / 'config.json')
    src = Path(cfg['manifest'])
    seq = Sequence.manifest(src, cfg['exposure_ms'] / 1000)
    doc = load(src)
    report = load(ROOT / name / 'pixel-audit.json')
    fits = {f['dataset_index']: f['cases'][variant] for f in report['frames']}
    for j, row in enumerate(doc['frames']):
        if row['split'] == 'test':
            assert row['dataset_index'] in report['held_out_frames']
            continue
        assert not row.get('reference') and not row.get('depth')
        obs = seq.load(j, cfg['width'], 'cpu')
        old = obs.camera
        fit = fits[row['dataset_index']]
        new = camera_at(old, old.center.new_tensor(fit['sweep']), old.center.new_tensor(fit['offset']))
        row['velocity'], row['angular'] = new.velocity.tolist(), new.angular.tolist()
        if variant == 'sweep_midpoint':
            pose = np.asarray(row['c2w'])
            pose[:3, :3], pose[:3, 3] = new.rotation.numpy(), new.center.numpy()
            row['c2w'] = pose.tolist()
            # World landmarks stay fixed. A shifted shutter center should observe a different ray.
    doc['source'] += f', diagnostic nominal poses and paired training exposure {variant}'
    doc['exposure_protocol']['motion_initialization'] = f'clean_training_pair_diagnostic_{variant}'
    output = ROOT / name / f'{variant}.json'
    output.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n')
    relative = (ROOT / name / variant).resolve()
    train(name, cfg, output, str(relative))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'sweep', 'sweep_midpoint'))
    p.add_argument('scenes', nargs='*', choices=SCENES, default=None)
    args = p.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    for name in args.scenes or SCENES:
        if args.action == 'fit':
            fit_scene(name)
        else:
            map_scene(name, args.action)


if __name__ == '__main__':
    main()
