"""Test projection-bounded midpoint updates using only the past map and blurry RGB."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from romo_gs.geometry import so3_exp
from romo_gs.mapper import Mapper
from romo_gs.render import render
from romo_gs.run import main as map_sequence
from scripts.refine_shutter_from_map import camera_at, camera_points, prefit, robust, sharp_map


ROOT = Path('runs/validation/synthetic-frozen-map-pose-support')
BASELINE = ROOT.parent / 'synthetic-frozen-map-shutter-five'
SCENES = ('blurfactory', 'blurtanabata', 'blurpool', 'blurwine', 'blurcozy2room')


def read(path):
    return json.loads(path.read_text())


def support(sharp, view):
    z = sharp.expected_depth
    clean_depth = torch.where((z > .08) & torch.isfinite(z) & (sharp.coverage > .86), z, 0)
    near = -F.max_pool2d(-clean_depth[None, None], 5, 1, 2)[0, 0]
    far = F.max_pool2d(clean_depth[None, None], 5, 1, 2)[0, 0]
    intensity = sharp.rgb.mean(-1)
    edge = ((intensity - torch.roll(intensity, 1, 0)).abs()
            + (intensity - torch.roll(intensity, 1, 1)).abs())
    y, x = torch.meshgrid(torch.arange(view.height, device=z.device),
                          torch.arange(view.width, device=z.device), indexing='ij')
    mask = ((near > .08) & (far < 1.12 * near) & (edge > .008)
            & (x >= 15) & (x < view.width - 15) & (y >= 15) & (y < view.height - 15))
    return mask, x, y


def project(points, k):
    return points[..., :2] * k[:2] / points[..., 2:].clamp_min(.01) + k[2:]


def projection_jacobian(frame, local):
    cam = frame.obs.camera
    world_rel = local @ cam.rotation.T
    # Differentiate the left rotation update in Keyframe.camera and then the pinhole projection.
    eye = torch.eye(3, device=local.device, dtype=local.dtype)
    d_translation = -cam.rotation.T * (.05 * frame.pose_scale)
    d_rotation = (torch.linalg.cross(world_rel[:, None, :].expand(-1, 3, -1),
                                    eye[None].expand(len(local), -1, -1)) @ cam.rotation).transpose(1, 2)
    d_rotation *= .055 * frame.pose_scale
    deriv = torch.cat((d_translation[None].expand(len(local), -1, -1), d_rotation), dim=2)
    ray = local[:, :2] / local[:, 2:]
    derivative = (deriv[:, :2] - ray[:, :, None] * deriv[:, 2:])
    return derivative * (cam.intrinsics[:2] / local[:, 2:])[:, :, None]


@torch.no_grad()
def bound_pose(frame, local, radius):
    camera = frame.obs.camera
    deriv = projection_jacobian(frame, local)
    flat = deriv.flatten(0, 1)
    gram = flat.T @ flat / len(local)
    original = project(local, camera.intrinsics)
    world_rel = local @ camera.rotation.T
    counter = torch.zeros(4, dtype=gram.dtype, device=gram.device)

    def step_bound(optimizer, args, kwargs):
        if frame.pose_offset.grad is None:
            return
        with torch.no_grad():
            offset = frame.pose_offset
            before = torch.dot(offset, gram @ offset).clamp_min(1e-12).sqrt()
            counter[0].add_(1)
            counter[1].add_(before > radius)
            offset.mul_((radius / before).clamp(max=1))
            # Normalize once more with full perspective to account for linearization error.
            delta = so3_exp(offset[3:] * (.055 * frame.pose_scale)) @ camera.rotation
            xyz = (world_rel - offset[:3] * (.05 * frame.pose_scale)) @ delta
            pixels = project(xyz, camera.intrinsics)
            exact = (pixels - original).square().sum(-1).mean().clamp_min(1e-12).sqrt()
            offset.mul_((radius / exact).clamp(max=1))
            counter[2].copy_(torch.maximum(counter[2], before))
            counter[3].copy_(torch.maximum(counter[3], exact))

    frame.optimizer.register_step_post_hook(step_bound)
    return counter, local


@torch.inference_mode()
def certify(mapper, frame, original, fitted, report):
    theta = mapper.map.theta.detach()
    transfer = mapper.settings.color_transfer
    native = mapper.settings.native_sh0
    frame.obs = replace(frame.obs, camera=original)
    reference_view, target = frame.image_at(2)
    frame.obs = replace(frame.obs, camera=fitted)
    fitted_view, _ = frame.image_at(2)
    sweep = reference_view.center.new_tensor(report['candidate_sweep'])
    motion_only = camera_at(reference_view, sweep, torch.zeros_like(sweep))
    sharp = sharp_map(theta, reference_view, transfer, native_sh0=native)
    mask, x, y = support(sharp, reference_view)
    validate = mask & ((x // 10 + 3 * (y // 10)) % 4 == 0)
    baseline = render(theta, motion_only, 'analytic', color_transfer=transfer,
                      backend='cuda', native_sh0=native)
    moved = render(theta, fitted_view, 'analytic', color_transfer=transfer,
                   backend='cuda', native_sh0=native)
    old_loss = float(robust(baseline.rgb, target, validate))
    new_loss = float(robust(moved.rgb, target, validate))
    accepted = 0
    quartiles = []
    for side_y in (False, True):
        for side_x in (False, True):
            portion = validate & ((x >= reference_view.width // 2) == side_x)
            portion &= ((y >= reference_view.height // 2) == side_y)
            count = int(portion.sum())
            if count < 60:
                continue
            a = float(robust(baseline.rgb, target, portion))
            b = float(robust(moved.rgb, target, portion))
            quartiles.append(dict(pixels=count, before=a, after=b))
            accepted += b < a
    retain = float((moved.coverage[validate] >= .70).float().mean())
    baseline_retain = float((baseline.coverage[validate] >= .70).float().mean())
    trusted = (new_loss < .98 * old_loss and accepted >= 3 and retain >= .95)
    local = None
    if trusted:
        corrected = sharp_map(theta, fitted_view, transfer, native_sh0=native)
        stable, _, _ = support(corrected, fitted_view)
        pixels = torch.nonzero(stable)
        if len(pixels) >= 350:
            generator = torch.Generator(device=pixels.device).manual_seed(850 + frame.obs.index)
            pts = pixels[torch.randperm(len(pixels), generator=generator, device=pixels.device)[:256]]
            y, x = pts.T
            local = camera_points(pts.flip(1).to(sweep.dtype), corrected.expected_depth[y, x],
                                  fitted_view.intrinsics)
        else:
            trusted = False
    return trusted, local, dict(motion_only=old_loss, with_pose=new_loss, supporting_quadrants=accepted,
                                coverage=retain, motion_only_coverage=baseline_retain, quadrants=quartiles)


def run(scene, variant, radius, frontend):
    if frontend == 'causal-sift' and scene == 'blurfactory':
        archive = ROOT.parent / 'synthetic-frozen-map-shutter/factory-sift-motion-pose'
    else:
        archive = BASELINE / frontend / scene
    config = read(archive / 'config.json')
    rows = []
    constrained = []
    boot_pose_fixed = []
    last = None
    original_spawn = Mapper.spawn
    output = ROOT / frontend / variant / scene
    output.parent.mkdir(parents=True, exist_ok=True)
    assert config['backend'] == 'cuda' and config['mode'] == 'analytic'
    assert config['camera_refinement'] == 'joint' and not config['initialize_motion_from_map']
    assert not config['densify_after_optimization'] and not config['reference_dir']
    manifest = read(Path(config['manifest']))
    assert all(not r.get('reference') for r in manifest['frames'] if r['split'] == 'train')
    config['output'] = str(output)

    def spawn(self, frame, initial, starting=False, sparse_only=False):
        nonlocal last
        camera = frame.obs.camera
        if starting and variant == 'anchored_bootstrap':
            frame.refine_pose = False
            frame.pose_offset.requires_grad_(False)
            boot_pose_fixed.append(frame.obs.index)
        if not starting and not sparse_only and frame.refine_motion and camera.exposure > 0:
            prior = None
            if last is not None:
                rotation, sweep = last
                relative = camera.rotation.T @ rotation
                prior = torch.cat((relative @ sweep[:3], relative @ sweep[3:]))
            report = prefit(self, frame, 55, frame.refine_pose, prior)
            event = {'manifest_index': frame.obs.index, 'timestamp': frame.obs.timestamp,
                     'refers_to_previous_map_frames': self.processed_frames - 1, **report}
            if report['accepted']:
                revised = frame.obs.camera
                if variant != 'repeat':
                    trust, local, info = certify(self, frame, camera, revised, report)
                    event['pose_validation'] = dict(accepted=trust, **info)
                    if trust and variant in ('bounded', 'anchored_bootstrap'):
                        stats, xyz = bound_pose(frame, local.clone(), radius)
                        constrained.append((event, stats, xyz, frame))
                    elif not trust:
                        sweep = camera.center.new_tensor(report['candidate_sweep'])
                        zero = torch.zeros_like(sweep)
                        # The motion-only proposal must itself pass the original spatial gate.
                        if (info['motion_only'] < .99 * report['validation_before']
                                and info['motion_only_coverage'] >= .95):
                            revised = camera_at(camera, sweep, zero)
                        else:
                            revised = camera
                        frame.obs = replace(frame.obs, camera=revised)
                revised = frame.obs.camera
                last = (revised.rotation, torch.cat((revised.velocity, revised.angular)) * revised.exposure)
                event['applied_initial_center'] = revised.center.tolist()
                event['applied_initial_rotation'] = revised.rotation.tolist()
            rows.append(event)
        return original_spawn(self, frame, initial, starting, sparse_only)

    args0 = sys.argv[:]
    sys.argv = ['romo_gs.run']
    for key, value in config.items():
        if value is not None and value is not False:
            sys.argv.append('--' + key.replace('_', '-'))
            if value is not True:
                sys.argv.extend(map(str, value if isinstance(value, list) else [value]))
    Mapper.spawn = spawn
    try:
        map_sequence()
    finally:
        sys.argv = args0
        Mapper.spawn = original_spawn
    with torch.no_grad():
        for event, stats, local, frame in constrained:
            base = frame.obs.camera
            cam = frame.camera()
            world = local @ base.rotation.T + base.center
            final = (project((world - cam.center) @ cam.rotation, cam.intrinsics)
                     - project(local, base.intrinsics)).square().sum(-1).mean().sqrt().item()
            steps, clipped, largest, corrected = stats.tolist()
            assert final <= radius * 1.02, (scene, event['manifest_index'], final, radius)
            event['projection_bound'] = dict(adam_steps=int(steps), clipped_steps=int(clipped),
                                              largest_linear_prediction_px=largest,
                                              largest_exact_projection_px_before_final_clamp=corrected,
                                              final_displacement_px=final)
    data = dict(variant=variant, radius_px=radius, archive=str(archive), frames=rows,
                fixed_bootstrap_manifest_indices=boot_pose_fixed)
    (output / 'pose-support.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('repeat', 'gated', 'bounded', 'anchored_bootstrap'))
    parser.add_argument('scenes', nargs='+', choices=SCENES)
    parser.add_argument('--frontend', choices=('orb', 'causal-sift'), default='orb')
    parser.add_argument('--radius', type=float, default=2.0)
    args = parser.parse_args()
    if args.radius <= 0:
        parser.error('The displacement bound must be positive')
    torch.set_num_threads(4)
    for scene in args.scenes:
        run(scene, args.variant, args.radius, args.frontend)


if __name__ == '__main__':
    main()
