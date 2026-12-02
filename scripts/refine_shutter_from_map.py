"""Estimate a new blurry keyframe's shutter sweep with only the previously built map."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from romo_gs.color import decode_display, encode_display
from romo_gs.cuda_renderer import rasterize
from romo_gs.geometry import project, so3_exp
from romo_gs.mapper import Mapper
from romo_gs.render import render, tile_lists


def sharp_map(theta, camera, transfer, *, native_sh0=False):
    projected = project(theta, camera, native_sh0=native_sh0)
    h, w = camera.height, camera.width
    tiles = tile_lists(
        *projected[:4:2], projected[3], projected[6], 0.0, h, w, 8, compact=True
    )
    return rasterize(
        projected, tiles, h, w, 0.0, "sharp", 5, None, transfer, expected_depth=True
    )


def camera_points(pixels, z, intrinsics):
    focal, center = intrinsics[:2], intrinsics[2:]
    rays = (pixels - center) / focal
    return torch.cat((rays * z[:, None], z[:, None]), dim=-1)


def warp(predicted_sharp_linear, points, sweep, offset, intrinsics, transfer):
    """Pull the same camera-local surface into the prior map over one exposure."""
    time = torch.linspace(-0.45, 0.45, 10, dtype=points.dtype, device=points.device)[
        None, :, None
    ]
    centered = so3_exp(offset[:, 3:])
    rotation = centered[:, None] @ so3_exp(sweep[:, None, 3:] * time)
    xyz = torch.einsum("btij,nj->btni", rotation, points)
    xyz = xyz + offset[:, None, None, :3] + (sweep[:, None, :3] * time)[:, :, None]
    pixels = (
        xyz[..., :2] / xyz[..., 2:].clamp_min(0.01) * intrinsics[:2] + intrinsics[2:]
    )
    shape = pixels.new_tensor(
        [predicted_sharp_linear.shape[-1] - 1, predicted_sharp_linear.shape[-2] - 1]
    )
    grid = pixels / shape * 2.0 - 1.0
    reference = predicted_sharp_linear.expand(len(sweep), -1, -1, -1)
    values = F.grid_sample(
        reference, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    rgb = values.mean(dim=2).transpose(1, 2)
    return encode_display(rgb, transfer)


def robust(pred, target, mask=None):
    error = pred - target
    if mask is not None:
        error = error[mask]
    return (error.square() + 0.015**2).sqrt().mean(dim=(-1, -2)) - 0.015


def better_candidates(sharp, pixels, z, target, camera, prior, transfer, steps):
    depth_scale = z.median()
    raw = torch.cat((camera.velocity, camera.angular)) * camera.exposure
    units = raw.new_ones(6) * 0.04
    units[:3] *= depth_scale
    orig = (raw / units).clamp(-2.25, 2.25)
    directions = raw.new_tensor(
        (
            (0, 0, 0, 0.55, 0, 0),
            (0, 0, 0, 0, 0.55, 0),
            (0, 0, 0, 0.60, 0.60, 0),
            (0, 0, 0, 0.60, -0.60, 0),
            (0.55, 0, 0, 0, 0, 0),
            (0, 0.55, 0, 0, 0, 0),
        )
    )
    starts = [orig, 2 * orig, *directions]
    if prior is not None:
        starts.append((prior / units).clamp(-2.25, 2.25))
    initial = torch.stack(starts)
    param = torch.nn.Parameter(initial.clone())
    offset = torch.nn.Parameter(torch.zeros_like(initial))
    offsets = units * 0.55
    limits = raw.new_tensor([2.25, 2.25, 1.5, 2.25, 2.25, 1.5])
    opt = torch.optim.Adam((param, offset), lr=0.065)
    map_linear = decode_display(sharp, transfer).permute(2, 0, 1)[None]
    points = camera_points(pixels, z, camera.intrinsics)
    with torch.no_grad():
        best_params = initial.clone()
        best_offsets = offset.detach().clone()
        best_loss = initial.new_full((len(initial),), float("inf"))
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        sweep = param.clamp(-limits, limits) * units
        pose = offset.clamp(-1.0, 1.0) * offsets
        values = warp(map_linear, points, sweep, pose, camera.intrinsics, transfer)
        loss = (
            robust(values, target)
            + 0.0015 * offset.square().mean(-1)
            + 0.0003 * param.square().mean(-1)
        )
        with torch.no_grad():
            better = loss < best_loss
            best_loss[better] = loss[better]
            best_params[better] = sweep[better]
            best_offsets[better] = pose[better]
        if step < steps:
            loss.sum().backward()
            opt.step()
    order = best_loss.argsort()[:4]
    return [(best_params[int(i)], best_offsets[int(i)]) for i in order]


def camera_at(camera, sweep, offset):
    delta = so3_exp(offset[3:])
    velocity = delta.T @ sweep[:3] / camera.exposure
    angular = sweep[3:] / camera.exposure
    return replace(
        camera,
        rotation=camera.rotation @ delta,
        center=camera.center + camera.rotation @ offset[:3],
        velocity=velocity,
        angular=angular,
    )


def prefit(mapper, keyframe, steps, adjust_pose, prior):
    theta = mapper.map.theta.detach()
    camera, target = keyframe.image_at(2)
    transfer = mapper.settings.color_transfer
    native_sh0 = mapper.settings.native_sh0
    with torch.no_grad():
        sharp = sharp_map(theta, camera, transfer, native_sh0=native_sh0)
        depth = sharp.expected_depth
        y, x = torch.meshgrid(
            torch.arange(camera.height, device=depth.device),
            torch.arange(camera.width, device=depth.device),
            indexing="ij",
        )
        kernel = 5
        z = torch.where((depth > 0.08) & (sharp.coverage > 0.86), depth, 0)
        z_max = F.max_pool2d(z[None, None], kernel, 1, kernel // 2)[0, 0]
        z_min = -F.max_pool2d(-z.clamp_min(0)[None, None], kernel, 1, kernel // 2)[0, 0]
        intensity = sharp.rgb.mean(-1)
        edges = (intensity - torch.roll(intensity, 1, 0)).abs() + (
            intensity - torch.roll(intensity, 1, 1)
        ).abs()
        mask = (
            (z_min > 0.08)
            & (z_max < 1.12 * z_min)
            & (edges > 0.008)
            & (x >= 15)
            & (x < camera.width - 15)
            & (y >= 15)
            & (y < camera.height - 15)
        )
        validation = ((x // 10 + 3 * (y // 10)) % 4 == 0) & mask
        fitting = mask & ~validation
        where = torch.nonzero(fitting)
        if len(where) < 1500 or int(validation.sum().item()) < 350:
            return {
                "accepted": False,
                "reason": "insufficient_stable_textured_surface",
                "fit_count": len(where),
                "validation_count": int(validation.sum().item()),
            }
        rand = torch.Generator(device=depth.device).manual_seed(75 + keyframe.obs.index)
        where = where[
            torch.randperm(len(where), device=depth.device, generator=rand)[:2400]
        ]
        yi, xi = where.T
        pixels = torch.stack((xi, yi), dim=-1).to(depth.dtype)

    proposals = better_candidates(
        sharp.rgb, pixels, depth[yi, xi], target[yi, xi], camera, prior, transfer, steps
    )
    zero = depth.new_zeros(6)
    base_sweep = torch.cat((camera.velocity, camera.angular)) * camera.exposure
    proposals.insert(0, (base_sweep, zero))

    def forward(view):
        return render(theta, view, "analytic", color_transfer=transfer, backend="cuda", native_sh0=native_sh0)

    with torch.no_grad():
        # Choose the candidate on the fit pixels with the production renderer.
        # Validate exactly that one on disjoint image blocks.
        variants = []
        for sweep, offset in proposals:
            used_offset = offset if adjust_pose else zero
            view = camera_at(camera, sweep, used_offset)
            estimate = forward(view)
            loss = float(robust(estimate.rgb, target, fitting))
            variants.append((loss, sweep, used_offset, estimate))
        best_fit, best_sweep, best_offset, best = min(variants, key=lambda r: r[0])
        base_fit, _, _, base = variants[0]
        test_old = float(robust(base.rgb, target, validation))
        test_new = float(robust(best.rgb, target, validation))
        retain = float((best.coverage[validation] >= 0.70).float().mean())
        accepted = test_new < 0.99 * test_old and retain >= 0.95
        if accepted:
            original = keyframe.obs.camera
            revised = camera_at(original, best_sweep, best_offset)
            keyframe.obs = replace(keyframe.obs, camera=revised)
        row = {
            "accepted": accepted,
            "fit_count": int(fitting.sum()),
            "validation_count": int(validation.sum()),
            "fit_before": base_fit,
            "fit_candidate": best_fit,
            "validation_before": test_old,
            "validation_candidate": test_new,
            "validation_min_coverage_rate": retain,
            "base_sweep": base_sweep.tolist(),
            "candidate_sweep": best_sweep.tolist(),
            "candidate_pose_offset": best_offset.tolist(),
            "initial_world_rotation": camera.rotation.tolist(),
        }
        if accepted:
            actual = keyframe.obs.camera
            row["final_initial_velocity"] = actual.velocity.tolist()
            row["final_initial_angular"] = actual.angular.tolist()
        return row


def launch(source, output, steps, adjust_pose):
    events = []
    original_spawn = Mapper.spawn
    last = None

    def spawn_after_prefit(self, keyframe, initial, starting=False, sparse_only=False):
        nonlocal last
        camera = keyframe.obs.camera
        if (
            not starting
            and not sparse_only
            and keyframe.refine_motion
            and camera.exposure > 0
        ):
            prior = None
            if last is not None:
                rotation, sweep = last
                relative = camera.rotation.T @ rotation
                prior = torch.cat((relative @ sweep[:3], relative @ sweep[3:]))
            report = prefit(
                self, keyframe, steps, adjust_pose and keyframe.refine_pose, prior
            )
            events.append(
                {
                    "manifest_index": keyframe.obs.index,
                    "timestamp": keyframe.obs.timestamp,
                    **report,
                }
            )
            if report["accepted"]:
                actual = keyframe.obs.camera
                last = (
                    actual.rotation,
                    torch.cat((actual.velocity, actual.angular)) * actual.exposure,
                )
        return original_spawn(self, keyframe, initial, starting, sparse_only)

    settings = json.loads((source / "config.json").read_text())
    if settings.get("backend") != "cuda" or settings.get("mode") != "analytic":
        raise ValueError(
            "Frozen-map motion initialization requires the CUDA analytic renderer"
        )
    settings["output"] = str(output)
    from romo_gs.run import main

    arguments = ["romo_gs.run"]
    for key, value in settings.items():
        if value is None or value is False:
            continue
        arguments.append("--" + key.replace("_", "-"))
        if value is not True:
            arguments.extend(map(str, value if isinstance(value, list) else [value]))
    old_argv = sys.argv
    Mapper.spawn = spawn_after_prefit
    sys.argv = arguments
    try:
        main()
    finally:
        Mapper.spawn = original_spawn
        sys.argv = old_argv
    (output / "frozen_map_motion_fit.json").write_text(
        json.dumps(
            {
                "execution_uses_only_earlier_map_and_current_blurry_rgb": True,
                "updates_pose": adjust_pose,
                "warp_iterations": steps,
                "frames": events,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=55)
    p.add_argument(
        "--pose",
        action="store_true",
        help="Also apply the fitted small pose correction",
    )
    args = p.parse_args()
    if args.steps <= 0:
        p.error("Use a positive number of warp fitting steps")
    launch(args.source, args.output, args.steps, args.pose)
