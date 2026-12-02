"""Estimate Factory's blur using its sharp training counterparts and verified depth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from romo_gs.deblurnerf import official_split
from romo_gs.geometry import so3_exp
from romo_gs.sequence import rgb_image
from verify_factory_reference_depth import CLEAR, SCENE, depth_image, stable


DEVICE = "cuda"
NODES = 11
SAMPLES = 10
FIT, CHECK = slice(0, 2400), slice(2400, None)


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32, device=DEVICE)


def lut(logits):
    lower = logits[:, 0].sigmoid()
    span = (1 - lower) * logits[:, 1].sigmoid()
    intervals = logits[:, 2:].softmax(-1).cumsum(-1)
    knots = torch.cat(
        (lower[:, None], lower[:, None] + span[:, None] * intervals), dim=1
    )
    grid = torch.linspace(0.0, NODES - 1, 256, device=DEVICE)
    index = grid.long().clamp(max=NODES - 2)
    fraction = grid - index
    return knots[:, index].lerp(knots[:, index + 1], fraction)


def build(manifest, nominal, intrinsics, tests):
    align = manifest["held_out_pose_alignment"]
    world_to_map = np.asarray(align["rotation"]).T
    scale = align["scale"]
    records = [row for row in manifest["frames"] if row["split"] == "train"]
    ids, coords, patches, blurry, sharp, initial = [], [], [], [], [], []
    K = np.asarray(intrinsics)
    for row in records:
        idx = row["dataset_index"]
        assert idx not in tests
        frame = rgb_image(row["rgb"])
        reference = rgb_image(CLEAR / f"{idx:03d}.png")
        depth = depth_image(idx) / scale
        height, width = depth.shape
        good = stable(depth)
        good[:35] = good[-35:] = False
        good[:, :45] = good[:, -45:] = False
        y, x = np.nonzero(good)
        take = np.random.default_rng(222 + idx).choice(len(x), 6000, replace=False)
        x, y = x[take], y[take]
        ray = np.c_[(np.column_stack((x, y)) - K[2:]) / K[:2], np.ones(len(x))]
        local = ray * depth[y, x, None]
        map_axes = np.asarray(row["c2w"])[:3, :3]
        into_nominal = nominal[idx, :3, :3].T @ world_to_map.T @ map_axes
        old = (
            np.r_[into_nominal @ row["velocity"], into_nominal @ row["angular"]] * 0.020
        )
        ids.append(idx)
        coords.append(local)
        patches.append(reference[y, x])
        blurry.append(frame[y, x] / 255)
        sharp.append(reference)
        initial.append(old)
    return (
        ids,
        tensor(coords),
        np.asarray(patches),
        tensor(blurry),
        np.asarray(sharp),
        tensor(initial),
    )


def grid_for(poses, points, focal, center, size, *, centered=False):
    times = (
        torch.arange(SAMPLES, device=DEVICE) + (0.5 if centered else 0.0)
    ) / SAMPLES - 0.5
    times = times[None, :, None]
    R = so3_exp(times * poses[:, None, 3:])
    xyz = (
        torch.einsum("btij,bnj->btni", R, points)
        + (times * poses[:, None, :3])[:, :, None, :]
    )
    uv = xyz[..., :2] / xyz[..., 2:].clamp_min(1e-4)
    return (uv * focal + center) / size * 2 - 1


def corrected_linear(reference, curve):
    red, green, blue = [curve[i][reference[..., i]] for i in range(3)]
    return torch.stack((red, green, blue), dim=1).clamp_min(5e-5).pow(2.2)


def render(poses, points, colors, lens, centered=False):
    return (
        F.grid_sample(
            colors,
            grid_for(poses, points, *lens, centered=centered),
            align_corners=True,
            mode="bilinear",
            padding_mode="border",
        )
        .mean(2)
        .permute(0, 2, 1)
        .clamp_min(5e-7)
        .pow(1 / 2.2)
    )


def squared(values, target):
    return (values - target).square().mean(dim=(-1, -2))


def psnr(values):
    return -10 * values.clamp_min(1e-12).log10()


def fit_response(logits, reference, target, points, sweeps, lens, steps):
    opt = torch.optim.Adam([logits], lr=0.075)
    fixed_grid = grid_for(sweeps, points[:, FIT], *lens).detach()
    B, C, H, W = reference.shape
    gx, gy = fixed_grid.unbind(-1)
    x = ((gx + 1) * 0.5 * (W - 1)).clamp(0, W - 1)
    y = ((gy + 1) * 0.5 * (H - 1)).clamp(0, H - 1)
    ix, iy = x.long(), y.long()
    dx, dy = x - ix, y - iy
    batch = torch.arange(B, device=DEVICE)[:, None, None]
    hwc = reference.permute(0, 2, 3, 1)
    samples = torch.stack(
        tuple(
            hwc[batch, (iy + iyoff).clamp(max=H - 1), (ix + ixoff).clamp(max=W - 1)]
            for iyoff, ixoff in ((0, 0), (0, 1), (1, 0), (1, 1))
        ),
        dim=-2,
    )
    weights = torch.stack(
        ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), dim=-1
    )
    color = torch.arange(3, device=DEVICE)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sampled = lut(logits)[color, samples].pow(2.2)
        mapped = (
            ((sampled * weights[..., None]).sum(dim=-2))
            .mean(dim=1)
            .clamp_min(5e-7)
            .pow(1 / 2.2)
        )
        data_loss = (mapped - target[:, FIT]).square().mean()
        curvature = logits[:, 2:].diff(n=2, dim=-1).square().mean()
        loss = data_loss + 1e-5 * curvature
        loss.backward()
        opt.step()


def fit_sweeps(points, target, colors, lens, seed, steps, expanded):
    count = len(points)
    fixed = seed.new_tensor(
        [
            [0, 0.045, 0.02, 0.00, 0.00, 0.0],
            [-0.03, -0.040, 0.0, -0.02, 0.00, 0.01],
            [0, 0.0, 0.05, 0.0, 0.018, -0.015],
        ]
    )
    guesses = (
        torch.cat(
            (seed[:, None], -seed[:, None], fixed[None].expand(count, -1, -1)), dim=1
        )
        if expanded
        else seed[:, None]
    )
    count_starts = guesses.shape[1]
    bounds = seed.new_tensor([0.25, 0.25, 0.25, 0.10, 0.10, 0.10])
    norms = seed.new_tensor([0.06, 0.06, 0.06, 0.025, 0.025, 0.025])
    params = torch.nn.Parameter((guesses / norms).flatten(0, 1))
    opt = torch.optim.Adam([params], lr=0.075)
    points = points[:, FIT].repeat_interleave(count_starts, 0)
    targets = target[:, FIT].repeat_interleave(count_starts, 0)
    batch = colors.repeat_interleave(count_starts, 0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pose = (params * norms).clamp(-bounds, bounds)
        losses = squared(render(pose, points, batch, lens), targets)
        obj = (losses + 3e-6 * params.square().mean(-1)).sum()
        obj.backward()
        opt.step()
    with torch.no_grad():
        candidates = (params * norms).clamp(-bounds, bounds)
        score = squared(render(candidates, points, batch, lens), targets).reshape(
            count, count_starts
        )
        choice = score.argmin(1)
        return candidates.reshape(count, count_starts, 6)[
            torch.arange(count, device=DEVICE), choice
        ]


def validate_forward(lens):
    points = tensor([[[0.1, -0.06, 2.0], [0.2, 0.15, 1.3]]])
    move = tensor([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]])
    projected = grid_for(move, points, *lens)
    step = 0.1 * lens[0][0] / points[0, :, 2] * 2 / lens[2][0] / SAMPLES
    torch.testing.assert_close(
        projected[0, 1:, :, 0] - projected[0, :-1, :, 0],
        step[None].expand(SAMPLES - 1, -1),
        atol=1e-6,
        rtol=1e-5,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    source = json.loads(args.manifest.read_text())
    for row in source["frames"]:
        for key in ("rgb", "reference", "landmarks", "depth"):
            if key in row:
                row[key] = str((args.manifest.parent / row[key]).resolve(strict=True))
    _, nominal, intrinsics, h, w, tests = official_split(SCENE)
    assert tests == {0, 8, 16, 24, 32}
    ids, points, _, target, rgb, prev = build(source, nominal, intrinsics, tests)
    assert not tests & set(ids)
    lens = (tensor(intrinsics[:2]), tensor(intrinsics[2:]), tensor([w - 1, h - 1]))
    validate_forward(lens)
    reference = torch.as_tensor(rgb, device=DEVICE).long()
    reference_nchw = reference.permute(0, 3, 1, 2).contiguous()
    logits = torch.nn.Parameter(tensor([[-6.0, 5.0] + [0.0] * (NODES - 1)] * 3))
    off = torch.zeros_like(prev)
    fit_response(logits, reference_nchw, target, points, off, lens, 55)
    print("Initial shared color response fit finished", flush=True)
    sweep = prev
    for stage, (color_steps, motion_steps) in enumerate(((65, 100), (55, 75), (0, 65))):
        with torch.no_grad():
            colors = corrected_linear(reference, lut(logits))
        sweep = fit_sweeps(
            points, target, colors, lens, sweep, motion_steps, expanded=stage == 0
        )
        if color_steps:
            fit_response(
                logits, reference_nchw, target, points, sweep, lens, color_steps
            )
        with torch.no_grad():
            after = corrected_linear(reference, lut(logits))
            loss = squared(render(sweep, points[:, FIT], after, lens), target[:, FIT])
        print("Stage", stage + 1, "fit PSNR", float(psnr(loss).mean()), flush=True)
    with torch.no_grad():
        learned = lut(logits)
        unmodified = tensor(np.linspace(0, 1, 256))[None].expand(3, -1)
        checks = {}
        for name, curve, motion, centered in (
            ("uncalibrated_no_motion", unmodified, off, False),
            ("uncalibrated_adjacent_orb", unmodified, prev, False),
            ("shared_color_no_motion", learned, off, False),
            ("shared_color_adjacent_orb", learned, prev, False),
            ("shared_color_fitted_motion", learned, sweep, False),
            ("shared_color_fitted_motion_centered", learned, sweep, True),
        ):
            colors = corrected_linear(reference, curve)
            estimate = render(motion, points[:, CHECK], colors, lens, centered=centered)
            checks[name] = psnr(squared(estimate, target[:, CHECK])).cpu().tolist()
        sweeps = sweep.cpu().numpy()
    report = {
        "manifest": str(args.manifest),
        "test_rgb_read_for_fitting": False,
        "fit_pixel_count_per_frame": 2400,
        "check_pixel_count_per_frame": 3600,
        "linearization_gamma": 2.2,
        "ten_exposure_samples": True,
        "factory_color_curve": learned[:, ::17].detach().cpu().tolist(),
        "psnr_check_means": {
            key: float(np.mean(values)) for key, values in checks.items()
        },
        "per_frame": [
            {
                "dataset_index": idx,
                "fitted_body_sweep": sweeps[i].tolist(),
                "psnr_on_check_pixels": {k: v[i] for k, v in checks.items()},
            }
            for i, idx in enumerate(ids)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["psnr_check_means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
