"""Sharp photometric pose fitting against a frozen map, one held-out view at a time."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
import yaml
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .frozen_map import load_model, render_model
from .geometry import so3_exp
from .losses import photometric
from .mapping_io import COLOR_TRANSFER, load_native_sequence, write_json
from .metrics import Metrics, average

# Image reduction factor, iterations, initial angle LR (rad), center LR (fraction of depth).
SCHEDULE = ((12, 90, .014, .014), (4, 65, .006, .006), (2, 45, .002, .002), (1, 55, .0008, .0008))


def lowpass(image, factor):
    """Antialias before subsampling the native sharp render and reference identically."""
    if factor == 1:
        return image
    size = tuple(max(1, round(n / factor)) for n in image.shape[:2])
    batch = image.permute(2, 0, 1)[None]
    return F.interpolate(batch, size=size, mode="bilinear", align_corners=False,
                         antialias=True)[0].permute(1, 2, 0)


def pose_delta(native, camera):
    relative = native.rotation.T @ camera.rotation
    skew = relative - relative.T
    sine = torch.linalg.norm(skew) / math.sqrt(8)
    cosine = (relative.trace() - 1) / 2
    return dict(shift=float((camera.center - native.center).norm()),
                rotation_deg=float(torch.atan2(sine, cosine).rad2deg()))


def camera_matrix(camera):
    pose = torch.eye(4, device=camera.center.device)
    pose[:3, :3], pose[:3, 3] = camera.rotation, camera.center
    return pose.tolist()


def optimize_pose(model, native, target, schedule=SCHEDULE):
    """Fit six pose parameters. Return the best full-resolution checkpoint, including the input."""
    if native.exposure != 0:
        raise ValueError("Test pose fitting requires a sharp camera")
    model = tuple(t.detach() for t in model)
    target = target.detach()
    with torch.no_grad():
        depth = (model[0] - native.center) @ native.rotation[:, 2]
        positive = depth[depth > .02]
        if not positive.numel():
            raise ValueError("No positive-depth splats at the native test pose")
        distance = positive.median()
        best = current = native
        best_loss = float(photometric(render_model(model, native, COLOR_TRANSFER), target))
        if not math.isfinite(best_loss):
            raise ValueError("Nonfinite initial full-resolution loss")

    for factor, steps, rot_lr, center_lr in schedule:
        base = current
        # Rotate about a point at representative scene depth. The free shift
        # then mostly controls image displacement while the angle controls parallax.
        pivot = base.rotation[:, 2] * distance
        angle = torch.zeros_like(base.center, requires_grad=True)
        shift = torch.zeros_like(angle, requires_grad=True)
        optimizer = torch.optim.Adam([{"params": [angle], "lr": rot_lr},
                                      {"params": [shift], "lr": center_lr}])
        reference = lowpass(target, factor)
        level_loss = math.inf
        for step in range(steps + 1):
            rotation = base.rotation @ so3_exp(angle)
            center = base.center + pivot - rotation[:, 2] * distance + (base.rotation @ shift) * distance
            camera = replace(base, rotation=rotation, center=center)
            rgb = render_model(model, camera, COLOR_TRANSFER)
            loss = photometric(lowpass(rgb, factor), reference)
            value = float(loss.detach())
            if not math.isfinite(value):
                break
            if value < level_loss:
                level_loss = value
                current = replace(camera, rotation=rotation.detach(), center=center.detach())
            if step == steps:
                break
            loss.backward()
            if not (torch.isfinite(angle.grad).all() and torch.isfinite(shift.grad).all()):
                break
            # Cosine decay leaves enough movement to correct large offsets early
            # and avoids oscillation around a subpixel minimum late in each level.
            scale = .02 + .98 * (1 + math.cos(math.pi * step / steps)) / 2
            for group, lr in zip(optimizer.param_groups, (rot_lr, center_lr)):
                group["lr"] = lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            value = float(photometric(render_model(model, current, COLOR_TRANSFER), target))
            if value < best_loss:
                best, best_loss = current, value
            # Start the final level at the lowest full-resolution loss seen.
            if factor == 2:
                current = best
    return best


def transfer_pose(sequence, train_w2c, slot):
    """Post-run diagnostic using only the two adjacent training corrections."""
    before = max((i for i in sequence.train_ids if i < slot), default=None)
    after = min((i for i in sequence.train_ids if i > slot), default=None)
    if before is None or after is None:
        raise ValueError("Pose transfer requires two bracketing training cameras")
    times = sequence.timestamps
    fraction = (times[slot] - times[before]) / (times[after] - times[before])
    native = sequence.records[slot]["c2w"]
    corrected = [np.linalg.inv(train_w2c[i]) @ np.linalg.inv(sequence.records[i]["c2w"]) @ native
                 for i in (before, after)]
    rotations = Rotation.from_matrix([p[:3, :3] for p in corrected])
    c2w = np.eye(4)
    c2w[:3, :3] = Slerp([0, 1], rotations)(fraction).as_matrix()
    c2w[:3, 3] = (1-fraction)*corrected[0][:3, 3] + fraction*corrected[1][:3, 3]
    return c2w


@torch.no_grad()
def score_transfer(run, sequence, metrics, device):
    """Evaluate after mapping without fitting to held-out RGB or using ground-truth poses."""
    cameras = json.loads((run / "tracked_info.json").read_text())["cameras"]
    train_w2c = {c["uid"]: c["pose"] for c in cameras}
    model = load_model(run, device)
    rows = []
    for slot in sequence.test_ids:
        pose = transfer_pose(sequence, train_w2c, slot)
        obs = sequence.load(slot, 0, device)
        view = replace(obs.camera, rotation=obs.rgb.new_tensor(pose[:3, :3]),
                       center=obs.rgb.new_tensor(pose[:3, 3]), antialias=True)
        scores = metrics.measure(render_model(model, view, COLOR_TRANSFER), obs.reference)
        rows.append(dict(dataset_index=sequence.records[slot]["physical_dataset_index"],
                         c2w=pose.tolist(), **scores))
    return dict(per_view=rows, mean=average([{k: r[k] for k in ("psnr", "ssim", "lpips")} for r in rows]))


def evaluate_stage(run, sequence, metrics, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    model = load_model(run, device)
    rows = {"native_orb": [], "test_pose_opt": []}
    for slot in sequence.test_ids:
        observation = sequence.load(slot, 0, device)
        record = sequence.records[slot]
        index = record.get("physical_dataset_index", slot)
        native = replace(observation.camera, antialias=cfg["Model"]["use_anti_aliasing"])
        target = observation.reference
        for mode in rows:
            torch.cuda.synchronize(device)
            start = perf_counter()
            cam = native if mode == "native_orb" else optimize_pose(model, native, target)
            with torch.no_grad():
                image = render_model(model, cam, COLOR_TRANSFER)
                scores = metrics.measure(image, target)
                loss = float(photometric(image, target))
            torch.cuda.synchronize(device)
            rows[mode].append(dict(dataset_index=index, **scores, photometric_loss=loss,
                                   pose_delta=pose_delta(native, cam), c2w=camera_matrix(cam),
                                   evaluation_seconds=perf_counter() - start))
    result = {"gaussians": len(model[0])}
    for mode, views in rows.items():
        result[mode] = dict(per_view=views, evaluation_seconds=sum(r["evaluation_seconds"] for r in views),
                            mean=average([{k: r[k] for k in ("psnr", "ssim", "lpips")} for r in views]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path, help="Frozen online or refined snapshot")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New evaluation JSON")
    parser.add_argument("--pose-transfer", action="store_true",
                        help="Score all three modes on test views bracketed by training cameras")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device("cuda")
    sequence = load_native_sequence(args.manifest)
    metrics = Metrics(device)
    if args.pose_transfer:
        first, last = sequence.train_ids[0], sequence.train_ids[-1]
        sequence.test_ids = tuple(i for i in sequence.test_ids if first < i < last)
        if not sequence.test_ids:
            parser.error("No test view has two bracketing training cameras")
    result = evaluate_stage(args.map, sequence, metrics, device)
    if args.pose_transfer:
        result["pose_transfer"] = score_transfer(args.map, sequence, metrics, device)
    write_json(args.output, result)
    print(json.dumps({mode: result[mode]["mean"] for mode in result if mode != "gaussians"}, indent=2))


if __name__ == "__main__":
    main()
