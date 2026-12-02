"""Re-render clean holdouts and measure training fit on all frozen motion controls."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_synthetic_public_backend import config, load, load_model, render_model, sharp_views
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_synthetic_public_motion import PUBLIC_ROOT, ROOT, SCENES, VARIANTS


def training_fit(run, sequence, ctl, rows, model, antialias, device):
    exposed = ctl["exposure_ms"] / 1000
    snap = load(run / "camera_motion.json") if ctl["refine_motion"] else []
    motion = {r["dataset_index"]: r for r in snap}
    assert not motion or set(motion) == {sequence.records[r["uid"]]["dataset_index"] for r in rows}
    scores = []
    for row in rows:
        i = row["uid"]
        idx = sequence.records[i]["dataset_index"]
        obs = sequence.load(i, 0, device)
        raw = replace(obs.camera, exposure=exposed, antialias=antialias)
        w2c = np.asarray(row.get("pose", row["raw_pose"]))
        rot = w2c[:3, :3].T
        center = -rot @ w2c[:3, 3]
        pose = replace(raw, rotation=raw.rotation.new_tensor(rot), center=raw.center.new_tensor(center))
        end = motion.get(idx)
        if end is None:
            revised = pose
        else:
            assert end["exposure_seconds"] == exposed
            revised = replace(pose, velocity=raw.velocity.new_tensor(end["velocity"]),
                              angular=raw.angular.new_tensor(end["angular"]))

        variants = {"as_trained": revised}
        if end is not None:
            variants["original_speed_at_final_pose"] = pose
        if not np.allclose(w2c, row["raw_pose"], rtol=0, atol=1e-6):
            variants["original_pose_at_final_speed"] = replace(revised, rotation=raw.rotation, center=raw.center)
        values = {}
        for label, camera in variants.items():
            prediction = render_model(model, camera, ctl["color_transfer"])
            values[label] = float(-10 * (prediction - obs.rgb).square().mean().clamp_min(1e-12).log10())
        values.setdefault("original_speed_at_final_pose", values["as_trained"])
        values.setdefault("original_pose_at_final_speed", values["as_trained"])

        points = (obs.landmarks[:, :3] - pose.center) @ pose.rotation
        points = points[points[:, 2] > .03]
        delta_velocity = revised.velocity - raw.velocity
        delta_angular = revised.angular - raw.angular
        delta = torch.linalg.cross(delta_angular.expand_as(points), points) + delta_velocity
        z = points[:, 2:]
        shift = (delta[:, :2] - delta[:, 2:] * points[:, :2] / z) * pose.intrinsics[:2] * exposed / z
        assert len(shift) > 0
        angle_change = Rotation.from_matrix(np.asarray(row["raw_pose"])[:3, :3] @ rot).magnitude()
        scores.append(dict(dataset_index=idx, training_psnr=values,
                           median_projected_sweep_change_px=float(shift.norm(dim=1).median()),
                           refined_rotation_degrees=float(np.degrees(angle_change)),
                           refined_center_change=float((pose.center - raw.center).norm())))
    annotated = dict(
        median_projected_sweep_change_px=median(r["median_projected_sweep_change_px"] for r in scores),
        median_refined_rotation_degrees=median(r["refined_rotation_degrees"] for r in scores),
        training_psnr=average([r["training_psnr"] for r in scores]),
    )
    return scores, annotated


def audit(scene, variant, metric, device, *, run_directory=None, motion_adam="shared", dense_init_pose="raw"):
    paired = PUBLIC_ROOT / "every-frame" / scene
    root = paired if variant == "joint" else ROOT / variant / scene
    if run_directory is not None:
        root = run_directory
    ctl = load(root / "control.json")
    expected = load(paired / "control.json")
    if motion_adam != "shared":
        expected["motion_adam"] = motion_adam
    if dense_init_pose != "raw":
        expected["dense_init_pose"] = dense_init_pose
    optimize_pose, optimize_motion = True, True
    if variant != "joint":
        optimize_pose = variant not in ("fixed-pose", "fixed-both")
        optimize_motion = variant == "fixed-pose"
        exposure = 0 if variant == "zero-exposure" else 20
        meta = load(root / "motion-ablation.json")
        assert meta == dict(scene=scene, variant=variant, exposure_ms=exposure,
                            optimize_pose=optimize_pose, optimize_motion=optimize_motion,
                            control_sha256=sha256((root / "control.json").read_bytes()).hexdigest())
        expected.update(exposure_ms=exposure, refine_motion=optimize_motion)
    assert expected == ctl and config(root) == config(paired), root
    base = load(paired / "tracked_info.json")["cameras"]
    rows = load(root / "tracked_info.json")["cameras"]
    assert len(base) == len(rows)
    for a, b in zip(base, rows, strict=True):
        assert all(a[k] == b[k] for k in ("uid", "name", "raw_pose", "is_key_frame", "width", "height", "fx", "fy", "cx", "cy"))
        if not optimize_pose:
            np.testing.assert_allclose(b.get("pose", b["raw_pose"]), b["raw_pose"], rtol=0, atol=1e-6)
    manifest = Path(ctl["manifest"])
    record = root / "backend-control.json"
    if not record.exists():
        record = paired / "backend-control.json"
    assert load(record)["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest()
    sequence = Sequence.manifest(manifest)
    tests = [i for i, rec in enumerate(sequence.records) if rec.get("split") == "test"]
    assert [r["uid"] for r in rows] == [i for i in range(len(sequence.records)) if i not in tests]
    antialias = config(root)["Model"]["use_anti_aliasing"]
    saved = load(root / "summary.json")
    model = load_model(root, device)
    size, sharp = sharp_views(root, sequence, tests, ctl, antialias, metric, device, model=model)
    assert saved["gaussians"] == size and saved["train_frames"] == len(rows)
    assert saved["keyframes"] == len(rows) and saved["lm_accepted"] <= len(rows)
    assert len(sharp) == len(saved["per_view"]) == 5
    error = 0.
    for a, b in zip(sharp, saved["per_view"], strict=True):
        assert a["dataset_index"] == b["dataset_index"]
        error = max(error, *(abs(a[k] - b[k]) for k in ("psnr", "ssim", "lpips")))
    assert error < .002, (root, error)
    fit, fit_mean = training_fit(root, sequence, ctl, rows, model, antialias, device)
    primary = average([{k: v for k, v in item.items() if k != "dataset_index"} for item in sharp])
    return dict(sharp=primary, sharp_per_view=sharp, fit=fit_mean, fit_per_view=fit, max_rerender_error=error,
                **{k: saved[k] for k in ("gaussians", "train_frames", "keyframes", "lm_accepted", "mapping_seconds")})


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("cuda")
    metric = Metrics(True, device)
    variants = ("joint", *VARIANTS)
    per_scene = {}
    with torch.inference_mode():
        for scene in SCENES:
            per_scene[scene] = {}
            for variant in variants:
                case = audit(scene, variant, metric, device)
                per_scene[scene][variant] = case
                print(scene, variant, case["sharp"], case["fit"]["training_psnr"], flush=True)
    averages = {}
    for variant in variants:
        modes = [data[variant] for data in per_scene.values()]
        averages[variant] = dict(
            sharp=average([case["sharp"] for case in modes]),
            training_psnr=average([case["fit"]["training_psnr"] for case in modes]),
            gaussians=mean(case["gaussians"] for case in modes),
            median_projected_sweep_change_px=median([row["median_projected_sweep_change_px"]
                                                     for case in modes for row in case["fit_per_view"]]),
        )
    (ROOT / "matched-motion-audit.json").write_text(json.dumps(dict(scenes=per_scene, scene_means=averages),
                                                               indent=2, allow_nan=False) + "\n")
    print(json.dumps(averages, indent=2), flush=True)
