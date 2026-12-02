"""Re-score a frozen original Deblur-NeRF map using training-only pose alignment."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from romo_gs.deblurnerf import estimate_similarity, official_split
from romo_gs.render import render
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence


def map_camera_poses(poses, scale, rotation, origin):
    corrected = poses.copy()
    corrected[:, :3, :3] = rotation.T @ poses[:, :3, :3]
    corrected[:, :3, 3] = (poses[:, :3, 3] - origin) @ rotation / scale
    return corrected


def interpolate_corrections(nominal, tracked, train, strength):
    indices = np.arange(len(nominal))
    orientations = Rotation.from_matrix(tracked[:, :3, :3] @ nominal[train, :3, :3].transpose(0, 2, 1))
    angles = Slerp(train, orientations)(indices.clip(train[0], train[-1])).as_rotvec()
    shifts = tracked[:, :3, 3] - nominal[train, :3, 3]
    translation = np.column_stack([np.interp(indices, train, row) for row in shifts.T])
    corrected = nominal.copy()
    corrected[:, :3, :3] = Rotation.from_rotvec(strength * angles).as_matrix() @ nominal[:, :3, :3]
    corrected[:, :3, 3] += strength * translation
    return corrected


def audit(run, scene, device, *, interpolate_training_poses=False):
    config = json.loads((run / "config.json").read_text())
    saved = json.loads((run / "summary.json").read_text())
    manifest = Path(config["manifest"])
    sequence = Sequence.manifest(manifest)
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    _, truth, _, _, _, holdouts = official_split(scene)
    train = [item["dataset_index"] for item in history]
    test = {r["dataset_index"]: i for i, r in enumerate(sequence.records) if r["split"] == "test"}
    if set(train) & holdouts or set(test) != holdouts:
        raise ValueError("Expected the original sharp test split and disjoint training poses")

    checkpoint = torch.load(run / "map.pt", map_location=device, weights_only=True)
    metrics = Metrics(config["lpips"], device)
    cases = {"saved_alignment": (None, None)}
    trajectories = {}
    for name in ("input", "refined"):
        tum = np.loadtxt(run / f"{name}.tum", ndmin=2)
        if tum.shape != (len(train), 8) or not np.allclose(tum[:, 0], [r["timestamp"] for r in history]):
            raise ValueError(f"{name}.tum does not match the training history")
        poses = np.tile(np.eye(4), (len(train), 1, 1))
        poses[:, :3, :3] = Rotation.from_quat(tum[:, 4:]).as_matrix()
        poses[:, :3, 3] = tum[:, 1:4]
        trajectories[name] = poses
        for method in ("orientation", "positions", "robust_orientation"):
            scale, rotation, origin, alignment = estimate_similarity(poses, truth[train], method)
            cases[f"{name}_{method}"] = (map_camera_poses(truth, scale, rotation, origin), alignment)

    if interpolate_training_poses:
        nominal, alignment = cases["input_robust_orientation"]
        for name, poses in trajectories.items():
            for strength in (0.5, 1.0):
                corrected = interpolate_corrections(nominal, poses, train, strength)
                cases[f"{name}_interpolated_{strength:.1f}"] = (
                    corrected, {**alignment, "interpolation_source": name, "interpolation_strength": strength})

    observations = {j: sequence.load(test[j], config["width"], device) for j in sorted(test)}
    results = {}
    for name, (poses, alignment) in cases.items():
        views = []
        for j, obs in observations.items():
            camera = replace(obs.camera, antialias=config.get("antialias", False))
            if poses is not None:
                camera = replace(camera,
                                 rotation=camera.rotation.new_tensor(poses[j, :3, :3]),
                                 center=camera.center.new_tensor(poses[j, :3, 3]))
            pred = render(checkpoint["theta"], camera, "sharp", backend=config["backend"],
                          color_transfer=config["color_transfer"], native_sh0=config.get("native_sh0", False)).rgb
            views.append({"dataset_index": j, **metrics.measure(pred, obs.reference)})
        means = average([{k: v for k, v in row.items() if k != "dataset_index"} for row in views])
        results[name] = {"training_alignment": alignment, "held_out_sharp": means, "per_view": views}
    baseline = results["saved_alignment"]["held_out_sharp"]
    if any(abs(value - saved["held_out_sharp"][key]) > 1e-4 for key, value in baseline.items()):
        raise RuntimeError(f"Frozen map did not reproduce its saved score: {baseline}")
    return {"run": str(run), "scene": scene.name, "gaussians": len(checkpoint["theta"]),
            "training_indices": train, "test_indices": sorted(test), "alignment_cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--interpolate-training-poses", action="store_true",
                        help="Also interpolate local pose corrections from the tracked training cameras")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        reports = [audit(run, args.scene, args.device, interpolate_training_poses=args.interpolate_training_poses)
                   for run in args.run]
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    for report in reports:
        print(report["run"])
        for name, case in report["alignment_cases"].items():
            print(name, case["held_out_sharp"], case["training_alignment"])


if __name__ == "__main__":
    main()
