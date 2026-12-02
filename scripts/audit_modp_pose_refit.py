"""Score a frozen MODP map in two Sim(3) gauges fitted only to training poses.

The raw gauge must reproduce the manifest and the archived sharp-view scores.
The refit changes only the evaluation cameras. Results go to pose-refit-audit.json
inside each run directory.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from romo_gs.deblurnerf import estimate_similarity
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from scripts.fit_modp_reprojection_gauge import load, save, sim_dict, sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras, verify_held_out_cameras
from scripts.score_modp_reprojection_gauge import load_model, render_model


def training_gauges(manifest, tracked, official):
    """Fit the same alignment model before and after camera optimization."""
    records = manifest["frames"]
    frame_ids = [row["dataset_index"] for row in records]
    if len(set(frame_ids)) != len(records) or any(i < 0 or i >= len(official) for i in frame_ids):
        raise ValueError("Training and test records must identify distinct reference cameras")
    training = [i for i, row in enumerate(records) if row["split"] == "train"]
    tracked = sorted(tracked, key=lambda row: row["uid"])
    if [row["uid"] for row in tracked] != training:
        raise ValueError("Pose audit requires each tracked training view exactly once")

    ids = [records[i]["dataset_index"] for i in training]
    nominal = np.asarray([records[i]["c2w"] for i in training])
    raw = np.linalg.inv([row["raw_pose"] for row in tracked])
    np.testing.assert_allclose(raw, nominal, atol=2e-6, rtol=0)
    final = np.linalg.inv([row.get("pose", row["raw_pose"]) for row in tracked])
    initial = manifest["held_out_pose_alignment"]
    gauges = {}
    for label, poses in (("raw", nominal), ("refit", final)):
        scale, rotation, translation, stats = estimate_similarity(poses, official[ids], initial["method"])
        gauges[label] = {**stats, **sim_dict((scale, rotation, translation))}
    for key in ("scale", "rotation", "translation", "translation_rmse", "rotation_rmse_deg"):
        np.testing.assert_allclose(gauges["raw"][key], initial[key], rtol=0, atol=1e-8)
    verify_held_out_cameras(official, sim_values(initial), manifest)
    return ids, gauges


@torch.no_grad()
def audit(run, scene, metrics, device):
    control = load(run / "control.json")
    manifest_path = Path(control["manifest"])
    manifest = load(manifest_path)
    official, provenance = read_reference_cameras(scene, manifest)
    ids, gauges = training_gauges(manifest, load(run / "tracked_info.json")["cameras"], official)
    refit = sim_values(gauges["refit"])
    seq = Sequence.manifest(manifest_path)
    model = load_model(run, device)
    antialias = yaml.safe_load((run / "config.yaml").read_text())["Model"]["use_anti_aliasing"]
    width = control.get("evaluation_width")
    if width is None:
        width = control["width"]

    tests = [(i, row["dataset_index"]) for i, row in enumerate(seq.records) if row["split"] == "test"]
    archived_rows = load(run / "summary.json")["per_view"]
    archived = {row["dataset_index"]: row for row in archived_rows}
    if len(archived) != len(archived_rows) or sorted(archived) != sorted(frame for _, frame in tests):
        raise ValueError("Pose audit requires archived scores for every held-out view")

    per_view = {"raw": [], "refit": []}
    for index, frame in tests:
        obs = seq.load(index, width, device)
        camera = replace(obs.camera, antialias=antialias)
        pose = mapped_camera(official[frame], refit)
        corrected = replace(camera, rotation=camera.rotation.new_tensor(pose[:3, :3]),
                            center=camera.center.new_tensor(pose[:3, 3]))
        for label, view in (("raw", camera), ("refit", corrected)):
            scores = metrics.measure(render_model(model, view, control["color_transfer"]), obs.reference)
            if label == "raw":
                for key, value in scores.items():
                    np.testing.assert_allclose(value, archived[frame][key], atol=.002, rtol=0,
                                               err_msg=f"{run}: raw replay, view {frame}, {key}")
            per_view[label].append(dict(dataset_index=frame, **scores))

    means = {name: average([{k: v for k, v in row.items() if k != "dataset_index"} for row in rows])
             for name, rows in per_view.items()}
    save(run / "pose-refit-audit.json", dict(training_dataset_indices=ids, reference_cameras=provenance,
         alignment=gauges, held_out_sharp=means, per_view=per_view))
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Dataset scene containing poses_bounds.npy")
    parser.add_argument("runs", type=Path, nargs="+", help="Completed mapping runs for this scene")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    metrics = Metrics(True, device)
    for run in args.runs:
        means = audit(run, args.scene, metrics, device)
        print(f"{run}  raw {means['raw']['psnr']:.3f} dB  refit {means['refit']['psnr']:.3f} dB")


if __name__ == "__main__":
    main()
