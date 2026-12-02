"""Compare measured ORB pixels and the DepthCov boundary on matched MODP maps."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


SCENES = ("blurfactory", "blurtanabata", "blurpool", "blurwine", "blurcozy2room")
ARMS = {"projected-legacy": ("legacy", False), "measured-legacy": ("legacy", True),
        "projected-correct": ("pixel-index", False), "measured-correct": ("pixel-index", True)}


def validate(archive, run, coordinates, measured):
    left, right = [load(folder / "control.json") for folder in (archive, run)]
    assert left.pop("depthcov_coordinates", "legacy") == "legacy"
    assert right.pop("depthcov_coordinates", "legacy") == coordinates
    assert ("orb_measured_depths" in right) == measured
    right.pop("orb_measured_depths", None)
    for control in (left, right):
        control.setdefault("log_densification_weight", "dssim")
    assert left == right
    a, b = [yaml.safe_load((folder / "config.yaml").read_text()) for folder in (archive, run)]
    for cfg in (a, b):
        cfg["Results"].pop("save_dir")
    assert a == b and a["Loss"]["lambda_depth"] == 0
    first, second = [load(folder / "summary.json") for folder in (archive, run)]
    for key in ("train_frames", "keyframes", "dense_pixel_candidates"):
        assert first[key] == second[key]
    cams = [load(path / "tracked_info.json")["cameras"] for path in (archive, run)]
    for before, after in zip(*cams, strict=True):
        assert before["uid"] == after["uid"]
        np.testing.assert_array_equal(before["raw_pose"], after["raw_pose"])
    return second


def postrun(scene, archive, work, arm):
    coordinates, measured = ARMS[arm]
    run = work / arm
    summary = validate(archive, run, coordinates, measured)
    control = load(run / "depthcov-coordinate-audit.json")
    assert control["coordinates"] == coordinates and len(control["queries"]) == 1
    shift = -.5 if coordinates == "pixel-index" else 0.
    for row in control["queries"]:
        for key in ("anchors", "query"):
            before = np.asarray(row[f"modp_{key}_xy"])
            after = np.asarray(row[f"estimator_{key}_xy"])
            np.testing.assert_array_equal(after, before + shift)
    if measured:
        proof = load(run / "measured-sparse-depths.json")
        assert len(proof["frames"]) == summary["train_frames"]
        assert proof["only_depth_pyramid_replaced"] and proof["original_depth_raster_verified"]
    print(scene, arm, summary["gaussians"], "rows", flush=True)
    return summary


def matched_map_arguments(modp, source, run, coord):
    return ["--modp", modp, "--manifest", source, "--output", run,
            "--depthcov-coordinates", coord, "--audit-depthcov-coordinates",
            "--width", 0, "--evaluation-width", 0, "--steps", 25,
            "--pose-opt-steps", 8, "--startup-keyframes", 8,
            "--pose-update", "paper", "--analytic", "--color-transfer", "gamma22",
            "--refine-motion", "--motion-adam", "per-camera", "--full-lm",
            "--lm-residual", "huber_ssim", "--log-densification", "--extra-points", 2600,
            "--depthcov-preserve-aspect", "--full-resolution-optimization",
            "--keyframe-interval", 0, "--exposure-ms", 20, "--skip-held-out-evaluation"]


def train(scene, archive, work, modp):
    source = Path(load(archive / "control.json")["manifest"])
    for arm, (coord, measured) in ARMS.items():
        if arm == "projected-legacy":
            continue
        run = work / arm
        if (run / "summary.json").exists() and (run / "point_cloud.ply").exists():
            postrun(scene, archive, work, arm)
            continue
        argv = matched_map_arguments(modp, source, run, coord)
        if measured:
            argv += ["--orb-measured-depths", work / "sidecar"]
        logfile = work / f"{arm}.log"
        move_partial(run)
        move_partial(logfile)
        if command("scripts.run_modp_control", argv, logfile):
            raise RuntimeError(f"{scene} {arm} failed; see {logfile}")
        postrun(scene, archive, work, arm)


def score_scene(scene, old, work, metrics, device):
    source = old / "map"
    gauge = old / "training-pixel-gauge.json"
    results, controls = {}, {}
    for arm, (coord, measured) in ARMS.items():
        folder = source if arm == "projected-legacy" else work / arm
        controls[arm] = validate(source, folder, coord, measured)
        results[arm] = score_arm(folder, gauge, work / "renders" / arm, metrics, device)
        results[arm]["point_cloud_sha256"] = hash_file(folder / "point_cloud.ply")
    base = results["projected-legacy"]
    assert all(result["held_out_cameras_in_map_coordinates"] == base["held_out_cameras_in_map_coordinates"]
               for result in results.values())
    assert all(result["manifest_sha256"] == base["manifest_sha256"] for result in results.values())
    old_scores = load(old / "scores.json")["held_out"]
    for mode, rows in base["held_out"].items():
        assert max(abs(row[k] - previous[k])
                   for row, previous in zip(rows["per_view"], old_scores[mode]["per_view"], strict=True)
                   for k in row) < .002
    changes = {}
    for name, first, second in (
        ("measured_at_legacy", "projected-legacy", "measured-legacy"),
        ("measured_at_correct", "projected-correct", "measured-correct"),
        ("coordinate_at_projected", "projected-legacy", "projected-correct"),
        ("coordinate_at_measured", "measured-legacy", "measured-correct"),
    ):
        delta, per_view = pair_views(results[first], results[second])
        changes[name] = dict(delta=delta, per_view=per_view)
    output = dict(gauge_sha256=hash_file(gauge), same_manifest=True, same_score_cameras=True,
                  mapper=controls, scores=results, changes=changes)
    save(work / "factorial-scores.json", output)
    print(scene, {k: [v["delta"][mode]["psnr"] for mode in base["held_out"]]
                  for k, v in changes.items()}, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Directory of RGB triplet runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    subjects = args.scene or SCENES
    if args.stage == "map":
        for scene in subjects:
            train(scene, args.archive / scene / "take-0/map", args.output / scene, args.modp)
    else:
        import torch

        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        with torch.inference_mode():
            results = {scene: score_scene(scene, args.archive / scene / "take-0", args.output / scene,
                                          metrics, device) for scene in subjects}
        save(args.output / "factorial-scores.json", dict(scenes=results))


if __name__ == "__main__":
    main()
