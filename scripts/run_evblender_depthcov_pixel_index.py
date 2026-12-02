"""Replay archived pure-RGB EvBlender maps using the default DepthCov boundary."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


def validate(archive, current):
    before, after = [load(run / "control.json") for run in (archive, current)]
    assert before.pop("depthcov_coordinates", "legacy") == "legacy"
    assert after.pop("depthcov_coordinates") == "pixel-index"
    assert after.pop("skip_held_out_evaluation") is True
    before.pop("skip_held_out_evaluation", None)
    for control in (before, after):
        control.setdefault("log_densification_weight", "dssim")
    assert before == after
    assert before["exposure_ms"] is None and before["exposure_source"] == "evblender_metadata"
    exposures = before["recorded_training_exposure_ms"]
    np.testing.assert_allclose([exposures["min"], exposures["max"]], 39.772727272727, rtol=0, atol=1e-8)
    a, b = [yaml.safe_load((folder / "config.yaml").read_text()) for folder in (archive, current)]
    for cfg in (a, b):
        cfg["Results"].pop("save_dir")
    assert a == b
    summaries = [load(folder / "summary.json") for folder in (archive, current)]
    for key in ("train_frames", "keyframes", "dense_pixel_candidates"):
        assert summaries[0][key] == summaries[1][key]
    audit = load(current / "depthcov-coordinate-audit.json")
    assert audit["coordinates"] == "pixel-index"
    assert audit["queries"]
    for row in audit["queries"]:
        for key in ("anchors", "query"):
            np.testing.assert_array_equal(np.asarray(row[f"estimator_{key}_xy"]),
                                          np.asarray(row[f"modp_{key}_xy"]) - .5)
    return summaries


def run_map(source, output, modp):
    target = output / "map"
    config = load(source / "control.json")
    result = target / "summary.json"
    if not result.is_file() or not (target / "point_cloud.ply").is_file():
        output.mkdir(parents=True, exist_ok=True)
        log = output / "map.log"
        move_partial(target)
        move_partial(log)
        code = command("scripts.run_modp_control", [
            "--modp", modp, "--manifest", config["manifest"], "--output", target,
            "--width", 0, "--evaluation-width", 0, "--steps", 25, "--pose-opt-steps", 8, "--startup-keyframes", 8,
            "--pose-update", "paper", "--analytic", "--color-transfer", "gamma22", "--refine-motion", "--motion-adam",
            "per-camera", "--full-lm", "--lm-residual", "huber_ssim", "--log-densification", "--extra-points", 2600,
            "--depthcov-preserve-aspect", "--full-resolution-optimization", "--keyframe-interval", 0,
            "--skip-held-out-evaluation", "--audit-depthcov-coordinates",
        ], log)
        if code:
            raise RuntimeError(f"{source}: mapping failed ({code}); see {log}")
    _, candidate = validate(source, target)
    print(output.name, candidate["gaussians"], "Gaussians on", candidate["train_frames"], "RGB frames", flush=True)


def score(source, gauge, target, metrics, device):
    updated = target / "map"
    summaries = validate(source, updated)
    left, right = [score_arm(run, gauge, target / "renders" / label, metrics, device)
                   for label, run in (("legacy", source), ("pixel-index", updated))]
    assert left["manifest_sha256"] == right["manifest_sha256"]
    assert left["held_out_cameras_in_map_coordinates"] == right["held_out_cameras_in_map_coordinates"]
    assert left["gauge_sha256"] == right["gauge_sha256"] == hash_file(gauge)
    delta, per_view = pair_views(left, right)
    result = dict(legacy=left, pixel_index=right, delta=delta, per_view_delta=per_view,
                  mapper=dict(zip(("legacy", "pixel_index"), summaries, strict=True)),
                  same_fixed_cameras=True, dataset_protocol="fixed pure-RGB EvBlender diagnostic")
    save(target / "paired-scores.json", result)
    print(target.name, {mode: row["psnr"] for mode, row in delta.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", nargs=3, action="append", required=True, metavar=("SCENE", "BASE_MAP", "GAUGE"))
    args = parser.parse_args()
    if args.stage == "map":
        for name, source, _ in args.scene:
            run_map(Path(source), args.output / name, args.modp)
    else:
        import torch

        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        with torch.inference_mode():
            results = {name: score(Path(source), Path(gauge), args.output / name, metrics, device)
                       for name, source, gauge in args.scene}
        save(args.output / "paired-scores.json", dict(scenes=results))


if __name__ == "__main__":
    main()
