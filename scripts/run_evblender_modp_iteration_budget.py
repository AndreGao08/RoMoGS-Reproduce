"""Replay the four archived pure-RGB EvBlender maps with 100 regular and 8 pose steps."""

import argparse
from pathlib import Path

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_synthetic_modp_iteration_budget import run_arm

EXPECTED = {"blurfactory": 28, "bluroutdoorpool": 28, "blurtanabata": 11, "blurwine": 28}
GAUGE_SUBDIRECTORIES = {"blurfactory": "blurfactory", "bluroutdoorpool": "bluroutdoorpool/equalized-8500",
                        "blurtanabata": "blurtanabata/single-map", "blurwine": "blurwine"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--scene", choices=EXPECTED, action="append")
    parser.add_argument("--arm", choices=("100-pose8", "1000-pose8"), default="100-pose8")
    for option in ("modp", "baseline", "gauges", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    device = metrics = None
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
    archive = load(args.baseline / "paired-scores.json")["scenes"]
    results = {}
    for scene in args.scene or EXPECTED:
        baseline = args.baseline / scene / "map"
        original = archive[scene]["pixel_index"]
        gauge = args.gauges / GAUGE_SUBDIRECTORIES[scene] / "training-pixel-gauge.json"
        assert hash_file(gauge) == original["gauge_sha256"]
        assert hash_file(Path(load(baseline / "control.json")["manifest"])) == original["manifest_sha256"]
        ids = original["training_frame_ids"]
        assert len(ids) == EXPECTED[scene]
        original = original | dict(point_cloud_sha256=hash_file(baseline / "point_cloud.ply"))
        updated = run_arm(args, scene, args.arm, baseline, original, gauge, ids, metrics, device,
                          metadata_exposure=True)
        results[scene] = {"25-pose8": original, args.arm: updated}
    if args.stage == "score" and not args.scene:
        save(args.output / "paired-scores.json", dict(protocol="fixed pure-RGB EvBlender diagnostic", scenes=results))


if __name__ == "__main__":
    main()
