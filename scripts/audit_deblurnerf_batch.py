"""Verify each Deblur-NeRF split and aggregate final image metrics by scene."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


HOLDOUT = {0, 8, 16, 24, 32}
METRICS = ("psnr", "ssim", "lpips")


def measure_run(run):
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    history = [json.loads(row) for row in (run / "history.jsonl").read_text().splitlines()]
    trained = [row["dataset_index"] for row in history]
    frames = summary["per_view"]
    held_out = [row["dataset_index"] for row in frames]
    if len(held_out) != len(HOLDOUT) or set(held_out) != HOLDOUT or HOLDOUT.intersection(trained):
        raise ValueError(f"{run} must evaluate each standard holdout once and exclude them from training")
    if len(set(trained)) != len(trained) or len(trained) != summary["train_frames"]:
        raise ValueError(f"{run} has inconsistent training frame counts")
    metrics = {name: mean(row[name] for row in frames) for name in METRICS}
    for name, value in metrics.items():
        if abs(value - summary["held_out_sharp"][name]) > 1e-8:
            raise ValueError(f"{run} reports an inconsistent mean for {name}")
    return {"run": str(run), "manifest": config["manifest"], "train_indices": trained,
            "test_indices": held_out, "gaussians": summary["gaussians"], **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("SCENE", "DIRECTORY"))
    parser.add_argument("--data", type=Path, default=Path("data/deblurnerf"))
    parser.add_argument("--clear-archive", type=Path, help="Optional BAD-Gaussians archive of clear training counterparts")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {name: Path(directory) for name, directory in args.run}
    if len(runs) != len(args.run):
        parser.error("Each scene must appear once")
    scenes = {name: measure_run(run) for name, run in runs.items()}
    report = {"scene_count": len(scenes), "per_scene": scenes,
              "held_out_scene_mean": {name: mean(row[name] for row in scenes.values())
                                      for name in (*METRICS, "gaussians")}}
    if args.clear_archive is not None:
        import torch
        from .audit_training_views import compare

        torch.set_num_threads(4)
        with torch.inference_mode(), ZipFile(args.clear_archive) as archive:
            for scene, run in runs.items():
                scenes[scene]["clean_training_views"] = compare(run, args.data / scene, archive, args.device)
        verified = {name: row["clean_training_views"]["cases"] for name, row in scenes.items()
                    if row["clean_training_views"]["reference_provenance"]["all_holdout_images_match"]}
        report["clean_training_scene_names"] = list(verified)
        report["clean_training_scene_mean"] = {
            pose: {name: mean(row[pose]["mean"][name] for row in verified.values()) for name in METRICS}
            for pose in next(iter(verified.values()), {})
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["held_out_scene_mean"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
