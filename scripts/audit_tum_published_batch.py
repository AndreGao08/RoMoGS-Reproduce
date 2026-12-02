"""Verify full-resolution TUM runs under the published MODP mapping schedule."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from scripts.modp.run_settings import load_control


SCENES = ("fr1-desk", "fr2-xyz", "fr3-office")
METRICS = ("psnr", "ssim", "lpips")
TABLE_3 = {"psnr": 25.284, "ssim": 0.840, "lpips": 0.194, "gaussians": 167234, "fps": 11.044}
PROTOCOL = "public MODP keyframe interpolation and metrics"


def load(path):
    return json.loads(path.read_text())


def measure_run(run):
    summary = load(run / "summary.json")
    control = load_control(run)
    config = yaml.safe_load((run / "config.yaml").read_text())
    mapper = config["Mapper"]
    if (mapper["optimization_iters"] != 25 or mapper["use_multi_reso"]
            or mapper["post_refinement"]["max_steps"] != 0):
        raise ValueError(f"{run} must use 25 full-resolution Adam steps and no offline refinement")
    if (control["width"], control["evaluation_width"], control["training_evaluation_stride"]) != (0, 0, 1):
        raise ValueError(f"{run} must train and evaluate on the original image dimensions and score every frame")
    if (not control["modp_evaluation"] or summary.get("training_evaluation_protocol") != PROTOCOL
            or control["exposure_ms"] != 0 or control["color_transfer"] != "encoded"):
        raise ValueError(f"{run} must score input RGB with zero exposure under the public MODP protocol")

    manifest = load(Path(control["manifest"]))
    frames = manifest["frames"]
    cameras = load(run / "tracked_info.json")["cameras"]
    ordered_ids = sorted(row["uid"] for row in cameras)
    if (any(row.get("split") == "test" for row in frames) or ordered_ids != list(range(len(frames)))
            or summary["train_frames"] != len(frames) or summary["evaluated_training_views"] != len(frames)):
        raise ValueError(f"{run} must use the full input sequence during mapping and final RGB scoring")
    if any((row["width"], row["height"]) != (640, 480) for row in cameras):
        raise ValueError(f"{run} does not use the original TUM dimensions")
    if sum(bool(row["is_key_frame"]) for row in cameras) != summary["keyframes"]:
        raise ValueError(f"{run} has inconsistent keyframe counts")

    pruned = summary.get("hessian_pruned", 0)
    ratio = control["hessian_prune_ratio"]
    hessian_interval = control.get("hessian_prune_interval")
    if ratio:
        events = load(run / "hessian_pruning.json")["pruning"]
        if (any(row["removed"] != math.floor(row["eligible"] * ratio) for row in events)
                or sum(row["removed"] for row in events) != pruned):
            raise ValueError(f"{run} has inconsistent Hessian pruning counts")
        if hessian_interval is not None:
            frames_with_pruning = [row["processed_frames"] for row in events]
            if frames_with_pruning != list(range(hessian_interval, len(frames) + 1, hessian_interval)):
                raise ValueError(f"{run} has inconsistent Hessian pruning times")
    scores = {key: summary["training_rgb_as_reference"][key] for key in METRICS}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"{run} has non-finite final image metrics")
    settings = {
        "steps_per_keyframe": mapper["optimization_iters"],
        "pose_opt_steps": mapper["CameraOptimizer"]["pose_opt_steps"],
        "extra_points": config["Model"]["extra_pts_num"],
        "opacity_prune_interval": mapper["prune_interval"],
        "hessian_prune_interval": hessian_interval or mapper["prune_interval"],
        **{key: control[key] for key in ("analytic", "native_static", "color_transfer", "exposure_ms",
                                         "refine_motion", "full_lm", "lm_residual", "depth_based_init",
                                         "hessian_prune_ratio")},
    }
    return {
        "run": str(run), "manifest": control["manifest"], "frames": len(frames),
        "keyframes": summary["keyframes"], "gaussians": summary["gaussians"], "hessian_pruned": pruned,
        "lm_accepted": summary.get("lm_accepted", 0), "mapping_seconds": summary["mapping_seconds"],
        "settings": settings, **scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/tum-pilot"))
    parser.add_argument("--suffix", default="native-static-rgb-published")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenes = {name: measure_run(args.runs / f"{name}-{args.suffix}") for name in SCENES}
    if any(row["settings"] != scenes[SCENES[0]]["settings"] for row in scenes.values()):
        raise ValueError("The three TUM sequences must use identical backend settings")

    frames = sum(row["frames"] for row in scenes.values())
    seconds = sum(row["mapping_seconds"] for row in scenes.values())
    pooled_fps = frames / seconds
    equal_mean = {key: mean(row[key] for row in scenes.values()) for key in (*METRICS, "gaussians")}
    weighted_mean = {key: sum(row[key] * row["frames"] for row in scenes.values()) / frames for key in METRICS}
    report = {
        "per_scene": scenes, "scored_frames": frames, "mapping_seconds": seconds,
        "frames_per_mapping_second": pooled_fps,
        "mean_scene_fps": mean(row["frames"] / row["mapping_seconds"] for row in scenes.values()),
        "scene_mean": equal_mean, "frame_weighted_mean": weighted_mean, "published_table3": TABLE_3,
        "scene_mean_minus_paper": {key: equal_mean[key] - TABLE_3[key] for key in equal_mean},
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["scene_mean"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
