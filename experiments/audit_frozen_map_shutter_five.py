"""Compare the same shutter prefit over both matched five-scene front ends."""

import json
from pathlib import Path
from statistics import mean, median

import torch

from audit_colmap_matched_mapping import normalize_config
from audit_synthetic_camera_calibration_cv import Metrics, audit
from audit_synthetic_training_pose_drift import load_pose
from romo_gs.deblurnerf import estimate_similarity, official_split
from scripts.audit_deblurnerf_batch import METRICS, measure_run


VALIDATION = Path("runs/validation")
ROOT = VALIDATION / "synthetic-frozen-map-shutter-five"
BASELINES = {
    "orb": ("huber-ssim-lm", "orb"),
    "causal-sift": ("synthetic-causal-colmap-mapper", "causal_sift_prefix"),
}
SCENES = ("blurfactory", "blurtanabata", "blurcozy2room", "blurpool", "blurwine")
TEST = {0, 8, 16, 24, 32}


def result_path(frontend, scene):
    if frontend == "causal-sift" and scene == "blurfactory":
        return VALIDATION / "synthetic-frozen-map-shutter/factory-sift-motion-pose"
    return ROOT / frontend / scene


def verified_run(run, reference, scene, expected):
    config = json.loads((run / "config.json").read_text())
    orig = measure_run(reference)
    measured = measure_run(run)
    assert measured["manifest"] == orig["manifest"]
    assert measured["train_indices"] == orig["train_indices"]
    assert measured["test_indices"] == orig["test_indices"]
    assert set(measured["test_indices"]) == TEST
    assert normalize_config(run) == normalize_config(reference)
    for key in (*METRICS, "train_indices", "test_indices"):
        assert orig[key] == expected[key], (scene, key)
    data = json.loads((run / "frozen_map_motion_fit.json").read_text())
    assert data["execution_uses_only_earlier_map_and_current_blurry_rgb"]
    assert data["updates_pose"] and data["warp_iterations"] == 55
    manifest = json.loads(Path(measured["manifest"]).read_text())
    events = data["frames"]
    for item in events:
        row = manifest["frames"][item["manifest_index"]]
        assert row["split"] == "train"
        assert row["timestamp"] == item["timestamp"]
        item["dataset_index"] = row["dataset_index"]
        if item["accepted"]:
            assert item["validation_candidate"] < 0.99 * item["validation_before"]
            assert item["validation_min_coverage_rate"] >= 0.95
    assert [row["dataset_index"] for row in events] == orig["train_indices"][
        config["bootstrap_frames"] :
    ]
    return orig, measured, events


def summarize_events(rows):
    accepted = [row for row in rows if row["accepted"]]
    drops = [
        1 - row["validation_candidate"] / row["validation_before"] for row in accepted
    ]
    return {
        "attempted": len(rows),
        "accepted": len(accepted),
        "median_validation_relative_rgb_loss_drop": median(drops) if drops else None,
        "per_frame": rows,
    }


def averaged(rows):
    return {metric: mean(row[metric] for row in rows) for metric in METRICS}


def heading(poses, truth):
    result = estimate_similarity(poses, truth, "robust_orientation")[3]
    return {name: result[name] for name in ("rotation_rmse_deg", "translation_rmse")}


def after_training(run, scene, indices):
    _, nominal, _, _, _, holdout = official_split(Path("data/deblurnerf") / scene)
    assert set(indices).isdisjoint(holdout)
    _, raw = load_pose(run / "input.tum")
    _, final = load_pose(run / "refined.tum")
    return {
        "raw": heading(raw, nominal[indices]),
        "adjusted": heading(final, nominal[indices]),
    }


def audit_frontend(frontend, baseline_folder, baseline_set, metrics):
    cases = {}
    for scene in SCENES:
        source = VALIDATION / baseline_folder / scene
        run = result_path(frontend, scene)
        old, new, steps = verified_run(
            run, source, scene, baseline_set["per_scene"][scene]
        )
        previous = baseline_set["training_only_calibration"]["per_scene"][scene]
        score = audit(run, scene, metrics)
        assert previous["held_out_per_frame"]["chosen_on_training_poses"]
        for report in (previous, score):
            assert {
                row["dataset_index"]
                for row in report["held_out_per_frame"]["chosen_on_training_poses"]
            } == TEST
        cases[scene] = {
            "baseline": old,
            "prefit": new,
            "baseline_calibration": previous,
            "prefit_calibration": score,
            "prefit_events": summarize_events(steps),
            "trajectory": {
                name: after_training(directory, scene, new["train_indices"])
                for name, directory in (("baseline", source), ("prefit", run))
            },
        }
    assert sum(len(row["prefit"]["test_indices"]) for row in cases.values()) == 25
    direct = {
        name: averaged([row[name] for row in cases.values()])
        for name in ("baseline", "prefit")
    }
    calibrated = {
        name: averaged(
            [
                row[name + "_calibration"]["held_out_mean"]["chosen_on_training_poses"]
                for row in cases.values()
            ]
        )
        for name in ("baseline", "prefit")
    }
    return {
        "matched_config_and_manifest": True,
        "scene_average_direct": direct,
        "scene_average_training_pose_calibration": calibrated,
        "total_prefit_acceptance": {
            key: sum(row["prefit_events"][key] for row in cases.values())
            for key in ("accepted", "attempted")
        },
        "per_scene": cases,
    }


def main():
    torch.set_num_threads(4)
    master = json.loads(
        (VALIDATION / "synthetic-colmap-matched-mapping.json").read_text()
    )
    scores = {}
    metrics = Metrics(True, "cuda")
    for frontend, (baseline_folder, baseline_key) in BASELINES.items():
        scores[frontend] = audit_frontend(
            frontend, baseline_folder, master["groups"][baseline_key], metrics
        )
        print(
            frontend,
            {
                key: value
                for key, value in scores[frontend].items()
                if key != "per_scene"
            },
            flush=True,
        )
    (ROOT / "matched-five-audit.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
