"""Compare pre-Adam keyframe insertion against the frozen 25/8 MODP maps."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


def audit(baseline, run, original):
    specs = [load(folder / "control.json") for folder in (baseline, run)]
    for config in specs:
        config.setdefault("log_densification_weight", "dssim")
    assert specs[1].pop("current_keyframe_insertion") and specs[0] == specs[1]
    assert specs[0]["skip_held_out_evaluation"]
    configs = [yaml.safe_load((folder / "config.yaml").read_text()) for folder in (baseline, run)]
    for config in configs:
        config["Results"].pop("save_dir")
    assert configs[0] == configs[1]
    tracked = [load(folder / "tracked_info.json")["cameras"] for folder in (baseline, run)]
    for left, right in zip(*tracked, strict=True):
        assert left["uid"] == right["uid"]
        np.testing.assert_array_equal(left["raw_pose"], right["raw_pose"])
    uid = [row["uid"] for row in tracked[0]]
    baseline_weighting = load(baseline / "dense_pixel_candidates.json")
    current_weighting = load(run / "dense_pixel_candidates.json")
    assert [row["index"] for row in baseline_weighting] == [row["index"] for row in current_weighting]
    startup = load(run / "dense-pixel-startup.json")
    assert [row["index"] for row in (*startup, *current_weighting)] == uid
    events = load(run / "current-keyframe-insertion.json")
    assert [row["index"] for row in events] == uid and all(row["suppressed_native_post_call"] for row in events)
    assert [row["index"] for row in events if row["startup_uniform"]] == [row["index"] for row in startup]
    assert events[0]["preexisting_non_placeholder_rows"] == 0
    assert events[0]["admitted_rows"] > 0 and events[0]["first_adam"]["updated_means_rows"] > 0
    optimizer = load(run / "adam-budget-trace.json")
    assert optimizer["frame_updates"][-1] == dict(is_last_frame=True, is_key_frame=False, index=None)
    assert len(optimizer["frame_updates"]) == len(uid) + 1
    windows = optimizer["optimization_windows"]
    assert [row["index"] for row in windows] == uid
    assert [row["gaussian_update_calls"] for row in windows] == [25]*8 + [20] + [25]*(len(uid)-9)
    assert all(row["camera_step_calls"] == 8 for row in windows)
    assert all(row["lm"]["included_birth_rows"] == row["admitted_rows"] for row in events)
    assert all(row["first_adam"]["updated_means_rows"] <= row["admitted_rows"] for row in events)
    assert all(row["lm"]["updated_means_rows"] == 0 for row in events if not row["lm"]["accepted"])
    summaries = [load(folder / "summary.json") for folder in (baseline, run)]
    for a in summaries:
        assert a["train_frames"] == a["keyframes"] == len(original["training_frame_ids"])
    return dict(baseline=summaries[0], current=summaries[1], startup=startup, insertion=events,
                eof_did_not_optimize_or_insert=True, preserve_native_pruning_schedule=True,
                initialized_in_first_window_from_origin_placeholders=events[0]["preexisting_origin_placeholders"],
                point_cloud=str((run / "point_cloud.ply").resolve()), point_cloud_sha256=hash_file(run / "point_cloud.ply"))


def run_scene(args, scene, metrics=None, device=None):
    old = args.baseline / scene / "projected-correct"
    reference = load(args.baseline / scene / "factorial-scores.json")["scores"]["projected-correct"]
    assert reference["point_cloud_sha256"] == hash_file(old / "point_cloud.ply")
    gauge = args.archive / scene / "take-0/training-pixel-gauge.json"
    source = Path(load(old / "control.json")["manifest"])
    assert reference["manifest_sha256"] == hash_file(source) and reference["gauge_sha256"] == hash_file(gauge)
    output = args.output / scene
    output.mkdir(parents=True, exist_ok=True)
    run = output / "map"
    if args.stage == "map" and not (run / "summary.json").is_file():
        log = output / "map.log"
        move_partial(run)
        move_partial(log)
        argv = matched_map_arguments(args.modp, source, run, "pixel-index")
        start = perf_counter()
        status = command("scripts.run_modp_control", argv + ["--current-keyframe-insertion", "--audit-adam-budget"], log)
        save(output / "execution.json", dict(wall_seconds=perf_counter() - start, exit_code=status))
        if status:
            raise RuntimeError(f"{scene}: mapping failed; see {log}")
    result = audit(old, run, reference)
    save(output / "insertion-audit.json", result)
    if args.stage == "score":
        score = score_arm(run, gauge, output / "renders", metrics, device)
        for key in ("held_out_cameras_in_map_coordinates", "physical_reference_paths"):
            score[key] = {str(i): value for i, value in score[key].items()}
        for key in ("manifest_sha256", "gauge_sha256", "held_out_cameras_in_map_coordinates"):
            assert score[key] == reference[key]
        delta, per_view = pair_views(reference, score)
        result.update(score=score, baseline_score=reference, delta=delta, per_view_delta=per_view)
        save(output / "scores.json", result)
        print(scene, {mode: row["psnr"] for mode, row in delta.items()}, flush=True)
    else:
        first = result["insertion"][0]
        print(scene, "first frame", first["admitted_rows"], first["first_adam"], first["lm"], flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--scene", choices=SCENES, action="append")
    for option in ("baseline", "archive", "modp", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    metrics = device = None
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
    results = {scene: run_scene(args, scene, metrics, device) for scene in args.scene or SCENES}
    if args.stage == "score" and not args.scene:
        save(args.output / "paired-scores.json", dict(scenes=results))


if __name__ == "__main__":
    main()
