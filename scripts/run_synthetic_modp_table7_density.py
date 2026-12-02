"""Replay the frozen synthetic MODP maps with one predeclared Table 7 density budget."""

from argparse import ArgumentParser
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm

TARGET_COUNT = 150_164
REFERENCE_BUDGET = 2600


def original_scene(root, scene):
    return root / scene / "projected-correct"


def make_plan(args):
    inputs = {}
    for scene in SCENES:
        run = original_scene(args.baseline, scene)
        summary = load(run / "summary.json")
        manifest_path = Path(load(run / "control.json")["manifest"])
        manifest = load(manifest_path)
        gauge = args.archive / scene / "take-0/training-pixel-gauge.json"
        manifest_sha256 = hash_file(manifest_path)
        gauge_sha256 = hash_file(gauge)
        ply_sha256 = hash_file(run / "point_cloud.ply")
        assert manifest_sha256 == load(gauge)["recovery"]["manifest_sha256"]
        train = [row for row in manifest["frames"] if row["split"] == "train"]
        assert len(train) == summary["train_frames"] == summary["keyframes"]
        inputs[scene] = dict(manifest=str(manifest_path), manifest_sha256=manifest_sha256,
                             gauge=str(gauge), gauge_sha256=gauge_sha256, baseline_ply_sha256=ply_sha256,
                             train_frames=len(train), baseline_gaussians=summary["gaussians"],
                             train_inputs=[dict(dataset_index=row["dataset_index"], rgb_sha256=hash_file(
                                 manifest_path.parent / row["rgb"]), landmarks_sha256=hash_file(
                                 manifest_path.parent / row["landmarks"])) for row in train])
    total_points = sum(row["baseline_gaussians"] for row in inputs.values())
    total_frames = sum(row["train_frames"] for row in inputs.values())
    required_new_points = len(inputs) * TARGET_COUNT - total_points
    raw = REFERENCE_BUDGET + required_new_points / total_frames
    result = dict(target_mean_gaussians=TARGET_COUNT, baseline_extra_points=REFERENCE_BUDGET,
                  baseline_total_frames=total_frames, baseline_total_gaussians=total_points,
                  required_new_points=required_new_points, assumed_retained_per_incremental_candidate=1.0,
                  unrounded_estimate=raw, selected_budget=round(raw),
                  estimation=("The sparse component stays fixed. A marginal dense candidate is assumed to produce "
                              "one retained Gaussian. Archived logs omit dense-only confidence counts and "
                              "pool occupancy and pruning outcomes with sparse births."),
                  scenes=inputs)
    if args.calibrate_from is not None:
        frozen = load(args.calibrate_from / "budget-plan.json")
        prior_budget = frozen["selected_budget"]
        assert frozen["scenes"] == inputs and prior_budget > REFERENCE_BUDGET
        observations = {}
        for scene in SCENES:
            root = args.calibrate_from / scene
            audit = load(root / "density-audit.json")
            assert audit["input_fingerprints"] == inputs[scene]
            model = root / "map"
            assert hash_file(model / "point_cloud.ply") == audit["point_cloud_sha256"]
            count = load(model / "summary.json")["gaussians"]
            assert count == audit["final_gaussians"]
            observations[scene] = dict(gaussians=count, point_cloud_sha256=audit["point_cloud_sha256"])
        reference_mean = total_points / len(inputs)
        increased_mean = np.mean([row["gaussians"] for row in observations.values()])
        assert increased_mean > reference_mean
        slope = float((increased_mean - reference_mean) / (prior_budget - REFERENCE_BUDGET))
        count_estimate = REFERENCE_BUDGET + (TARGET_COUNT - reference_mean) / slope
        result = dict(target_mean_gaussians=TARGET_COUNT, baseline_extra_points=REFERENCE_BUDGET,
                      baseline_total_frames=total_frames, baseline_total_gaussians=total_points,
                      calibrated_from=str(args.calibrate_from), prior_budget=prior_budget,
                      prior_mean_gaussians=float(increased_mean), mean_gaussians_per_budget_unit=slope,
                      calibration_observations=observations, unrounded_estimate=count_estimate,
                      selected_budget=round(count_estimate), scenes=inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "budget-plan.json"
    if path.exists():
        assert load(path) == result
    else:
        save(path, result)
    return result


def occupancy_counts(logfile):
    pattern = r"Adding new gaussians \(before/after\): (\d+) / (\d+)"
    return [dict(sparse_and_dense_before_hash=int(before), sparse_and_dense_admitted=int(after))
            for before, after in re.findall(pattern, logfile.read_text())]


def verify_map(baseline, run, record, extra):
    original, updated = [load(directory / "control.json") for directory in (baseline, run)]
    for control in (original, updated):
        control.setdefault("log_densification_weight", "dssim")
    assert original == updated and updated["skip_held_out_evaluation"] and updated["exposure_ms"] == 20
    assert updated["depthcov_coordinates"] == "pixel-index" and updated["log_densification_weight"] == "dssim"
    configs = [yaml.safe_load((directory / "config.yaml").read_text()) for directory in (baseline, run)]
    for config, candidates in zip(configs, (REFERENCE_BUDGET, extra), strict=True):
        config["Results"].pop("save_dir")
        assert config["Model"].pop("extra_pts_num") == candidates
        assert config["Mapper"]["optimization_iters"] == 25
        assert config["Mapper"]["CameraOptimizer"]["pose_opt_steps"] == 8
    assert configs[0] == configs[1]
    ordered = [load(directory / "tracked_info.json")["cameras"] for directory in (baseline, run)]
    manifest = load(Path(record["manifest"]))
    frame_ids = [row["dataset_index"] for row in record["train_inputs"]]
    assert [manifest["frames"][row["uid"]]["dataset_index"] for row in ordered[0]] == frame_ids
    for before, after in zip(*ordered, strict=True):
        assert before["uid"] == after["uid"]
        np.testing.assert_array_equal(before["raw_pose"], after["raw_pose"])
    startup = load(run / "dense-pixel-startup.json")
    assert all(row["dense_pixel_budget"] == extra and row["strategy"] == "native_uniform_without_replacement"
               and row["level"] == 0 for row in startup)
    baseline_log, new_log = [load(directory / "dense_pixel_candidates.json") for directory in (baseline, run)]
    assert [row["index"] for row in (*startup, *new_log)] == [row["uid"] for row in ordered[0]]
    table = [dict(index=row["index"], level=row["level"], strategy=row["strategy"],
                  baseline_budget=REFERENCE_BUDGET, increased_budget=extra,
                  baseline_candidates=REFERENCE_BUDGET, increased_candidates=row["dense_pixel_budget"])
             for row in startup]
    for a, b in zip(baseline_log, new_log, strict=True):
        assert a["index"] == b["index"] and a["level"] == b["level"] == 0
        assert a["candidates"] <= REFERENCE_BUDGET and b["candidates"] <= extra
        table.append(dict(index=b["index"], level=0, strategy="dssim_weighted_without_replacement",
                          baseline_budget=REFERENCE_BUDGET, increased_budget=extra,
                          baseline_candidates=a["candidates"], increased_candidates=b["candidates"]))
    occupancy = [occupancy_counts(logfile) for logfile in (baseline.with_suffix(".log"), run.parent / "map.log")]
    for row, frame_id, baseline_occupancy, updated_occupancy in zip(table, frame_ids, *occupancy, strict=True):
        row.update(dataset_index=frame_id, baseline_occupancy=baseline_occupancy, increased_occupancy=updated_occupancy)
    old_summary, summary = [load(directory / "summary.json") for directory in (baseline, run)]
    assert old_summary["train_frames"] == summary["train_frames"] == record["train_frames"]
    return dict(same_controls_except_extra_pts_num=True, raw_training_exposure_ms=20,
                per_frame_candidate_sampling=table, baseline_mapper=old_summary, mapper=summary,
                final_gaussians=summary["gaussians"], point_cloud_sha256=hash_file(run / "point_cloud.ply"))


def experiment(args, scene, record, candidates, metrics=None, device=None):
    folder = args.output / scene
    run = folder / "map"
    initial = original_scene(args.baseline, scene)
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "map" and not ((run / "point_cloud.ply").is_file() and (run / "summary.json").is_file()):
        logfile = folder / "map.log"
        move_partial(run)
        move_partial(logfile)
        options = matched_map_arguments(args.modp, record["manifest"], run, "pixel-index")
        options[options.index("--extra-points") + 1] = candidates
        start = perf_counter()
        status = command("scripts.run_modp_control", options, logfile)
        save(folder / "execution.json", dict(wall_seconds=perf_counter() - start, exit_code=status,
                                              argv=list(map(str, options))))
        if status:
            raise RuntimeError(f"{scene}: mapping failed; see {logfile}")
    result = verify_map(initial, run, record, candidates)
    result.update(execution=load(folder / "execution.json"), input_fingerprints=record,
                  point_cloud=str((run / "point_cloud.ply").resolve()))
    if args.stage == "score":
        before = load(args.baseline / scene / "factorial-scores.json")["scores"]["projected-correct"]
        after = score_arm(run, Path(record["gauge"]), folder / "renders", metrics, device)
        for key in ("held_out_cameras_in_map_coordinates", "physical_reference_paths"):
            after[key] = {str(i): row for i, row in after[key].items()}
        for key in ("manifest_sha256", "gauge_sha256", "held_out_cameras_in_map_coordinates", "training_frame_ids"):
            assert after[key] == before[key]
        result["scores"] = dict(baseline=before, increased=after)
        result["delta"], result["per_view_delta"] = pair_views(before, after)
        save(folder / "scores.json", result)
        print(scene, result["final_gaussians"], {mode: row["psnr"] for mode, row in result["delta"].items()}, flush=True)
    else:
        save(folder / "density-audit.json", result)
        print(scene, result["final_gaussians"], result["mapper"]["mapping_seconds"], flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "map", "score"))
    parser.add_argument("--calibrate-from", type=Path, help="Completed first density experiment, counts only")
    parser.add_argument("--scene", choices=SCENES, action="append")
    for key in ("modp", "baseline", "archive", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = make_plan(args)
    if args.stage == "plan":
        print(plan["selected_budget"])
        return
    device = metrics = None
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
    results = {scene: experiment(args, scene, plan["scenes"][scene], plan["selected_budget"], metrics, device)
               for scene in args.scene or SCENES}
    if args.stage == "score" and not args.scene:
        modes = next(iter(results.values()))["delta"]
        mean_metric_delta = {mode: {name: float(np.mean([row["delta"][mode][name] for row in results.values()]))
                                    for name in modes[mode]} for mode in modes}
        save(args.output / "paired-scores.json", dict(
            budget_plan=str(args.output / "budget-plan.json"), budget_plan_sha256=hash_file(args.output / "budget-plan.json"),
            mean_gaussians=float(np.mean([row["final_gaussians"] for row in results.values()])),
            baseline_mean_gaussians=plan["baseline_total_gaussians"] / len(results), mean_metric_delta=mean_metric_delta,
            realized_marginal_retention=(sum(row["final_gaussians"] for row in results.values()) -
                                         plan["baseline_total_gaussians"]) /
                                        (plan["baseline_total_frames"] * (plan["selected_budget"] - REFERENCE_BUDGET)),
            scenes=results))


if __name__ == "__main__":
    main()
