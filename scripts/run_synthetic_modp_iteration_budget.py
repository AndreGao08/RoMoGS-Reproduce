"""Replay synthetic raw ORB maps with preset public MODP Adam iteration windows."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.modp.run_settings import load_control
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm

ARMS = {"25-pose8": (25, 8), "50-pose8": (50, 8), "100-pose8": (100, 8), "100-pose32": (100, 32), "1000-pose8": (1000, 8)}
BASE = "projected-correct"
BASELINE_ARM = "25-pose8"


def budget(config):
    mapper = config["Mapper"]
    return dict(regular_iters=mapper["optimization_iters"], init_iters=mapper["initialization_iters"],
                init_counter=mapper["initialization_frames"], pose_active_iters=mapper["CameraOptimizer"]["pose_opt_steps"])


def audit_maps(baseline, candidate, steps, pose, ids, metadata_exposure=False):
    old, current = [load_control(folder) for folder in (baseline, candidate)]
    assert old.pop("pose_opt_steps") == 8
    assert current.pop("pose_opt_steps") == pose
    assert old == current and current["skip_held_out_evaluation"]
    assert current["depth_based_init_weight"] == "dssim"
    assert current["depthcov_coordinates"] == "pixel-index"
    if metadata_exposure:
        assert current["exposure_source"] == "evblender_metadata" and current["exposure_ms"] is None
        ms = current["recorded_training_exposure_ms"]
        np.testing.assert_allclose([ms["min"], ms["max"]], 39.772727272727, rtol=0, atol=1e-8)
    else:
        assert current["exposure_source"] == "explicit" and current["exposure_ms"] == 20
    configs = [yaml.safe_load((folder / "config.yaml").read_text()) for folder in (baseline, candidate)]
    configured = [budget(cfg) for cfg in configs]
    assert configured == [dict(regular_iters=25, init_iters=20, init_counter=8, pose_active_iters=8),
                          dict(regular_iters=steps, init_iters=20, init_counter=8, pose_active_iters=pose)]
    for cfg in configs:
        cfg["Results"].pop("save_dir")
        cfg["Mapper"].pop("optimization_iters")
        cfg["Mapper"]["CameraOptimizer"].pop("pose_opt_steps")
    assert configs[0] == configs[1]
    snapshots = [load(run / "tracked_info.json")["cameras"] for run in (baseline, candidate)]
    assert len(snapshots[0]) == len(ids)
    for left, right in zip(*snapshots, strict=True):
        assert left["uid"] == right["uid"]
        np.testing.assert_array_equal(left["raw_pose"], right["raw_pose"])
    manifest = load(Path(current["manifest"]))
    assert [manifest["frames"][row["uid"]]["dataset_index"] for row in snapshots[0]] == ids
    weighted = [load(run / "dense_pixel_candidates.json") for run in (baseline, candidate)]
    assert [(row["index"], row["level"]) for row in weighted[0]] == [
        (row["index"], row["level"]) for row in weighted[1]]
    startup = load(candidate / "dense-pixel-startup.json")
    assert [row["uid"] for row in snapshots[0]] == [row["index"] for row in startup + weighted[0]]
    assert all(row["level"] == 0 and row["dense_pixel_budget"] == 2600 and
               row["strategy"] == "native_uniform_without_replacement" for row in startup)
    reports = [load(run / "summary.json") for run in (baseline, candidate)]
    assert all(row["train_frames"] == row["keyframes"] == len(ids) for row in reports)
    trace = load(candidate / "adam-budget-trace.json")
    updates = trace["frame_updates"]
    windows = trace["optimization_windows"]
    assert updates[-1] == dict(is_last_frame=True, is_key_frame=False, index=None)
    assert [row["index"] for row in windows] == [row["uid"] for row in snapshots[0]]
    assert len(updates) == len(windows) + 1
    for window in windows:
        assert window["is_key_frame"] and not window["is_last_frame"] and window["explicit_steps"] == -1
        before = window["initialization_counter_before"]
        advanced = before == window["initialization_counter_after"] + 1
        expected = (20 if before == 0 else steps) if advanced else 0
        assert window["gaussian_update_calls"] == expected
        assert window["camera_step_calls"] == min(expected, pose)
    assert sum(row["initialization_counter_before"] == 0 and row["gaussian_update_calls"] == 20
               for row in windows) == 1
    return dict(configured=configured, same_manifest=True, same_raw_poses=True,
                same_training_controls_except_regular_and_pose_iters=True,
                initialization_gaussian_iters=20, eof_called_optimize=False, actual_candidate_optimizer_trace=trace,
                exposure={key: current[key] for key in ("exposure_ms", "exposure_source", "recorded_training_exposure_ms")
                          if key in current},
                startup=startup, training_ids=ids, mapper=reports, per_view_optimizer_observations=[
                    [{key: cam.get(key) for key in ("uid", "cam_opt_iterations", "gaussian_opt_iterations")}
                     for cam in cameras] for cameras in snapshots],
                archived_timing_comparable=False)


def run_arm(args, scene, label, baseline, original, gauge, expected_ids, metrics=None, device=None, *,
            metadata_exposure=False):
    steps, pose = ARMS[label]
    folder = args.output / scene / label
    folder.mkdir(parents=True, exist_ok=True)
    run = folder / "map"
    frozen_manifest = Path(load(baseline / "control.json")["manifest"])
    assert hash_file(frozen_manifest) == original["manifest_sha256"]
    assert hash_file(gauge) == original["gauge_sha256"]
    if args.stage == "map" and not ((run / "point_cloud.ply").is_file() and (run / "summary.json").is_file()):
        log = folder / "map.log"
        move_partial(run)
        move_partial(log)
        move_partial(folder / "execution.json")
        argv = matched_map_arguments(args.modp, frozen_manifest, run, "pixel-index")
        argv[argv.index("--steps") + 1] = steps
        argv[argv.index("--pose-opt-steps") + 1] = pose
        if metadata_exposure:
            for argument in ("--exposure-ms", "--depthcov-coordinates"):
                index = argv.index(argument)
                del argv[index:index+2]
        argv.append("--audit-adam-budget")
        if (folder / "record-gaussian-births.request").is_file():
            argv.append("--audit-gaussian-births")
        start = perf_counter()
        status = command("scripts.run_modp_control", argv, log)
        save(folder / "execution.json", dict(wall_seconds=perf_counter() - start, argv=list(map(str, argv)), exit_code=status))
        if status:
            raise RuntimeError(f"{scene} {label}: mapping failed; see {log}")
    result = audit_maps(baseline, run, steps, pose, expected_ids, metadata_exposure)
    if (folder / "record-gaussian-births.request").is_file():
        birth_files = [run / filename for filename in ("gaussian-birth-events.json", "gaussian-birth-rows.npz")]
        assert all(path.is_file() for path in birth_files)
        result["gaussian_birth_audit_sha256"] = {path.name: hash_file(path) for path in birth_files}
    result["ply_sha256"] = hash_file(run / "point_cloud.ply")
    result["ply"] = str((run / "point_cloud.ply").resolve())
    result["wall_run"] = load(folder / "execution.json")
    if label == "1000-pose8":
        from plyfile import PlyData

        vertices = PlyData.read(run / "point_cloud.ply")["vertex"].data
        invalid = [field for field in vertices.dtype.names if not np.isfinite(vertices[field]).all()]
        if invalid:
            raise ValueError(f"{scene}: frozen PLY contains nonfinite fields {invalid}")
        for camera in load(run / "tracked_info.json")["cameras"]:
            if not np.isfinite(camera["pose"]).all():
                raise ValueError(f"{scene}: nonfinite refined pose at manifest index {camera['uid']}")
        for motion in load(run / "camera_motion.json"):
            if not np.isfinite([motion["velocity"], motion["angular"]]).all():
                raise ValueError(f"{scene}: nonfinite shutter velocity at dataset index {motion['dataset_index']}")
        result["finite_gaussian_rows_checked"] = len(vertices)
    save(folder / "budget-audit.json", result)
    if args.stage == "score":
        scores_path = folder / "scores.json"
        if label == "1000-pose8" and scores_path.is_file():
            cached = load(scores_path)
            if (cached.get("ply_sha256") == result["ply_sha256"]
                    and cached["score"]["manifest_sha256"] == original["manifest_sha256"]
                    and cached["score"]["gauge_sha256"] == original["gauge_sha256"]
                    and cached["score"]["held_out_cameras_in_map_coordinates"] == original["held_out_cameras_in_map_coordinates"]
                    and all((folder / "renders" / mode / f"{row['dataset_index']:03d}.png").is_file()
                            for mode, data in cached["score"]["held_out"].items() for row in data["per_view"])):
                print(scene, label, "reused verified frozen scores", flush=True)
                return cached
        move_partial(scores_path)
        updated = score_arm(run, gauge, folder / "renders", metrics, device)
        for key in ("held_out_cameras_in_map_coordinates", "physical_reference_paths"):
            updated[key] = {str(index): row for index, row in updated[key].items()}
        for key in ("manifest_sha256", "gauge_sha256", "held_out_cameras_in_map_coordinates"):
            assert updated[key] == original[key]
        result["score"] = updated
        result["delta"], result["per_view_delta"] = pair_views(original, updated)
        print(scene, label, {mode: diff["psnr"] for mode, diff in result["delta"].items()}, flush=True)
        temporary = scores_path.with_suffix(".tmp")
        save(temporary, result)
        temporary.replace(scores_path)
    else:
        print(scene, label, len(expected_ids), result["mapper"][1]["mapping_seconds"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--scene", choices=SCENES, action="append")
    parser.add_argument("--arm", choices=ARMS, action="append")
    for option in ("modp", "projected-correct", "archive", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    selected = args.scene or SCENES
    arms = args.arm or ("50-pose8", "100-pose8", "100-pose32")
    metrics = device = None
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
    summaries = {}
    for label in arms:
        for scene in selected:
            reference = args.projected_correct / scene
            baseline = reference / BASE
            original = load(reference / "factorial-scores.json")["scores"][BASE]
            assert hash_file(baseline / "point_cloud.ply") == original["point_cloud_sha256"]
            gauge = args.archive / scene / "take-0/training-pixel-gauge.json"
            assert hash_file(gauge) == original["gauge_sha256"]
            ids = original["training_frame_ids"]
            summaries.setdefault(scene, {BASELINE_ARM: original})
            summaries[scene][label] = run_arm(args, scene, label, baseline, original, gauge, ids, metrics, device)
    if args.stage == "score" and not args.scene and not args.arm:
        save(args.output / "paired-scores.json", dict(scenes=summaries))


if __name__ == "__main__":
    main()
