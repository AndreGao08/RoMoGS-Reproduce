"""Controlled EvBlender oracle experiment: frozen original ORB vs frozen true shutter midpoint."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save, sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras
from scripts.modp.run_settings import load_control
from scripts.run_evblender_modp_iteration_budget import EXPECTED, GAUGE_SUBDIRECTORIES
from scripts.run_modp_sparse_depth_factorial import matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


def prepare(args, scene, target):
    source = Path(load(args.baseline / scene / "map/control.json")["manifest"])
    gauge_path = args.gauges / GAUGE_SUBDIRECTORIES[scene] / "training-pixel-gauge.json"
    gauge = load(gauge_path)
    assert hash_file(source) == gauge["recovery"]["manifest_sha256"]
    old = load(source)
    root = Path(gauge["official_pose_file"]).parent
    from romo_gs.evblender import llff

    official, provenance = read_reference_cameras(root, old)
    assert provenance == gauge["reference_cameras"]
    per_image, _, _ = llff(root / "poses_bounds.npy")
    per_image[:, :3, 3] = (per_image[:, :3, 3] - np.asarray(provenance["reference_origin"])) / (
        provenance["world_units_per_reference_unit"])
    midpoint_delta = float(np.max(abs(per_image - official)))
    np.testing.assert_allclose(per_image, official, rtol=0, atol=2e-12)
    new = deepcopy(old)
    destination = target / "oracle-input"
    destination.mkdir(parents=True, exist_ok=True)
    alternate = destination / "sequence.json"
    evidence = []
    for row in new["frames"]:
        assert "depth" not in row and Path(row["rgb"]).is_absolute()
        if row["split"] == "test":
            assert Path(row["reference"]).is_absolute()
            continue
        assert "reference" not in row
        idx = row["dataset_index"]
        before = np.asarray(row["c2w"])
        after = mapped_camera(official[idx], sim_values(gauge["fitted"]))
        original = source.parent / row["landmarks"]
        points = np.load(original, allow_pickle=False)
        local = (points[:, :3] - before[:3, 3]) @ before[:3, :3]
        changed = points.copy()
        changed[:, :3] = local @ after[:3, :3].T + after[:3, 3]
        np.testing.assert_array_equal(changed[:, 3:], points[:, 3:])
        after_local = (changed[:, :3] - after[:3, 3]) @ after[:3, :3]
        np.testing.assert_allclose(after_local, local, rtol=0, atol=4e-6)
        row["landmarks"] = f"landmarks_{idx:03d}.npy"
        row["c2w"] = after.tolist()
        output_points = destination / row["landmarks"]
        if output_points.exists():
            np.testing.assert_array_equal(changed, np.load(output_points, allow_pickle=False))
        else:
            np.save(output_points, changed, allow_pickle=False)
        evidence.append(dict(dataset_index=idx, rows=len(points), rgb_sha256=hash_file(Path(row["rgb"])),
                             orb_landmarks_sha256=hash_file(original), oracle_landmarks_sha256=hash_file(output_points),
                             max_local_error=float(np.max(abs(local-after_local), initial=0)),
                             center_change_map_units=float(np.linalg.norm(after[:3, 3]-before[:3, 3]))))
    assert len(evidence) == EXPECTED[scene]
    if alternate.is_file():
        assert load(alternate) == new
    else:
        save(alternate, new)
    for a, b in zip(old["frames"], new["frames"], strict=True):
        assert a == (b if a["split"] == "test" else b | dict(c2w=a["c2w"], landmarks=a["landmarks"]))
    audit = dict(original_manifest=str(source), original_manifest_sha256=hash_file(source),
                 oracle_manifest_sha256=hash_file(alternate), reference=provenance, gauge_sha256=hash_file(gauge_path),
                 identical_initial_local_velocity_and_angular=True, no_training_reference_or_depth=True,
                 held_out_rows_identical=True, per_image_vs_continuous_midpoint_max_element_error=midpoint_delta,
                 frames=evidence)
    save(target / "input-audit.json", audit)
    return source, alternate, gauge_path


def verify_exact_sparse(args, source, alternate, target):
    import sys
    import torch

    from romo_gs.sequence import Sequence
    from scripts.modp.fixed_sparse_projection import FixedSparseProjection
    from scripts.run_modp_control import InputFrames

    sys.path.insert(0, str(args.modp.resolve()))
    torch.set_num_threads(2)
    dataset = [Sequence.manifest(path) for path in (source, alternate)]
    loaders = [InputFrames(seq, 0, fixed_sparse_projection=FixedSparseProjection(source, seq.records)) for seq in dataset]
    report = []
    for index in loaders[0].indices:
        a, b = [loader.camera(index) for loader in loaders]
        for x, y in zip(a.sparse_depths, b.sparse_depths, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        np.testing.assert_array_equal(a.color_pts_depth[:, 3:], b.color_pts_depth[:, 3:])
        local = []
        for camera in (a, b):
            pose = camera.get_raw_pose().numpy()
            local.append(camera.pts @ pose[:3, :3].T + pose[:3, 3])
            np.testing.assert_array_equal(camera.color_pts_depth[:, :3], camera.pts)
        np.testing.assert_allclose(*local, atol=4e-6, rtol=0)
        report.append(dict(dataset_index=dataset[0].records[index]["dataset_index"], nonzero_count=int(torch.count_nonzero(a.sparse_depths[0])),
                           max_local_xyz_error=float(np.max(abs(local[0]-local[1]), initial=0)),
                           all_sparse_depth_pyramids_bitwise_equal=True, visible_rgb_and_axis_depth_bitwise_equal=True))
    save(target / "sparse-projection-proof.json", report)


def run(args, scene, target):
    original, oracle, gauge = prepare(args, scene, target)
    if args.stage == "prepare":
        verify_exact_sparse(args, original, oracle, target)
        print(scene, "validated input", EXPECTED[scene], flush=True)
        return
    assert (target / "sparse-projection-proof.json").is_file()
    results = {}
    controls, configs = [], []
    for label, manifest in (("orb-fixed", original), ("oracle-fixed", oracle)):
        arm = target / label
        model = arm / "map"
        if args.stage == "map" and not (model / "summary.json").is_file():
            arm.mkdir(parents=True, exist_ok=True)
            log = arm / "map.log"
            move_partial(model)
            move_partial(log)
            argv = matched_map_arguments(args.modp, manifest, model, "pixel-index")
            argv[argv.index("--steps")+1] = args.steps
            for flag in ("--exposure-ms", "--pose-update", "--pose-opt-steps"):
                ix = argv.index(flag)
                del argv[ix:ix+2]
            argv.extend(("--fixed-camera", "--fixed-sparse-projection", original, "--audit-adam-budget"))
            if command("scripts.run_modp_control", argv, log):
                raise RuntimeError(f"{scene} {label}: {log}")
        control = load_control(model)
        assert control.pop("manifest") == str(manifest)
        assert control["exposure_ms"] is None and control["exposure_source"] == "evblender_metadata"
        controls.append(control)
        config = yaml.safe_load((model / "config.yaml").read_text())
        config["Results"].pop("save_dir")
        assert not config["Mapper"]["CameraOptimizer"]["use_camera_opt"]
        configs.append(config)
        cameras = load(model / "tracked_info.json")["cameras"]
        assert len(cameras) == EXPECTED[scene]
        inputs = load(manifest)["frames"]
        for camera in cameras:
            np.testing.assert_array_equal(camera["raw_pose"], camera["pose"])
            np.testing.assert_allclose(np.linalg.inv(camera["pose"]), inputs[camera["uid"]]["c2w"], rtol=0, atol=2e-6)
        trace = load(model / "adam-budget-trace.json")
        calls = [row["gaussian_update_calls"] for row in trace["optimization_windows"]]
        assert calls.count(20)==1 and calls.count(args.steps)==EXPECTED[scene]-1
        motion = load(model/"camera_motion.json")
        original_motion = {row["dataset_index"]: row for row in inputs if row["split"] == "train"}
        moved = 0
        for row in motion:
            start = original_motion[row["dataset_index"]]
            frozen_velocity = np.asarray([start["velocity"], start["angular"]], dtype=np.float32)
            final_velocity = np.asarray([row["velocity"], row["angular"]], dtype=np.float32)
            assert np.isfinite(final_velocity).all()
            moved += int(not np.array_equal(frozen_velocity, final_velocity))
            np.testing.assert_allclose(row["exposure_seconds"], start["exposure"], rtol=0, atol=1e-12)
        assert len(motion) == EXPECTED[scene] and moved > 0
        from plyfile import PlyData

        vertices = PlyData.read(model/"point_cloud.ply")["vertex"].data
        assert all(np.isfinite(vertices[name]).all() for name in vertices.dtype.names)
        result = dict(ply=str(model/"point_cloud.ply"), ply_sha256=hash_file(model/"point_cloud.ply"),
                      frozen_poses_exact=True, updated_velocity_frame_count=moved,
                      mapping=load(model/"summary.json"), actual_optimizer_trace=trace)
        if args.stage == "score":
            result["score"] = score_arm(model, gauge, arm/"renders", args.metrics, args.device,
                                        scoring_manifest=original if manifest != original else None,
                                        allow_training_pose_override=manifest != original)
        results[label] = result
    assert controls[0] == controls[1] and configs[0] == configs[1]
    results["timing_context"] = ("100-step jobs shared the GPU with the regular 1000-step queue."
                                 if args.steps == 100 else "Scheduled after the regular 1000-step and birth-audit queues.")
    if args.stage == "score":
        left, right = (results[arm]["score"] for arm in ("orb-fixed", "oracle-fixed"))
        assert left["held_out_cameras_in_map_coordinates"] == right["held_out_cameras_in_map_coordinates"]
        delta, per_view = pair_views(left, right)
        results.update(delta=delta, per_view_delta=per_view)
        print(scene, args.steps, delta, flush=True)
    save(target / f"{args.stage}.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "map", "score"))
    parser.add_argument("--steps", type=int, choices=(100, 1000), required=True)
    parser.add_argument("--scene", choices=EXPECTED, required=True)
    for field in ("baseline", "gauges", "modp", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        args.device = torch.device("cuda")
        args.metrics = Metrics(True, args.device)
        torch.set_grad_enabled(False)
    run(args, args.scene, args.output / args.scene / f"{args.steps}-steps")


if __name__ == "__main__":
    main()
