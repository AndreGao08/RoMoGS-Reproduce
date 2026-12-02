"""Replay frozen GT maps with learned, recorded-endpoint, or zero shutter motion."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from audit_synthetic_public_backend import load_model, render_model
from romo_gs.evblender import ev_capture, ev_trajectory
from romo_gs.sequence import Sequence
from verify_ev_dataset_gt import GAUGES, ROOT, SCENES, read, save, sha

ARMS = ("learned", "recorded_endpoints", "zero")


def physical_motion(rotation, center, opened, closed, trajectory):
    dt = closed - opened
    middle = (opened + closed) / 2
    # Dense interpolants provide endpoints; interior samples measure the rate approximation.
    phases = np.linspace(-.5, .5, 33)
    rotations, centers = trajectory(middle + phases * dt)
    np.testing.assert_allclose(rotations[16], rotation, atol=2e-6, rtol=0)
    np.testing.assert_allclose(centers[16], center, atol=2e-6, rtol=0)
    travel = rotation.T @ (centers[-1] - centers[0])
    sweep = rotation.T @ Rotation.from_matrix(rotations[-1] @ rotations[0].T).as_rotvec()
    direct = Rotation.from_matrix(rotation.T @ rotations[-1] @ rotations[0].T @ rotation).as_rotvec()
    np.testing.assert_allclose(sweep, direct, atol=1e-7, rtol=0)
    return travel / dt, sweep / dt, phases, rotations, centers


def path_errors(v, w, R, C, dt, phases, measured_rot, measured_cen):
    offset = (dt * phases)[:, None]
    result = {}
    for sign in (1, -1):
        modeled_rot = R @ Rotation.from_rotvec(sign * offset * w).as_matrix()
        modeled_cen = C + sign * offset * (R @ v)
        angles = np.rad2deg(Rotation.from_matrix(modeled_rot.transpose(0, 2, 1) @ measured_rot).magnitude())
        displacements = np.linalg.norm(modeled_cen - measured_cen, axis=1)
        result["as_recorded" if sign == 1 else "reversed"] = dict(
            orientation_rms_deg=float(np.sqrt(np.mean(angles ** 2))),
            center_rms_map_units=float(np.sqrt(np.mean(displacements ** 2))),
        )
    return result


@torch.inference_mode()
def audit(scene, steps):
    run_dir = ROOT.parent / "evblender-fixed-oracle-poses" / scene / f"{steps}-steps"
    run = run_dir / "oracle-fixed/map"
    validated = ROOT / scene / f"{steps}-gt/verified.json"
    expected = read(validated)
    ply_sha = sha(run / "point_cloud.ply")
    assert expected["ply_sha256"] == ply_sha
    baseline = {row["id"]: row["psnr"] for row in expected["blurred_training"]["views"]}
    audit_path = run_dir / "input-audit.json"
    source = read(audit_path)
    cfg = read(run / "control.json")
    params = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["analytic"] and not params["Mapper"]["CameraOptimizer"]["use_camera_opt"]
    manifest = Path(cfg["manifest"])
    assert sha(manifest) == source["oracle_manifest_sha256"]
    sequence = Sequence.manifest(manifest)
    trained = {row["uid"]: row for row in read(run / "tracked_info.json")["cameras"]}
    motion = {row["dataset_index"]: row for row in read(run / "camera_motion.json")}
    assert set(motion) == set(baseline)
    model = load_model(run, "cuda")
    reference = source["reference"]
    scene_dir = Path(reference["scene"])
    for filename, filehash in reference["metadata_sha256"].items():
        assert sha(scene_dir / filename) == filehash
    images, opens, closes, _ = ev_capture(scene_dir)
    stamps, nominal_trajectory = ev_trajectory(scene_dir, reference["reference_origin"],
                                               reference["world_units_per_reference_unit"])
    gauge_path = GAUGES[scene]
    assert sha(gauge_path) == source["gauge_sha256"]
    gauge = read(gauge_path)["fitted"]
    Rg, Cg, s = np.asarray(gauge["rotation"]), gauge["translation"], gauge["scale"]
    assert s > 0
    np.testing.assert_allclose(Rg @ Rg.T, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(Rg), 1., atol=1e-10)

    def trajectory(t):
        rotations, positions = nominal_trajectory(t)
        mapped_rotations, mapped_centers = Rg.T @ rotations, (positions - Cg) @ Rg / s
        np.testing.assert_allclose(Rg @ mapped_rotations, rotations, atol=1e-11, rtol=0)
        np.testing.assert_allclose(s * mapped_centers @ Rg.T + Cg, positions, atol=1e-11, rtol=0)
        return mapped_rotations, mapped_centers

    all_frames = []
    for uid, frame in enumerate(sequence.records):
        if frame["split"] != "train":
            continue
        j = frame["dataset_index"]
        assert (manifest.parent / frame["rgb"]).resolve() == images[j].resolve()
        dt = float(closes[j] - opens[j])
        assert 0 < dt and stamps[0] <= opens[j] < closes[j] <= stamps[-1]
        assert abs(dt - motion[j]["exposure_seconds"]) < 1e-12
        pose = np.linalg.inv(trained[uid]["pose"])
        np.testing.assert_array_equal(trained[uid]["pose"], trained[uid]["raw_pose"])
        np.testing.assert_allclose(pose, frame["c2w"], atol=2e-6, rtol=0)
        R, C = pose[:3, :3], pose[:3, 3]
        # Derive rates in the exact mid-camera coordinates from the archived data.
        ideal = np.asarray(frame["c2w"])
        v, w, phases, rotations, centers = physical_motion(ideal[:3, :3], ideal[:3, 3],
                                                           opens[j], closes[j], trajectory)
        # Express physical rates in the exported camera axes used by the renderer.
        v, w = R.T @ ideal[:3, :3] @ v, R.T @ ideal[:3, :3] @ w
        raw_pose, raw_center = nominal_trajectory(np.array([opens[j], closes[j]]))
        np.testing.assert_allclose(s * Rg @ R @ v * dt, raw_center[1] - raw_center[0], atol=2e-7, rtol=0)
        np.testing.assert_allclose(Rg @ R @ w * dt,
                                   Rotation.from_matrix(raw_pose[1] @ raw_pose[0].T).as_rotvec(),
                                   atol=2e-7, rtol=0)
        learned = np.asarray(motion[j]["velocity"]), np.asarray(motion[j]["angular"])
        obs = sequence.load(uid, 0, "cuda")
        assert obs.rgb.shape == (400, 600, 3) and obs.reference is None
        cam = replace(obs.camera, rotation=obs.rgb.new_tensor(R), center=obs.rgb.new_tensor(C),
                      exposure=dt, antialias=params["Model"]["use_anti_aliasing"])
        values = {}
        for key, (velocity, angular) in zip(ARMS, (learned, (v, w), (np.zeros(3), np.zeros(3))), strict=True):
            candidate = replace(cam, velocity=obs.rgb.new_tensor(velocity), angular=obs.rgb.new_tensor(angular))
            image = render_model(model, candidate, cfg["color_transfer"])
            diff = image - obs.rgb
            values[key] = dict(psnr=float(-10 * torch.log10(diff.square().mean().clamp_min(1e-12))),
                               l1=float(diff.abs().mean()), velocity_map_per_second=velocity.tolist(),
                               angular_rad_per_second=angular.tolist(),
                               angular_travel_deg=float(np.rad2deg(np.linalg.norm(angular) * dt)),
                               center_travel_map_units=float(np.linalg.norm(velocity) * dt),
                               trajectory_errors=path_errors(velocity, angular, R, C, dt, phases, rotations, centers))
        reproduction_error = abs(values["learned"]["psnr"] - baseline[j])
        assert reproduction_error < .002, (scene, j, reproduction_error)
        all_frames.append(dict(id=j, exposure_ms=1000 * dt, open_seconds=float(opens[j]),
                               close_seconds=float(closes[j]), dense_knots_inside_exposure=int(
                                   ((stamps >= opens[j]) & (stamps <= closes[j])).sum()),
                               archived_psnr=baseline[j], reproduction_error_db=reproduction_error, arms=values))

    assert {row["id"] for row in all_frames} == set(baseline) and len(all_frames) == len(trained)
    scores = {}
    for arm in ARMS:
        rows = [row["arms"][arm] for row in all_frames]
        scores[arm] = dict(
            mean_psnr=mean(row["psnr"] for row in rows), mean_l1=mean(row["l1"] for row in rows),
            median_angular_travel_deg=median(row["angular_travel_deg"] for row in rows),
            median_center_travel_map_units=median(row["center_travel_map_units"] for row in rows),
            median_best_direction_rotation_rms_deg=median(min(
                v["orientation_rms_deg"] for v in row["trajectory_errors"].values()) for row in rows),
            count_psnr_above_learned=int(sum(row["psnr"] > frame["arms"]["learned"]["psnr"]
                                            for row, frame in zip(rows, all_frames, strict=True))),
        )
    result = dict(scene=scene, steps=steps, map=str(run), ply_sha256=ply_sha,
                  inputs={str(p): sha(p) for p in (manifest, gauge_path, audit_path, validated,
                                                  run / "tracked_info.json", run / "camera_motion.json",
                                                  run / "config.yaml", run / "control.json")},
                  reference=reference, scores=scores, frames=all_frames,
                  max_reproduction_error_db=max(row["reproduction_error_db"] for row in all_frames),
                  note="Training views only, same analytic kernel and recorded exposure in all arms. "
                       "Physical rates approximate the recorded dense trajectory by endpoint displacement "
                       "and rotation in the midpoint camera frame. Positive and reversed path errors are "
                       "reported because a time reversal is indistinguishable under symmetric integration.")
    save(ROOT / scene / f"fixed-gt-shutter-{steps}.json", result)
    print(scene, steps, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, action="append")
    parser.add_argument("--steps", type=int, choices=(100, 1000), default=100)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for scene in args.scene or SCENES:
        audit(scene, args.steps)
