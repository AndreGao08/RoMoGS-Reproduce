"""Diagnose shared ORB exposure phase using only training observations and sensor metadata."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from romo_gs.deblurnerf import estimate_similarity
from romo_gs.evblender import ev_capture, ev_trajectory
from scripts.fit_modp_reprojection_gauge import (
    FOLDS, HUBER_PX, RNG_SEED, SAMPLE_PER_FRAME, errors, fit, gather, load, reconstruct,
    reprojection, save, sim_dict, sim_values,
)
from scripts.modp.reference_cameras import read_reference_cameras, uses_recorded_evblender_exposure


PHASES = np.linspace(0., 1., 21)
MIDPOINT = len(PHASES) // 2
TANGENT_STEP = .0005
IDENTIFIABILITY_FLOOR = .001  # px per full phase; numerical degeneracy only
COST_FLOOR = 1e-9


def equal_frame_huber(gauge, data, K):
    xy, _ = reprojection(gauge, data, K)
    distance = np.linalg.norm(xy, axis=1)
    clipped = np.minimum(distance, HUBER_PX)
    robust = .5 * clipped**2 + HUBER_PX * (distance - clipped)
    counts = data[3]
    return float(np.mean([piece.mean() for piece in np.split(robust, np.cumsum(counts)[:-1])]))


def phase_tangent(phase, gauge, phase_cameras, frames, obs, K):
    lo, hi = max(0., phase - TANGENT_STEP), min(1., phase + TANGENT_STEP)
    base = gather(frames, obs, phase_cameras(phase))
    def pixels(transform, data):
        return reprojection(transform, data, K)[0]

    # Both tangents use the same point order and frame normalization.
    counts = base[3]
    weights = np.repeat(1 / np.sqrt(counts * len(counts)), counts)[:, None]
    gradient = (pixels(gauge, gather(frames, obs, phase_cameras(hi)))
                - pixels(gauge, gather(frames, obs, phase_cameras(lo)))) / (hi - lo)
    phase_column = (gradient * weights).ravel()
    scale, rotation, translation = gauge

    def perturb(delta):
        return scale * np.exp(delta[0]), Rotation.from_rotvec(delta[1:4]).as_matrix() @ rotation, translation + delta[4:]

    vectors = []
    for delta in np.eye(7) * 1e-5:
        difference = (pixels(perturb(delta), base) - pixels(perturb(-delta), base)) / 2e-5
        vectors.append((difference * weights).ravel())
    gauge_columns = np.stack(vectors, axis=1)
    weights_in_gauge = np.linalg.lstsq(gauge_columns, phase_column, rcond=1e-10)[0]
    raw = np.linalg.norm(phase_column)
    independent = np.linalg.norm(phase_column - gauge_columns @ weights_in_gauge)
    return dict(raw_px_per_phase=float(raw), after_projecting_out_gauge_px_per_phase=float(independent),
                independent_fraction=float(independent / raw) if raw else 0.)


def profile(training, validation, observations, phase_cameras, intrinsics, initial):
    curves = []
    center_data = gather(training, observations, phase_cameras(.5))
    midpoint, midpoint_diagnostics = fit(center_data, initial, intrinsics)
    fitted_gauges = []
    for j, phase in enumerate(PHASES):
        data = gather(training, observations, phase_cameras(float(phase)))
        if j == MIDPOINT:
            gauge, diagnostics = midpoint, midpoint_diagnostics
        else:
            gauge, diagnostics = fit(data, initial, intrinsics)
        fitted_gauges.append(gauge)
        curves.append(dict(
            phase=float(phase), gauge=sim_dict(gauge), optimization=diagnostics,
            training_refitted_huber_px2=equal_frame_huber(gauge, data, intrinsics),
            training_fixed_midpoint_gauge_huber_px2=equal_frame_huber(midpoint, data, intrinsics),
            training_fixed_trajectory_initializer_huber_px2=equal_frame_huber(initial, data, intrinsics),
        ))
    costs = np.asarray([row["training_refitted_huber_px2"] for row in curves])
    best = int(np.argmin(costs))
    magnitude = phase_tangent(float(PHASES[best]), fitted_gauges[best], phase_cameras,
                             training, observations, intrinsics)
    identifiable = (np.ptp(costs) > COST_FLOOR
                    and magnitude["after_projecting_out_gauge_px_per_phase"] > IDENTIFIABILITY_FLOOR)
    choice = best if identifiable else MIDPOINT
    result = dict(initializer=sim_dict(initial), train_frame_ids=training, validation_frame_ids=validation,
                  selected_phase=float(PHASES[choice]), minimum_training_grid_phase=float(PHASES[best]),
                  identifiable=bool(identifiable), selected_at_grid_boundary=choice in (0, len(PHASES) - 1),
                  refitted_profile_huber_span=float(np.ptp(costs)), phase_tangent=magnitude, curves=curves)
    if validation:
        rows = {}
        for label, idx in (("selected", choice), ("midpoint", MIDPOINT)):
            camera = phase_cameras(float(PHASES[idx]))
            data = gather(validation, observations, camera)
            measured = errors(fitted_gauges[idx], validation, data, intrinsics)
            rows[label] = dict(huber_px2=equal_frame_huber(fitted_gauges[idx], data, intrinsics), **measured)
        result.update(validation=rows, validation_selected_minus_midpoint={
            key: rows["selected"][key] - rows["midpoint"][key]
            for key in ("huber_px2", "mean_frame_median_px", "mean_frame_p90_px")
        })
    return result


def load_phase_cameras(scene_path, manifest, reference, origin, units):
    _, start, stop, midpoint = ev_capture(scene_path)
    times, sample_at = ev_trajectory(scene_path, origin, units)
    train = np.array([r["dataset_index"] for r in manifest["frames"] if r["split"] == "train"])
    assert len(train) and np.all(stop[train] > start[train])
    assert np.all(start[train] >= times[0] - 1e-8) and np.all(stop[train] <= times[-1] + 1e-8)
    rows = [r for r in manifest["frames"] if r["split"] == "train"]
    np.testing.assert_allclose([r["exposure"] for r in rows], (stop-start)[train], rtol=0, atol=1e-12)
    np.testing.assert_allclose([r["timestamp"] for r in rows], (midpoint-midpoint[0])[train], rtol=0, atol=1e-8)
    cache = {}

    def cameras(phase):
        if phase not in cache:
            poses = reference.copy()
            R, t = sample_at(start[train] + phase * (stop-start)[train])
            poses[train, :3, :3], poses[train, :3, 3] = R, t
            cache[phase] = poses
        return cache[phase]

    np.testing.assert_allclose(cameras(.5)[train], reference[train], rtol=0, atol=1e-10)
    return cameras, dict(native_pose_samples=len(times), source_start_seconds=float(times[0]),
                         source_end_seconds=float(times[-1]),
                         training_windows=[dict(dataset_index=int(i), start=float(start[i]), end=float(stop[i]))
                                           for i in train])


def scene_audit(scene, track, manifest_path, dataset_root):
    manifest = load(manifest_path)
    assert uses_recorded_evblender_exposure(manifest), "Expected recorded EvBlender shutter metadata"
    K = np.asarray(manifest["intrinsics"])
    reference, reference_meta = read_reference_cameras(dataset_root / scene, manifest)
    cameras, timing = load_phase_cameras(dataset_root / scene, manifest, reference,
                                        reference_meta["reference_origin"], reference_meta["world_units_per_reference_unit"])
    observation, provenance = reconstruct(track, manifest_path, K, reference)
    ids = sorted(observation)
    assert len(ids) >= 6
    raw = {r["dataset_index"]: r["c2w"] for r in manifest["frames"] if r["split"] == "train"}
    init = manifest["held_out_pose_alignment"]
    folds = []
    for i in range(FOLDS):
        valid = ids[i::FOLDS]
        train = sorted(set(ids) - set(valid))
        fold_initializer = estimate_similarity(np.asarray([raw[j] for j in train]), reference[train], init["method"])[:3]
        folds.append(profile(train, valid, observation, cameras, K, fold_initializer))
    full = profile(ids, [], observation, cameras, K, sim_values(init))
    print(scene, "joint all-training phase", full["selected_phase"], "fold pairs",
          [(r["selected_phase"], r["validation_selected_minus_midpoint"]["mean_frame_median_px"]) for r in folds],
          flush=True)
    return dict(membership=provenance, reference_cameras=reference_meta, capture_timing=timing,
                manifest_midpoint_initializer=sim_dict(sim_values(init)), folds=folds, all_training_diagnostic=full)


def synthetic_case(mode):
    rng = np.random.default_rng(47)
    n = 9
    x = np.linspace(-.7, .7, n)
    base = np.repeat(np.eye(4)[None], n, axis=0)
    base[:, :3, 3] = np.c_[x, .65 * x**2 - .2, .14 * np.sin(5 * x)]
    assert np.linalg.matrix_rank(base[:, :3, 3] - base[0, :3, 3]) == 3
    base[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .06, (n, 3))).as_matrix()
    velocities = rng.normal(0, .26, (n, 3))
    angular = rng.normal(0, .05, (n, 3))

    def trajectory(phase):
        P = base.copy()
        dt = phase - .5
        if mode == "varying":
            P[:, :3, 3] += dt * velocities
            P[:, :3, :3] = Rotation.from_rotvec(dt * angular).as_matrix() @ P[:, :3, :3]
        elif mode == "common_rigid":
            axis = np.array([.12, .08, -.14])
            Q = Rotation.from_rotvec(dt * axis).as_matrix()
            # Linear translation along the rotation axis is a constant screw motion.
            P[:, :3, 3] = P[:, :3, 3] @ Q.T + dt * 1.6 * axis
            P[:, :3, :3] = Q @ P[:, :3, :3]
        return P

    known_phase = .7
    known = (1.55, Rotation.from_rotvec([.09, -.07, .12]).as_matrix(), np.array([.34, .15, .27]))
    K = np.array([540., 535., 299.5, 199.5])
    points = rng.normal(0, .4, (n, 32, 3))
    points[..., 2] = 3.4 + .24 * np.arange(n)[:, None] + .08 * np.tanh(points[..., 2] / .4)
    assert np.all(points[:-1, :, 2].max(axis=1) < points[1:, :, 2].min(axis=1))
    target = {}
    for i, pose in enumerate(trajectory(known_phase)):
        transformed = (known[0] * (known[1] @ points[i].T)).T + known[2]
        view = np.linalg.solve(pose[:3, :3], (transformed - pose[:3, 3]).T).T
        target[i] = points[i], view[:, :2] / view[:, 2:] * K[:2] + K[2:]
    init = (1.5, Rotation.from_rotvec([.05, -.05, .09]).as_matrix(), np.array([.22, .18, .36]))
    folds = []
    for i in range(FOLDS):
        valid = list(range(i, n, FOLDS))
        train = sorted(set(range(n)) - set(valid))
        row = profile(train, valid, target, trajectory, K, init)
        if mode == "varying":
            assert row["identifiable"] and abs(row["selected_phase"] - known_phase) < 1e-12
            assert row["validation"]["selected"]["mean_frame_median_px"] < 1e-6
            assert row["validation"]["midpoint"]["mean_frame_median_px"] > 1
        else:
            assert not row["identifiable"] and row["selected_phase"] == .5
            assert row["validation"]["midpoint"]["mean_frame_median_px"] < 1e-6
        folds.append({key: row[key] for key in ("selected_phase", "identifiable", "phase_tangent",
                                                "refitted_profile_huber_span", "validation_selected_minus_midpoint")})
    return dict(phase_used_to_generate_observations=known_phase, folds=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--scene", nargs=3, metavar=("NAME", "TRACKS", "MANIFEST"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tests = {mode: synthetic_case(mode) for mode in ("varying", "stationary", "common_rigid")}
    results = dict(phase_grid=PHASES.tolist(), huber_px=HUBER_PX, train_sample_cap_per_frame=SAMPLE_PER_FRAME,
                   sample_seed=RNG_SEED, whole_frame_folds=FOLDS, phase_tangent_floor_px_per_phase=IDENTIFIABILITY_FLOOR,
                   training_profile_cost_floor_px2=COST_FLOOR, synthetic=tests,
                   scenes={name: scene_audit(name, Path(track), Path(manifest), args.dataset_root)
                           for name, track, manifest in args.scene})
    save(args.output, results)


if __name__ == "__main__":
    main()
