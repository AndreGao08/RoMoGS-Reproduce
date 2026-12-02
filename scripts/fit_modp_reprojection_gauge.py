"""Fit a training-only ORB reprojection gauge for frozen MODP PLY scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from romo_gs.deblurnerf import estimate_similarity, read_orb
from scripts.modp.reference_cameras import read_reference_cameras, verify_held_out_cameras


HUBER_PX = 2.0
SAMPLE_PER_FRAME = 256
FOLDS = 3
RNG_SEED = 1729


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def reconstruct(track, manifest_path, intrinsics, official=None, *, expected_training_ids=None,
                sample_cap=SAMPLE_PER_FRAME, image_size=None, verify_prepared_depth=False):
    manifest = load(manifest_path)
    train = {r["dataset_index"]: r for r in manifest["frames"] if r["split"] == "train"}
    held_out = {r["dataset_index"] for r in manifest["frames"] if r["split"] == "test"}
    if expected_training_ids is None:
        if official is None:
            raise ValueError("Provide nominal cameras or an explicit ORB training-frame schedule")
        expected = set(range(len(official))) - held_out
    else:
        expected = set(expected_training_ids)
        if expected.intersection(held_out) or not set(train).issubset(expected):
            raise ValueError("ORB schedule contains held-out frames or misses manifest training frames")
    poses, tracks, _, _, selection = read_orb(track, expected, return_selection=True)
    subset = manifest.get("training_frame_subset")
    if subset is not None:
        ids = set(subset["frame_ids"])
        if ids != set(train) or not ids.issubset(poses):
            raise ValueError("Explicit training-frame subset disagrees with valid ORB capture membership")
        poses = {i: pose for i, pose in poses.items() if i in ids}
        tracks = tracks[np.isin(tracks[:, 0], list(ids))]
    if set(poses) != set(train):
        raise ValueError("Tracking members disagree with the manifest; rebuild data from the same ORB capture")
    if (selection["method"] != "largest_initial_numeric_map"
            and manifest.get("orb_map_selection", selection) != selection):
        raise ValueError("The surviving ORB map provenance differs from this manifest; use its original capture")
    first = min(poses)
    pivot = poses[first][:3, 3].copy()
    seed = tracks[tracks[:, 0] == first, 2:5]
    seed_z = ((seed - pivot) @ poses[first][:3, :3])[:, 2]
    units = np.median(seed_z[seed_z > 0]) / 2
    tracks[:, 2:5] = (tracks[:, 2:5] - pivot) / units
    width, height = (2 * intrinsics[2:] + 1).astype(int) if image_size is None else image_size
    rng = np.random.default_rng(RNG_SEED)
    observations = {}
    checks = []
    for idx, pose in sorted(poses.items()):
        pose[:3, 3] = (pose[:3, 3] - pivot) / units
        np.testing.assert_allclose(pose, train[idx]["c2w"], rtol=0, atol=1e-11)
        rows = tracks[tracks[:, 0] == idx, 2:]
        xyz, xy = rows[:, :3], rows[:, 3:]
        z = ((xyz - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        valid = ((z > .03) & (z < 60) & np.isfinite(xy).all(1)
                 & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                 & (xy[:, 1] >= 0) & (xy[:, 1] < height))
        xyz, xy = xyz[valid], xy[valid]
        prepared = np.load(manifest_path.parent / train[idx]["landmarks"])
        stored = prepared[:, :3]
        np.testing.assert_array_equal(xyz.astype(np.float32), stored)
        if verify_prepared_depth:
            np.testing.assert_array_equal((2.5 * z[valid] / intrinsics[0]).astype(np.float32), prepared[:, 6])
        observations[idx] = (xyz, xy)
        checks.append(dict(dataset_index=idx, eligible=len(xyz),
                           maximum_manifest_xyz_error=float(np.max(np.abs(xyz - stored), initial=0.))))
    for check in checks:
        idx = check["dataset_index"]
        xyz, xy = observations[idx]
        if sample_cap is None:
            check["sampled"] = len(xyz)
            continue
        count = min(sample_cap, len(xyz))
        check["sampled"] = count
        if count == 0:
            del observations[idx]
            check["excluded_reason"] = "no observations after manifest filters"
            continue
        sampled = rng.choice(len(xyz), count, replace=False)
        observations[idx] = (xyz[sampled], xy[sampled])
    provenance = dict(tracks=str(track), tracks_sha256={
        name: hash_file(track / name) for name in ("orb_poses.tsv", "orb_landmarks.tsv")
    }, manifest=str(manifest_path), manifest_sha256=hash_file(manifest_path), pivot=pivot.tolist(),
        units=float(units), held_out_ids=sorted(held_out), observation_map_selection=selection, checks=checks)
    return observations, provenance


def sim_values(document):
    return document["scale"], np.asarray(document["rotation"]), np.asarray(document["translation"])


def sim_dict(values):
    scale, rotation, translation = values
    return dict(scale=float(scale), rotation=rotation.tolist(), translation=translation.tolist())


def gather(ids, observations, official):
    xyz, uv = zip(*(observations[i] for i in ids), strict=True)
    counts = np.array([len(batch) for batch in xyz])
    return np.concatenate(xyz), np.concatenate(uv), np.repeat(official[list(ids)], counts, axis=0), counts


def reprojection(values, data, intrinsics):
    s, R, t = values
    xyz, uv, camera, _ = data
    reference = s * xyz @ R.T + t
    local = np.einsum("ni,nij->nj", reference - camera[:, :3, 3], camera[:, :3, :3])
    depth = local[..., 2]
    predicted = local[..., :2] / np.maximum(depth[..., None], .03) * intrinsics[:2] + intrinsics[2:]
    return predicted - uv, depth


def fit(training, initial, intrinsics):
    s0, R0, t0 = initial
    counts = training[3]
    centers = training[2][np.cumsum(counts) - 1, :3, 3]
    if len(counts) < 3 or counts.sum() < 4 or np.linalg.matrix_rank(centers - centers[0]) < 1:
        raise ValueError("Sim(3) fitting requires three training frames and distinct camera centers")
    equal_frame_weight = np.repeat(1. / np.sqrt(counts), counts)

    def transform(delta):
        return s0 * np.exp(delta[0]), Rotation.from_rotvec(delta[1:4]).as_matrix() @ R0, t0 + delta[4:7]

    def residual(delta):
        xy, _ = reprojection(transform(delta), training, intrinsics)
        length = np.linalg.norm(xy, axis=-1)
        # A radial Huber loss applies one fixed 2 px transition per correspondence.
        divisor = np.maximum(length, HUBER_PX)
        weight = np.sqrt(2 * HUBER_PX / divisor - (HUBER_PX / divisor)**2)
        return (xy * (weight * equal_frame_weight)[:, None]).ravel()

    result = least_squares(residual, np.zeros(7), x_scale="jac", max_nfev=100)
    if not result.success:
        raise RuntimeError(result.message)
    singular_values = np.linalg.svd(result.jac, compute_uv=False)
    rank = int((singular_values > singular_values[0] * 1e-8).sum())
    if rank < 7:
        raise ValueError(f"Unidentifiable reprojection Sim(3), Jacobian rank {rank}/7")
    return transform(result.x), dict(cost=float(result.cost), evaluations=int(result.nfev),
                                     optimality=float(result.optimality), status=int(result.status),
                                     jacobian_rank=rank, jacobian_singular_values=singular_values.tolist())


def errors(values, ids, data, intrinsics):
    residual, depth = reprojection(values, data, intrinsics)
    r = np.linalg.norm(residual, axis=-1)
    groups = np.split(r, np.cumsum(data[3])[:-1])
    frame_rows = [dict(dataset_index=i, count=len(row), median_px=float(np.median(row)),
                       p90_px=float(np.percentile(row, 90)))
                  for i, row in zip(ids, groups, strict=True)]
    return dict(count=int(r.size), positive_depth=int((depth > .03).sum()),
                point_median_px=float(np.median(r)), point_p90_px=float(np.percentile(r, 90)),
                mean_frame_median_px=float(np.mean([row["median_px"] for row in frame_rows])),
                mean_frame_p90_px=float(np.mean([row["p90_px"] for row in frame_rows])),
                per_frame=frame_rows)


def fit_scene(scene, track, baseline_root, dataset_root, *, manifest_path=None):
    if manifest_path is None:
        manifest_path = Path(load(baseline_root / scene / "control.json")["manifest"])
    manifest = load(manifest_path)
    intrinsics = np.asarray(manifest["intrinsics"])
    scene_root = dataset_root / scene
    poses_path = scene_root / "poses_bounds.npy"
    official, provenance_reference = read_reference_cameras(scene_root, manifest)
    initial = sim_values(manifest["held_out_pose_alignment"])
    held_out_check = verify_held_out_cameras(official, initial, manifest)
    obs, provenance = reconstruct(track, manifest_path, intrinsics, official)
    ids = sorted(obs)
    if len(ids) < FOLDS + 2:
        raise ValueError(f"{scene} has too few nonempty frames for {FOLDS}-fold validation: {len(ids)}")
    data = gather(ids, obs, official)
    fitted, optimization = fit(data, initial, intrinsics)
    folds = []
    source_cameras = {r["dataset_index"]: r["c2w"] for r in manifest["frames"] if r["split"] == "train"}
    method = manifest["held_out_pose_alignment"]["method"]
    for fold in range(FOLDS):
        validation_ids = ids[fold::FOLDS]
        training_ids = sorted(set(ids) - set(validation_ids))
        training = gather(training_ids, obs, official)
        validation = gather(validation_ids, obs, official)
        # Refit the trajectory-based initializer on the training fold so even
        # its starting point uses no nominal poses from the validation fold.
        fold_initial = estimate_similarity(
            np.asarray([source_cameras[i] for i in training_ids]), official[training_ids], method)[:3]
        adjusted, diagnostics = fit(training, fold_initial, intrinsics)
        folds.append(dict(training_ids=training_ids, validation_ids=validation_ids,
                          initializer=sim_dict(fold_initial), fitted=sim_dict(adjusted),
                          optimization=diagnostics,
                          train_initial=errors(fold_initial, training_ids, training, intrinsics),
                          train_fitted=errors(adjusted, training_ids, training, intrinsics),
                          validation_initial=errors(fold_initial, validation_ids, validation, intrinsics),
                          validation_fitted=errors(adjusted, validation_ids, validation, intrinsics)))
    start_error = errors(initial, ids, data, intrinsics)
    final_error = errors(fitted, ids, data, intrinsics)
    print(scene, "all training pixel median", start_error["point_median_px"], final_error["point_median_px"],
          "validation mean-frame medians", [(f["validation_initial"]["mean_frame_median_px"],
                                               f["validation_fitted"]["mean_frame_median_px"]) for f in folds],
          flush=True)
    return dict(official_pose_file=str(poses_path), official_pose_file_sha256=hash_file(poses_path),
                reference_cameras=provenance_reference, initial_held_out_camera_check=held_out_check,
                intrinsics=intrinsics.tolist(), recovery=provenance, initial=sim_dict(initial),
                fitted=sim_dict(fitted), optimization=optimization, starts_at_training_pose_alignment=True,
                all_initial=start_error, all_fitted=final_error, folds=folds)


def sanity_check():
    rng = np.random.default_rng(788)
    intrinsics = np.array([540., 540., 299.5, 199.5])
    cameras = np.repeat(np.eye(4)[None], 5, axis=0)
    cameras[:, :3, :3] = Rotation.from_rotvec(rng.normal(0., .06, size=(5, 3))).as_matrix()
    cameras[:, :3, 3] = rng.normal(0., .3, size=(5, 3))
    points = rng.normal(0., .5, size=(5, 48, 3))
    points[..., 2] += 4.0
    known = (1.83, Rotation.from_rotvec([.17, -.09, .08]).as_matrix(), np.array([.4, -.2, .7]))
    initial = (1.6, Rotation.from_rotvec([.1, -.07, .1]).as_matrix(), np.array([.25, -.1, .5]))
    scale, rotation, translation = known
    observations = {}
    for i, (camera, frame_xyz) in enumerate(zip(cameras, points, strict=True)):
        world = (scale * (rotation @ frame_xyz.T)).T + translation
        local = np.linalg.solve(camera[:3, :3], (world - camera[:3, 3]).T)
        assert (local[2] > 0).all()
        pixels = (local[:2] / local[2]).T * intrinsics[:2] + intrinsics[2:]
        observations[i] = frame_xyz, pixels
    fitted, _ = fit(gather(range(len(cameras)), observations, cameras), initial, intrinsics)
    scale, rotation, translation = fitted
    assert scale > 0
    result = dict(scale_absolute_error=float(abs(scale - known[0])),
                  rotation_error_deg=float(np.degrees(Rotation.from_matrix(rotation @ known[1].T).magnitude())),
                  translation_l2_error=float(np.linalg.norm(translation - known[2])))
    assert max(result.values()) < 1e-6, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True, help="Directory containing each scene's MODP run")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory containing each scene's poses_bounds.npy")
    parser.add_argument("--scene", action="append", nargs=2, required=True, metavar=("NAME", "TRACKS"),
                        help="Scene name and its directory containing orb_poses.tsv and orb_landmarks.tsv")
    parser.add_argument("--output", type=Path, required=True, help="Path for the frozen gauge JSON")
    args = parser.parse_args()
    save(args.output, dict(huber_pixels=HUBER_PX, train_sample_cap_per_frame=SAMPLE_PER_FRAME,
                           sample_seed=RNG_SEED, cross_validation_folds=FOLDS, equal_frame_weight=True,
                           synthetic_sanity_check=sanity_check(),
                           scenes={name: fit_scene(name, Path(tracks), args.baseline_root, args.dataset_root)
                                   for name, tracks in args.scene}))


if __name__ == "__main__":
    main()
