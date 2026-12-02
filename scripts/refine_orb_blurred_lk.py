"""Refine first-seen ORB relative poses with adjacent blurred RGB and native axial depth."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.fit_modp_reprojection_gauge import hash_file, save

SOURCE_FILES = ("frames.tsv", "camera.yaml", "tracker_config.json", "orb_poses.tsv",
                "orb_landmarks.tsv", "orb_final.tracks.tsv")


def flow(before, after, old, initial):
    return cv2.calcOpticalFlowPyrLK(
        before, after, old.copy(), initial.copy(), winSize=(21, 21), maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, .01),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-4)[:2]


def refine_pixels(before, after, x, y):
    refined, f = flow(before, after, x, y)
    if refined is None or f is None:
        return y, np.zeros(len(x), dtype=bool)
    backwards, b = flow(after, before, refined, x)
    if backwards is None or b is None:
        return y, np.zeros(len(x), dtype=bool)
    good = ((f.ravel() > 0) & (b.ravel() > 0) & (np.linalg.norm(backwards - x, axis=1) <= 1)
            & (np.linalg.norm(refined - y, axis=1) <= 4))
    return refined, good


def fit_depth_pose(x, y, depth, good, intrinsics, prior):
    fx, fy, cx, cy = intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    xyz = np.c_[(x - intrinsics[2:]) / intrinsics[:2], np.ones(len(x))] * depth[:, None]
    tile = (y // 48).astype(int)
    hold = (tile[:, 0] + 2 * tile[:, 1]) % 3 == 0
    good &= (depth > .001) & np.isfinite(depth)
    fit, check = good & ~hold, good & hold
    train_tiles, check_tiles = [len(np.unique(tile[arm], axis=0)) for arm in (fit, check)]
    report = dict(fit_count=int(fit.sum()), validation_count=int(check.sum()),
                  fit_tiles=train_tiles, validation_tiles=check_tiles)
    if fit.sum() < 24 or check.sum() < 12 or train_tiles < 6 or check_tiles < 3:
        return None, report | dict(reason="insufficient spatial fit/validation coverage")
    cv2.setRNGSeed(172)
    ok, rvec, trans, mask = cv2.solvePnPRansac(
        xyz[fit], y[fit], K, None, iterationsCount=150, reprojectionError=2.5,
        confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    inliers = len(mask) if mask is not None else 0
    report["pnp_inliers"] = inliers
    if not ok or inliers < 18 or inliers < .5 * fit.sum():
        return None, report | dict(reason="insufficient PnP inliers")
    rvec, trans = cv2.solvePnPRefineLM(xyz[fit][mask[:, 0]], y[fit][mask[:, 0]], K, None, rvec, trans)
    rot = cv2.Rodrigues(rvec)[0].T
    relative = np.eye(4)
    relative[:3, :3], relative[:3, 3] = rot, (-rot @ trans).ravel()
    original_center, new_center = prior[:3, 3], relative[:3, 3]
    a, b = np.linalg.norm(original_center), np.linalg.norm(new_center)
    multiplier = b / max(a, 1e-12)
    rot_change = float(np.degrees(Rotation.from_matrix(rot.T @ prior[:3, :3]).magnitude()))
    direction = (float(np.degrees(np.arccos(np.clip(original_center @ new_center / (a * b), -1, 1))))
                 if min(a, b) >= 1e-10 else None)

    def validation_error(delta):
        points = (xyz[check] - delta[:3, 3]) @ delta[:3, :3]
        pixels = points[:, :2] / np.maximum(points[:, 2:], .001) * intrinsics[:2] + intrinsics[2:]
        return float(np.median(np.where(points[:, 2] > .001, np.linalg.norm(pixels - y[check], axis=1), np.inf)))

    before, after = [validation_error(delta) for delta in (prior, relative)]
    good = after < .9 * before and rot_change < 8 and (
        direction is not None and direction < 40 and .5 < multiplier < 2)
    return (relative if good else None), report | dict(
        reason="accepted" if good else "validation or change gate", candidate_relative_c2w=relative.tolist(),
        validation_original_px=before if np.isfinite(before) else None,
        validation_candidate_px=after if np.isfinite(after) else None, rotation_change_deg=rot_change,
        direction_change_deg=direction, baseline_ratio=float(multiplier))


def read_inputs(source, ids, holdout):
    schedule = {}
    for line in (source / "frames.tsv").read_text().splitlines():
        frame, stamp, image = line.split("\t", 2)
        idx = int(frame)
        if idx in schedule or idx in holdout:
            raise ValueError(f"Unexpected duplicate or held-out frame {idx} in ORB schedule")
        schedule[idx] = (stamp, Path(image).resolve())
    assert ids == sorted(set(ids)) and set(ids) <= schedule.keys()
    poses = {}
    native_lines = {}
    maps = {}
    for line in (source / "orb_poses.tsv").read_text().splitlines():
        fields = line.split("\t")
        idx = int(fields[0])
        if idx not in ids:
            continue
        assert idx not in poses and abs(float(fields[1]) - float(schedule[idx][0])) <= 1e-9
        assert int(fields[2]) == 2 and int(fields[3]) >= 0
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(np.asarray(fields[7:11], dtype=float)).as_matrix()
        pose[:3, 3] = np.asarray(fields[4:7], dtype=float)
        poses[idx], maps[idx], native_lines[idx] = pose, int(fields[3]), fields
    assert list(poses) == ids and len(set(maps.values())) == 1
    tracks = np.loadtxt(source / "orb_final.tracks.tsv", ndmin=2)
    rows = np.loadtxt(source / "orb_landmarks.tsv", ndmin=2)
    assert tracks.shape[1] == 9
    np.testing.assert_array_equal(tracks[:, [0, 1, 3, 4, 5, 6, 7]], rows)
    features = {}
    for idx in ids:
        observations = tracks[(tracks[:, 0] == idx) & (tracks[:, 1] == maps[idx])]
        assert len(observations)
        counts = Counter(observations[:, 2].astype(int))
        features[idx] = (observations, {int(obs[2]): obs for obs in observations if counts[int(obs[2])] == 1})
    return schedule, poses, native_lines, features


def estimate(source, receiver, ids, holdout):
    cv2.setNumThreads(1)
    schedule, poses, native_lines, features = read_inputs(source, ids, holdout)
    cfg = cv2.FileStorage(str(source / "camera.yaml"), cv2.FILE_STORAGE_READ)
    intrinsics = np.array([cfg.getNode("Camera1." + name).real() for name in ("fx", "fy", "cx", "cy")])
    cfg.release()
    assert np.isfinite(intrinsics).all() and min(intrinsics[:2]) > 0
    pose_out, rows_out, tracks_out, evidence, moved = [], [], [], [], []
    previous, previous_image, corrected = None, None, None
    image_hashes = {}
    for idx in ids:
        timestamp, path = schedule[idx]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Cannot read training frame {idx}: {path}")
        image_hashes[idx] = hash_file(path)
        if previous is None:
            corrected = poses[idx].copy()
            fields = native_lines[idx]
        else:
            dt = float(timestamp) - float(schedule[previous][0])
            assert dt > 0
            prior = np.linalg.inv(poses[previous]) @ poses[idx]
            before, after = features[previous][1], features[idx][1]
            common = sorted(before.keys() & after.keys())
            selected = None
            row = dict(pair=[previous, idx], timestamps=[schedule[previous][0], timestamp], delta_time=dt,
                       matches=len(common), original_relative_c2w=prior.tolist())
            if idx - previous > 3:
                detail = dict(reason="frame gap exceeds three")
            elif len(common) < 36:
                detail = dict(reason="fewer than 36 shared native IDs")
            else:
                old, new = [np.stack([observations[key] for key in common]) for observations in (before, after)]
                x, y = old[:, 6:8].astype(np.float32), new[:, 6:8].astype(np.float32)
                flow_pixels, valid = refine_pixels(previous_image, image, x, y)
                depth = ((old[:, 3:6] - poses[previous][:3, 3]) @ poses[previous][:3, :3])[:, 2]
                row["lk_valid"] = int(valid.sum())
                row["lk_refinement_median_px"] = float(np.median(np.linalg.norm(flow_pixels[valid] - y[valid], axis=1))) if valid.any() else None
                selected, detail = fit_depth_pose(x, flow_pixels, depth, valid, intrinsics, prior)
            applied = prior if selected is None else selected
            corrected = corrected @ applied
            evidence.append(row | detail | dict(accepted=selected is not None, applied_relative_c2w=applied.tolist(),
                                                 output_c2w=corrected.tolist()))
            values = np.r_[corrected[:3, 3], Rotation.from_matrix(corrected[:3, :3]).as_quat()]
            fields = native_lines[idx][:4] + [format(v, ".17g") for v in values]
        pose_out.append("\t".join(fields))
        frame_tracks = features[idx][0].copy()
        local = (frame_tracks[:, 3:6] - poses[idx][:3, 3]) @ poses[idx][:3, :3]
        if previous is not None:
            frame_tracks[:, 3:6] = local @ corrected[:3, :3].T + corrected[:3, 3]
        check = (frame_tracks[:, 3:6] - corrected[:3, 3]) @ corrected[:3, :3]
        np.testing.assert_allclose(check, local, rtol=0, atol=1e-10)
        moved.append(dict(dataset_index=idx, landmarks=len(local),
                          max_local_error=float(np.max(abs(check - local), initial=0.0))))
        tracks_out.append(frame_tracks)
        rows_out.append(frame_tracks[:, [0, 1, 3, 4, 5, 6, 7]])
        previous, previous_image = idx, image
    receiver.mkdir(parents=True, exist_ok=False)
    for name in ("camera.yaml", "tracker_config.json"):
        (receiver / name).write_bytes((source / name).read_bytes())
    (receiver / "frames.tsv").write_text("".join(f"{i}\t{schedule[i][0]}\t{schedule[i][1]}\n" for i in ids))
    (receiver / "orb_poses.tsv").write_text("\n".join(pose_out) + "\n")
    np.savetxt(receiver / "orb_landmarks.tsv", np.concatenate(rows_out), fmt="%.17g", delimiter="\t")
    np.savetxt(receiver / "orb_final.tracks.tsv", np.concatenate(tracks_out), fmt="%.17g", delimiter="\t")
    result = dict(ids=ids, intrinsics=intrinsics.tolist(), selected_edges=len(evidence),
                  accepted=sum(row["accepted"] for row in evidence), pairs=evidence, landmark_checks=moved,
                  training_rgb_sha256=image_hashes, source_sha256={name: hash_file(source / name) for name in SOURCE_FILES})
    save(receiver / "lk-pose-decisions.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-frame-ids", type=int, nargs="+", required=True)
    parser.add_argument("--holdout-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    result = estimate(args.source, args.output, args.train_frame_ids, set(args.holdout_ids))
    print(result["accepted"], "/", result["selected_edges"])
