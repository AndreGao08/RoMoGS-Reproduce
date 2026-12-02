"""Prepare a fixed-phase causal ORB control, using only an existing manifest."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.fit_modp_reprojection_gauge import hash_file, load, save


PATH_FIELDS = ("rgb", "reference", "depth", "landmarks")


def shifted_frames(rows, phase):
    previous = None
    for row in rows:
        if row["split"] == "test":
            yield row.copy(), 0.
            continue
        output = row.copy()
        ratio = 0.
        if previous is not None and phase != .5:
            dt = row["timestamp"] - previous["timestamp"]
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Causal phase control requires increasing training timestamps")
            ratio = (.5 - phase) * row["exposure"] / dt
            old = np.asarray(previous["c2w"])
            raw = np.asarray(row["c2w"])
            moved = raw.copy()
            rotation = Rotation.from_matrix(old[:3, :3].T @ raw[:3, :3]).as_rotvec()
            moved[:3, :3] = raw[:3, :3] @ Rotation.from_rotvec(ratio * rotation).as_matrix()
            moved[:3, 3] += ratio * (raw[:3, 3] - old[:3, 3])
            output["c2w"] = moved.tolist()
            for key in ("velocity", "angular"):
                output[key] = (moved[:3, :3].T @ raw[:3, :3] @ row[key]).tolist()
        yield output, ratio
        previous = row


def move_points(original, original_row, output_row):
    if output_row["c2w"] == original_row["c2w"]:
        return original.copy(), 0.
    before, after = (np.asarray(row["c2w"]) for row in (original_row, output_row))
    local = (original[:, :3] - before[:3, 3]) @ before[:3, :3]
    result = original.copy()
    result[:, :3] = local @ after[:3, :3].T + after[:3, 3]
    restored = (result[:, :3] - after[:3, 3]) @ after[:3, :3]
    np.testing.assert_allclose(restored, local, rtol=1e-6, atol=2e-6)
    np.testing.assert_array_equal(original[:, 3:], result[:, 3:])
    return result, float(np.max(np.abs(local - restored), initial=0.))


def prefix_check(frames, phase, manifest_dir):
    # Exercise actual first-seen pose/landmark rows of this capture. Removing
    # the suffix or changing its frame inputs must give the same mapped prefix.
    train = [i for i, row in enumerate(frames) if row["split"] == "train"]
    stop = train[min(len(train), 5) - 1] + 1
    complete = list(shifted_frames(frames, phase))
    edited = deepcopy(frames)
    for row in edited[stop:]:
        if row["split"] == "train":
            row["c2w"][0][3] += .35
            row["velocity"][1] -= 1.
    a = list(shifted_frames(frames[:stop], phase))
    b = list(shifted_frames(edited, phase))[:stop]
    assert a == b == complete[:stop]
    for source, (left, _), (right, _) in zip(frames[:stop], a, b, strict=True):
        if source["split"] == "train":
            points = np.load(manifest_dir / source["landmarks"])
            np.testing.assert_array_equal(move_points(points, source, left)[0], move_points(points, source, right)[0])
    return dict(rows=stop, actual_training_frames=[row["dataset_index"] for row in frames[:stop]
                                                    if row["split"] == "train"],
                unchanged_when_removed_or_perturbed_future=True)


def prepare(manifest_path, output, phase):
    manifest = load(manifest_path)
    frames = manifest["frames"]
    train = [r for r in frames if r["split"] == "train"]
    if len(train) < 2:
        raise ValueError("Expected at least two first-seen ORB training frames")
    for row in train:
        if not np.isfinite(row["exposure"]) or row["exposure"] <= 0:
            raise ValueError("Only positive recorded shutter intervals are supported")
    prefix = prefix_check(frames, phase, manifest_path.parent)
    output.mkdir(parents=True, exist_ok=False)
    updated, audit_rows = [], []
    for initial, (row, ratio) in zip(frames, shifted_frames(frames, phase), strict=True):
        for key in PATH_FIELDS:
            if key in row:
                row[key] = str((manifest_path.parent / row[key]).resolve())
        if initial["split"] == "test":
            assert initial["c2w"] == row["c2w"]
            updated.append(row)
            continue
        points = np.load(row["landmarks"])
        mapped, point_error = move_points(points, initial, row)
        if phase == .5 or initial is train[0]:
            for key in ("c2w", "velocity", "angular", "timestamp"):
                assert row[key] == initial[key]
            np.testing.assert_array_equal(mapped, points)
        landmark = f"landmarks_{row['dataset_index']:03}.npy"
        np.save(output / landmark, mapped)
        row["landmarks"] = landmark
        raw, moved = (np.asarray(data["c2w"]) for data in (initial, row))
        world_motion_errors = {}
        for key in ("velocity", "angular"):
            error = np.max(np.abs(raw[:3, :3] @ initial[key] - moved[:3, :3] @ row[key]))
            assert error < 1e-10
            world_motion_errors[key] = float(error)
        audit_rows.append(dict(dataset_index=row["dataset_index"], causal_ratio=ratio,
                               center_shift=float(np.linalg.norm(moved[:3, 3] - raw[:3, 3])),
                               rotation_shift_deg=float(np.degrees(Rotation.from_matrix(
                                   raw[:3, :3].T @ moved[:3, :3]).magnitude())),
                               landmarks=len(mapped), max_local_xyz_error=point_error,
                               max_world_motion_error=world_motion_errors))
        updated.append(row)
    save(output / "sequence.json", dict(manifest, frames=updated))
    save(output / "phase-input-control.json", dict(
        source_manifest=str(manifest_path), source_manifest_sha256=hash_file(manifest_path),
        manifest_sha256=hash_file(output / "sequence.json"), input_phase=phase, target_phase=.5,
        prior_valid_input_pose_only=True, first_frame_exact=True, identity_arm_exact=phase == .5,
        fixed_held_out_cameras=True, prefix_check=prefix, frames=audit_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.phase <= 1:
        parser.error("--phase must lie in [0, 1]")
    prepare(args.manifest, args.output, args.phase)


if __name__ == "__main__":
    main()
