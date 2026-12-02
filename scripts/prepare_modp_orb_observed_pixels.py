"""Recover unsampled, ordered ORB measurement pixels for a prepared RGB manifest."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.fit_modp_reprojection_gauge import hash_file, load, reconstruct, save


def prepare(manifest_path, track, output):
    manifest = load(manifest_path)
    calibration_path = track / "camera.yaml"
    camera = cv2.FileStorage(str(calibration_path), cv2.FILE_STORAGE_READ)
    calib = [camera.getNode(f"Camera1.{key}").real() for key in ("fx", "fy", "cx", "cy")]
    width, height = [int(camera.getNode(f"Camera.{key}").real()) for key in ("width", "height")]
    camera.release()
    assert width > 0 and height > 0
    K = np.asarray(manifest["intrinsics"])
    np.testing.assert_allclose(K, calib, rtol=0, atol=1e-7)
    schedule_path = track / "frames.tsv"
    schedule = [row.split("\t", 2) for row in schedule_path.read_text().splitlines()]
    expected_ids = [int(row[0]) for row in schedule]
    assert len(expected_ids) == len(set(expected_ids))
    frames, proof = reconstruct(track, manifest_path, K, expected_training_ids=expected_ids, sample_cap=None,
                                image_size=(width, height), verify_prepared_depth=True)
    output.mkdir(parents=True, exist_ok=False)
    records = {row["dataset_index"]: row for row in manifest["frames"] if row["split"] != "test"}
    arrays, frames_proof = {}, {}
    for idx, (xyz, xy) in frames.items():
        source = records[idx]
        c2w = np.asarray(source["c2w"])
        depth = (xyz - c2w[:3, 3]) @ c2w[:3, 2]
        assert np.all(depth > 0)
        arrays[f"xy_{idx}"] = xy
        arrays[f"z_{idx}"] = depth
        axis_scale = np.load(manifest_path.parent / source["landmarks"])[:, 6]
        np.testing.assert_array_equal((2.5 * depth / K[0]).astype(np.float32), axis_scale)
        frames_proof[idx] = dict(rows=len(xyz), landmarks_sha256=hash_file(manifest_path.parent / source["landmarks"]))
    np.savez_compressed(output / "observations.npz", **arrays)
    save(output / "sidecar.json", dict(
        source=proof, native_width=width, native_height=height, ordered_prepared_xyz_exact=True,
        prepared_depth_scale_column_exact=True, observed_pixel_convention="ORB integer pixel centers",
        frames=frames_proof, observations_sha256=hash_file(output / "observations.npz"),
        capture_schedule_sha256=hash_file(schedule_path), capture_camera_sha256=hash_file(calibration_path),
        expected_capture_frame_ids=expected_ids,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.manifest, args.track, args.output)
