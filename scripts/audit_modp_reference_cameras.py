"""CPU test of LLFF nominal poses and normalized EvBlender shutter midpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.modp.reference_cameras import read_reference_cameras, verify_held_out_cameras


def llff_rows(centers, angles):
    pose = np.zeros((len(centers), 3, 5))
    camera = Rotation.from_euler("z", angles).as_matrix()
    pose[:, :, :3] = camera[:, :, [1, 0, 2]] * np.array([1, 1, -1])
    pose[:, :, 3] = centers
    pose[:, :, 4] = [400, 600, 500]
    return np.column_stack((pose.reshape(len(centers), -1), np.tile([2., 8.], (len(centers), 1))))


def check(scene):
    images = scene / "images_1"
    images.mkdir()
    # Empty placeholders guarantee the loader succeeds without decoding pixels.
    for i in range(3):
        (images / f"{i:03d}.png").touch()

    np.save(scene / "poses_bounds.npy", llff_rows(
        [[14, 20, 30], [10, 20, 30], [18, 20, 30]], [.11, -.4, -.3]))
    np.save(scene / "all_poses_bounds.npy", llff_rows([[6, 20, 30], [18, 20, 30]], [0., 1.]))
    np.save(scene / "all_timestamps.npy", [0, 4_000_000])
    np.savez(images / "timestamps.npz", timestamps_start=[0, 1_000_000, 4_000_000],
             timestamps_end=[0, 3_000_000, 4_000_000])
    nominal = [{"dataset_index": 0, "split": "test"},
               {"dataset_index": 1, "split": "train"},
               {"dataset_index": 2, "split": "test"}]
    manifest = dict(source="EvBlender/unit", exposure_protocol={"source": "evblender_exposure_metadata"},
                    frames=nominal)
    poses, meta = read_reference_cameras(scene, manifest)
    assert meta["reference_origin"] == [10., 20., 30.]
    assert meta["world_units_per_reference_unit"] == 2.
    assert len(meta["metadata_sha256"]) == 4
    np.testing.assert_allclose(poses[:, :3, 3], [[2, 0, 0], [1, 0, 0], [4, 0, 0]], atol=1e-13)
    np.testing.assert_allclose(poses[1, :3, :3], Rotation.from_euler("z", .5).as_matrix(), atol=1e-13)
    original, original_meta = read_reference_cameras(scene, dict(source="Deblur-NeRF/unit", frames=nominal))
    assert len(original_meta["metadata_sha256"]) == 1
    np.testing.assert_allclose(original[1, :3, 3], [10, 20, 30], atol=1e-13)
    np.testing.assert_allclose(original[1, :3, :3], Rotation.from_euler("z", -.4).as_matrix(), atol=1e-13)

    initial = 1.7, Rotation.from_euler("z", .36).as_matrix(), np.array([.2, -.3, .4])
    scale, R, t = initial
    for record in nominal:
        pose = poses[record["dataset_index"]]
        camera = np.eye(4)
        camera[:3, 3] = ((pose[:3, 3] - t) @ R) / scale
        camera[:3, :3] = np.linalg.solve(R, pose[:3, :3])
        record["c2w"] = camera.tolist()
    holdouts = verify_held_out_cameras(poses, initial, manifest)
    try:
        verify_held_out_cameras(original, initial, manifest)
    except AssertionError:
        wrong_protocol_detected = True
    else:
        raise AssertionError("The unnormalized LLFF cameras passed the EvBlender check")
    return dict(held_out_check=holdouts, wrong_protocol_detected=wrong_protocol_detected,
                training_midpoint_reference_center=poses[1, :3, 3].tolist(),
                reference_origin=meta["reference_origin"],
                world_units_per_reference_unit=meta["world_units_per_reference_unit"],
                metadata_file_count=len(meta["metadata_sha256"]))


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        print(json.dumps(check(Path(temporary)), indent=2))
