"""Resolve a manifest's nominal camera protocol without opening RGB or depth."""

from hashlib import sha256

import numpy as np

from romo_gs.evblender import ev_records, llff


def uses_recorded_evblender_exposure(metadata):
    protocol = metadata.get("exposure_protocol") or {}
    return (protocol.get("source") == "evblender_exposure_metadata"
            or metadata.get("source", "").startswith("Ev-DeblurNeRF-Blender/"))


def read_reference_cameras(scene, manifest):
    pose_file = "poses_bounds.npy"
    files = [pose_file]
    if uses_recorded_evblender_exposure(manifest):
        files += ["all_poses_bounds.npy", "all_timestamps.npy", "images_1/timestamps.npz"]
        rows, _, center, scale = ev_records(scene)
        poses = np.asarray([row["c2w"] for row in rows])
        protocol = "evblender_exposure_midpoints"
        held_out = {row["dataset_index"] for row in rows if row["split"] == "test"}
        listed = {row["dataset_index"] for row in manifest["frames"] if row["split"] == "test"}
        if held_out != listed:
            raise ValueError("Manifest held-out IDs disagree with recorded EvBlender shutter metadata")
    else:
        poses, _, _ = llff(scene / pose_file)
        center, scale = np.zeros(3), 1.
        protocol = "deblurnerf_llff_nominal"
    provenance = dict(protocol=protocol, manifest_source=manifest.get("source"),
                      reference_origin=center.tolist(), world_units_per_reference_unit=float(scale),
                      scene=str(scene),
                      metadata_sha256={name: sha256((scene / name).read_bytes()).hexdigest()
                                       for name in files})
    return poses, provenance


def mapped_camera(pose, values):
    scale, rotation, translation = values
    mapped = pose.copy()
    mapped[:3, :3] = rotation.T @ pose[:3, :3]
    mapped[:3, 3] = rotation.T @ (pose[:3, 3] - translation) / scale
    return mapped


def verify_held_out_cameras(official, init, manifest, atol=1e-7):
    errors = {}
    for row in manifest["frames"]:
        if row["split"] != "test":
            continue
        index = row["dataset_index"]
        mapped = mapped_camera(official[index], init)
        actual = np.asarray(row["c2w"])
        np.testing.assert_allclose(mapped, actual, rtol=0, atol=atol,
                                   err_msg=f"Reference protocol does not reproduce held-out camera {index}")
        errors[index] = float(np.max(np.abs(mapped - actual)))
    if not errors:
        raise ValueError("Manifest contains no held-out cameras")
    return dict(max_element_error=max(errors.values()), error_by_dataset_index=errors)
