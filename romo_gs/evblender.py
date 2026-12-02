"""Prepare the Ev-DeblurNeRF-Blender split using local files and known cameras."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
import torch

from .sequence import project_camera_rotations, rgb_image


def llff(path):
    pose = np.load(path)
    mat = pose[:, :15].reshape(-1, 3, 5)
    c2w = np.repeat(np.eye(4)[None], len(mat), axis=0)
    # LLFF stores down, right, back. Rendering uses right, down, forward.
    basis = mat[:, :, [1, 0, 2]] * np.array([1, 1, -1])
    # Blender may export object scale in the camera's basis. Camera motion,
    # depth and pose alignment use a rotation in SO(3).
    c2w[:, :3, :3] = project_camera_rotations(basis)
    c2w[:, :3, 3] = mat[:, :, 3]
    return c2w, mat[:, :, 4], pose[:, -2:]


def ev_capture(scene):
    images = sorted((scene / "images_1").glob("*.png"))
    with np.load(scene / "images_1/timestamps.npz") as meta:
        start = meta["timestamps_start"] * 1e-6
        end = meta["timestamps_end"] * 1e-6
    if start.shape != (len(images),) or end.shape != start.shape:
        raise ValueError(f"Inconsistent image and shutter records in {scene}")
    midpoint = (start + end) / 2
    if not np.isfinite(midpoint).all() or np.any(end < start) or np.any(np.diff(midpoint) <= 0):
        raise ValueError(f"Inconsistent image and shutter records in {scene}")
    return images, start, end, midpoint


def ev_trajectory(scene, reference_origin, world_scale):
    """Return timestamped SE(3) interpolation in the prepared reference coordinates."""
    path, _, _ = llff(scene / "all_poses_bounds.npy")
    times = np.load(scene / "all_timestamps.npy") * 1e-6
    centers = (path[:, :3, 3] - reference_origin) / world_scale
    slerp = Slerp(times, Rotation.from_matrix(path[:, :3, :3]))

    def at(t):
        t = np.clip(t, times[0], times[-1])
        position = np.stack([np.interp(t, times, centers[:, j]) for j in range(3)], -1)
        return slerp(t).as_matrix(), position

    return times, at


def ev_records(scene):
    images, start, end, midpoint = ev_capture(scene)
    image_poses, hwf, bounds = llff(scene / "poses_bounds.npy")
    sharp = end == start
    if len(images) != len(image_poses):
        raise ValueError(f"Inconsistent image and camera records in {scene}")
    reference_origin = image_poses[np.flatnonzero(~sharp)[0], :3, 3].copy()
    world_scale = float(np.median(bounds[~sharp, 0]))
    image_poses[:, :3, 3] = (image_poses[:, :3, 3] - reference_origin) / world_scale
    times, at = ev_trajectory(scene, reference_origin, world_scale)

    records = []
    for i, image in enumerate(images):
        pose = image_poses[i].copy()
        record = {"timestamp": float(midpoint[i]), "rgb": str(image), "dataset_index": i}
        if sharp[i]:
            record.update(reference=str(image), exposure=0.0, split="test",
                          velocity=[0, 0, 0], angular=[0, 0, 0])
        else:
            if start[i] < times[0] - 1e-8 or end[i] > times[-1] + 1e-8:
                raise ValueError(f"Missing trajectory coverage for exposure {image.name}")
            pose[:3, :3], pose[:3, 3] = at(midpoint[i])
            rotations, centers = at(np.array([start[i], end[i]]))
            exposure = float(end[i] - start[i])
            world_angular = Rotation.from_matrix(rotations[1] @ rotations[0].T).as_rotvec() / exposure
            record.update(exposure=exposure, split="train",
                          velocity=(pose[:3, :3].T @ (centers[1] - centers[0]) / exposure).tolist(),
                          angular=(pose[:3, :3].T @ world_angular).tolist())
        record["c2w"] = pose.tolist()
        records.append(record)
    h, w, focal = hwf[0]
    intrinsics = [float(focal), float(focal), (float(w) - 1) / 2, (float(h) - 1) / 2]
    return records, intrinsics, reference_origin, world_scale


def sparse_points(i, others, frames, K):
    keypoints, desc, pose, rgb = frames[i]
    coordinates, colors = [], []
    if desc is None:
        return np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 3))
    projection = K @ np.linalg.inv(pose)[:3]
    matcher = cv2.BFMatcher()
    for j in others:
        ref_kp, ref_desc, ref_pose, _ = frames[j]
        if ref_desc is None or len(ref_desc) < 2:
            continue
        matches = [a for pair in matcher.knnMatch(desc, ref_desc, k=2) if len(pair) == 2
                   for a, b in [pair] if a.distance < 0.76 * b.distance]
        if not matches:
            continue
        current = np.array([keypoints[m.queryIdx].pt for m in matches])
        partner = np.array([ref_kp[m.trainIdx].pt for m in matches])
        other_projection = K @ np.linalg.inv(ref_pose)[:3]
        hom = cv2.triangulatePoints(projection, other_projection, current.T, partner.T).T
        valid = np.abs(hom[:, 3]) > 1e-8
        current, partner = current[valid], partner[valid]
        points = hom[valid, :3] / hom[valid, 3:]
        xyz1 = (points - pose[:3, 3]) @ pose[:3, :3]
        xyz2 = (points - ref_pose[:3, 3]) @ ref_pose[:3, :3]
        ray1 = points - pose[:3, 3]
        ray2 = points - ref_pose[:3, 3]
        parallax = np.linalg.norm(np.cross(ray1, ray2), axis=1)
        parallax /= np.maximum(np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1), 1e-8)

        def error(xyz, px):
            projected = xyz @ K.T
            return np.linalg.norm(projected[:, :2] / np.maximum(projected[:, 2:], 1e-6) - px, axis=1)

        valid = ((xyz1[:, 2] > 0.12) & (xyz2[:, 2] > 0.12) & (xyz1[:, 2] < 35)
                 & (parallax > 0.004) & (error(xyz1, current) < 1.75) & (error(xyz2, partner) < 1.75))
        xy = np.rint(current[valid]).astype(int)
        xy[:, 0] = xy[:, 0].clip(0, rgb.shape[1] - 1)
        xy[:, 1] = xy[:, 1].clip(0, rgb.shape[0] - 1)
        coordinates.append(np.c_[xy, points[valid]])
        colors.append(rgb[xy[:, 1], xy[:, 0]] / 255.0)
    if not coordinates:
        return np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 3))
    samples, rgb = np.concatenate(coordinates), np.concatenate(colors)
    # Keep at most one triangulated point at each current image position.
    _, unique = np.unique(samples[:, :2], axis=0, return_index=True)
    return samples[unique, :2], samples[unique, 2:], rgb[unique]


def scaled_depth(prediction, xy, sparse_depth, fallback):
    median = max(float(np.median(prediction)), 1e-6)
    disparity = prediction / median
    xy = xy.astype(int)
    if len(sparse_depth) < 8:
        # Scene-normalized weak scale prior when the bootstrap lacks parallax.
        return fallback / np.maximum(disparity, 0.05), None, np.ones(len(xy), dtype=bool)
    values = disparity[xy[:, 1], xy[:, 0]]
    inverse = 1 / sparse_depth
    anchor = float(np.median(inverse))
    fit = least_squares(lambda p: (p[0] * values + p[1] - inverse) / anchor,
                        [anchor, 0.0], bounds=([0.025 * anchor, -3 * anchor], [6 * anchor, 3 * anchor]),
                        loss="soft_l1", f_scale=0.12)
    estimated = fit.x[0] * disparity + fit.x[1]
    error = np.abs(estimated[xy[:, 1], xy[:, 0]] - inverse) / np.maximum(inverse, 0.02)
    inliers = error < 0.40
    if inliers.sum() < max(8, len(xy) // 4) or np.median(estimated) <= 0:
        return fallback / np.maximum(disparity, 0.05), None, inliers
    # The learned model emits affine-ambiguous relative inverse depth.
    depth = 1 / np.clip(estimated, 1 / 35, 1 / 0.12)
    return depth, float(np.median(depth)), inliers


def prepare(scene, output, depth_model, device):
    from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    scene = scene.resolve()
    records, intrinsics, origin, scale = ev_records(scene)
    fx, fy, cx, cy = intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    model = DepthAnythingForDepthEstimation.from_pretrained(str(depth_model), local_files_only=True).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(str(depth_model), local_files_only=True)
    output.mkdir(parents=True, exist_ok=False)
    features = cv2.SIFT_create(nfeatures=1800)
    train_records = [item for item in records if item["split"] == "train"]
    frames = {}
    for i, record in enumerate(train_records):
        img = rgb_image(record["rgb"])
        points, desc = features.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None)
        frames[i] = (points, desc, np.array(record["c2w"]), img)

    history = []
    for i, record in enumerate(train_records):
        _, _, pose, rgb = frames[i]
        others = list(range(i - 1, max(-1, i - 9), -1))
        if i < 2:
            # A three-observation startup buffer allows sparse triangulation at startup.
            others += list(range(i + 1, min(3, len(train_records))))
        xy, points, colors = sparse_points(i, others, frames, K)
        depths = ((points - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        with torch.inference_mode():
            input_data = processor(images=rgb, return_tensors="pt").to(device)
            pred = model(**input_data).predicted_depth[0].float().cpu().numpy()
        pred = cv2.resize(pred, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        depth, median, inliers = scaled_depth(pred, xy, depths, np.median(history[-5:]) if history else 2.5)
        if median is not None:
            history.append(median)
        depth_file = f"depth_{i:02d}.png"
        depth = np.rint(np.clip(depth, 0.12, 35) * 1000).astype(np.uint16)
        if not cv2.imwrite(str(output / depth_file), depth):
            raise OSError(f"Failed to save {depth_file}")
        # Landmarks are sampled again by the mapper using its own spawn budget.
        landmark_scale = depths[inliers] * 2.5 / fx
        landmarks = np.c_[points[inliers], colors[inliers], landmark_scale]
        landmark_file = f"landmarks_{i:02d}.npy"
        np.save(output / landmark_file, landmarks.astype(np.float32))
        record.update(depth=depth_file, landmarks=landmark_file,
                      triangulated=int(len(points)), retained_landmarks=int(inliers.sum()),
                      calibrated_depth_median=median)
        print(f'{i+1:02}/{len(train_records)} {Path(record["rgb"]).name} '
              f'landmarks={inliers.sum()}/{len(points)} median={np.median(depth)/1000:.2f}', flush=True)
    manifest = {"source": f"Ev-DeblurNeRF-Blender/{scene.name}, supplied poses and shutter trajectory",
                "scene": str(scene), "intrinsics": intrinsics, "depth_scale": 1000, "exposure": 0,
                "depth_model": str(depth_model), "startup_buffer": 3,
                "world_origin": origin.tolist(), "world_units_per_map_unit": scale, "frames": records}
    (output / "sequence.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--depth-model", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepare(args.scene, args.output, args.depth_model.resolve(), args.device)


if __name__ == "__main__":
    main()
