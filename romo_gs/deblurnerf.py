"""Prepare the original Deblur-NeRF synthetic split with an ORB-SLAM3 pose stream."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .evblender import ev_capture, ev_records, llff, sparse_points
from .sequence import rgb_image
from .orb_surviving_map import generation_membership, posthoc_membership


def official_split(scene):
    images = sorted(p for p in (scene / "images_1").iterdir() if p.suffix.lower() in {".png", ".jpg"})
    poses, hwf, _ = llff(scene / "poses_bounds.npy")
    if len(images) != 34 or len(poses) != 34:
        raise ValueError(f"{scene} does not have the complete original 34-view split")
    height, width, focal = hwf[0]
    tests = set(range(0, len(images), 8))
    reference_training_index = next(i for i in range(len(images)) if i not in tests)
    check = rgb_image(images[reference_training_index])
    if tuple(check.shape[:2]) != (int(height), int(width)):
        sx, sy = check.shape[1] / width, check.shape[0] / height
        height, width = check.shape[:2]
    else:
        sx = sy = 1.0
    intrinsics = [float(focal * sx), float(focal * sy), (float(width) - 1) / 2, (float(height) - 1) / 2]
    return images, poses, intrinsics, int(height), int(width), tests


def orb_config(intrinsics, size, fps, features, fast_threshold, min_fast):
    fx, fy, cx, cy = intrinsics
    height, width = size
    return f"""%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {fx:.10f}
Camera1.fy: {fy:.10f}
Camera1.cx: {cx:.10f}
Camera1.cy: {cy:.10f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {width}
Camera.height: {height}
Camera.fps: {max(1, round(fps))}
Camera.RGB: 0

ORBextractor.nFeatures: {features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: {fast_threshold}
ORBextractor.minThFAST: {min_fast}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""


def track(args):
    images, _, intrinsics, height, width, tests = official_split(args.scene)
    fps = args.fps
    timestamps = np.arange(len(images)) / fps
    if args.evblender_metadata:
        captured, start, end, midpoint = ev_capture(args.scene)
        if captured != images or set(np.flatnonzero(start == end)) != tests:
            raise ValueError("EvBlender exposure metadata disagrees with the 34-view split")
        timestamps = midpoint - midpoint[0]
        fps = 1 / np.median(np.diff(timestamps))
    args.output.mkdir(parents=True, exist_ok=False)
    schedule = args.output / "frames.tsv"
    feature_images = {i: (image if args.feature_image_dir is None else args.feature_image_dir / image.name)
                      for i, image in enumerate(images) if i not in tests}
    missing = [path for path in feature_images.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing tracker feature image {missing[0]}")
    schedule.write_text("".join(f"{i}\t{timestamps[i]:.9f}\t{image.resolve()}\n"
                                for i, image in feature_images.items()))
    config = args.output / "camera.yaml"
    config.write_text(orb_config(intrinsics, (height, width), fps, args.features,
                                 args.fast_threshold, args.min_fast))
    (args.output / "tracker_config.json").write_text(json.dumps({
        "features": args.features, "fast_threshold": args.fast_threshold, "min_fast": args.min_fast,
        "clahe": args.clahe, "fps_assumed": None if args.evblender_metadata else args.fps,
        "timestamp_pacing": args.realtime,
        **({"feature_image_dir": str(args.feature_image_dir.resolve())} if args.feature_image_dir is not None else {}),
        **({"min_wall_interval_ms": args.min_wall_interval_ms} if args.min_wall_interval_ms is not None else {}),
        "timestamp_source": "evblender_exposure_midpoints" if args.evblender_metadata else "synthetic_constant_fps",
        "orb_camera_fps": fps,
        "calibrated_bootstrap_requested": os.environ.get("ROMO_ORB_CALIBRATED_BOOTSTRAP") == "1",
    }, indent=2) + "\n")
    outputs = [args.output / "orb_poses.tsv", args.output / "orb_landmarks.tsv"]
    options = ["clahe"] if args.clahe else []
    if args.realtime:
        options.append("--realtime")
    if args.min_wall_interval_ms is not None:
        options.extend(("--min-wall-interval-ms", str(args.min_wall_interval_ms)))
    if args.orb_diagnostics or args.evblender_metadata:
        options.extend(("--diagnostics", str(args.output / "orb_final")))
    with (args.output / "orb.log").open("w") as log:
        subprocess.run([str(args.orb.resolve()), str(args.vocab.resolve()), str(config), str(schedule),
                        *map(str, outputs), *options],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"{args.scene.name}: ORB-SLAM3 log at {args.output / 'orb.log'}")


def huber_alignment_weights(errors, cutoff):
    return np.minimum(1.0, cutoff / np.maximum(errors, 1e-7))


def robust_orientation_similarity(estimate, truth):
    relative = Rotation.from_matrix(truth[:, :3, :3] @ estimate[:, :3, :3].transpose(0, 2, 1))
    orientation = relative.mean()
    angular_cutoff = max(0.0015, 1.75 * np.median((orientation.inv() * relative).magnitude()))
    for _ in range(8):
        angles = (orientation.inv() * relative).magnitude()
        orientation = relative.mean(weights=huber_alignment_weights(angles, angular_cutoff))

    rotation = orientation.as_matrix()
    x = estimate[:, :3, 3] @ rotation.T
    y = truth[:, :3, 3]
    weights = np.full(len(estimate), 1.0 / len(estimate))
    for step in range(9):
        a, b = weights @ x, weights @ y
        xc, yc = x - a, y - b
        scale = np.sum(weights[:, None] * xc * yc) / np.sum(weights[:, None] * xc**2)
        translation = b - scale * a
        errors = np.linalg.norm(scale * x + translation - y, axis=1)
        if step == 0:
            cutoff = max(1e-5, 1.75 * np.median(errors))
        weights = huber_alignment_weights(errors, cutoff)
        weights /= weights.sum()
    return float(scale), rotation, translation


def estimate_similarity(estimate, truth, alignment="orientation"):
    """Align tracked centers to dataset coordinates with the training cameras only."""
    x, y = estimate[:, :3, 3], truth[:, :3, 3]
    a, b = x.mean(0), y.mean(0)
    xc, yc = x - a, y - b
    u, values, vh = np.linalg.svd(yc.T @ xc)
    signs = np.array([1.0, 1.0, np.linalg.det(u @ vh)])
    rotation = u @ np.diag(signs) @ vh
    denominator = np.square(xc).sum()
    if len(estimate) < 3 or denominator < 1e-9:
        raise ValueError("Insufficient baseline for similarity alignment")
    if alignment == "robust_orientation":
        scale, rotation, translation = robust_orientation_similarity(estimate, truth)
    elif alignment == "orientation":
        relative = truth[:, :3, :3] @ estimate[:, :3, :3].transpose(0, 2, 1)
        rotation = Rotation.from_matrix(relative).mean().as_matrix()
        scale = float(np.sum((xc @ rotation.T) * yc) / denominator)
        translation = b - scale * (rotation @ a)
    else:
        scale = float(values @ signs / denominator)
        translation = b - scale * (rotation @ a)
    if scale <= 0:
        raise ValueError("Non-positive alignment scale")
    positioned = scale * x @ rotation.T + translation
    angular = Rotation.from_matrix((rotation @ estimate[:, :3, :3]).transpose(0, 2, 1) @ truth[:, :3, :3])
    return scale, rotation, translation, dict(
        method=alignment,
        translation_rmse=float(np.sqrt(np.square(positioned - y).sum(1).mean())),
        reference_trajectory_span=float(np.linalg.norm(np.ptp(y, axis=0))),
        rotation_rmse_deg=float(np.degrees(np.sqrt(np.mean(angular.magnitude()**2)))),
    )


def read_orb(folder, expected, *, return_selection=False):
    poses = {}
    timestamps = {}
    states = []
    for line in (folder / "orb_poses.tsv").read_text().splitlines():
        fields = line.split("\t")
        frame = int(fields[0])
        if frame not in expected:
            raise ValueError(f"Unexpected image in ORB output {frame}")
        if frame in timestamps:
            raise ValueError(f"Duplicate frame {frame} in the ORB input pose TSV")
        timestamps[frame] = float(fields[1])
        state, map_id = map(int, fields[2:4])
        states.append((frame, state, map_id))
        if state == 2 and map_id >= 0:
            values = np.array(fields[4:], dtype=float)
            if len(values) == 7 and np.isfinite(values).all() and np.linalg.norm(values[3:]) > 0:
                mat = np.eye(4)
                mat[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
                mat[:3, 3] = values[:3]
                poses[frame] = (map_id, mat)
    membership = generation_membership(folder, timestamps, states, poses)
    if membership is None:
        membership = posthoc_membership(folder, timestamps)
    if membership is None:
        selection = {"method": "largest_initial_numeric_map", "confirmed_active_resets": 0}
    else:
        selected_map, members, selection = membership
        # Both membership protocols retain first-seen pose and landmark values.
        # Only the legacy fallback needs the final native trajectory.
        kept = {i: row for i, row in poses.items() if i in members and row[0] == selected_map}
        selection.update(discarded_first_seen_frame_ids=sorted(poses.keys() - kept.keys()),
                         retained_first_seen_frame_ids=sorted(kept))
        poses = kept
    counts = Counter(map_id for map_id, _ in poses.values())
    if not counts or max(counts.values()) < 3:
        raise ValueError(f"ORB-SLAM3 supplied fewer than three poses in the same map ({counts})")
    map_id = counts.most_common(1)[0][0]
    frame_poses = {i: mat for i, (m, mat) in poses.items() if m == map_id}
    table = np.loadtxt(folder / "orb_landmarks.tsv", ndmin=2)
    if table.ndim != 2 or table.shape[1] != 7:
        raise ValueError("ORB-SLAM3 produced an invalid landmark table")
    point_rows = table[:, 1] == map_id
    if membership is not None:
        point_rows &= np.isin(table[:, 0], list(frame_poses))
    result = frame_poses, table[point_rows], counts, states
    return (*result, selection) if return_selection else result


def final_orb_poses(folder, expected):
    """Match final EuRoC camera-to-world poses (nanoseconds) to training frame IDs."""
    schedule = np.loadtxt(folder / "frames.tsv", usecols=(0, 1), ndmin=2)
    if not np.isfinite(schedule).all() or np.any(np.diff(schedule[:, 1]) <= 0):
        raise ValueError("Invalid ORB frame schedule")
    ids = schedule[:, 0].astype(int)
    if not np.array_equal(ids, schedule[:, 0]) or set(ids) != set(expected) or len(set(ids)) != len(ids):
        raise ValueError("EuRoC export requires a unique training-only schedule")
    trace = np.loadtxt(folder / "orb_final.euroc", ndmin=2)
    if trace.shape[1] != 8 or not np.isfinite(trace).all():
        raise ValueError("Invalid EuRoC pose export")
    tolerance = max(2e-9, 4 * np.spacing(np.abs(schedule[:, 1]).max()))
    poses = {}
    for timestamp, *values in trace:
        matched = ids[np.isclose(schedule[:, 1], timestamp * 1e-9, rtol=0, atol=tolerance)]
        if len(matched) != 1 or int(matched[0]) in poses:
            raise ValueError("EuRoC timestamp does not identify one unique training frame")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
        pose[:3, 3] = values[:3]
        poses[int(matched[0])] = pose
    return poses


def retriangulate_orb(folder, poses, intrinsics, map_id):
    """Triangulate shared ORB landmark IDs in the exported trajectory's gauge."""
    fx, fy, cx, cy = intrinsics
    rows = np.loadtxt(folder / "orb_final.tracks.tsv", ndmin=2)
    if rows.shape[1] != 9 or not np.isfinite(rows).all():
        raise ValueError("Invalid ORB track table (expected frame, map, landmark, XYZ, pixel and octave)")
    rows = rows[(rows[:, 1] == map_id) & np.isin(rows[:, 0], list(poses))]
    rows = rows[np.argsort(rows[:, 2], kind="stable")]
    cameras = {i: np.linalg.inv(p)[:3] for i, p in poses.items()}
    landmarks = []
    for track in np.split(rows, np.flatnonzero(np.diff(rows[:, 2])) + 1):
        if len(np.unique(track[:, 0])) < 2:
            continue
        projections = np.stack([cameras[int(i)] for i in track[:, 0]])
        xy = (track[:, 6:8] - [cx, cy]) / [fx, fy]
        equations = xy[:, :, None] * projections[:, 2:3] - projections[:, :2]
        _, _, vh = np.linalg.svd(equations.reshape(-1, 4), full_matrices=False)
        point = vh[-1]
        if abs(point[3]) < 1e-10:
            continue
        point = point / point[3]
        local = projections @ point
        positive = local[:, 2] > 1e-7
        error = np.linalg.norm((local[:, :2] / np.maximum(local[:, 2:], 1e-7) - xy) * [fx, fy], axis=1)
        good = positive & (error <= 3 * 1.2 ** track[:, 8])
        if len(np.unique(track[good, 0])) >= 2:
            for row in track[good]:
                landmarks.append([row[0], map_id, *point[:3], *row[6:8]])
    table = np.asarray(landmarks)
    if not len(table) or set(table[:, 0]) != set(poses):
        raise ValueError("Missing consistent multi-view landmarks for an exported camera")
    return table


def choose_depth_samples(xy, z, limit, rng):
    indices = np.rint(xy).astype(int)
    _, unique = np.unique(indices, axis=0, return_index=True)
    chosen = rng.choice(unique, min(limit, len(unique)), replace=False)
    return xy[chosen].astype(np.float32), z[chosen].astype(np.float32)


@torch.inference_mode()
def depthcov_prediction(estimator, image, xy, z, rng):
    h, w = image.shape[:2]
    sparse_pixels, sparse_z = choose_depth_samples(xy, z, 192, rng)
    if len(sparse_pixels) < 8:
        return np.zeros((h, w), dtype=np.float32)
    # Query a half-resolution grid in the native calibration, then resample.
    x, y = np.meshgrid(np.linspace(0, w - 1, (w + 1) // 2, dtype=np.float32),
                       np.linspace(0, h - 1, (h + 1) // 2, dtype=np.float32))
    query = np.column_stack((x.ravel(), y.ravel()))
    colors = torch.from_numpy(image).float().div(255)
    prediction, good = estimator.query(colors, sparse_z, sparse_pixels, query)
    prediction = prediction.reshape(x.shape)
    good = good.reshape(x.shape) & np.isfinite(prediction) & (prediction > 0.03) & (prediction < 60)
    depth = cv2.resize(np.where(good, prediction, 0), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    return depth


def known_camera_points(images, truth, intrinsics, indices):
    """Diagnostic only. A startup buffer and causal blurred-frame triangulation."""
    poses = {i: truth[i].copy() for i in indices}
    frames = {}
    points = cv2.SIFT_create(nfeatures=3000)
    for i in indices:
        rgb = rgb_image(images[i])
        keys, descriptors = points.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        frames[i] = keys, descriptors, poses[i], rgb

    fx, fy, cx, cy = intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    batches = []
    for pos, idx in enumerate(indices):
        nearby = list(reversed(indices[max(0, pos - 8):pos]))
        if pos < 3:
            nearby += indices[pos + 1:5]
        xy, xyz, _ = sparse_points(idx, nearby, frames, K)
        batches.append(np.c_[np.full(len(xy), idx), np.zeros(len(xy)), xyz, xy])
    return poses, np.concatenate(batches)



def prepare(args):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    images, truth, intrinsics, height, width, tests = official_split(args.scene)
    train = set(range(len(images))) - tests
    timestamps = np.arange(len(images)) / args.fps
    exposures = None
    recorded = None
    if args.evblender_metadata:
        recorded, calibration, _, _ = ev_records(args.scene)
        if (calibration != intrinsics or [Path(row["rgb"]) for row in recorded] != images
                or {row["dataset_index"] for row in recorded if row["split"] == "test"} != tests):
            raise ValueError("EvBlender camera and exposure metadata disagrees with the 34-view split")
        timestamps = np.array([row["timestamp"] for row in recorded])
        timestamps -= timestamps[0]
        exposures = [row["exposure"] for row in recorded]
        truth = np.asarray([row["c2w"] for row in recorded])
    if args.known_cameras:
        poses, landmarks = known_camera_points(images, truth, intrinsics, sorted(train))
        maps, states, selection = {}, [], None
        tracker = {"source": "dataset cameras, SIFT on blurred inputs, five-view startup"}
    else:
        poses, landmarks, maps, states, selection = read_orb(args.tracks, train, return_selection=True)
        tracker = json.loads((args.tracks / "tracker_config.json").read_text())
        if getattr(args, "use_final_orb_poses", False):
            if selection["confirmed_active_resets"]:
                raise ValueError("Post-BA landmark association requires a reset-free capture")
            final = final_orb_poses(args.tracks, train)
            poses = {i: final[i] for i in poses if i in final}
            if len(poses) < 3:
                raise ValueError("Fewer than three final poses match the selected ORB map")
    requested_frames = getattr(args, "train_frame_ids", None)
    if requested_frames is not None:
        requested = set(requested_frames)
        if len(requested) < 3 or not requested.issubset(poses):
            raise ValueError("Training-frame subset needs at least three valid first-seen poses from one map")
        poses = {i: pose for i, pose in poses.items() if i in requested}
        landmarks = landmarks[np.isin(landmarks[:, 0], list(requested))]
    if getattr(args, "use_final_orb_poses", False):
        # A selected landmark must have two supporting observations in the actual input subset.
        landmarks = retriangulate_orb(args.tracks, poses, intrinsics, maps.most_common(1)[0][0])
        tracker.update(trajectory="final_euroc", landmarks="retriangulated_multi_view_ORB_tracks")
    use_track_timestamps = getattr(args, "track_timestamps", False)
    if use_track_timestamps:
        schedule = {}
        for line in (args.tracks / "frames.tsv").read_text().splitlines():
            frame, timestamp, _ = line.split("\t", 2)
            index = int(frame)
            if index not in train or index in schedule:
                raise ValueError("ORB timestamp schedule contains duplicate or held-out frame IDs")
            schedule[index] = float(timestamp)
        selected = sorted(poses)
        if not set(selected).issubset(schedule):
            raise ValueError("ORB timestamp schedule misses selected frames")
        recorded_times = [schedule[index] for index in selected]
        if not np.isfinite(recorded_times).all() or np.any(np.diff(recorded_times) <= 0):
            raise ValueError("ORB training timestamps must be finite and strictly increasing")
        timestamps[selected] = recorded_times
    first = min(poses)
    pivot = poses[first][:3, 3].copy()
    seed_points = landmarks[landmarks[:, 0] == first, 2:5]
    seed_depth = ((seed_points - pivot) @ poses[first][:3, :3])[:, 2]
    good = seed_depth > 0
    if not good.any():
        raise ValueError("No positive landmark depth in first tracked frame")
    units = np.median(seed_depth[good]) / 2
    for pose in poses.values():
        pose[:3, 3] = (pose[:3, 3] - pivot) / units
    landmarks[:, 2:5] = (landmarks[:, 2:5] - pivot) / units
    used = sorted(poses)
    scale, rotation, translation, alignment = estimate_similarity(
        np.array([poses[i] for i in used]), truth[used], args.alignment)
    estimate = None
    if not args.no_depth_cache:
        from depth_cov.depth_cov_estimator import DepthCovEstimator
        estimate = DepthCovEstimator(dict(level=-1, model_path=str(args.depth_model.resolve()), device=args.device,
                                          std_valid_threshold=args.depth_std))
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    records = []
    for i in sorted(set(used) | tests):
        image = str(images[i].resolve())
        record = {"timestamp": float(timestamps[i]), "rgb": image, "dataset_index": i}
        if i in tests:
            c2w = truth[i].copy()
            c2w[:3, :3] = rotation.T @ c2w[:3, :3]
            c2w[:3, 3] = rotation.T @ (c2w[:3, 3] - translation) / scale
            record.update(c2w=c2w.tolist(), split="test", reference=image, exposure=0.0)
            records.append(record)
            continue

        pose = poses[i]
        exposure = exposures[i] if exposures is not None else args.exposure_fraction / args.fps
        record.update(c2w=pose.tolist(), split="train", exposure=exposure)
        prev = used[used.index(i) - 1] if i != first else None
        if args.motion_init == "generator":
            # Released Blender scripts draw independent positive world-axis
            # translation and XYZ Euler offsets for each exposure.
            interval = record["exposure"]
            trans = rotation.T @ np.full(3, args.generator_translation_limit / (2 * scale))
            basis = np.diag([1., -1., -1.])  # Blender from OpenCV camera coordinates
            nominal_blender = rotation @ pose[:3, :3] @ basis
            euler = Rotation.from_matrix(nominal_blender).as_euler("xyz")
            perturbation = args.generator_euler_limit / 2
            start = Rotation.from_euler("xyz", euler - perturbation / 2).as_matrix()
            end = Rotation.from_euler("xyz", euler + perturbation / 2).as_matrix()
            sweep = rotation.T @ Rotation.from_matrix(end @ start.T).as_rotvec()
            # Ten samples at i/N-0.5 have mean -0.5/N. Apply only to
            # the diagnostic training view, leaving sharp references nominal.
            shift = -0.5 / args.generator_samples
            centered_pose = pose.copy()
            centered_pose[:3, 3] += shift * trans
            centered_pose[:3, :3] = Rotation.from_rotvec(shift * sweep).as_matrix() @ pose[:3, :3]
            record.update(c2w=centered_pose.tolist(), velocity=(centered_pose[:3, :3].T @ trans / interval).tolist(),
                          angular=(centered_pose[:3, :3].T @ sweep / interval).tolist())
        elif args.motion_init == "recorded":
            camera_axes = pose[:3, :3].T @ rotation.T @ truth[i, :3, :3]
            record.update(velocity=(camera_axes @ recorded[i]["velocity"] / scale).tolist(),
                          angular=(camera_axes @ recorded[i]["angular"]).tolist())
        elif args.motion_init == "small" or prev is None:
            # Exact zero has a zero motion gradient for a symmetric shutter.
            record.update(velocity=[0.03, 0, 0], angular=[0, 0.03, 0])
        else:
            previous = poses[prev]
            dt = timestamps[i] - timestamps[prev] if args.evblender_metadata or use_track_timestamps else (i - prev) / args.fps
            vel = pose[:3, :3].T @ (pose[:3, 3] - previous[:3, 3]) / dt
            omega = Rotation.from_matrix(previous[:3, :3].T @ pose[:3, :3]).as_rotvec() / dt
            record.update(velocity=vel.tolist(), angular=omega.tolist())
        frame_pts = landmarks[landmarks[:, 0] == i, 2:]
        xyz, xy = frame_pts[:, :3], frame_pts[:, 3:]
        z = ((xyz - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        good = ((z > 0.03) & (z < 60) & np.isfinite(xy).all(1) &
                (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
        xyz, xy, z = xyz[good], xy[good], z[good]
        rgb = rgb_image(image)
        px = np.rint(xy).astype(int)
        px[:, 0] = px[:, 0].clip(0, width - 1)
        px[:, 1] = px[:, 1].clip(0, height - 1)
        colors = rgb[px[:, 1], px[:, 0]] / 255
        pts = np.c_[xyz, colors, 2.5 * z / intrinsics[0]].astype(np.float32)
        landmarks_file = f"landmarks_{i:02d}.npy"
        np.save(args.output / landmarks_file, pts)
        record["landmarks"] = landmarks_file
        message = f"{args.scene.name} {i:02d}: {len(pts)} sparse landmarks"
        if estimate is not None:
            depth = depthcov_prediction(estimate, rgb, xy, z, rng)
            depth_file = f"depth_{i:02d}.png"
            if not cv2.imwrite(str(args.output / depth_file), np.rint(depth * 1000).astype(np.uint16)):
                raise OSError(f"Failed to write {depth_file}")
            record["depth"] = depth_file
            message += f", DepthCov coverage {100*np.count_nonzero(depth)/depth.size:.1f}%"
        print(message, flush=True)
        records.append(record)
    if args.known_cameras:
        frontend = "known-camera diagnostic"
    elif tracker.get("frontend") == "colmap":
        frontend = "batch COLMAP on blurry training RGB"
    else:
        frontend = "ORB-SLAM3"
    report = {
        "source": f"{'EvBlender' if args.evblender_metadata else 'Deblur-NeRF'}/{args.scene.name} synthetic motion blur, {frontend}, DepthCov",
        "intrinsics": intrinsics,
        "depth_scale": 1000,
        "exposure": 0,
        "exposure_protocol": {
            "fps_assumed": None if args.evblender_metadata else args.fps,
            "exposure_fraction_assumed": args.exposure_fraction,
            "source": "evblender_exposure_metadata" if args.evblender_metadata else "synthetic_assumptions",
            "motion_initialization": args.motion_init,
            "generator_translation_limit": args.generator_translation_limit,
            "generator_euler_limit": args.generator_euler_limit,
            "generator_samples": args.generator_samples,
        },
        "tracking_coverage": len(used) / len(train),
        "tracker": tracker,
        "depth_model": str(args.depth_model.resolve()),
        "depth_std": args.depth_std,
        "unused_training_indices": sorted(train - set(used)),
        "orb_map_sizes": dict(maps),
        "orb_states": states,
        "held_out_pose_alignment": {
            **alignment, "uses_only_tracked_training_poses": True,
            "scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
        },
        "frames": records,
    }
    if selection is not None and selection["method"] != "largest_initial_numeric_map":
        report["orb_map_selection"] = selection
    if requested_frames is not None:
        report["training_frame_subset"] = {"method": "explicit_first_seen_subset", "frame_ids": sorted(poses)}
    (args.output / "sequence.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p_track = sub.add_parser("track")
    p_track.add_argument("--orb", required=True, type=Path)
    p_track.add_argument("--vocab", required=True, type=Path)
    p_track.add_argument("--features", type=int, default=3500)
    p_track.add_argument("--fast-threshold", type=int, default=20)
    p_track.add_argument("--min-fast", type=int, default=7)
    p_track.add_argument("--clahe", action="store_true")
    p_track.add_argument("--realtime", action="store_true", help="Pace frame delivery according to input timestamps")
    p_track.add_argument("--feature-image-dir", type=Path,
                         help="Explicit diagnostic feature PNGs by original filename; preparation still uses source RGB")
    p_track.add_argument("--min-wall-interval-ms", type=float,
                         help="Minimum wall-clock gap between delivered frames; preserve sensor timestamps and FPS")
    p_track.add_argument("--orb-diagnostics", action="store_true",
                         help="Also write ORB map-change events and the post-sequence native trajectory")
    p_prepare = sub.add_parser("prepare")
    pose_source = p_prepare.add_mutually_exclusive_group(required=True)
    pose_source.add_argument("--tracks", type=Path)
    pose_source.add_argument("--known-cameras", action="store_true")
    p_prepare.add_argument("--depth-model", required=True, type=Path)
    p_prepare.add_argument("--use-final-orb-poses", action="store_true",
                           help="Use a reset-free --orb-diagnostics capture and re-triangulate tracks at final EuRoC poses")
    p_prepare.add_argument("--depth-std", type=float, default=0.06)
    p_prepare.add_argument("--train-frame-ids", type=int, nargs="+",
                           help="Explicit subset of valid first-seen training frame indices")
    p_prepare.add_argument("--track-timestamps", action="store_true",
                           help="Use native frames.tsv timestamps for original training frames")
    p_prepare.add_argument("--no-depth-cache", action="store_true",
                           help="Compute DepthCov in the mapper instead of preprocessing a full grid")
    p_prepare.add_argument("--exposure-fraction", type=float)
    p_prepare.add_argument("--device", default="cuda")
    p_prepare.add_argument("--motion-init", choices=("adjacent", "small", "generator", "recorded"), default="adjacent",
                           help="Recorded motion uses the EvBlender trajectory as a diagnostic prior")
    p_prepare.add_argument("--generator-translation-limit", type=float)
    p_prepare.add_argument("--generator-euler-limit", type=float,
                           help="Maximum Euler component drawn by the published Blender script, in radians")
    p_prepare.add_argument("--generator-samples", type=int, default=10)
    p_prepare.add_argument("--alignment", choices=("orientation", "positions", "robust_orientation"), default="orientation")
    for command in (p_track, p_prepare):
        command.add_argument("--scene", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--fps", default=30.0, type=float)
        command.add_argument("--evblender-metadata", action="store_true",
                             help="Use EvBlender's recorded exposure times and RGB capture timestamps")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("Use a positive frame rate")
    if args.action == "track" and args.min_wall_interval_ms is not None:
        if not np.isfinite(args.min_wall_interval_ms) or args.min_wall_interval_ms < 0:
            parser.error("--min-wall-interval-ms must be finite and non-negative")
    if args.action == "prepare":
        if args.use_final_orb_poses and args.known_cameras:
            parser.error("--use-final-orb-poses requires --tracks")
        if args.track_timestamps and (args.evblender_metadata or args.known_cameras):
            parser.error("--track-timestamps requires archived ORB tracks on the original 34-view split")
        if args.evblender_metadata:
            if args.exposure_fraction is not None or args.motion_init == "generator":
                parser.error("EvBlender captures use recorded shutter durations and support adjacent, small or recorded motion")
        elif args.exposure_fraction is None or not 0 < args.exposure_fraction <= 1 or args.motion_init == "recorded":
            parser.error("Deblur-NeRF requires an exposure fraction in (0, 1] and does not include recorded motion")
    if args.action == "prepare" and args.motion_init == "generator":
        if (args.generator_samples < 2
                or not all(x is not None and np.isfinite(x) and x > 0 for x in
                           (args.generator_translation_limit, args.generator_euler_limit))):
            parser.error("Generator prior requires at least two shutter samples and positive generator limits")
    (track if args.action == "track" else prepare)(args)


if __name__ == "__main__":
    main()
