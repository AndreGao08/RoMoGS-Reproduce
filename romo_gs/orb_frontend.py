"""Capture and replay the 34-view Deblur-NeRF ORB front end without reference geometry."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .protocol import FRAME_COUNT, TEST_IDS, TRAIN_IDS

FPS = 30.
FEATURES = 4000
FAST_THRESHOLD = 12
MIN_FAST = 5


def orb_config(intrinsics, size, *, fps=None, features=FEATURES, scale_factor=1.2):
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
Camera.fps: {int(FPS if fps is None else fps)}
Camera.RGB: 0

ORBextractor.nFeatures: {features}
ORBextractor.scaleFactor: {scale_factor}
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: {FAST_THRESHOLD}
ORBextractor.minThFAST: {MIN_FAST}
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


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def read_inputs(scene, calibration):
    image_dir = scene / "images_1"
    names = [f"{index:03d}.png" for index in range(FRAME_COUNT)]
    actual = {path.name for path in image_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    if actual != set(names):
        raise ValueError(f"Expected precisely 000.png through 033.png in {image_dir}")
    images = [(image_dir / name).resolve() for name in names]
    if len(set(images)) != FRAME_COUNT:
        raise ValueError("Each physical frame must resolve to a unique image path")
    with Image.open(images[min(TRAIN_IDS)]) as first:
        width, height = first.size
    data = json.loads(calibration.read_text())
    if (data["width"], data["height"]) != (width, height):
        raise ValueError("Calibration and input image dimensions differ")
    k = np.asarray(data["intrinsics"], dtype=float)
    if k.shape != (4,) or not np.isfinite(k).all() or np.any(k[:2] <= 0):
        raise ValueError("Expected four finite intrinsics (fx, fy, cx, cy) with positive focal lengths")
    return images, k, height, width


def capture(output, images, k, size, args):
    if len(images) != FRAME_COUNT:
        raise ValueError("Expected 34 input frames")
    if not math.isfinite(args.pace_ms) or args.pace_ms < 0:
        raise ValueError("--pace-ms must be finite and nonnegative")
    for path in images:
        with Image.open(path) as image:
            if image.size != size[::-1]:
                raise ValueError(f"Capture image {path} does not match the native calibration size")
    output.mkdir(parents=True)
    config = output / "camera.yaml"
    config.write_text(orb_config(k, size))
    schedule = output / "frames.tsv"
    schedule.write_text("".join(f"{i}\t{i / FPS:.9f}\t{image}\n" for i, image in enumerate(images)))
    write_json(output / "tracker_config.json", dict(
        features=FEATURES, fast_threshold=FAST_THRESHOLD, min_fast=MIN_FAST,
        clahe=False, min_wall_interval_ms=args.pace_ms, fps_assumed=FPS, orb_camera_fps=FPS,
        timestamp_source="synthetic_constant_fps", timestamp_pacing=False,
        calibrated_bootstrap_requested=args.calibrated_bootstrap,
        track_all_frames=True, physical_frame_by_visit=list(range(FRAME_COUNT)),
    ))
    environment = dict(os.environ, ROMO_ORB_CALIBRATED_BOOTSTRAP=str(int(args.calibrated_bootstrap)))
    command = [args.tracker.resolve(), args.vocabulary.resolve(), config, schedule, output / "orb_poses.tsv",
               output / "orb_landmarks.tsv"]
    command.extend(("--diagnostics", output / "orb_final", "--min-wall-interval-ms", str(args.pace_ms),
                    "--report-loop-events"))
    with (output / "orb.log").open("w") as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)


def read_euroc_poses(path, schedule):
    ids = np.array(list(schedule))
    seconds = np.array(list(schedule.values()))
    trace = np.loadtxt(path, ndmin=2)
    if (not len(trace) or trace.shape[1] != 8 or not np.isfinite(trace).all()
            or np.any(np.linalg.norm(trace[:, 4:], axis=1) < 1e-9)):
        raise ValueError("Invalid EuRoC pose export")
    tolerance = max(2e-9, 4 * np.spacing(np.abs(seconds).max()))
    poses = {}
    for timestamp, *values in trace:
        matched = ids[np.isclose(seconds, timestamp * 1e-9, rtol=0, atol=tolerance)]
        if len(matched) != 1 or int(matched[0]) in poses:
            raise ValueError("EuRoC timestamp does not identify one unique input frame")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
        pose[:3, 3] = values[:3]
        poses[int(matched[0])] = pose
    return poses


def retriangulate_orb(rows, poses, intrinsics):
    """Triangulate shared ORB landmark IDs in the exported trajectory's gauge."""
    fx, fy, cx, cy = intrinsics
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
                landmarks.append([row[0], *point[:3], *row[6:8]])
    table = np.asarray(landmarks)
    if not len(table) or set(table[:, 0]) != set(poses):
        raise ValueError("Missing consistent multi-view landmarks for an exported camera")
    return table


def read_schedule(raw, images):
    frames = [line.split("\t", 2) for line in (raw / "frames.tsv").read_text().splitlines()]
    if len(frames) != FRAME_COUNT or len(images) != FRAME_COUNT:
        raise ValueError("Expected one native forward visit per physical input image")
    schedule = {}
    for i, (frame_id, stamp, path) in enumerate(frames):
        if int(frame_id) != i or Path(path).resolve() != images[i]:
            raise ValueError(f"Capture frame {i} does not match the forward image sequence")
        seconds = float(stamp)
        if not math.isclose(seconds, i / FPS, abs_tol=2e-9, rel_tol=0):
            raise ValueError("Expected a monotonic 30 Hz capture schedule")
        schedule[i] = seconds
    return schedule


def training_geometry(rows, poses, train, k):
    """Triangulate from blurred views and put landmarks and camera centers in the same gauge."""
    training_rows = rows[np.isin(rows[:, 0], train)]
    training_rows = training_rows[np.argsort(training_rows[:, 8], kind="stable")]
    _, preferred = np.unique(training_rows[:, [0, 2]], axis=0, return_index=True)
    points = retriangulate_orb(training_rows[preferred], {i: poses[i] for i in train}, k)
    first = min(train)
    pivot = poses[first][:3, 3].copy()
    initial_depth = (points[points[:, 0] == first, 1:4] - pivot) @ poses[first][:3, 2]
    positive = initial_depth[initial_depth > 0]
    if not len(positive):
        raise ValueError("No positive landmark depth in the first training frame")
    units = float(np.median(positive) / 2)
    normalized = {index: pose.copy() for index, pose in poses.items()}
    for pose in normalized.values():
        pose[:3, 3] = (pose[:3, 3] - pivot) / units
    points[:, 1:4] = (points[:, 1:4] - pivot) / units
    return normalized, points


def prepare(raw, output, images, k, size):
    """Read the native trajectory and write mapper inputs in a common training gauge."""
    from .sequence import rgb_image, verify_tracking_only_holdout

    schedule = read_schedule(raw, images)
    poses = read_euroc_poses(raw / "orb_final.euroc", schedule)
    keyframes = read_euroc_poses(raw / "orb_final.keyframes.euroc", schedule)
    # ORB writes frame poses relative to its first keyframe, and keyframes in map coordinates.
    origin = np.linalg.inv(next(iter(keyframes.values())))
    fallback = sorted(keyframes.keys() - poses.keys())
    poses.update({i: origin @ keyframes[i] for i in fallback})
    rows = np.loadtxt(raw / "orb_final.tracks.tsv", ndmin=2)
    if rows.shape[1] != 9 or not np.isfinite(rows).all() or not np.isin(rows[:, 0], list(schedule)).all():
        raise ValueError("Invalid native landmark tracks")
    train = sorted(set(TRAIN_IDS) & poses.keys() & set(rows[:, 0]))
    test = sorted(set(TEST_IDS) & poses.keys())
    if len(train) < 3 or not test:
        raise ValueError("Insufficient native training or test coverage")
    physical = sorted(train + test)
    slots = {frame: slot for slot, frame in enumerate(physical)}
    height, width = size
    normalized, points = training_geometry(rows, poses, train, k)

    records = []
    output.mkdir(parents=True)
    previous = None
    for slot, index in enumerate(physical):
        image = images[index]
        pose = normalized[index]
        record = dict(timestamp=schedule[index], rgb=str(image), dataset_index=slot,
                      physical_dataset_index=index, c2w=pose.tolist())
        if index in test:
            records.append(dict(record, split="test", reference=str(image), exposure=0.))
            continue
        record.update(split="train", exposure=.6 / FPS)
        if previous is None:
            record.update(velocity=[.03, 0., 0.], angular=[0., .03, 0.])
        else:
            old = normalized[previous]
            dt = (index - previous) / FPS
            velocity = pose[:3, :3].T @ (pose[:3, 3] - old[:3, 3]) / dt
            angular = Rotation.from_matrix(old[:3, :3].T @ pose[:3, :3]).as_rotvec() / dt
            record.update(velocity=velocity.tolist(), angular=angular.tolist())
        previous = index
        view = points[points[:, 0] == index]
        xyz, xy = view[:, 1:4], view[:, 4:6]
        z = ((xyz - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        good = ((z > .03) & (z < 60) & np.isfinite(xy).all(1)
                & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
        xyz, xy, z = xyz[good], xy[good], z[good]
        if not len(xyz):
            raise ValueError(f"No usable training landmarks for frame {index}")
        pixels = np.rint(xy).astype(int).clip(0, [width - 1, height - 1])
        rgb = rgb_image(image)
        if rgb.shape[:2] != size:
            raise ValueError(f"Training image {image} does not match the native calibration size")
        colors = rgb[pixels[:, 1], pixels[:, 0]] / 255
        points_xyzrgb = np.c_[xyz, colors, 2.5 * z / k[0]].astype(np.float32)
        filename = f"landmarks_{slot:02d}.npy"
        np.save(output / filename, points_xyzrgb)
        records.append(dict(record, landmarks=filename))

    doc = dict(source=f"Deblur-NeRF/{images[0].parent.parent.name} synthetic motion blur, ORB-SLAM3",
               intrinsics=k.tolist(), depth_scale=1000, exposure=0,
               exposure_protocol=dict(fps_assumed=FPS, exposure_fraction_assumed=.6, source="synthetic_assumptions",
                                      motion_initialization="adjacent"),
               physical_dataset_indices=physical, physical_train_ids=train, physical_test_ids=test,
               tracking_coverage=len(physical) / FRAME_COUNT, frames=records,
               tracker=dict(track_all_frames=True, forward_capture=str(raw.resolve()), schedule=list(schedule),
                            native_keyframe_fallback_ids=[i for i in fallback if i in slots],
                            missing_train_ids=sorted(set(TRAIN_IDS) - set(train)),
                            missing_test_ids=sorted(set(TEST_IDS) - set(test))),
               orb_test_poses=dict(source="orb", missing_frame_ids=sorted(set(TEST_IDS) - set(test)),
                                   c2w={str(slots[i]): normalized[i].tolist() for i in test}),
               training_isolation=dict(training_frame_ids=[slots[i] for i in train],
                                       held_out_frame_ids=[slots[i] for i in test],
                                       landmark_observation_frame_ids=[slots[i] for i in train],
                                       depth_cache_frame_ids=[], held_out_rgb_used_by_tracker=True,
                                       geometry_source="retriangulated_from_training_observations_in_ORB_pose_gauge"))
    verify_tracking_only_holdout(doc, output)
    write_json(output / "sequence.json", doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("capture", "prepare", "run"):
        command = commands.add_parser(action)
        command.add_argument("--scene", type=Path, required=True, help="Scene dir containing images_1")
        command.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parents[1] / "configs/deblurnerf-intrinsics.json",
                             help="Calibration JSON containing width, height and intrinsics [fx, fy, cx, cy]")
        command.add_argument("--output", type=Path, required=True)
        if action != "prepare":
            command.add_argument("--tracker", type=Path, required=True)
            command.add_argument("--vocabulary", type=Path, required=True)
            command.add_argument("--pace-ms", type=float, default=500)
            command.add_argument("--calibrated-bootstrap", action=argparse.BooleanOptionalAction, default=True)
        if action == "prepare":
            command.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    images, k, height, width = read_inputs(args.scene.resolve(), args.calibration)
    raw = args.output / "capture" if args.command == "run" else args.output
    if args.command == "prepare":
        raw = args.capture
    else:
        capture(raw, images, k, (height, width), args)
    if args.command != "capture":
        prepare(raw, args.output / "input", images, k, (height, width))
        print(args.output / "input/sequence.json")


if __name__ == "__main__":
    main()
