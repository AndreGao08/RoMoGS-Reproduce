"""Capture and replay the 34-view Deblur-NeRF ORB front end without reference geometry."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from .protocol import TEST_IDS, TRAIN_IDS


def orb_config(intrinsics, size):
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
Camera.fps: {int(FPS)}
Camera.RGB: 0

ORBextractor.nFeatures: {FEATURES}
ORBextractor.scaleFactor: 1.2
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


VISITS = tuple(range(34)) + tuple(range(32, -1, -1))
FPS = 30.
FEATURES = 4000
FAST_THRESHOLD = 12
MIN_FAST = 5


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def read_inputs(scene, calibration):
    image_dir = scene / "images_1"
    names = [f"{index:03d}.png" for index in range(34)]
    actual = {path.name for path in image_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    if actual != set(names):
        raise ValueError(f"Expected precisely 000.png through 033.png in {image_dir}")
    images = [(image_dir / name).resolve() for name in names]
    if len(set(images)) != 34:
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
    schedule.write_text("".join(f"{i}\t{i / FPS:.9f}\t{images[frame]}\n" for i, frame in enumerate(VISITS)))
    write_json(output / "tracker_config.json", dict(
        features=FEATURES, fast_threshold=FAST_THRESHOLD, min_fast=MIN_FAST,
        clahe=False, min_wall_interval_ms=args.pace_ms, fps_assumed=FPS, orb_camera_fps=FPS,
        timestamp_source="synthetic_forward_reverse_constant_fps", timestamp_pacing=False,
        calibrated_bootstrap_requested=args.calibrated_bootstrap,
        track_all_frames=True, physical_frame_by_visit=VISITS,
    ))
    environment = dict(os.environ, ROMO_ORB_CALIBRATED_BOOTSTRAP=str(int(args.calibrated_bootstrap)))
    command = [args.tracker.resolve(), args.vocabulary.resolve(), config, schedule, output / "orb_poses.tsv",
               output / "orb_landmarks.tsv"]
    command.extend(("--diagnostics", output / "orb_final", "--min-wall-interval-ms", str(args.pace_ms),
                    "--report-loop-events"))
    with (output / "orb.log").open("w") as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)


def materialize(output, images, poses, rows, k, size, tracker):
    """Normalize native poses and triangulate/colorsample only blurred training RGB."""
    from scipy.spatial.transform import Rotation

    from scripts.modp.pose_orb_observations import export_training_observations
    from .orb_frontend_graph import retriangulate_orb
    from .sequence import rgb_image, verify_tracking_only_holdout

    height, width = size
    training_rows = rows[np.isin(rows[:, 0], sorted(TRAIN_IDS))]
    training_rows = training_rows[np.argsort(training_rows[:, 8], kind="stable")]
    _, preferred = np.unique(training_rows[:, [0, 2]], axis=0, return_index=True)
    points = retriangulate_orb(training_rows[preferred], {i: poses[i] for i in sorted(TRAIN_IDS)}, k)
    first = min(TRAIN_IDS)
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

    records, archive = [], {}
    output.mkdir(parents=True)
    previous = None
    for index, image in enumerate(images):
        pose = normalized[index]
        record = dict(timestamp=index / FPS, rgb=str(image), dataset_index=index, c2w=pose.tolist())
        if index in TEST_IDS:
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
        filename = f"landmarks_{index:02d}.npy"
        np.save(output / filename, points_xyzrgb)
        archive[f"xyz_{index}"] = points_xyzrgb[:, :3]
        archive[f"xy_{index}"] = xy.astype(np.float32)
        records.append(dict(record, landmarks=filename))

    doc = dict(source=f"Deblur-NeRF/{images[0].parent.parent.name} synthetic motion blur, ORB-SLAM3",
               intrinsics=k.tolist(), depth_scale=1000, exposure=0,
               exposure_protocol=dict(fps_assumed=FPS, exposure_fraction_assumed=.6, source="synthetic_assumptions",
                                      motion_initialization="adjacent"),
               tracking_coverage=1., tracker=tracker, frames=records,
               orb_test_poses=dict(source="orb", missing_frame_ids=[],
                                   c2w={str(i): normalized[i].tolist() for i in sorted(TEST_IDS)}),
               training_isolation=dict(training_frame_ids=sorted(TRAIN_IDS), held_out_frame_ids=sorted(TEST_IDS),
                                       landmark_observation_frame_ids=sorted(TRAIN_IDS), depth_cache_frame_ids=[],
                                       held_out_rgb_used_by_tracker=True,
                                       geometry_source="retriangulated_from_training_observations_in_ORB_pose_gauge"))
    verify_tracking_only_holdout(doc, output)
    export_training_observations(output / "orb-reprojection-observations.npz", archive)
    (output / "sequence.json").write_text(json.dumps(doc, indent=2) + "\n")


def replay(raw, output, images, k, size, solver):
    from .orb_frontend_graph import read_capture, solve_two_pass

    output.mkdir(parents=True, exist_ok=True)
    poses, visits, ba_rows, rows = read_capture(raw, images, VISITS, k, FPS)
    after, metrics = solve_two_pass(poses, ba_rows, k, output / "ba", solver)
    tracker = json.loads((raw / "tracker_config.json").read_text())
    tracker.update(frontend_geometry="pure_orb_forward_reverse_two_pass_global_ba",
                   source_capture=str(raw.resolve()), geometry_optimization=metrics["optimization"],
                   physical_pose_visits=visits)
    (output / "trajectory.json").write_text(json.dumps(
        dict(source=str(raw.resolve()), visits=visits, c2w={i: pose.tolist() for i, pose in after.items()}, **metrics),
        indent=2) + "\n")
    materialize(output / "input", images, after, rows, k, size, tracker)
    print(output / "input" / "sequence.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("capture", "replay", "run"):
        command = commands.add_parser(action)
        command.add_argument("--scene", type=Path, required=True, help="Scene dir containing images_1")
        command.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parents[1] / "configs/deblurnerf-intrinsics.json",
                             help="Calibration JSON containing width, height and intrinsics [fx, fy, cx, cy]")
        command.add_argument("--output", type=Path, required=True)
        if action != "replay":
            command.add_argument("--tracker", type=Path, required=True)
            command.add_argument("--vocabulary", type=Path, required=True)
            command.add_argument("--pace-ms", type=float, default=500)
            command.add_argument("--calibrated-bootstrap", action=argparse.BooleanOptionalAction, default=True)
        if action != "capture":
            command.add_argument("--solver", type=Path, required=True)
        if action == "replay":
            command.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    images, k, height, width = read_inputs(args.scene.resolve(), args.calibration)
    if args.command == "run":
        args.output.mkdir(parents=True)
        raw, result = args.output / "capture", args.output
    elif args.command == "capture":
        raw = args.output
    else:
        raw, result = args.capture, args.output
    if args.command != "replay":
        capture(raw, images, k, (height, width), args)
    if args.command != "capture":
        replay(raw, result, images, k, (height, width), args.solver)


if __name__ == "__main__":
    main()
