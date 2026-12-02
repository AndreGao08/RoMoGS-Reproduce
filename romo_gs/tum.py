"""Prepare TUM-format RGB sequences and audit online reconstruction and tracking."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from .deblurnerf import estimate_similarity, orb_config, read_orb
from .render import render
from .run import Metrics, average
from .sequence import Sequence, rows, tum_trajectory


# Calibrated color cameras from the TUM RGB-D dataset file-format documentation.
CALIBRATION = {
    1: ([517.3, 516.5, 318.6, 255.3], [.2624, -.9531, -.0054, .0026, 1.1633]),
    2: ([520.9, 521.0, 325.1, 249.7], [.2312, -.7849, -.0033, -.0001, .9172]),
    3: ([535.4, 539.2, 320.1, 247.6], [0., 0., 0., 0., 0.]),
}


def prepare(args):
    entries = rows(args.scene / "rgb.txt")[::args.stride]
    if args.max_frames:
        entries = entries[:args.max_frames]
    if len(entries) < 3:
        raise ValueError("Expected at least three RGB frames")
    if args.calibration is None:
        intrinsics, distortion = CALIBRATION[args.camera]
        dataset = "TUM"
    else:
        calibration = np.loadtxt(args.calibration).reshape(-1)
        if calibration.shape != (4,) or not np.isfinite(calibration).all() or (calibration[:2] <= 0).any():
            raise ValueError("Expected four finite pinhole parameters fx fy cx cy with positive focal lengths")
        intrinsics, distortion = calibration.tolist(), [0.] * 5
        dataset = "TUM-format"
    camera = np.array([[intrinsics[0], 0, intrinsics[2]], [0, intrinsics[1], intrinsics[3]], [0, 0, 1]])
    parameters = np.asarray(distortion)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "rgb").mkdir()
    first = cv2.imread(str(args.scene / entries[0][1]))
    if first is None:
        raise OSError(f"Could not read {args.scene / entries[0][1]}")
    height, width = first.shape[:2]
    if parameters.any():
        size = (width, height)
        proper, _ = cv2.getOptimalNewCameraMatrix(camera, parameters, size, 0, size)
        xy_map = cv2.initUndistortRectifyMap(camera, parameters, None, proper, size, cv2.CV_16SC2)
        intrinsics = [float(proper[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))]
    schedule, filenames = [], []
    for i, (timestamp, filename) in enumerate(entries):
        path = args.scene / filename
        rgb = cv2.imread(str(path))
        if rgb is None or rgb.shape[:2] != (height, width):
            raise ValueError(f"Invalid RGB frame {path}")
        if parameters.any():
            rgb = cv2.remap(rgb, *xy_map, cv2.INTER_LINEAR)
            path = args.output / "rgb" / f"{i:06d}.png"
            if not cv2.imwrite(str(path), rgb):
                raise OSError(f"Could not write {path}")
        filenames.append(path)
        schedule.append(f"{i}\t{timestamp}\t{path.resolve()}\n")
    script = args.output / "frames.tsv"
    script.write_text("".join(schedule))
    config = args.output / "camera.yaml"
    fps = 1 / np.median(np.diff([float(row[0]) for row in entries]))
    config.write_text(orb_config(intrinsics, (height, width), fps, 3000, 16, 5))
    tracking = args.tracks or args.output
    if args.tracks is None:
        outputs = [tracking / "orb_poses.tsv", tracking / "orb_landmarks.tsv"]
        diagnostics = ["--diagnostics", str(tracking / "orb_final")] if args.orb_diagnostics else []
        pacing = ["--realtime"] if args.realtime else []
        with (tracking / "orb.log").open("w") as log:
            subprocess.run([str(args.orb.resolve()), str(args.vocab.resolve()), str(config),
                            str(script), *map(str, outputs), *diagnostics, *pacing],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    poses, points, counts, states = read_orb(tracking, range(len(entries)))
    if args.tracks is not None:
        capture = rows(tracking / "orb_poses.tsv")
        if len(states) != len(entries) or any(abs(float(r[1]) - float(entries[int(r[0])][0])) > 1e-6 for r in capture):
            raise ValueError("The captured trajectory timestamps do not match the selected RGB frames")
    first_id = min(poses)
    origin = poses[first_id][:3, 3].copy()
    depth = ((points[points[:, 0] == first_id, 2:5] - origin) @ poses[first_id][:3, :3])[:, 2]
    unit = np.median(depth[depth > 0]) / 2
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("ORB map did not supply a valid scale")
    frames = []
    point_frames, starts = np.unique(points[:, 0], return_index=True)
    frame_points = dict(zip(point_frames.astype(int), np.split(points, starts[1:])))
    for i, pose in sorted(poses.items()):
        observations = frame_points.get(i, points[:0])
        xyz = (observations[:, 2:5] - origin) / unit
        pixel = observations[:, 5:7]
        pose[:3, 3] = (pose[:3, 3] - origin) / unit
        z = ((xyz - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        valid = ((z > 0.03) & (z < 60) & (pixel[:, 0] >= 0) & (pixel[:, 0] < width)
                 & (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
        x = np.rint(pixel[valid, 0]).astype(int).clip(0, width - 1)
        y = np.rint(pixel[valid, 1]).astype(int).clip(0, height - 1)
        rgb = cv2.imread(str(filenames[i]))[y, x, ::-1] / 255
        sparse = f"landmarks_{i:06d}.npy"
        np.save(args.output / sparse, np.c_[xyz[valid], rgb, 2.5 * z[valid] / intrinsics[0]].astype(np.float32))
        frames.append(dict(timestamp=float(entries[i][0]), dataset_index=i * args.stride,
                           rgb=str(filenames[i].resolve()), split="train", c2w=pose.tolist(), landmarks=sparse))
    source = f"{dataset}/{args.scene.name}, monocular RGB and ORB-SLAM3"
    manifest = dict(source=source, intrinsics=intrinsics, exposure=args.exposure_ms / 1000, frames=frames,
                    input_frames=len(entries), stride=args.stride, orb_map_sizes=dict(counts),
                    orb_tracking_directory=str(tracking.resolve()))
    events = tracking / "orb_final.events.tsv"
    if events.is_file():
        manifest["orb_map_change_indices"] = [int(event[0]) * args.stride for event in rows(events)]
    (args.output / "sequence.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"{source}: {len(frames)}/{len(entries)} poses", flush=True)


def pose_audit(run, truth_file, time):
    data = tum_trajectory(truth_file)
    pos = np.searchsorted(data[:, 0], time).clip(1, len(data) - 1)
    close = ((time >= data[0, 0]) & (time <= data[-1, 0])
             & (np.minimum(np.abs(time - data[pos, 0]), np.abs(time - data[pos - 1, 0])) <= .03))
    if close.sum() < 3:
        raise ValueError("Insufficient time-synchronized ground truth to align the trajectories")
    truth = np.tile(np.eye(4), (int(close.sum()), 1, 1))
    truth[:, :3, :3] = Slerp(data[:, 0], Rotation.from_quat(data[:, 4:]))(time[close]).as_matrix()
    for axis in range(3):
        truth[:, axis, 3] = np.interp(time[close], data[:, 0], data[:, axis + 1])
    report = {}
    for name in ("input", "refined"):
        records = np.loadtxt(run / f"{name}.tum", ndmin=2)
        if len(records) != len(time) or not np.allclose(records[:, 0], time, rtol=0, atol=1e-6):
            raise ValueError(f"{name} pose timestamps do not match the mapping history")
        poses = np.tile(np.eye(4), (len(truth), 1, 1))
        poses[:, :3, :3] = Rotation.from_quat(records[close, 4:]).as_matrix()
        poses[:, :3, 3] = records[close, 1:4]
        _, _, _, report[name] = estimate_similarity(poses, truth, "positions")
    return {"synchronized_frames": len(truth), **report}


@torch.inference_mode()
def audit(args):
    config = json.loads((args.run / "config.json").read_text())
    sequence = Sequence.manifest(Path(config["manifest"]))
    history = [json.loads(line) for line in (args.run / "history.jsonl").read_text().splitlines()]
    refined = np.loadtxt(args.run / "refined.tum", ndmin=2)
    time = np.array([row["timestamp"] for row in history])
    poses = pose_audit(args.run, args.groundtruth, time)
    orientation = Rotation.from_quat(refined[:, 4:]).as_matrix()
    checkpoint = torch.load(args.run / "map.pt", map_location=args.device, weights_only=True)
    metrics = Metrics(config["lpips"], args.device)
    by_index = {row["dataset_index"]: i for i, row in enumerate(history)}
    requested = list(by_index) if args.view_indices is None else json.loads(args.view_indices.read_text())
    if (not isinstance(requested, list) or not requested or
            any(type(index) is not int or index not in by_index for index in requested) or
            len(set(requested)) != len(requested)):
        raise ValueError("Expected a JSON list of distinct dataset indices present in the mapping history")
    view_indices = requested[::args.stride]
    images = []
    for index in view_indices:
        i = by_index[index]
        row = history[i]
        obs = sequence.load(row["index"], config["width"], args.device)
        cam = replace(obs.camera, rotation=obs.camera.rotation.new_tensor(orientation[i]),
                      center=obs.camera.center.new_tensor(refined[i, 1:4]),
                      antialias=config.get("antialias", False))
        projection = render(checkpoint["theta"], cam, "sharp", color_transfer=config["color_transfer"],
                            backend=config["backend"], native_sh0=config.get("native_sh0", False))
        images.append(metrics.measure(projection.rgb, obs.rgb))
    value = {"pose_alignment": poses, "evaluated_training_views": len(images), "evaluation_stride": args.stride,
             "dataset_indices": view_indices, "training_rgb_as_reference": average(images)}
    output = args.output or args.run / "tum_audit.json"
    output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(value, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    build = cmd.add_parser("prepare")
    build.add_argument("--scene", type=Path, required=True)
    calibration = build.add_mutually_exclusive_group(required=True)
    calibration.add_argument("--camera", type=int, choices=tuple(CALIBRATION))
    calibration.add_argument("--calibration", type=Path, help="Pinhole calibration file for already undistorted RGB")
    tracker = build.add_mutually_exclusive_group(required=True)
    tracker.add_argument("--orb", type=Path)
    tracker.add_argument("--tracks", type=Path, help="Use an existing causal ORB capture of the same RGB frames")
    build.add_argument("--vocab", type=Path)
    build.add_argument("--orb-diagnostics", action="store_true")
    build.add_argument("--realtime", action="store_true", help="Pace frame delivery using the RGB timestamps")
    build.add_argument("--exposure-ms", type=float, default=0.0)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--max-frames", type=int, default=0)
    check = cmd.add_parser("audit")
    check.add_argument("--run", type=Path, required=True)
    check.add_argument("--groundtruth", type=Path, required=True)
    check.add_argument("--device", default="cuda")
    check.add_argument("--view-indices", type=Path, help="Measure the dataset frame indices in this JSON list")
    check.add_argument("--output", type=Path)
    for parser in (build, check):
        parser.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.stride < 1 or getattr(args, "max_frames", 0) < 0:
        p.error("Expected positive stride and non-negative frame limit")
    if args.action == "prepare":
        if args.orb is not None and args.vocab is None:
            p.error("ORB tracking requires --vocab")
        if not np.isfinite(args.exposure_ms) or args.exposure_ms < 0:
            p.error("Expected a finite non-negative exposure time")
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    (prepare if args.action == "prepare" else audit)(args)


if __name__ == "__main__":
    main()
