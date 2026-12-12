"""Paired ODE training on the blurred Gen3 prefix. Only score sharp views after freezing the map."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import yaml

from romo_gs.cuda_renderer import extension
from romo_gs.frozen_map import load_model, render_model
from romo_gs.geometry import Camera
from romo_gs.mapping_io import COLOR_TRANSFER, write_json
from romo_gs.metrics import Metrics, average
from romo_gs.ode import ODEConfig
from romo_gs.offline_ode import train
from romo_gs.orb_frontend import orb_config
from romo_gs.pose_accuracy import fit_training, llff_cameras, llff_truth
from romo_gs.sequence import Sequence, rgb_image

ROOT = Path(__file__).resolve().parents[1]


def inputs(scene):
    with np.load(scene / "images_1/timestamps.npz") as times:
        start, end = times["timestamps_start"], times["timestamps_end"]
    blurred = (start >= 0) & (end > start)
    n = int(blurred.sum())
    if (not 3 <= n < len(start) or not blurred[:n].all() or
            not ((start[n:] == -1) & (end[n:] == -1)).all()):
        raise ValueError("Expected a blurred prefix followed by untimed sharp views")
    intervals = np.stack((start[:n], end[:n]), axis=1).astype(float) * 1e-6
    if not (np.diff(intervals.mean(1)) > 0).all():
        raise ValueError("Shutter midpoints must increase")
    images = [scene / f"images_1/{i:02d}.png" for i in range(n)]

    def calibration(folder):
        cam = yaml.safe_load((folder / "K.yaml").read_text())["cam0"]
        if cam["camera_model"] != "pinhole":
            raise ValueError("Expected pinhole intrinsics")
        return tuple(cam["resolution"]), np.array(cam["intrinsics"])

    resolution, k = calibration(scene)
    with Image.open(images[0]) as im:
        size = im.size
    if size != resolution:
        # Handheld 10 ms speed1 includes the pre-crop calibration. Check
        # both sibling calibrations before applying the principal-point shift.
        a, b = (calibration(scene.parent / other) for other in ("speed2", "speed3"))
        if not (scene.name == "speed1" and a[0] == b[0] == size and np.allclose(a[1], b[1])
                and np.allclose(k - a[1], [0, 0, 87, 49])):
            raise ValueError("Image dimensions do not match the calibrated crop")
        k = a[1]
    return images, intervals, k, size, list(range(n, len(start)))


def track(raw, images, times, k, size):
    fps = max(1, round(1 / np.median(np.diff(times))))
    config = orb_config(k, size[::-1], fps=fps)
    schedule = "".join(f"{i}\t{t:.9f}\t{im}\n" for i, (im, t) in enumerate(zip(images, times)))
    settings, frames = raw / "camera.yaml", raw / "frames.tsv"
    if raw.exists():
        if frames.read_text() != schedule or settings.read_text() != config:
            raise ValueError("Capture does not match the training images, timestamps or intrinsics")
        return
    raw.mkdir(parents=True)
    settings.write_text(config)
    frames.write_text(schedule)
    vendor = Path(os.environ.get("ROMO_VENDOR_DIR", ROOT / "third_party")).resolve()
    cmd = [ROOT / "build/orb/romo_orb", vendor / "ORB_SLAM3/Vocabulary/ORBvoc.txt", settings, frames,
           raw / "orb_poses.tsv", raw / "orb_landmarks.tsv", "--stream", "--min-wall-interval-ms", "85"]
    with (raw / "orb.log").open("w") as log:
        subprocess.run(cmd, cwd=raw, input=b"1"*len(images), stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, ROMO_ORB_CALIBRATED_BOOTSTRAP="1"))


def orb_samples(raw, images, times, k, size):
    track(raw, images, times, k, size)
    poses = (raw / "orb_poses.tsv").read_text().splitlines()
    points = np.loadtxt(raw / "orb_landmarks.tsv", ndmin=2)
    if len(poses) != len(images) or points.shape[1] != 7 or not np.isfinite(points).all():
        raise ValueError("Incomplete ORB capture")
    map_id = None
    for i, line in enumerate(poses):
        row = np.fromstring(line, sep=" ")
        if (len(row) not in (4, 11) or row[0] != i or not np.isfinite(row).all()
                or abs(row[1] - times[i]) > 1e-8):
            raise ValueError(f"Invalid ORB packet at frame {i}")
        if map_id is not None and (row[2] in (0, 1, 4) or (row[3] >= 0 and row[3] != map_id)):
            raise ValueError(f"ORB map reset at {i}. Independent coordinate frames cannot be combined.")
        if row[2] != 2:
            continue
        map_id = row[3]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(row[7:]).as_matrix()
        pose[:3, 3] = row[4:7]
        pts = points[points[:, 0] == i]
        if not (pts[:, 1] == map_id).all():
            raise ValueError("Unexpected landmark map")
        yield i, pose, pts[:, 2:5], pts[:, 5:]


def uslam_samples(scene, images, k):
    """Use released training poses unchanged. Only the sparse points need triangulation."""
    rows = np.load(scene / "uslam_poses_bounds.npy", mmap_mode="r", allow_pickle=False)
    poses = llff_cameras(rows[:len(images)], len(images))
    fx, fy, cx, cy = k
    projection = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) @ np.linalg.inv(poses)[:, :3]
    sift, matcher = cv2.SIFT_create(contrastThreshold=.01), cv2.BFMatcher()

    def matches(a, b):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2)
                if m.distance < .8*n.distance}

    # Triangulate once per adjacent pair. Each observation supplies its own color.
    observations = [[] for _ in images]
    previous = None
    for j, path in enumerate(images):
        points, desc = sift.detectAndCompute(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), None)
        uv = np.array([p.pt for p in points])
        last, previous = previous, (uv, desc)
        if last is None or min(len(uv), len(last[0])) < 2:
            continue
        xy, other = last
        reverse = matches(desc, other)
        pairs = [(a, b) for a, b in matches(other, desc).items() if reverse.get(b) == a]
        if not pairs:
            continue
        i = j - 1
        a, b = np.array(pairs).T
        h = cv2.triangulatePoints(projection[i], projection[j], xy[a].T, uv[b].T).T
        valid = np.abs(h[:, 3]) > 1e-10
        h = h[valid] / h[valid, 3:]
        rays = h[:, :3] - poses[[i, j], None, :3, 3]
        rays /= np.linalg.norm(rays, axis=2, keepdims=True).clip(1e-10)
        keep = (rays[0]*rays[1]).sum(1) < np.cos(np.deg2rad(1))
        views = ((i, xy[a][valid]), (j, uv[b][valid]))
        for index, target in views:
            p = h @ projection[index].T
            pixel = p[:, :2] / p[:, 2:].clip(.02)
            near, far = rows[index, -2:]
            keep &= (p[:, 2] > near) & (p[:, 2] < far) & (np.linalg.norm(pixel-target, axis=1) <= 5.)
        for index, target in views:
            observations[index].append(np.c_[h[keep, :3], target[keep]])
    for i, points in enumerate(observations):
        data = np.concatenate(points) if points else np.empty((0, 5))
        yield i, poses[i], data[:, :3], data[:, 3:]


def prepare(scene, dest, raw=None):
    images, intervals, k, size, held_out = inputs(scene)
    times = intervals.mean(1)
    samples = orb_samples(raw, images, times, k, size) if raw else uslam_samples(scene, images, k)
    records = []
    dest.mkdir()
    for i, pose, xyz, uv in samples:
        z = (xyz - pose[:3, 3]) @ pose[:3, 2]
        keep = (z > .02) & (uv >= 0).all(1) & (uv < size).all(1)
        if raw and not keep.any():
            continue
        rgb = rgb_image(images[i])
        if rgb.shape[1::-1] != size:
            raise ValueError("Inconsistent image sizes")
        x, y = uv[keep].round().astype(int).clip(0, np.array(size)-1).T
        filename = f"points-{i}.npy"
        np.save(dest / filename, np.c_[xyz[keep], rgb[y, x]/255., 2.5*z[keep]/k[0]].astype(np.float32))
        records.append(dict(split="train", dataset_index=len(records), physical_dataset_index=i,
                            timestamp=times[i], exposure=intervals[i, 1]-intervals[i, 0], rgb=str(images[i]),
                            c2w=pose.tolist(), landmarks=filename))
    if len(records) < 3:
        raise ValueError("Too few poses to estimate a training alignment")
    manifest = dest / "sequence.json"
    source = "Gen3 direct ORB" if raw else "Gen3 UltimateSLAM"
    write_json(manifest, dict(frames=records, intrinsics=k.tolist(), source=source))
    return Sequence(dest, records, k, 0., 1., source), manifest, held_out, size


@torch.no_grad()
def evaluate(scene, run, sequence, held_out, size, metrics):
    """Fit one similarity using training cameras only. Never optimize a held-out pose."""
    training = [r["physical_dataset_index"] for r in sequence.records]
    truth = llff_truth(scene / "poses_bounds.npy", count=held_out[-1]+1)
    cameras = json.loads((run / "tracked_info.json").read_text())["cameras"]
    if [c["uid"] for c in cameras] != list(sequence.train_ids):
        raise ValueError("Expected a saved pose for every training camera in order")
    estimate = np.linalg.inv([r["pose"] for r in cameras])
    try:
        scale, rotation, shift = fit_training(estimate, truth[training])
    except ValueError as error:
        # A tracker can retain its map ID even when the trajectory is inconsistent.
        # Mark this arm as unscorable and still evaluate the other renderer.
        return dict(alignment_error=str(error), mean=None, views={})
    model = load_model(run, "cuda")
    tensor = model[0].new_tensor
    zero = tensor([0., 0., 0.])
    scores = []
    for i in held_out:
        basis = rotation.T @ truth[i, :3, :3]
        center = (truth[i, :3, 3] - shift) @ rotation / scale
        view = Camera(tensor(sequence.intrinsics), tensor(basis), tensor(center), zero, zero, 0., *size[::-1], True)
        prediction = render_model(model, view, COLOR_TRANSFER)
        target = tensor(rgb_image(scene / f"images_1/{i:02d}.png"))/255
        scores.append(metrics.measure(prediction, target))
    return dict(mean=average(scores), views=dict(zip(held_out, scores)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Gen3 speed directory")
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--orb", action="store_true", help="Track the blurred prefix with ORB instead of UltimateSLAM")
    source.add_argument("--capture", type=Path, help="Replay a matching training-only ORB capture")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--ode-stateful", action="store_true", help="Use the original state-conditioned field")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    scene, output = args.scene.resolve(), args.output.resolve()
    if args.steps < 2:
        parser.error("Expected at least two training steps")
    if args.capture and not args.capture.is_dir():
        parser.error("No existing ORB capture at the requested path")
    output.mkdir(parents=True)
    raw = output / "capture" if args.orb else args.capture
    sequence, manifest, test, size = prepare(scene, output/"input", raw.resolve() if raw else None)
    extension()
    metrics = Metrics("cuda")
    records = sequence.records
    results = dict(scene="/".join(scene.parts[-3:]), source=sequence.source, steps=args.steps, seed=7,
                   ode_stateful=args.ode_stateful,
                   train=[r["physical_dataset_index"] for r in records], test=test,
                   exposure_ms=[r["exposure"]*1000 for r in records],
                   intrinsics=sequence.intrinsics.tolist(), resolution=size,
                   manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    for label in ("midpoint", "layered"):
        with TemporaryDirectory(dir=output) as tmp:
            run = Path(tmp)/"map"
            torch.cuda.synchronize()
            cfg = ODEConfig(ode_midpoint=label == "midpoint", ode_stateful=args.ode_stateful)
            stats = train(sequence, manifest, run, cfg, seed=7,
                          iterations=args.steps, sh_degree=3, base_velocity="zero", pose_lr=None, pose_rot_lr=.0005,
                          max_gaussians=300000, densify_grad_threshold=.0002)
            scores = evaluate(scene, run, sequence, test, size, metrics)
            results[label] = dict(seconds=stats["mapping_seconds"], initial=stats["initial_gaussians"],
                                  gaussians=stats["gaussians"], **scores)
            print(label, results[label]["seconds"], scores.get("alignment_error", scores["mean"]), flush=True)
            write_json(output / "results.json", results)


if __name__ == "__main__":
    main()
