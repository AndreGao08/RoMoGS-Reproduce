"""Rank fixed raw ORB captures using only blurred training RGB and tracker intrinsics."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from romo_gs.deblurnerf import read_orb


SCENES = ("blurfactory", "blurtanabata", "blurpool", "blurwine", "blurcozy2room")
HELD_OUT = {0, 8, 16, 24, 32}
PIXEL_CAP = 25.


def world_to_camera(pose):
    rotation = pose[:3, :3].T
    return np.c_[rotation, -rotation @ pose[:3, 3]]


def ratio_mutual(matcher, first, second):
    def nearest(a, b):
        return {left.queryIdx: left.trainIdx for left, right in matcher.knnMatch(a, b, k=2)
                if left.distance < .75 * right.distance}

    forward, reverse = nearest(first, second), nearest(second, first)
    return {i: j for i, j in forward.items() if reverse.get(j) == i}


def threeview(cameras, observations, intrinsics):
    inverse = np.linalg.inv(intrinsics)
    projections = [world_to_camera(camera) for camera in cameras]
    pixels = [np.c_[value, np.ones(len(value))] for value in observations]
    normalized = [(value @ inverse.T)[:, :2] for value in pixels]
    errors = []
    for target in range(3):
        first, second = [i for i in range(3) if i != target]
        xyz = cv2.triangulatePoints(projections[first], projections[second],
                                    normalized[first].T, normalized[second].T).T
        world = xyz * np.sign(xyz[:, 3])[:, None]
        camera = world @ projections[target].T
        homogeneous = camera @ intrinsics.T
        prediction = homogeneous[:, :2] / np.maximum(homogeneous[:, 2:3], 1e-15)
        valid = (np.isfinite(prediction).all(1) & (camera[:, 2] > 0)
                 & ((world @ projections[first][2]) > 0) & ((world @ projections[second][2]) > 0))
        error = np.where(valid, np.linalg.norm(prediction-observations[target], axis=1), PIXEL_CAP)
        errors.append(np.minimum(PIXEL_CAP, error))
    return np.stack(errors)


def rank_by_loss(rows):
    means = np.mean([row["loss"] for row in rows], axis=0)
    return dict(n=len(rows), px=means.tolist(), selected=int(np.argmin(means)))


def evaluate(scene, archive, dataset):
    folders = sorted((archive / scene / "after-fix/raw").glob("take-*"))
    assert len(folders) == 3
    train = set(range(34)) - HELD_OUT
    schedules = [(folder / "frames.tsv").read_bytes() for folder in folders]
    assert len(set(schedules)) == 1 and len({(folder / "camera.yaml").read_bytes() for folder in folders}) == 1
    rows = [row.split("\t") for row in schedules[0].decode().splitlines()]
    images = {int(index): Path(path) for index, _, path in rows}
    assert set(images) == train
    assert all(image.resolve() == (dataset / scene / "images_1" / f"{i:03}.png").resolve()
               for i, image in images.items())
    cameras = [read_orb(folder, train)[0] for folder in folders]
    ids = sorted(set.intersection(*(set(poses) for poses in cameras)))

    sift, matcher = cv2.SIFT_create(nfeatures=2200), cv2.BFMatcher(cv2.NORM_L2)
    features, pairs = {}, {}
    for i in ids:
        keypoints, descriptor = sift.detectAndCompute(cv2.imread(str(images[i]), cv2.IMREAD_GRAYSCALE), None)
        features[i] = np.array([point.pt for point in keypoints]), descriptor
    for i, j in combinations(ids, 2):
        if j - i <= 8:
            pairs[i, j] = ratio_mutual(matcher, features[i][1], features[j][1])

    camera = cv2.FileStorage(str(folders[0] / "camera.yaml"), cv2.FILE_STORAGE_READ)
    fx, fy, cx, cy = (camera.getNode(f"Camera1.{key}").real() for key in ("fx", "fy", "cx", "cy"))
    camera.release()
    assert fx > 0 and fy > 0
    calibration = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    measurements = []
    for a, b, c in combinations(ids, 3):
        if c - a > 8:
            continue
        ab, bc, ac = pairs[a, b], pairs[b, c], pairs[a, c]
        cycle = sorted((i, j, bc[j]) for i, j in ab.items() if j in bc and ac.get(i) == bc[j])
        if len(cycle) < 15:
            continue
        observations = [features[i][0][index] for i, index in zip((a, b, c), np.array(cycle).T, strict=True)]
        values = np.stack([threeview([poses[i] for i in (a, b, c)], observations, calibration)
                           for poses in cameras])
        # Each triplet has the same weight irrespective of match count.
        measurements.append(dict(frames=[a, b, c], matches=len(cycle), loss=values.mean(axis=(1, 2)).tolist()))
    early_last = ids[7]
    early = [row for row in measurements if row["frames"][2] <= early_last]
    later = [row for row in measurements if row["frames"][0] > early_last]
    return dict(folders=[str(f) for f in folders], common_ids=ids, full=rank_by_loss(measurements),
                early=rank_by_loss(early), later=rank_by_loss(later), all_triplets=measurements, early_last=early_last)


def sanity():
    rng = np.random.default_rng(3)
    poses = [np.eye(4) for _ in range(3)]
    poses[1][0, 3], poses[2][0, 3] = .3, .6
    xyz = rng.uniform(-1, 1, (200, 3))
    xyz[:, 2] += 4
    calibration = np.array([[540., 0, 300], [0, 540., 200], [0, 0, 1]])
    pixels = [np.c_[xyz, np.ones(len(xyz))] @ world_to_camera(pose).T @ calibration.T for pose in poses]
    observations = [value[:, :2] / value[:, 2:3] for value in pixels]
    exact = threeview(poses, observations, calibration).mean()
    reversed_poses = [pose.copy() for pose in poses]
    for pose in reversed_poses:
        pose[0, 3] *= -1
    reversed_error = threeview(reversed_poses, observations, calibration).mean()
    assert exact < 1e-8 and abs(reversed_error - PIXEL_CAP) < 1e-8
    return dict(true=exact, reversed=reversed_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("runs/validation/synthetic-deconvolved-orb"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/deblurnerf"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    output = dict(sanity=sanity(), scenes={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        row = evaluate(scene, args.archive_root, args.dataset_root)
        output["scenes"][scene] = row
        print(scene, [row[split]["selected"] for split in ("early", "later", "full")], flush=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
