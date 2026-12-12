"""Frame-synchronous ORB poses and sparse depths, in the tracker’s own gauge."""
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
import os
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .geometry import Camera
from .mapping_io import EXPOSURE_SECONDS, write_json
from .orb_frontend import FPS, orb_config, read_schedule
from .protocol import FRAME_COUNT, TEST_IDS, TRAIN_IDS
from .sequence import Observation, rgb_image, verify_tracking_only_holdout


UPDATES = "orb_poses.tsv.updates.tsv"


@dataclass(frozen=True)
class StreamObservation(Observation):
    # Slot -> camera-to-world [R | c] published by ORB for an older training keyframe.
    keyframes: dict[int, torch.Tensor]


def _by_visit(stream, count):
    line = stream.readline()
    for i in range(count):
        rows = []
        while line and int(line.split()[0]) == i:
            rows.append(line)
            line = stream.readline()
        yield "".join(rows)
    if line:
        raise ValueError("Unexpected or out-of-order ORB snapshot rows")


def replay(raw, images):
    """Replay only the per-visit snapshots. No final trajectory or global tracks."""
    read_schedule(raw, images)
    # Earlier captures predate the keyframe stream.
    path = raw / UPDATES
    with ((raw / "orb_poses.tsv").open() as poses, (raw / "orb_landmarks.tsv").open() as points,
          (path.open() if path.exists() else StringIO()) as updates):
        yield from zip(poses, _by_visit(points, len(images)), _by_visit(updates, len(images)), strict=True)


@contextmanager
def live(raw, images, k, size, tracker, vocabulary, bootstrap):
    raw.mkdir(parents=True)
    config, schedule = raw / "camera.yaml", raw / "frames.tsv"
    config.write_text(orb_config(k, size))
    schedule.write_text("".join(f"{i}\t{i / FPS:.9f}\t{p}\n" for i, p in enumerate(images)))
    poses, points = raw / "orb_poses.tsv", raw / "orb_landmarks.tsv"
    cmd = [tracker, vocabulary, config, schedule, poses, points, "--stream"]
    env = dict(os.environ, ROMO_ORB_CALIBRATED_BOOTSTRAP=str(int(bootstrap)))
    with (raw / "orb.log").open("w") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=log, text=True, env=env) as proc:
        def receive(prefix):
            for line in proc.stdout:
                if line.startswith(prefix):
                    return line[len(prefix):].strip()
                log.write(line)
            raise RuntimeError(f"Missing tracker message {prefix}. See {log.name}")

        def packets():
            with poses.open() as trajectory, points.open() as landmarks, (raw / UPDATES).open() as updates:
                for i in range(len(images)):
                    if i == 0:
                        advance()
                    count, revised = map(int, receive("ROMO_PACKET ").split())
                    if i + 1 < len(images):
                        advance()
                    yield (trajectory.readline(), "".join(landmarks.readline() for _ in range(count)),
                           "".join(updates.readline() for _ in range(revised)))

        def advance():
            proc.stdin.write("1")
            proc.stdin.flush()

        try:
            receive("ROMO_READY")
            yield packets()
            proc.stdin.close()
            log.write(proc.stdout.read())
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            if proc.poll() is None:
                proc.terminate()


class DirectSequence:
    """Append one native camera at a time and archive the exact inputs for BA."""
    def __init__(self, images, k, size, raw, folder):
        self.images, self.k, self.size = images, k, size
        self.raw, self.folder = raw, folder
        self.records, self.schedule = [], []
        self.map_id = self.previous = None
        self.test_camera = None
        folder.mkdir(parents=True)

    def append(self, pose_line, point_lines, update_lines, device):
        self.test_camera = None
        fields = np.fromstring(pose_line, sep=" ")
        i = len(self.schedule)
        if (len(fields) not in (4, 11) or i >= FRAME_COUNT or fields[0] != i
                or not np.isfinite(fields).all() or abs(fields[1] - i / FPS) > 2e-9):
            raise ValueError(f"Invalid ORB snapshot at visit {i}")
        self.schedule.append(i)
        # ResetActiveMap can reuse the same map ID. A return to monocular
        # initialization after tracking has begun also breaks the gauge.
        if self.records and fields[2] in (0, 1, 4):
            raise ValueError(f"ORB lost its active map at visit {i}. Cannot merge independent gauges.")
        if fields[2] != 2:
            return None
        if len(fields) != 11:
            raise ValueError("A tracked frame needs a native pose")
        if fields[3] >= 0:
            if self.map_id is not None and fields[3] != self.map_id:
                raise ValueError("Cannot combine different ORB maps")
            self.map_id = fields[3]
        updates = np.fromstring(update_lines, sep=" ").reshape(-1, 10)
        prior = updates[:, 2]
        if (not np.isfinite(updates).all() or not ((updates[:, 0] == i) & (updates[:, 1] == fields[3])).all()
                or not ((prior >= 0) & (prior < i) & (prior == prior.astype(int))).all()
                or len(np.unique(prior)) != len(prior)):
            raise ValueError("Invalid earlier keyframes in ORB snapshot")
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.from_quat(fields[7:]).as_matrix()
        c2w[:3, 3] = fields[4:7]
        slot = len(self.records)
        row = dict(timestamp=i / FPS, rgb=str(self.images[i]), dataset_index=slot,
                   physical_dataset_index=i, c2w=c2w.tolist())

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float32)

        if i in TEST_IDS:
            self.records.append(dict(row, split="test", reference=row["rgb"], exposure=0.))
            # The tracker supplied a pose. The mapper has no access to test RGB.
            zero = torch.zeros(3, device=device)
            self.test_camera = Camera(tensor(self.k), tensor(c2w[:3, :3]), tensor(c2w[:3, 3]),
                                      zero, zero, 0., *self.size, True)
            return None
        rows = np.fromstring(point_lines, sep=" ").reshape(-1, 7)
        if not np.isfinite(rows).all() or not ((rows[:, 0] == i) & (rows[:, 1] == fields[3])).all():
            raise ValueError("Landmarks disagree with their frame or map")
        xyz, uv = rows[:, 2:5], rows[:, 5:]
        z = (xyz - c2w[:3, 3]) @ c2w[:3, 2]
        h, w = self.size
        keep = (z > .02) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
        if not keep.any():
            return None
        image = rgb_image(self.images[i])
        if image.shape[:2] != self.size:
            raise ValueError("Training image resolution changed")
        x, y = np.rint(uv[keep]).astype(int).clip(0, [w - 1, h - 1]).T
        points = np.c_[xyz[keep], image[y, x] / 255, 2.5*z[keep]/self.k[0]].astype(np.float32)
        path = f"landmarks_{slot:02d}.npy"
        np.save(self.folder / path, points)
        self.records.append(dict(row, split="train", landmarks=path, exposure=EXPOSURE_SECONDS))
        velocity, angular = np.zeros(3), np.zeros(3)
        if self.previous is not None:
            last, old = self.previous
            dt = (i - last) / FPS
            velocity = c2w[:3, :3].T @ (c2w[:3, 3] - old[:3, 3]) / dt
            angular = Rotation.from_matrix(old[:3, :3].T @ c2w[:3, :3]).as_rotvec() / dt
        self.previous = i, c2w

        camera = Camera(tensor(self.k), tensor(c2w[:3, :3]), tensor(c2w[:3, 3]), tensor(velocity),
                        tensor(angular), EXPOSURE_SECONDS, h, w, True)
        slots = {r["physical_dataset_index"]: r["dataset_index"] for r in self.records if r["split"] == "train"}
        keyframes = {}
        if len(updates):
            rotation = Rotation.from_quat(updates[:, 6:]).as_matrix()
            poses = tensor(np.concatenate((rotation, updates[:, 3:6, None]), axis=2))
            keyframes = {slots[j]: pose for j, pose in zip(prior, poses) if j in slots}
        return StreamObservation(slot, i / FPS, camera, tensor(image) / 255, None, tensor(points), None, keyframes)

    def finish(self):
        ids = [r["physical_dataset_index"] for r in self.records]
        train, test = ([i for i in ids if i in split] for split in (TRAIN_IDS, TEST_IDS))
        if len(train) < 3 or not test:
            raise ValueError("Insufficient native training or test coverage")
        ti, vi = ([ids.index(i) for i in split] for split in (train, test))
        doc = dict(source=f"{self.images[0].parent.parent.name} direct ORB-SLAM3", intrinsics=self.k.tolist(),
                   physical_dataset_indices=ids, physical_train_ids=train, physical_test_ids=test, frames=self.records,
                   tracker=dict(track_all_frames=True, forward_capture=str(self.raw.resolve()), schedule=self.schedule,
                                pose_source="orb_poses.tsv", native_keyframe_fallback_ids=[],
                                keyframe_updates=UPDATES if (self.raw / UPDATES).exists() else None,
                                missing_train_ids=sorted(set(TRAIN_IDS)-set(train)),
                                missing_test_ids=sorted(set(TEST_IDS)-set(test))),
                   orb_test_poses=dict(source="orb", c2w={str(i): self.records[i]["c2w"] for i in vi}),
                   training_isolation=dict(training_frame_ids=ti, held_out_frame_ids=vi, depth_cache_frame_ids=[],
                                           landmark_observation_frame_ids=ti, held_out_rgb_used_by_tracker=True,
                                           geometry_source="native_orb_frame_snapshot"))
        verify_tracking_only_holdout(doc, self.folder)
        manifest = self.folder / "sequence.json"
        write_json(manifest, doc)
        return manifest
