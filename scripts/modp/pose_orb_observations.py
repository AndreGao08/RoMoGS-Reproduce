"""Export and validate training-only ORB reprojection targets in the manifest's world coordinates."""
import hashlib
from io import BytesIO

import numpy as np
from PIL import Image
import torch


from romo_gs.protocol import TRAIN_IDS

HUBER_PIXELS = 2.0


OBSERVATION_KEYS = frozenset(f"{field}_{i}" for i in TRAIN_IDS for field in ("xyz", "xy"))


def export_training_observations(path, arrays):
    if arrays.keys() != OBSERVATION_KEYS:
        raise ValueError("Expected one measured ORB XY and world XYZ array per training frame")
    np.savez_compressed(path, **arrays)


class PoseORBObservations:
    def __init__(self, path, sequence):
        training = {i: record for i, record in enumerate(sequence.records) if record["split"] == "train"}
        expected = OBSERVATION_KEYS
        if len(training) != len(TRAIN_IDS) or {r["dataset_index"] for r in training.values()} != set(TRAIN_IDS):
            raise ValueError("ORB pose observations require 29 distinct training dataset IDs")
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.intrinsics = torch.as_tensor(sequence.intrinsics, dtype=torch.float32)
        self.observations = {}
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            actual = set(archive.files)
            if actual != expected or len(archive.files) != len(actual):
                raise ValueError(f"ORB pose observation keys must match the training split exactly "
                                 f"(missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)})")
            for index, record in training.items():
                frame_id = record["dataset_index"]
                xyz, xy = (archive[f"{field}_{frame_id}"] for field in ("xyz", "xy"))
                if "landmarks" not in record:
                    raise ValueError(f"Training frame {frame_id} has no prepared landmarks")
                landmarks = np.load(sequence.root / record["landmarks"], allow_pickle=False)
                if (landmarks.ndim != 2 or landmarks.shape[1] != 7 or xyz.dtype != np.float32
                        or xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0
                        or not np.isfinite(xyz).all() or not np.array_equal(xyz, landmarks[:, :3])):
                    raise ValueError(f"ORB XYZ must match prepared landmarks in world coordinates for frame {frame_id}")
                with Image.open(sequence.root / record["rgb"]) as image:
                    size = image.size
                if (xy.dtype != np.float32 or xy.shape != (len(xyz), 2) or not np.isfinite(xy).all()
                        or np.any(xy < 0) or np.any(xy >= size)):
                    raise ValueError(f"ORB XY must be native-resolution measured pixels for frame {frame_id}")
                c2w = np.asarray(record["c2w"])
                camera_z = (xyz - c2w[:3, 3]) @ c2w[:3, 2]
                if not np.all(camera_z > 0):
                    raise ValueError(f"ORB XYZ must have positive depth in the input camera for frame {frame_id}")
                self.observations[index] = torch.from_numpy(xyz), torch.from_numpy(xy)

    def loss(self, index, world_to_camera):
        xyz, xy = (value.to(world_to_camera) for value in self.observations[index])
        return orb_reprojection_loss(world_to_camera, xyz, xy, self.intrinsics.to(world_to_camera))


def orb_reprojection_loss(world_to_camera, xyz, xy, intrinsics):
    camera = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    projected = camera[:, :2] / camera[:, 2:].clamp_min(1e-3) * intrinsics[:2] + intrinsics[2:]
    radial_error = torch.linalg.vector_norm(projected - xy, dim=-1)
    return torch.nn.functional.huber_loss(radial_error, torch.zeros_like(radial_error), delta=HUBER_PIXELS)
