"""Sequential RGB, depth, optional tracker landmarks, and camera metadata."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .geometry import Camera
from .protocol import FRAME_COUNT, TEST_IDS, TRAIN_IDS


def covered_split(manifest):
    """Map compact sequence slots back to the official physical train/test split."""
    physical = manifest.get("physical_dataset_indices")
    if (not physical or physical != sorted(set(physical)) or not set(physical) <= set(range(FRAME_COUNT))
            or [r.get("physical_dataset_index") for r in manifest["frames"]] != physical):
        raise ValueError("Invalid physical frame IDs in the native capture")
    train = tuple(i for i, frame in enumerate(physical) if frame in TRAIN_IDS)
    test = tuple(i for i, frame in enumerate(physical) if frame in TEST_IDS)
    if ([physical[i] for i in train] != manifest["physical_train_ids"]
            or [physical[i] for i in test] != manifest["physical_test_ids"]):
        raise ValueError("Physical frame IDs disagree with the official split")
    return train, test


def verify_tracking_only_holdout(manifest, root):
    """Validate the 34-frame tracking protocol before any mapper opens an image."""
    tracker = manifest.get("tracker", {})
    if not tracker.get("track_all_frames") or tracker.get("schedule") != list(range(FRAME_COUNT)):
        raise ValueError("Mapping requires a single forward 34-frame ORB capture")
    audit = manifest["training_isolation"]
    records = manifest["frames"]
    ids = [row["dataset_index"] for row in records]
    train = {row["dataset_index"] for row in records if row["split"] == "train"}
    test = {row["dataset_index"] for row in records if row["split"] == "test"}
    depths = {row["dataset_index"] for row in records if "depth" in row}
    train_ids, test_ids = covered_split(manifest)
    if (test != set(test_ids) or train != set(train_ids)
            or len(train | test) != len(ids) or len(set(ids)) != len(ids)
            or train != set(audit["training_frame_ids"]) or test != set(audit["held_out_frame_ids"])
            or not set(audit["landmark_observation_frame_ids"]) <= train
            or depths != set(audit["depth_cache_frame_ids"]) or not depths <= train):
        raise ValueError("34-frame capture has inconsistent training/held-out observation provenance")
    sharp_paths = {(root / row[key]).resolve() for row in records if row["split"] == "test"
                   for key in ("rgb", "reference") if row.get(key)}
    for row in records:
        if row["split"] == "test" and any(key in row for key in ("landmarks", "depth", "velocity", "angular")):
            raise ValueError("A held-out frame carries training-only observations")
        if row["split"] == "train" and any((root / row[key]).resolve() in sharp_paths
                                           for key in ("rgb", "reference", "depth", "landmarks") if row.get(key)):
            raise ValueError("A training record points to a held-out image")
    return train_ids, test_ids


@dataclass(frozen=True)
class Observation:
    index: int
    timestamp: float
    camera: Camera
    rgb: torch.Tensor
    depth: torch.Tensor | None
    landmarks: torch.Tensor | None
    reference: torch.Tensor | None


def rgb_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def project_camera_rotations(bases):
    """Return the closest proper rotations for a batch of camera axes."""
    left, _, right = np.linalg.svd(bases)
    left[:, :, 2] *= np.linalg.det(left @ right)[:, None]
    return left @ right


class Sequence:
    def __init__(self, root, records, intrinsics, exposure, depth_scale, source):
        if not records:
            raise ValueError("No frames associated with a camera pose")
        self.root = root
        self.intrinsics = np.array(intrinsics, dtype=float)
        self.exposure = float(exposure)
        self.depth_scale = float(depth_scale)
        if (self.intrinsics.shape != (4,) or not np.isfinite(self.intrinsics).all()
                or np.any(self.intrinsics[:2] <= 0)):
            raise ValueError("Expected four finite intrinsics (fx, fy, cx, cy) with positive focal lengths")
        if not np.isfinite(self.depth_scale) or self.depth_scale <= 0:
            raise ValueError("Depth scale must be finite and positive")
        self.source = source
        self.timestamps = np.array([item["timestamp"] for item in records], dtype=float)
        transforms = np.array([item["c2w"] for item in records], dtype=float)
        if transforms.shape != (len(records), 4, 4) or not np.isfinite(transforms).all():
            raise ValueError("Every camera-to-world pose must be a finite 4×4 matrix")
        bases = transforms[:, :3, :3]
        # Some archived LLFF-derived manifests still carry the Blender camera
        # object's uniform scale. Preserve the center and restore its rotation.
        gram = bases.transpose(0, 2, 1) @ bases
        scale_squared = np.trace(gram, axis1=1, axis2=2) / 3
        positive = scale_squared > 1e-12
        normalized = gram / np.maximum(scale_squared, 1e-12)[:, None, None]
        identity = np.eye(3)
        scaled = (positive & (np.abs(scale_squared - 1) > 1e-5)
                  & (np.max(np.abs(normalized - identity), axis=(1, 2)) < 1e-4)
                  & (np.linalg.det(bases) > 0))
        if scaled.any():
            bases[scaled] = project_camera_rotations(bases[scaled])
            records = list(records)
            for index in np.flatnonzero(scaled):
                records[index] = dict(records[index], c2w=transforms[index].tolist())
        self.records = records
        self.train_ids = tuple(i for i, r in enumerate(records) if r.get("split") == "train")
        self.test_ids = tuple(i for i, r in enumerate(records) if r.get("split") == "test")
        if not np.isfinite(self.timestamps).all():
            raise ValueError("Frame timestamps must be finite")
        self.rotations, self.centers = transforms[:, :3, :3], transforms[:, :3, 3]
        if np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Frame timestamps must be strictly increasing")
        self.estimate_motion([i for i, record in enumerate(records) if record.get("split") != "test"])

    def estimate_motion(self, training_indices):
        """Infer camera-local motion from consecutive input poses only."""
        self.velocity = np.zeros_like(self.centers)
        self.angular = np.zeros_like(self.centers)
        if len(training_indices) < 2:
            return

        earlier, later = training_indices[:-1], training_indices[1:]
        dt = (self.timestamps[later] - self.timestamps[earlier])[:, None]
        new_camera_to_world = self.rotations[later]
        translation = (self.centers[later] - self.centers[earlier]) / dt
        self.velocity[later] = np.einsum("nki,nk->ni", new_camera_to_world, translation)
        relative = np.swapaxes(self.rotations[earlier], -1, -2) @ new_camera_to_world
        self.angular[later] = Rotation.from_matrix(relative).as_rotvec() / dt

    @classmethod
    def manifest(cls, path, exposure=None):
        doc = json.loads(path.read_text())
        verify_tracking_only_holdout(doc, path.parent)
        if exposure is not None:
            for frame in doc["frames"]:
                if frame.get("split") != "test":
                    frame["exposure"] = exposure
        return cls(path.parent, doc["frames"], doc["intrinsics"],
                   doc.get("exposure", 0.0), doc.get("depth_scale", 1.0),
                   doc.get("source", "manifest"))

    def __len__(self):
        return len(self.records)

    def load(self, index, width, device, reference_dir=None):
        rec = self.records[index]

        def tensor(array):
            return torch.as_tensor(array, device=device, dtype=torch.float32)

        img = rgb_image(self.root / rec["rgb"])
        original_h, original_w = img.shape[:2]
        target_w = min(width, original_w) if width else original_w
        target_h = max(1, round(original_h * target_w / original_w))
        size = (target_w, target_h)
        sx, sy = target_w / original_w, target_h / original_h
        resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        fx, fy, cx, cy = self.intrinsics
        K = tensor((fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5))
        camera = Camera(K, tensor(self.rotations[index]), tensor(self.centers[index]),
                        tensor(rec.get("velocity", self.velocity[index])),
                        tensor(rec.get("angular", self.angular[index])),
                        float(rec.get("exposure", self.exposure)), target_h, target_w)
        depth = None
        if rec.get("depth"):
            path = self.root / rec["depth"]
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(path)
            depth = tensor(cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST_EXACT).astype(np.float32)) / self.depth_scale
        reference = None
        ref = self.root / rec["reference"] if rec.get("reference") else None
        if reference_dir:
            ref = Path(reference_dir) / Path(rec["rgb"]).name
        if ref is not None and ref.is_file():
            reference = tensor(cv2.resize(rgb_image(ref), size, interpolation=cv2.INTER_AREA)) / 255
        landmarks = None
        if rec.get("landmarks"):
            data = np.load(self.root / rec["landmarks"], allow_pickle=False)
            if data.ndim != 2 or data.shape[1] != 7 or not np.isfinite(data).all():
                raise ValueError("Landmarks must be Nx7 arrays of world XYZ, RGB in [0,1], and scale")
            landmarks = tensor(data)
        return Observation(index, float(self.timestamps[index]), camera, tensor(resized) / 255,
                           depth, landmarks, reference)
