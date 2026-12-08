"""Contracts shared by the native ORB mapper, snapshot, and frozen scorer."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from romo_gs.keyframe_insertion import insert_current_keyframe
from romo_gs.mapping import (
    ONLINE_DIR,
    SNAPSHOT_FILES,
    TrainingFrames,
    load_native_sequence,
    save_online_snapshot,
    verify_export,
)
from romo_gs.pose_optimization import CameraPoseOptimizer
from romo_gs.protocol import TEST_IDS, TRAIN_IDS


def synthetic_manifest():
    pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    rows = []
    for i in range(34):
        common = dict(dataset_index=i, physical_dataset_index=i, timestamp=i / 30, c2w=pose, rgb=f"image-{i}.png")
        if i in TRAIN_IDS:
            rows.append(dict(common, split="train", exposure=.02, landmarks=f"points-{i}.npy"))
        else:
            rows.append(dict(common, split="test", exposure=0., reference=common["rgb"]))
    return dict(
        physical_dataset_indices=list(range(34)), physical_train_ids=list(TRAIN_IDS), physical_test_ids=list(TEST_IDS),
        frames=rows, intrinsics=[541., 541., 299.5, 199.5], source="test", tracker=dict(track_all_frames=True, schedule=list(range(34))),
        orb_test_poses=dict(source="orb", c2w={str(i): pose for i in TEST_IDS}),
        training_isolation=dict(training_frame_ids=list(TRAIN_IDS), held_out_frame_ids=list(TEST_IDS),
                                landmark_observation_frame_ids=list(TRAIN_IDS), depth_cache_frame_ids=[]),
    )


class MappingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "sequence.json"

    def write_manifest(self, doc):
        self.manifest.write_text(json.dumps(doc))

    def test_split_is_checked_before_reading_observations(self):
        self.write_manifest(synthetic_manifest())
        sequence = load_native_sequence(self.manifest)
        frames = TrainingFrames(sequence)
        with patch.object(sequence, "load") as load:
            with self.assertRaisesRegex(ValueError, "held-out"):
                frames.camera(TEST_IDS[0])
            load.assert_not_called()
        self.assertEqual(tuple(frames.indices), TRAIN_IDS)

    def test_rejects_out_of_order_capture(self):
        doc = synthetic_manifest()
        doc["tracker"]["schedule"][2:4] = [3, 2]
        self.write_manifest(doc)
        with self.assertRaisesRegex(ValueError, "single forward"):
            load_native_sequence(self.manifest)

    def test_rejects_non_native_camera_and_training_depth(self):
        doc = synthetic_manifest()
        doc["orb_test_poses"]["source"] = "sim3"
        self.write_manifest(doc)
        with self.assertRaisesRegex(ValueError, "original ORB test cameras"):
            load_native_sequence(self.manifest)
        doc = synthetic_manifest()
        i = TRAIN_IDS[0]
        doc["frames"][i]["depth"] = "depth.png"
        doc["training_isolation"]["depth_cache_frame_ids"] = [i]
        self.write_manifest(doc)
        with self.assertRaisesRegex(ValueError, "RGB and ORB-landmark"):
            load_native_sequence(self.manifest)

    def test_camera_step_uses_the_supplied_gradient_and_keeps_first_pose_fixed(self):
        raw = torch.eye(4)
        optimizer = CameraPoseOptimizer(2, dict(device="cpu", lr=.01, weight_decay=0., anchor_first=True))
        cameras = []
        for i in range(2):
            camera = SimpleNamespace(cam_idx=i, cam_opt_idx=i, opt_pose=True, get_raw_pose=lambda: raw,
                                     set_embeds_trainable=lambda *_: None)
            optimizer.add_cam(camera)
            cameras.append(camera)
        self.assertFalse(cameras[0].get_pose().requires_grad)
        loss = (cameras[1].get_pose()[0, 3] - .5).abs()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch.testing.assert_close(cameras[0].get_pose(), raw)
            self.assertLess((cameras[1].get_pose()[0, 3] - .5).abs(), loss)
        self.assertFalse(optimizer.active)

    def test_export_requires_each_training_camera_once(self):
        cameras = [{"uid": i} for i in TRAIN_IDS]
        verify_export({"cameras": cameras})
        with self.assertRaises(ValueError):
            verify_export({"cameras": cameras[1:] + [cameras[-1]]})

    def test_online_snapshot_is_frozen_and_nonoverwriting(self):
        for name in SNAPSHOT_FILES:
            (self.root / name).write_bytes(b"online")
        save_online_snapshot(self.root)
        (self.root / "point_cloud.ply").write_bytes(b"refined")
        self.assertEqual((self.root / ONLINE_DIR / "point_cloud.ply").read_bytes(), b"online")
        with self.assertRaises(OSError):
            save_online_snapshot(self.root)
        self.assertFalse((self.root / f".{ONLINE_DIR}.partial").exists())

    def test_insertion_uses_projected_startup_phase_and_suppresses_native_duplicate(self):
        calls = []
        cam = SimpleNamespace(cam_idx=1, to_device=lambda device: None)
        mapper = SimpleNamespace(cur_view=cam, device="cpu", initialization_frames=2, active_window=[cam],
                                 gaussians=SimpleNamespace(get_num_gaussians=1))

        def insert(level):
            calls.append(("insert", mapper.initialization_frames, level))

        def optimize(**kw):
            calls.append(("optimize", mapper.initialization_frames, kw["level"]))
            mapper.initialization_frames -= 1

        mapper.densification, mapper.optimize = insert, optimize
        verify_complete = insert_current_keyframe(mapper)
        mapper.optimize(is_key_frame=True, level=1)
        mapper.densification(level=1)
        verify_complete()
        self.assertEqual(calls, [("insert", 1, 1), ("optimize", 2, 1)])


if __name__ == "__main__":
    unittest.main()
