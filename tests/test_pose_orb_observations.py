import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from romo_gs.protocol import TRAIN_IDS
from romo_gs.pose_optimization import CameraPoseOptimizer
from scripts.modp.pose_orb_observations import PoseORBObservations, orb_reprojection_loss


class PoseORBTests(unittest.TestCase):
    def test_world_to_camera_and_active_mean(self):
        xyz = torch.tensor([[0., 0., 2.], [.1, 0., 2.], [0., .2, 2.]], dtype=torch.float64)
        k = torch.tensor([100., 100., 30., 25.], dtype=xyz.dtype)
        xy = xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:]
        raw = torch.eye(4, dtype=xyz.dtype).requires_grad_()
        self.assertEqual(orb_reprojection_loss(raw, xyz, xy, k).item(), 0.)
        observations = SimpleNamespace(loss=lambda _, pose: orb_reprojection_loss(pose, xyz, xy, k))
        optimizer = CameraPoseOptimizer(3, {"device": "cpu", "lr": .001, "weight_decay": 0.},
                                        orb_observations=observations, orb_weight=.02)
        previous_shift = torch.tensor([.01, 0., 0.], dtype=xyz.dtype)
        angle = torch.zeros(3, dtype=xyz.dtype)

        def loss(offset):
            pose = optimizer.transform((offset, angle), raw)
            return orb_reprojection_loss(pose, xyz, xy, k)

        analytic = torch.autograd.grad(loss(previous_shift.requires_grad_()), previous_shift)[0]
        perturbation = torch.tensor([1e-6, 0., 0.], dtype=xyz.dtype)
        finite = (loss(previous_shift + perturbation) - loss(previous_shift - perturbation)) / 2e-6
        torch.testing.assert_close(analytic[0], finite)
        self.assertAlmostEqual(analytic[0].item(), 25., places=9)
        angle.requires_grad_()
        rotation_slope = torch.autograd.grad(loss(previous_shift), angle)[0][1]
        with torch.no_grad():
            angle[1] = 1e-6
            plus = loss(previous_shift)
            angle[1] = -1e-6
            minus = loss(previous_shift)
            angle[1] = 0.
        torch.testing.assert_close(rotation_slope, (plus - minus) / 2e-6)
        self.assertGreater(rotation_slope, 0.)
        for i in range(3):
            camera = SimpleNamespace(cam_idx=i, opt_pose=i < 2, get_raw_pose=lambda: raw,
                                     set_embeds_trainable=lambda _, index: setattr(camera, "cam_opt_idx", index))
            optimizer.add_cam(camera)
            with torch.no_grad():
                optimizer.offsets[i][0].copy_(previous_shift)
            camera.get_pose()
        optimizer._add_orb_gradients(sorted(optimizer.active))
        self.assertEqual(optimizer.active, {0, 1})
        for i in (0, 1):
            torch.testing.assert_close(optimizer.offsets[i][0].grad[0], torch.tensor(.25))
        self.assertIsNone(optimizer.offsets[2][0].grad)
        self.assertIsNone(raw.grad)

    def test_strict_training_keys_and_landmark_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (60, 50)).save(root / "blur.png")
            xyz = np.array([[0., 0., 2.], [0., .1, 3.]], np.float32)
            xy = np.array([[30., 25.], [30., 28.]], np.float32)
            np.save(root / "points.npy", np.column_stack((xyz, np.zeros((2, 4), np.float32))))
            # Deliberately interleave a physical held-out ID with training records.
            records = [dict(dataset_index=0, split="test", rgb="missing-test.png")]
            records += [dict(dataset_index=i, split="train", landmarks="points.npy",
                             rgb="blur.png", c2w=np.eye(4)) for i in TRAIN_IDS]
            sequence = SimpleNamespace(root=root, records=records, intrinsics=[100., 100., 30., 25.])
            arrays = {f"{kind}_{i}": data for i in TRAIN_IDS for kind, data in (("xyz", xyz), ("xy", xy))}
            path = root / "observations.npz"
            np.savez(path, **arrays)
            self.assertEqual(set(PoseORBObservations(path, sequence).observations), set(range(1, 30)))
            np.savez(path, **arrays, xy_0=xy, xyz_0=xyz)
            with self.assertRaisesRegex(ValueError, "unexpected.*xy_0"):
                PoseORBObservations(path, sequence)
            arrays["xyz_10"] = xyz[::-1]
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "match prepared landmarks"):
                PoseORBObservations(path, sequence)


if __name__ == "__main__":
    unittest.main()
