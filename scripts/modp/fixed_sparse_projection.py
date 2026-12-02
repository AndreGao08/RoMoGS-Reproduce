"""Retain reference-camera sparse raster and colors under a changed camera gauge."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.fit_modp_reprojection_gauge import load


class FixedSparseProjection:
    def __init__(self, path, records):
        self.root = Path(path).parent
        self.source = load(Path(path))["frames"]
        assert len(self.source) == len(records)
        for before, after in zip(self.source, records, strict=True):
            for key in ("dataset_index", "rgb", "timestamp", "split"):
                assert before[key] == after[key]
            assert "depth" not in before and "depth" not in after

    def place(self, index, camera, points, rgb):
        source = self.source[index]
        c2w = torch.as_tensor(source["c2w"], dtype=torch.float32)
        w2c = torch.eye(4)
        w2c[:3, :3] = c2w[:3, :3].T
        w2c[:3, 3] = -(w2c[:3, :3] @ c2w[:3, 3])
        reference_xyz = np.load(self.root / source["landmarks"], allow_pickle=False)[:, :3]
        ref = SimpleNamespace(raw_pose=w2c, K=camera.K, height=camera.height, width=camera.width)
        far, median, raster, original_pts, color_points = camera.project_pts.__func__(ref, reference_xyz, rgb)
        actual_pose = camera.get_raw_pose().numpy()
        if np.array_equal(w2c.numpy(), actual_pose):
            np.testing.assert_array_equal(camera.get_sparse_depth().numpy(), raster)
        else:
            old = np.asarray(source["c2w"])
            new = np.linalg.inv(actual_pose.astype(np.float64))
            original_pts = ((original_pts - old[:3, 3]) @ old[:3, :3] @ new[:3, :3].T + new[:3, 3]).astype(np.float32)
            color_points[:, :3] = original_pts
        camera.max_depth, camera.median_depth, camera.pts = far, median, original_pts
        camera.color_pts_depth = color_points
        levels = [torch.from_numpy(raster)]
        for _ in range(1, camera.MAX_LEVEL):
            levels.append(camera.downsample(levels[-1], mode="depth"))
        camera.sparse_depths = levels
        return raster
