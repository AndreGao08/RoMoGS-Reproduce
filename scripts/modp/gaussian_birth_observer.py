"""Observe admitted Gaussian rows without changing the mapper or sampling."""

import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
import torch


class GaussianBirthObserver:
    def __init__(self, mapper, records, motion):
        self.mapper = mapper
        self.records = records
        self.motion = motion
        self.ids = {}
        self.blocks = {key: [] for key in ("birth_xyz", "birth_rgb", "birth_log_scales", "birth_axis_scales",
                                            "birth_quat_wxyz", "birth_opacity_logit", "birth_sh0")}
        self.events = []
        self.count = 0
        model = mapper.gaussians
        for i, group in enumerate(model.gaussian_groups):
            self.attach(i, group)
        create = model.create_new_group

        def create_and_observe(*args, **kwargs):
            old_length = len(model.gaussian_groups)
            result = create(*args, **kwargs)
            for i in range(old_length, len(model.gaussian_groups)):
                self.attach(i, model.gaussian_groups[i])
            return result

        model.create_new_group = create_and_observe

    def attach(self, index, group):
        self.ids[index] = np.full(group.get_num, -1, dtype=np.int64)
        append = group.extend_gaussians_from_color_points
        prune = group.prune_by_mask

        def observe_append(points, colors, init_scale=1e-4):
            ids = self.ids[index]
            assert len(ids) == group.get_num
            xyz = np.array(points, dtype=np.float32, copy=True)
            result = append(points, colors, init_scale)
            assert group.get_num == len(ids) + len(xyz)
            if len(xyz):
                row_ids = np.arange(self.count, self.count + len(xyz), dtype=np.int64)
                self.ids[index] = np.concatenate((ids, row_ids))
                cam = self.mapper.cur_view
                uid = int(cam.cam_idx)
                record = self.records[uid]
                assert record.get("split") != "test"
                with torch.no_grad():
                    refined = cam.get_pose()
                    motion = self.motion(uid, refined) if self.motion is not None else None
                    self.events.append(dict(uid=uid, dataset_index=record.get("dataset_index", uid), group=index,
                                            group_start=len(ids), first_birth_id=self.count, count=len(xyz),
                                            raw_world_to_camera=cam.get_raw_pose().detach().cpu().tolist(),
                                            refined_world_to_camera=refined.detach().cpu().tolist(),
                                            learned_motion=None if motion is None else
                                            [motion[0].cpu().tolist(), motion[1].cpu().tolist(), motion[2]]))
                with torch.no_grad():
                    sl = slice(len(ids), None)
                    attrs = group.splats
                    packed = torch.cat((attrs["means"][sl], attrs["scales"][sl], attrs["scales"][sl].exp(),
                                        attrs["quats"][sl], attrs["opacities"][sl].reshape(-1, 1),
                                        attrs["sh0"][sl].reshape(-1, 3)), dim=1).detach().cpu().numpy()
                xyz_out, log_scales, scales, quats, opacity, sh0 = np.split(packed, (3, 6, 9, 13, 14), axis=1)
                normalized_scale = np.broadcast_to(np.asarray(init_scale, dtype=np.float32), (len(xyz), 3))
                np.testing.assert_array_equal(xyz_out, xyz)
                np.testing.assert_array_equal(log_scales, normalized_scale)
                np.testing.assert_array_equal(quats, np.broadcast_to([1., 0., 0., 0.], quats.shape))
                np.testing.assert_array_equal(opacity, np.zeros_like(opacity))
                rgb = np.asarray(colors)
                np.testing.assert_array_equal(sh0, ((rgb - .5) / .28209479177387814).astype(np.float32))
                values = (xyz, rgb.astype(np.float32, copy=True), log_scales, scales, quats, opacity, sh0)
                for name, value in zip(self.blocks, values, strict=True):
                    self.blocks[name].append(value)
                self.count += len(xyz)
            return result

        def observe_prune(keep):
            mask = keep.detach().cpu().numpy().astype(bool, copy=False)
            result = prune(keep)
            self.ids[index] = self.ids[index][mask]
            assert len(self.ids[index]) == group.get_num
            return result

        group.extend_gaussians_from_color_points = observe_append
        group.prune_by_mask = observe_prune

    def save(self, output):
        folder = Path(output)
        model = self.mapper.gaussians
        groups = model.valid_groups
        centers = np.concatenate([model.gaussian_groups[i].splats["means"].detach().cpu().numpy() for i in groups])
        ids = np.concatenate([self.ids[i] for i in groups])
        ply = PlyData.read(folder / "point_cloud.ply")["vertex"].data
        vertices = np.column_stack([ply[key] for key in ("x", "y", "z")])
        np.testing.assert_array_equal(centers, vertices)
        kept = ids[ids >= 0]
        assert len(np.unique(kept)) == len(kept) and np.all(kept < self.count)
        birth_to_ply = np.full(self.count, -1, dtype=np.int64)
        birth_to_ply[kept] = np.flatnonzero(ids >= 0)
        widths = (3, 3, 3, 3, 4, 1, 3)
        recorded = {key: np.concatenate(blocks) if blocks else np.empty((0, width), dtype=np.float32)
                    for (key, blocks), width in zip(self.blocks.items(), widths, strict=True)}
        np.savez_compressed(folder / "gaussian-birth-rows.npz", **recorded,
                            ply_row_to_birth_id=ids, birth_id_to_ply_row=birth_to_ply)
        result = dict(ply_order_validated_exact=True, valid_group_order=groups, total_births=self.count,
                      surviving_births=len(kept), ply_rows=len(ids), placeholder_rows=int((ids < 0).sum()),
                      native_birth_attributes_verified=True,
                      source_classification="not recorded: native occupancy filters combine sparse and dense rows",
                      events=self.events)
        (folder / "gaussian-birth-events.json").write_text(json.dumps(result, indent=2) + "\n")
