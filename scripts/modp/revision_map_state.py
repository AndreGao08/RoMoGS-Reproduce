"""Matched live-occupancy diagnostics for causal ORB revision replay."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch


OWNER = "revision_birth_frame"


def quaternion_left_matrix(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])


def world_to_birth(values, basis):
    return torch.bmm(values.unsqueeze(1), basis).squeeze(1)


def birth_to_world(values, basis):
    return torch.bmm(basis, values.unsqueeze(2)).squeeze(2)


@torch.no_grad()
def adam_in_birth_basis(optimizer, parameter, rows, basis):
    """Take a native zero-weight-decay Adam step in the unchanged birth basis."""
    assert all(g["weight_decay"] == 0 and not g["amsgrad"] for g in optimizer.param_groups)
    if parameter.grad is None or not len(rows):
        optimizer.step()
        return
    world_before = parameter[rows]
    old_gradient = parameter.grad[rows]
    # With no weight decay, Adam's update depends only on this gradient and
    # its existing moments. Zero is exact scratch storage for its displacement.
    parameter[rows] = 0
    parameter.grad[rows] = world_to_birth(old_gradient, basis)
    try:
        optimizer.step()
        world_delta = birth_to_world(parameter[rows], basis)
    except BaseException:
        parameter[rows] = world_before
        raise
    finally:
        parameter.grad[rows] = old_gradient
    parameter[rows] = world_before + world_delta


def hash_indices(points, scale, size):
    # Reproduce the public integer hash independently of its dense bit arrays.
    xyz = (points * scale).astype(np.int64)
    xyz = (xyz ^ (xyz * 2654435761) ^ (xyz * 805459861)) % size
    return (xyz[:, 0] * size + xyz[:, 1]) * size + xyz[:, 2]


class RevisionMapState:
    def __init__(self, mapper, records, joint):
        self.mapper = mapper
        self.records = records
        self.joint = joint
        self.model = mapper.gaussians
        self.groups = tuple(self.model.gaussian_groups)
        if self.model.max_sh_degree != 0:
            raise ValueError("Joint revision diagnostics require degree-zero spherical harmonics")
        self.hash = self.model.hash_block
        if not self.hash.use_hash or self.hash.use_color_hash:
            raise ValueError("Matched revision map refresh requires the native uncolored occupancy hash")
        self.insert = self.hash.setOccupy
        self.query = self.hash.getOccupy
        self.hash_reference = None
        self.insertion_sizes = {}
        self.row_bases = {}
        self.cache = {}
        self.frames = []
        self.probed_queries = 0
        self.rebuilt_queries = 0
        self.query_candidates = 0
        self.pruned = 0
        self.born = 0

        def insert_and_remember(points, colors, target_size=None):
            index = int(mapper.cur_idx)
            self.insertion_sizes[records[index]["dataset_index"]] = target_size
            # Subsequent queries will see the newly added native bits.
            self.hash_reference = None
            return self.insert(points, colors, target_size)

        def query_and_verify(points, colors, target_size=None):
            actual = self.query(points, colors, target_size)
            if self.hash_reference is not None:
                self.verify_query(points, actual, target_size)
                self.rebuilt_queries += 1
                self.query_candidates += len(points)
            return actual

        self.hash.setOccupy = insert_and_remember
        self.hash.getOccupy = query_and_verify
        for group in self.groups:
            self.attach(group)

    def attach(self, group):
        group.non_trainable_params[OWNER] = torch.full(
            (group.get_num,), -1, dtype=torch.long, device=group.splats["means"].device)
        append = group.extend_gaussians_from_color_points
        prune = group.prune_by_mask
        groups_update = group.update

        def append_with_owner(points, colors, init_scale=1e-4):
            record = self.records[int(self.mapper.cur_idx)]
            assert record.get("split") != "test"
            frame = record["dataset_index"]
            assert frame in self.insertion_sizes
            owners = group.non_trainable_params[OWNER]
            assert group.get_num == len(owners)
            result = append(points, colors, init_scale)
            assert group.get_num == len(owners) + len(points)
            group.non_trainable_params[OWNER] = torch.cat((owners, owners.new_full((len(points),), frame)))
            self.cache.pop(group, None)
            self.born += len(points)
            return result

        def prune_with_owner(keep):
            before = group.non_trainable_params[OWNER]
            self.pruned += int((~keep).sum())
            result = prune(keep)
            assert torch.equal(group.non_trainable_params[OWNER], before[keep])
            self.cache.pop(group, None)
            return result

        def step_in_birth_basis():
            if not self.row_bases:
                return groups_update()
            rows, position, quaternion = self.optimizer_bases(group)
            for name, optimizer in group.optimizers.items():
                if name == "means":
                    adam_in_birth_basis(optimizer, group.splats[name], rows, position)
                elif name == "quats":
                    adam_in_birth_basis(optimizer, group.splats[name], rows, quaternion)
                else:
                    optimizer.step()
                optimizer.zero_grad()

        group.extend_gaussians_from_color_points = append_with_owner
        group.prune_by_mask = prune_with_owner
        if self.joint:
            group.update = step_in_birth_basis

    def optimizer_bases(self, group):
        if group not in self.cache:
            owners = group.non_trainable_params[OWNER]
            means = group.splats["means"]
            rows = []
            position, quaternion = [], []
            for frame, (rot, quat) in self.row_bases.items():
                indices = torch.where(owners == frame)[0]
                rows.append(indices)
                position.append(means.new_tensor(rot).expand(len(indices), -1, -1))
                quaternion.append(means.new_tensor(quat).expand(len(indices), -1, -1))
            self.cache[group] = torch.cat(rows), torch.cat(position), torch.cat(quaternion)
        return self.cache[group]

    @torch.no_grad()
    def move(self, transforms):
        moved = 0
        maximum_covariance_error = 0.
        for frame, delta in transforms.items():
            Q = delta[:3, :3]
            L = quaternion_left_matrix(Q)
            for group in self.groups:
                rows = group.non_trainable_params[OWNER] == frame
                centers = group.splats["means"]
                quats = group.splats["quats"]
                rotation = centers.new_tensor(Q)
                left = quats.new_tensor(L)
                old_quats = quats[rows]
                updated_quats = old_quats @ left.T
                centers[rows] = centers[rows] @ rotation.T + centers.new_tensor(delta[:3, 3])
                quats[rows] = updated_quats
                # Check the actual quaternion transform independently at every event.
                if len(old_quats):
                    from romo_gs.modp_render_control import basis_from_quaternion

                    scales = group.splats["scales"][rows].exp()
                    before = rotation @ basis_from_quaternion(old_quats, scales)
                    after = basis_from_quaternion(updated_quats, scales)
                    a, b = before @ before.mT, after @ after.mT
                    rel = (a - b).norm(dim=(1, 2)) / a.norm(dim=(1, 2)).clamp_min(1e-30)
                    maximum_covariance_error = max(maximum_covariance_error, float(rel.max()))
                moved += len(old_quats)
            last = self.row_bases.get(frame)
            self.row_bases[frame] = (Q, L) if last is None else (Q @ last[0], L @ last[1])
        self.cache.clear()
        return moved, maximum_covariance_error

    def verify_query(self, points, actual, target_size):
        expected = np.ones(len(points), dtype=np.bool_)
        for scale, occupied in zip(self.hash.hash_scales, self.hash_reference, strict=True):
            if target_size is not None and scale > 1 / target_size:
                break
            idx = hash_indices(points, scale, self.hash.hash_size)
            expected &= np.isin(idx, occupied, assume_unique=False, kind="sort")
        np.testing.assert_array_equal(actual, expected)

    @torch.no_grad()
    def refresh(self, frame, transforms):
        assert tuple(self.model.gaussian_groups) == self.groups
        moved, covariance_error = self.move(transforms) if self.joint else (0, 0.)
        assert covariance_error < 5e-6
        self.hash.hash_maps.fill(False)
        by_scale = [[] for _ in self.hash.hash_scales]
        probes = []
        grouped = defaultdict_points(self.groups)
        for source, points in grouped.items():
            size = self.insertion_sizes[source]
            self.insert(points, None, size)
            for i, scale in enumerate(self.hash.hash_scales):
                if size is not None and scale > 1 / size:
                    break
                by_scale[i].append(hash_indices(points, scale, self.hash.hash_size))
            probes.append((size, points[::max(1, len(points) // 8)][:8]))
        self.hash_reference = [np.unique(np.concatenate(items)) if items else np.empty(0, dtype=np.int64)
                               for items in by_scale]
        for size, points in probes:
            # Exercise native positive queries and deliberately displaced probes.
            sampling = np.concatenate((points, points + np.array([9.37, 3.17, -4.29], dtype=points.dtype)))
            actual = self.query(sampling, None, size)
            assert actual[:len(points)].all()
            self.verify_query(sampling, actual, size)
            self.probed_queries += len(sampling)
        self.frames.append(dict(dataset_index=frame, revised_frames=sorted(transforms), moved_rows=moved,
                                reset_hash_from_live_rows=sum(len(points) for points in grouped.values()),
                                max_relative_covariance_error=covariance_error))

    def summary(self, output):
        from plyfile import PlyData

        groups = [self.model.gaussian_groups[i] for i in self.model.valid_groups]
        owners = torch.cat([group.non_trainable_params[OWNER] for group in groups]).cpu().numpy()
        means = torch.cat([group.splats["means"].detach() for group in groups]).cpu().numpy()
        ply = PlyData.read(output / "point_cloud.ply")["vertex"]
        np.testing.assert_array_equal(means, np.column_stack([ply[key] for key in "xyz"]))
        assert len(owners) == self.born + 4 - self.pruned
        assert int((owners < 0).sum()) == 4
        np.save(output / "birth_frame_by_ply_row.npy", owners)
        return dict(arm="joint" if self.joint else "camera-only", frames=self.frames,
                    hash_policy="rebuild native occupancy from surviving centers at nonempty revision boundaries",
                    hash_check_probes=self.probed_queries, real_post_refresh_queries=self.rebuilt_queries,
                    real_candidates_checked=self.query_candidates, admitted_birth_rows=self.born,
                    pruned_rows=self.pruned, placeholders=4, final_ply_row_alignment_exact=True)


def defaultdict_points(groups):
    batches = {}
    for group in groups:
        owners = group.non_trainable_params[OWNER].cpu().numpy()
        xyz = group.splats["means"].detach().cpu().numpy()
        for frame in np.unique(owners):
            if frame >= 0:
                batches.setdefault(int(frame), []).append(xyz[owners == frame])
    return {frame: np.concatenate(rows) for frame, rows in batches.items()}
