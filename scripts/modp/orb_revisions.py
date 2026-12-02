"""Causal replay of same-recording ORB pose revisions for public MODP."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from romo_gs.deblurnerf import read_orb
from romo_gs.modp_render_control import CameraPoseOptimizer


def pose(values):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


class RevisionTimeline:
    def __init__(self, records, capture):
        files = ("frames.tsv", "orb_poses.tsv", "orb_landmarks.tsv", "orb_final.pose-revisions.tsv")
        self.hashes = {name: sha256((capture / name).read_bytes()).hexdigest() for name in files}
        self.arrivals = [int(row.split("\t")[0]) for row in (capture / "frames.tsv").read_text().splitlines()]
        self.ordinal = {frame: i for i, frame in enumerate(self.arrivals)}
        train = {r["dataset_index"]: np.asarray(r["c2w"]) for r in records if r.get("split") != "test"}
        held_out = {r["dataset_index"] for r in records if r.get("split") == "test"}
        if held_out.intersection(self.arrivals):
            raise ValueError("Revision capture contains held-out frames")
        raw, points, maps, _ = read_orb(capture, self.arrivals)
        if set(raw) != set(train) or len(maps) != 1 or (capture / "orb_final.events.tsv").read_text().strip():
            raise ValueError("Revision capture and immediate input must share one ORB map and the same training IDs")
        self.map_id = next(iter(maps))
        first = min(raw, key=self.ordinal.__getitem__)
        self.pivot = raw[first][:3, 3].copy()
        seed = points[points[:, 0] == first, 2:5]
        seed_z = ((seed - self.pivot) @ raw[first][:3, :3])[:, 2]
        self.units = float(np.median(seed_z[seed_z > 0]) / 2)
        if not np.isfinite(self.units) or self.units <= 0:
            raise ValueError("Invalid ORB map normalization")
        self.initial = train
        for frame, expected in train.items():
            np.testing.assert_allclose(self.normalized(raw[frame]), expected, rtol=0, atol=1e-11)
        timestamps = np.loadtxt(capture / "orb_poses.tsv", usecols=(0, 1), ndmin=2)
        assert list(timestamps[:, 0].astype(int)) == self.arrivals
        by_time = {round(float(stamp), 9): int(frame) for frame, stamp in timestamps}
        rows = np.loadtxt(capture / "orb_final.pose-revisions.tsv", ndmin=2)
        assert rows.shape[1] == 12 and np.isfinite(rows).all()
        self.events = defaultdict(dict)
        birth = {}
        for row in rows:
            now, target = int(row[0]), by_time[round(float(row[2]), 9)]
            assert by_time[round(float(row[1]), 9)] == now
            assert self.ordinal[target] <= self.ordinal[now]
            if target not in train or int(row[4]) != self.map_id:
                continue
            value = pose(row[5:])
            if now == target:
                assert target not in birth
                np.testing.assert_allclose(value, raw[target], rtol=0, atol=3e-6)
                birth[target] = value
            else:
                assert target not in self.events[now]
                self.events[now][target] = value
        assert set(birth) == set(train)
        self.birth = birth

    def normalized(self, native):
        result = native.copy()
        result[:3, 3] = (result[:3, 3] - self.pivot) / self.units
        return result

    def due(self, after_ordinal, through_ordinal):
        """Coalesce all arrivals since the last mapper frame, keeping the latest per target."""
        latest = {}
        for now in self.arrivals[after_ordinal + 1:through_ordinal + 1]:
            for target, value in self.events.get(now, {}).items():
                latest[target] = now, value
        return latest


class RevisionPoseOptimizer(CameraPoseOptimizer):
    """Keep Adam in its original basis while expressing its pose delta in the current world axes."""

    def __init__(self, num_frames, config):
        super().__init__(num_frames, config)
        self.world_basis = {}

    def rebase(self, camera, world_rotation):
        index = camera.cam_opt_idx
        if index < 0:
            return
        offset = self.offsets[index]
        change = offset[0].new_tensor(world_rotation)
        old = self.world_basis.get(id(offset))
        self.world_basis[id(offset)] = change if old is None else change @ old
        self.frozen_poses.pop(index, None)

    def transform(self, offset, raw):
        basis = self.world_basis.get(id(offset))
        if basis is not None:
            offset = tuple(basis @ value for value in offset)
        return super().transform(offset, raw)


def rebase_camera(camera, new_camera_to_world, optimizer, graph, opt_log):
    old_raw = camera.get_raw_pose().detach().cpu().numpy().astype(np.float64)
    old_refined = camera.get_pose().detach().cpu().numpy().astype(np.float64)
    # W2C_old * WorldChange^-1 is W2C_new; all camera-local values are invariant.
    new_raw = np.linalg.inv(new_camera_to_world)
    world_change = new_camera_to_world @ old_raw
    inverse_change = np.linalg.inv(world_change)
    np.testing.assert_allclose(old_raw @ inverse_change, new_raw, atol=2e-6, rtol=0)
    camera.raw_pose = camera.raw_pose.new_tensor(new_raw)
    camera.pose = camera.raw_pose
    camera.pos3D = new_camera_to_world[:3, 3].copy()
    optimizer.rebase(camera, world_change[:3, :3])

    # MODP's camera graph uses world-space cached ORB points. Preserve their
    # camera-local values and depths while updating that cache with the pose.
    rotation = world_change[:3, :3]
    shift = world_change[:3, 3]
    camera.pts = (camera.pts @ rotation.T + shift).astype(camera.pts.dtype)
    color_points = camera.color_pts_depth.copy()
    color_points[:, :3] = color_points[:, :3] @ rotation.T + shift
    camera.color_pts_depth = color_points
    index = camera.cam_idx
    if index in graph.camIdx_to_kfIdx:
        graph.kf_cameras_pos3D[graph.camIdx_to_kfIdx[index]] = camera.pos3D
    for other, entries in graph.covisibility_dict.items():
        if other == index:
            entries.clear()
        else:
            entries.pop(index, None)
    if graph.last_kf_info is not None and graph.last_kf_info["cam_idx"] == index:
        graph.last_kf_info.update(pose=camera.get_raw_pose().detach().cpu().numpy(), pts=camera.pts)

    refined = camera.get_pose().detach().cpu().numpy()
    exact = old_refined @ inverse_change
    np.testing.assert_allclose(refined, exact, atol=6e-6, rtol=0)
    opt_log["tracked_poses"][camera.name] = refined
    _, _, is_keyframe = opt_log["poses_pair"][index]
    opt_log["poses_pair"][index] = camera.get_raw_pose().detach().cpu().numpy(), refined, is_keyframe
    old_delta = old_refined @ np.linalg.inv(old_raw)
    new_delta = refined @ np.linalg.inv(new_raw)
    return float(np.max(np.abs(old_delta - new_delta)))


class CausalOrbRevisionReplay:
    def __init__(self, mapper, records, capture, map_state=None):
        self.mapper = mapper
        self.records = records
        self.capture = Path(capture)
        self.timeline = RevisionTimeline(records, self.capture)
        self.map_state = None
        self.camera_to_world = self.timeline.initial.copy()
        if map_state is not None:
            from scripts.modp.revision_map_state import RevisionMapState

            self.map_state = RevisionMapState(mapper, records, joint=map_state == "refresh-joint")
        self.seen = {}
        self.last_native = dict(self.timeline.birth)
        self.ordinal = -1
        self.rows = []
        self.pose_errors = []
        self.adam_steps = 0
        self.pose_steps = 0
        mapper.camera_optimizer = RevisionPoseOptimizer(len(records), mapper.configs["Mapper"]["CameraOptimizer"])

        get_frame = mapper.get_frame
        gaussian_update = mapper.gaussians.update
        pose_update = mapper.camera_optimizer.step

        def next_frame():
            camera = get_frame()
            if camera is not None:
                self.before_frame(camera)
            return camera

        def update_gaussians(*args, **kwargs):
            self.adam_steps += 1
            return gaussian_update(*args, **kwargs)

        def update_poses():
            self.pose_steps += 1
            return pose_update()

        mapper.get_frame = next_frame
        mapper.gaussians.update = update_gaussians
        mapper.camera_optimizer.step = update_poses

    @torch.no_grad()
    def before_frame(self, camera):
        start = perf_counter()
        record = self.records[camera.cam_idx]
        assert record.get("split") != "test"
        current = record["dataset_index"]
        ordinal = self.timeline.ordinal[current]
        assert ordinal > self.ordinal and current not in self.seen
        updated = []
        transforms = {}
        for target, (released, native) in self.timeline.due(self.ordinal, ordinal).items():
            assert target in self.seen and self.timeline.ordinal[target] < self.timeline.ordinal[released] <= ordinal
            if np.allclose(native, self.last_native[target], rtol=0, atol=1e-12):
                continue
            revision = self.timeline.normalized(native)
            error = rebase_camera(self.seen[target], revision, self.mapper.camera_optimizer,
                                  self.mapper.kf_graph, self.mapper.opt_log)
            self.pose_errors.append(error)
            updated.append(dict(dataset_index=target, available_at=released, local_pose_delta_error=error))
            self.last_native[target] = native
            if self.map_state is not None:
                transforms[target] = revision @ np.linalg.inv(self.camera_to_world[target])
                self.camera_to_world[target] = revision
        if transforms:
            self.map_state.refresh(current, transforms)
        self.seen[current] = camera
        self.ordinal = ordinal
        self.rows.append(dict(dataset_index=current, revisions=updated, history_changed=len(updated),
                              gaussian_adam_steps_before_frame=self.adam_steps,
                              pose_adam_steps_before_frame=self.pose_steps,
                              revision_seconds=perf_counter() - start))

    def save(self, path):
        cameras = {}
        with torch.no_grad():
            for frame, cam in self.seen.items():
                cameras[frame] = dict(final_raw_w2c=cam.get_raw_pose().cpu().tolist(),
                                      final_refined_w2c=cam.get_pose().cpu().tolist())
        path.write_text(json.dumps(dict(
            capture=str(self.capture), replay_source="pre-recorded ORB revision TSV at recorded arrival times",
            input_hashes=self.timeline.hashes, map_id=self.timeline.map_id,
            pivot=self.timeline.pivot.tolist(), native_units_per_map_unit=self.timeline.units,
            prefix_audit="Run scripts.audit_modp_revision_state independently; no repeated prefix audit during replay",
            map_state=None if self.map_state is None else self.map_state.summary(path.parent),
            max_preserved_local_pose_delta_error=max(self.pose_errors, default=0.),
            gaussian_adam_steps=self.adam_steps, pose_adam_steps=self.pose_steps,
            frames=self.rows, final_cameras=cameras,
            unapplied_arrivals_after_last_mapper_frame=self.timeline.arrivals[self.ordinal + 1:],
            ), indent=2, allow_nan=False) + "\n")


def synchronize_exported_poses(run):
    """Pair each final refined pose with its final raw pose; preserve the arrival snapshot."""
    control = json.loads((run / "control.json").read_text())
    if "orb_pose_revisions" not in control:
        raise ValueError(f"No causal ORB revision replay to synchronize in {run}")
    records = json.loads(Path(control["manifest"]).read_text())["frames"]
    audit_file = run / "causal-orb-replay.json"
    audit = json.loads(audit_file.read_text())
    final = audit["final_cameras"]
    tracked_file = run / "tracked_info.json"
    tracked = json.loads(tracked_file.read_text())
    expected = {r["dataset_index"] for r in records if r.get("split") != "test"}
    actual = set()
    for camera in tracked["cameras"]:
        record = records[camera["uid"]]
        assert record.get("split") != "test"
        frame = record["dataset_index"]
        assert frame not in actual
        actual.add(frame)
        final_pose = final[str(frame)]
        arrival = camera.setdefault("arrival_raw_pose", camera["raw_pose"])
        np.testing.assert_allclose(arrival, np.linalg.inv(record["c2w"]), rtol=0, atol=3e-6)
        pose = camera.setdefault("pose", final_pose["final_refined_w2c"])
        np.testing.assert_array_equal(pose, final_pose["final_refined_w2c"])
        camera["raw_pose"] = final_pose["final_raw_w2c"]
    assert actual == expected == {int(frame) for frame in final}
    temporary = tracked_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(tracked, indent=4, allow_nan=False) + "\n")
    temporary.replace(tracked_file)
    if "replay_source" not in audit:
        audit["replay_source"] = "pre-recorded ORB revision TSV at recorded arrival times"
        temporary = audit_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        temporary.replace(audit_file)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synchronize-export", type=Path, nargs="+", required=True)
    for run in parser.parse_args().synchronize_export:
        synchronize_exported_poses(run)
