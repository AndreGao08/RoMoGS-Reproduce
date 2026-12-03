"""Native ORB capture geometry and the two-pass Ceres solve."""
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation


FINAL_EXPORT = re.compile(
    r"(?m)^Saving trajectory to (.+?\.euroc) \.\.\.\s*$"
    r"(.*?)^End of saving trajectory to \1 \.\.\.\s*$", re.DOTALL)
MAP_SIZE = re.compile(r"(?m)^\s*Map (\d+) has (\d+) KFs\s*$")
ACTIVE_RESET = re.compile(r"(?im)^\s*SYSTEM\s*->\s*reset(?:t)?ing active map in monocular case\s*$")


def read_euroc_poses(path, schedule):
    ids = np.array(list(schedule))
    seconds = np.array(list(schedule.values()))
    trace = np.loadtxt(path, ndmin=2)
    if (not len(trace) or trace.shape[1] != 8 or not np.isfinite(trace).all()
            or np.any(np.linalg.norm(trace[:, 4:], axis=1) < 1e-9)):
        raise ValueError("Invalid EuRoC pose export")
    tolerance = max(2e-9, 4 * np.spacing(np.abs(seconds).max()))
    poses = {}
    for timestamp, *values in trace:
        matched = ids[np.isclose(seconds, timestamp * 1e-9, rtol=0, atol=tolerance)]
        if len(matched) != 1 or int(matched[0]) in poses:
            raise ValueError("EuRoC timestamp does not identify one unique training frame")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
        pose[:3, 3] = values[:3]
        poses[int(matched[0])] = pose
    return poses


def retriangulate_orb(rows, poses, intrinsics):
    """Triangulate shared ORB landmark IDs in the exported trajectory's gauge."""
    fx, fy, cx, cy = intrinsics
    rows = rows[np.argsort(rows[:, 2], kind="stable")]
    cameras = {i: np.linalg.inv(p)[:3] for i, p in poses.items()}
    landmarks = []
    for track in np.split(rows, np.flatnonzero(np.diff(rows[:, 2])) + 1):
        if len(np.unique(track[:, 0])) < 2:
            continue
        projections = np.stack([cameras[int(i)] for i in track[:, 0]])
        xy = (track[:, 6:8] - [cx, cy]) / [fx, fy]
        equations = xy[:, :, None] * projections[:, 2:3] - projections[:, :2]
        _, _, vh = np.linalg.svd(equations.reshape(-1, 4), full_matrices=False)
        point = vh[-1]
        if abs(point[3]) < 1e-10:
            continue
        point = point / point[3]
        local = projections @ point
        positive = local[:, 2] > 1e-7
        error = np.linalg.norm((local[:, :2] / np.maximum(local[:, 2:], 1e-7) - xy) * [fx, fy], axis=1)
        good = positive & (error <= 3 * 1.2 ** track[:, 8])
        if len(np.unique(track[good, 0])) >= 2:
            for row in track[good]:
                landmarks.append([row[0], *point[:3], *row[6:8]])
    table = np.asarray(landmarks)
    if not len(table) or set(table[:, 0]) != set(poses):
        raise ValueError("Missing consistent multi-view landmarks for an exported camera")
    return table


def reproject(w2c, points, intrinsics):
    local = np.einsum("nij,nj->ni", w2c[:, :3, :3], points) + w2c[:, :3, 3]
    return local[:, :2] / np.maximum(local[:, 2:], 1e-7) * intrinsics[:2] + intrinsics[2:], local[:, 2]


def initialize(w2c, rows, intrinsics, indices):
    points, observations = [], []
    rows = rows[np.isin(rows[:, 0], list(indices))]
    rows = rows[np.argsort(rows[:, 2], kind="stable")]
    for group in np.split(rows, np.flatnonzero(np.diff(rows[:, 2])) + 1):
        if len(np.unique(group[:, 0])) < 2:
            continue
        # Prioritize the sharper octave, then the earlier export for repeated views.
        group = group[np.argsort(group[:, 8], kind="stable")]
        _, preferred = np.unique(group[:, 0], return_index=True)
        group = group[preferred]
        camera_ids = np.array([indices[int(i)] for i in group[:, 0]])
        projection = w2c[camera_ids, :3]
        pixels = group[:, 6:8]
        xy = (pixels - intrinsics[2:]) / intrinsics[:2]
        equations = xy[:, :, None] * projection[:, 2:3] - projection[:, :2]
        _, _, vh = np.linalg.svd(equations.reshape(-1, 4), full_matrices=False)
        if abs(vh[-1, 3]) < 1e-10:
            continue
        point = vh[-1, :3] / vh[-1, 3]
        projected, depths = reproject(w2c[camera_ids], np.broadcast_to(point, (len(group), 3)), intrinsics)
        error = np.linalg.norm(projected - pixels, axis=1)
        good = (depths > 1e-5) & (error < 10 * 1.2 ** group[:, 8])
        # Only retain points with enough triangulation angle to constrain depth.
        rays = np.einsum("nji,nj->ni", projection[good, :3, :3], np.c_[xy[good], np.ones(good.sum())])
        if len(rays) < 2:
            continue
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        if np.min(rays @ rays.T) > np.cos(np.deg2rad(.25)):
            continue
        observations.extend((i, len(points), *p, 1.2 ** -octave)
                            for i, p, octave in zip(camera_ids[good], pixels[good], group[good, 8], strict=True))
        points.append(point)
    return np.asarray(points), np.asarray(observations)


def first_pass(poses, rows, intrinsics, folder, solver):
    active = sorted(poses)
    # Fix first pose and one translation component of a distinct camera for Sim(3).
    origin = poses[active[0]]
    transform = np.linalg.inv(origin)
    initial = np.linalg.inv(np.array([transform @ poses[i] for i in active]))
    indices = {frame: j for j, frame in enumerate(active)}
    points, obs = initialize(initial, rows, intrinsics, indices)
    if not len(points):
        raise ValueError("No geometrically usable ORB tracks")
    used = set(obs[:, 0].astype(int))
    # Some initialized keyframes have no exported pixels, e.g. the first frame.
    # Preserve their unmodified native camera and solve the connected observed views.
    if len(used) < len(active):
        active = [i for i in active if indices[i] in used]
        origin = poses[active[0]]
        transform = np.linalg.inv(origin)
        initial = np.linalg.inv(np.array([transform @ poses[i] for i in active]))
        indices = {frame: j for j, frame in enumerate(active)}
        points, obs = initialize(initial, rows, intrinsics, indices)
    if len(active) < 3 or set(obs[:, 0].astype(int)) != set(range(len(active))):
        raise ValueError("BA camera graph lacks the required multi-view support")
    camera_values = np.c_[Rotation.from_matrix(initial[:, :3, :3]).as_rotvec(), initial[:, :3, 3]]
    index, axis = np.unravel_index(np.abs(camera_values[1:, 3:]).argmax(), (len(active) - 1, 3))
    folder.mkdir(parents=True)
    source, solution = folder / "ceres-input.txt", folder / "ceres-solution.txt"
    with source.open("w") as stream:
        print(len(active), len(points), len(obs), index + 1, axis + 3, *intrinsics, file=stream)
        for a in (camera_values, points, obs):
            np.savetxt(stream, a, fmt="%.17g")
    with (folder / "ceres.log").open("w") as log:
        subprocess.run([str(solver.resolve()), str(source), str(solution)], check=True, stdout=log, stderr=log)
    result = np.loadtxt(solution, max_rows=len(active))
    output = np.tile(np.eye(4), (len(active), 1, 1))
    output[:, :3, :3] = Rotation.from_rotvec(result[:, :3]).as_matrix()
    output[:, :3, 3] = result[:, 3:]
    optimized_points = np.loadtxt(solution, skiprows=len(active), ndmin=2)
    ids, point_ids = obs[:, :2].astype(int).T
    def measure(w2c, pts):
        pixels, depths = reproject(w2c[ids], pts[point_ids], intrinsics)
        error = np.linalg.norm(pixels - obs[:, 2:4], axis=1)
        return dict(median_px=float(np.median(error)), rmse_px=float(np.sqrt(np.mean(error**2))),
                    positive_depth_fraction=float(np.mean(depths > 0)))
    metrics = dict(before=measure(initial, points), after=measure(output, optimized_points),
                   optimized_ids=active, landmarks=len(points), observations=len(obs))
    return {**poses, **dict(zip(active, origin @ np.linalg.inv(output), strict=True))}, metrics


def matrix(parameters):
    result = np.repeat(np.eye(4)[None], len(parameters), axis=0)
    result[:, :3, :3] = Rotation.from_rotvec(parameters[:, :3]).as_matrix()
    result[:, :3, 3] = parameters[:, 3:]
    return result


def solve_two_pass(poses, rows, intrinsics, folder, solver):
    first, first_metrics = first_pass(poses, rows, intrinsics, folder / "pass1", solver)
    active = first_metrics["optimized_ids"]
    with (folder / "pass1" / "ceres-input.txt").open() as stream:
        n_cameras, n_points, n_observations, gauge_frame, gauge_axis = map(int, stream.readline().split()[:5])
        observations = np.loadtxt(stream, skiprows=n_cameras + n_points, ndmin=2)
    first_solution = folder / "pass1" / "ceres-solution.txt"
    first_values = np.loadtxt(first_solution, max_rows=n_cameras)
    xyz = np.loadtxt(first_solution, skiprows=n_cameras, ndmin=2)
    cameras, tracks = observations[:, :2].astype(int).T
    uv, z = reproject(matrix(first_values)[cameras], xyz[tracks], intrinsics)
    residual = np.linalg.norm(uv - observations[:, 2:4], axis=1)
    valid = (z > 0) & np.isfinite(residual)
    threshold_px = 2.5
    inlier = (residual <= threshold_px) & valid
    track_support = np.bincount(tracks[inlier], minlength=n_points)
    keep = inlier & (track_support[tracks] >= 2)
    camera_ids = np.unique(cameras[keep])
    point_ids = np.unique(tracks[keep])
    if len(camera_ids) < 3:
        raise ValueError("Fewer than three cameras survive the residual cut")
    if camera_ids[0] != 0 or gauge_frame not in camera_ids:
        raise ValueError("The existing gauge anchor has no retained observations")
    scale_camera = np.searchsorted(camera_ids, gauge_frame)
    retained = observations[keep].copy()
    retained[:, :2] = np.c_[np.searchsorted(camera_ids, cameras[keep]),
                             np.searchsorted(point_ids, tracks[keep])]
    stage = folder / "pass2"
    stage.mkdir()
    source, solution = stage / "ceres-input.txt", stage / "ceres-solution.txt"
    with source.open("w") as stream:
        print(len(camera_ids), len(point_ids), len(retained), scale_camera, gauge_axis, *intrinsics, file=stream)
        for table in (first_values[camera_ids], xyz[point_ids], retained):
            np.savetxt(stream, table, fmt="%.17g")
    with (stage / "ceres.log").open("w") as log:
        subprocess.run([str(solver.resolve()), str(source), str(solution)], stdout=log, stderr=log, check=True)
    parameters = np.loadtxt(solution, max_rows=len(camera_ids))
    points = np.loadtxt(solution, skiprows=len(camera_ids), ndmin=2)
    camera_rows, point_rows = retained[:, :2].astype(int).T
    matrices = matrix(parameters)
    uv, z = reproject(matrices[camera_rows], points[point_rows], intrinsics)
    error = np.linalg.norm(uv - retained[:, 2:4], axis=1)
    supported = [active[i] for i in camera_ids]
    refined = poses[active[0]] @ np.linalg.inv(matrices)
    second = {**first, **dict(zip(supported, refined, strict=True))}
    per_frame = {}
    for i, frame_id in enumerate(active):
        frame = cameras == i
        per_frame[frame_id] = dict(before=int(frame.sum()), above_2p5=int((frame & (residual > threshold_px)).sum()),
                                   removed=int((frame & ~keep).sum()), remaining=int((frame & keep).sum()))
    cut = dict(threshold_px=threshold_px, input_observations=n_observations,
               above_2p5=int((residual > threshold_px).sum()),
               pass1_nonpositive_or_nonfinite=int((~valid).sum()),
               pass2_nonpositive_depth=int((~(z > 0)).sum()), removed_total=int((~keep).sum()),
               removed_unsupported_track_observations=int((inlier & ~keep).sum()),
               remaining=int(keep.sum()), pass2_supported_camera_ids=supported,
               pass2_median_px=float(np.median(error)), pass2_rmse_px=float(np.sqrt(np.mean(error**2))),
               per_frame=per_frame)
    return second, dict(optimization=first_metrics, cut=cut,
                        c2w_pass1={i: pose.tolist() for i, pose in first.items()})


def read_capture(folder, images, visits, intrinsics, fps):
    """Check exact arrival order, calibration, and one reset-free native map."""
    frames = [line.split("\t", 2) for line in (folder / "frames.tsv").read_text().splitlines()]
    if len(frames) != len(visits):
        raise ValueError("ORB capture does not contain the complete 67-visit schedule")
    schedule = {}
    for index, ((visit, timestamp, path), physical) in enumerate(zip(frames, visits, strict=True)):
        seconds = float(timestamp)
        if int(visit) != index or abs(seconds - index / fps) > 2e-9:
            raise ValueError("ORB arrival IDs and timestamps must match the monotonic schedule")
        if not np.isfinite(seconds) or (index and seconds <= schedule[index - 1]):
            raise ValueError("ORB arrival times must be finite and strictly increasing")
        if not Path(path).is_absolute() or Path(path).resolve() != images[physical]:
            raise ValueError(f"ORB visit {index} does not match physical image {physical}")
        schedule[index] = seconds

    config = (folder / "camera.yaml").read_text()
    camera_k = [float(re.search(rf"(?m)^Camera1\.{key}:\s*(\S+)", config)[1])
                for key in ("fx", "fy", "cx", "cy")]
    if not np.allclose(camera_k, intrinsics, atol=1e-8, rtol=0):
        raise ValueError("ORB capture calibration does not match the requested intrinsics")

    log = (folder / "orb.log").read_text(errors="replace")
    exports = [body for name, body in FINAL_EXPORT.findall(log) if Path(name).name == "orb_final.euroc"]
    maps = MAP_SIZE.findall(exports[0]) if len(exports) == 1 else []
    if ACTIVE_RESET.search(log) or len(maps) != 1:
        raise ValueError("Two-pass BA requires one reset-free native map; re-record this capture")
    map_id = int(maps[0][0])
    raw = [line.split("\t") for line in (folder / "orb_poses.tsv").read_text().splitlines()]
    if [int(row[0]) for row in raw] != list(schedule) or not np.allclose(
            [float(row[1]) for row in raw], list(schedule.values()), rtol=0, atol=2e-9):
        raise ValueError("ORB pose TSV must report all 67 scheduled arrivals")
    generations = folder / "orb_poses.tsv.generations.tsv"
    if generations.is_file():
        sidecar = [line.split("\t") for line in generations.read_text().splitlines()]
        if len(sidecar) != len(raw) or any(
                len(meta) != 6 or int(meta[0]) != int(row[0]) or float(meta[1]) != float(row[1])
                or int(meta[2]) != int(row[2]) or (int(row[3]) >= 0 and int(meta[3]) != int(row[3]))
                or (int(meta[4]), int(meta[5])) != (0, 0)
                for meta, row in zip(sidecar, raw, strict=True)):
            raise ValueError("ORB generation sidecar is inconsistent or contains an active-map reset")
    tracked = {int(row[0]) for row in raw if int(row[2]) == 2 and int(row[3]) == map_id
               and len(row) == 11 and np.isfinite(np.asarray(row[4:], dtype=float)).all()}
    if {int(row[3]) for row in raw if int(row[2]) == 2 and int(row[3]) >= 0} != {map_id}:
        raise ValueError("Native trajectory and first-seen ORB observations use different maps")

    native = read_euroc_poses(folder / "orb_final.euroc", schedule)
    keyframes = read_euroc_poses(folder / "orb_final.keyframes.euroc", schedule)
    if not keyframes:
        raise ValueError("Missing native ORB keyframes")
    origin = np.linalg.inv(next(iter(keyframes.values())))
    expressed = {i: origin @ pose for i, pose in keyframes.items()}
    shared = sorted(native.keys() & expressed.keys())
    if len(shared) < 3:
        raise ValueError("Insufficient shared native frame and keyframe poses")
    first, second = (np.stack([table[i] for i in shared]) for table in (native, expressed))
    center_rmse = np.sqrt(np.mean(np.sum((first[:, :3, 3] - second[:, :3, 3]) ** 2, axis=1)))
    span = np.linalg.norm(np.ptp(second[:, :3, 3], axis=0))
    relative = first[:, :3, :3] @ second[:, :3, :3].transpose(0, 2, 1)
    angle_rmse = np.sqrt(np.mean(np.degrees(Rotation.from_matrix(relative).magnitude()) ** 2))
    if angle_rmse > .5 or center_rmse > max(1e-5, .02 * span):
        raise ValueError("Native ORB frame/keyframe gauges disagree")
    for index in expressed.keys() - native.keys():
        native[index] = expressed[index]

    chosen, poses = {}, {}
    for arrival, pose in sorted(native.items()):
        physical = visits[arrival]
        if physical not in poses:
            chosen[physical], poses[physical] = arrival, pose
    if sorted(poses) != list(range(len(images))):
        raise ValueError(f"Missing native ORB poses for physical frames {sorted(set(range(len(images))) - poses.keys())}")
    rows = np.loadtxt(folder / "orb_final.tracks.tsv", ndmin=2)
    if rows.shape[1] != 9 or not np.isfinite(rows).all() or not np.isin(rows[:, 0], list(schedule)).all():
        raise ValueError("Invalid native ORB tracks")
    if set(rows[:, 1]) != {map_id}:
        raise ValueError("Native ORB tracks contain points from another map")
    ba_rows = rows[np.isin(rows[:, 0], list(tracked & native.keys()))]
    ba_rows[:, 0] = np.asarray(visits)[ba_rows[:, 0].astype(int)]
    rows[:, 0] = np.asarray(visits)[rows[:, 0].astype(int)]
    return poses, chosen, ba_rows, rows
