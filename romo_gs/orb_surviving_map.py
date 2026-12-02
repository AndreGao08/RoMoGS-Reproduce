"""Recover a surviving ORB map's membership from its native trajectory export."""

from hashlib import sha256
from pathlib import Path
import re

import numpy as np


ACTIVE_RESET = re.compile(r"(?im)^\s*SYSTEM\s*->\s*reset(?:t)?ing active map in monocular case\s*$")
FINAL_EXPORT = re.compile(
    r"(?m)^Saving trajectory to (.+?\.euroc) \.\.\.\s*$"
    r"(.*?)^End of saving trajectory to \1 \.\.\.\s*$", re.DOTALL)
ATLAS_COUNT = re.compile(r"(?m)^There are (\d+) maps in the atlas$")
MAP_SIZE = re.compile(r"(?m)^\s*Map (\d+) has (\d+) KFs\s*$")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def posthoc_membership(folder, timestamps):
    """Use native end-of-input membership only when the log confirms a map reset."""
    log_path = folder / "orb.log"
    if not log_path.is_file():
        return None
    log = log_path.read_text(errors="replace")
    resets = len(ACTIVE_RESET.findall(log))
    if not resets:
        return None

    def reject(reason):
        raise ValueError(
            f"{folder}: ORB reset its active map {resets} time(s), but {reason}. "
            "Restore the matching native .euroc export, frames.tsv and orb.log, "
            "or re-record with the bridge's --diagnostics option."
        )

    matches = FINAL_EXPORT.findall(log)
    if len(matches) != 1:
        reject("the log does not identify one complete native EuRoC trajectory export")
    name, atlas = matches[0]
    native_path = folder / Path(name).name
    schedule_path = folder / "frames.tsv"
    if not native_path.is_file() or not schedule_path.is_file():
        reject("the native trajectory or its timestamp schedule is missing")
    count = ATLAS_COUNT.findall(atlas)
    maps = [(int(map_id), int(keyframes)) for map_id, keyframes in MAP_SIZE.findall(atlas)]
    if len(count) != 1 or int(count[0]) != len(maps) or not maps or len(dict(maps)) != len(maps):
        reject("the native export does not identify the surviving Atlas maps")
    # Native SaveTrajectoryEuRoC chooses the first map with a maximum
    # keyframe count, and excludes frames whose reference KF resolves elsewhere.
    final_map, keyframes = max(maps, key=lambda row: row[1])
    if not keyframes:
        reject("the selected native Atlas map has no keyframes")

    try:
        rows = [line.split("\t", 2) for line in schedule_path.read_text().splitlines() if line]
        schedule = [(int(frame), float(stamp)) for frame, stamp, _ in rows]
        trace = np.loadtxt(native_path, ndmin=2)
    except (OSError, ValueError) as error:
        reject(f"the native trajectory or input schedule is unreadable ({error})")
    if [frame for frame, _ in schedule] != list(timestamps):
        reject("the native export's schedule and first-seen pose TSV list different frames")
    seconds = np.array([stamp for _, stamp in schedule])
    tsv = np.array(list(timestamps.values()))
    tolerance = max(2e-9, 4 * np.spacing(np.max(np.abs(seconds), initial=0.)))
    if (not np.isfinite(seconds).all() or not np.isfinite(tsv).all()
            or np.any(np.diff(seconds) <= 2 * tolerance)
            or not np.allclose(seconds, tsv, rtol=0, atol=tolerance)):
        reject("the scheduled timestamps do not match the first-seen pose TSV uniquely")
    if (trace.shape[1] != 8 or not len(trace) or not np.isfinite(trace).all()
            or np.any(np.linalg.norm(trace[:, 4:], axis=1) < 1e-9)):
        reject("the native EuRoC export contains no valid trajectory")
    stamps = trace[:, 0] * 1e-9
    if np.any(np.diff(stamps) < -tolerance):
        reject("native export timestamps are out of arrival order")
    native_frames = set()
    for stamp in stamps:
        right = int(np.searchsorted(seconds, stamp))
        near = [i for i in (right - 1, right) if 0 <= i < len(seconds) and abs(seconds[i] - stamp) <= tolerance]
        if len(near) != 1:
            reject(f"native timestamp {stamp:.9f} has no unique scheduled frame")
        native_frames.add(schedule[near[0]][0])
    return final_map, native_frames, dict(
        method="posthoc_native_euroc_surviving_map_membership",
        confirmed_active_resets=resets, surviving_map_id=final_map,
        native_member_frame_ids=sorted(native_frames), timestamp_tolerance_seconds=float(tolerance),
        sources={path.name: file_hash(path) for path in (native_path, schedule_path, log_path)},
    )


def generation_membership(folder, timestamps, states, valid_poses):
    """Choose a coordinate family from map generations observed on each arrival."""
    path = folder / "orb_poses.tsv.generations.tsv"
    if not path.is_file():
        return None
    parsed = []
    try:
        for line in path.read_text().splitlines():
            frame, seconds, state, map_id, generation, reset_count = line.split("\t")
            parsed.append((int(frame), float(seconds), int(state), int(map_id), int(generation), int(reset_count)))
    except ValueError as error:
        raise ValueError(f"Malformed ORB generation sidecar {path}") from error
    bad_capture = f"ORB generation sidecar {path} does not match the first-seen pose TSV"
    if len(parsed) != len(states):
        raise ValueError(bad_capture)
    if not parsed:
        raise ValueError(f"Empty ORB generation sidecar {path}")

    families = {}
    segments = []
    last_reset = 0
    last_map_generation = {}
    for capture, recorded in zip(parsed, states, strict=True):
        frame, seconds, state, map_id, generation, reset_count = capture
        actual_frame, actual_state, actual_map = recorded
        if (frame != actual_frame or seconds != timestamps[frame] or state != actual_state
                or (actual_map >= 0 and map_id != actual_map)
                or not 0 <= generation <= reset_count or reset_count < last_reset
                or (map_id >= 0 and generation < last_map_generation.get(map_id, 0))):
            raise ValueError(bad_capture)
        last_reset = reset_count
        if map_id >= 0:
            last_map_generation[map_id] = generation
        key = map_id, generation
        if not segments or (segments[-1]["map_id"], segments[-1]["map_generation"]) != key:
            segments.append(dict(map_id=map_id, map_generation=generation,
                                 first_arriving_frame=frame, last_arriving_frame=frame, valid_frames=[]))
        segment = segments[-1]
        segment["last_arriving_frame"] = frame
        if frame in valid_poses:
            segment["valid_frames"].append(frame)
            families.setdefault(key, []).append(frame)
    if not families:
        raise ValueError(f"ORB generation sidecar {path} contains no valid first-seen poses")
    # Dict insertion order makes equal-size ties prefer the first observed family.
    key, selected = max(families.items(), key=lambda item: len(item[1]))
    valid_frames = set(selected)
    return key[0], valid_frames, dict(
        method="whole_capture_first_seen_map_generation_selection",
        confirmed_active_resets=last_reset, selected_map_id=key[0], selected_map_generation=key[1],
        generation_metadata_visibility="per_arrival", selection_visibility="whole_capture",
        segments=segments, sources={path.name: file_hash(path)},
    )
