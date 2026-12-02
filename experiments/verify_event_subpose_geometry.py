"""Recompute scale-free relative motion from native ORB poses and timed dataset poses."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from verify_ev_dataset_gt import DATA, cv_poses

OUT = Path("runs/validation/evblender-event-shutter-triplet-frontend")
MODES = ("midpoint", "repeat_midpoint", "shutter_triplet")


def raw_track(folder):
    poses = [row.split() for row in (folder / "orb_poses.tsv").read_text().splitlines()]
    generations = [row.split() for row in (folder / "orb_poses.tsv.generations.tsv").read_text().splitlines()]
    track = {}
    for pose, family in zip(poses, generations, strict=True):
        assert pose[:3] == family[:3]
        if int(pose[2]) == 2 and len(pose) == 11:
            frame, phase = divmod(int(pose[0]), 4)
            center = np.array(pose[4:7], dtype=float)
            rotation = Rotation.from_quat(np.array(pose[7:], dtype=float))
            assert pose[3] == family[3]
            track[frame, phase] = (rotation, center, tuple(family[3:5]))
    return track


def errors(first, second, ref_first, ref_second):
    def local(a, b):
        return a[0].inv() * b[0], a[0].inv().apply(b[1] - a[1])
    rotation, translation = local(first, second)
    real_rotation, real_translation = local(ref_first, ref_second)
    angle = float(np.degrees((rotation * real_rotation.inv()).magnitude()))
    norms = np.linalg.norm(translation) * np.linalg.norm(real_translation)
    if norms < 1e-12:
        return angle, None
    a = translation / np.linalg.norm(translation)
    b = real_translation / np.linalg.norm(real_translation)
    direction = np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)), a @ b))
    return angle, float(direction)


def verify(scene, score):
    raw = DATA / scene
    middle, _ = cv_poses(raw / "poses_bounds.npy")
    dense, _ = cv_poses(raw / "all_poses_bounds.npy")
    times = np.load(raw / "all_timestamps.npy").astype(float)
    interpolate = Slerp(times, Rotation.from_matrix(dense[:, :3, :3]))
    with np.load(raw / "images_1/timestamps.npz") as bounds:
        starts, ends = (bounds[k] for k in ("timestamps_start", "timestamps_end"))
    frames = np.flatnonzero(ends > starts).tolist()
    reference = {}
    for frame in frames:
        for phase in range(3):
            t = starts[frame] + (phase + 1) * .25 * (ends[frame] - starts[frame])
            position = np.array([np.interp(t, times, dense[:, axis, 3]) for axis in range(3)])
            reference[frame, phase] = (interpolate(t), position)
        assert np.linalg.norm(reference[frame, 1][1] - middle[frame, :3, 3]) < 1e-9

    result = {}
    for repeat in (1, 2):
        tracks = {m: raw_track(OUT / scene / m / f"repeat-{repeat}") for m in MODES}
        shared = [i for i in frames if all((i, 1) in tr for tr in tracks.values())]
        adjacent = [(i, j) for i, j in zip(frames, frames[1:]) if i in shared and j in shared
                    and all(tr[i, 1][2] == tr[j, 1][2] for tr in tracks.values())]
        sweep_frames = [i for i in frames if all(all((i, k) in tr for k in range(3)) and
                        len({tr[i, k][2] for k in range(3)}) == 1 for tr in [tracks[m] for m in MODES[1:]])]
        for name, track in tracks.items():
            record = score["runs"][f"{name}/{repeat}"]
            med = lambda rows, k: float(np.median([r[k] for r in rows if r[k] is not None]))
            mid = [errors(track[i, 1], track[j, 1], reference[i, 1], reference[j, 1]) for i, j in adjacent]
            summary = dict(midpoints=sum((i, 1) in track for i in frames), common_adjacent=len(adjacent),
                           adjacent_rotation_deg=med(mid, 0), adjacent_direction_deg=med(mid, 1))
            assert summary["midpoints"] == 29-len(record["missing_midpoints"])
            if name != "midpoint":
                full = {r["frame"]: r for r in record["within_exposure_25_to_75"]}
                rows = []
                for i in sweep_frames:
                    measured = errors(track[i, 0], track[i, 2], reference[i, 0], reference[i, 2])
                    expected = (full[i]["relative_rotation_error_deg"], full[i]["translation_direction_deg"])
                    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-6)
                    rows.append(measured)
                summary.update(common_sweeps=len(rows), sweep_rotation_deg=med(rows, 0), sweep_direction_deg=med(rows, 1))
            result[f"{name}/{repeat}"] = summary
    return result


if __name__ == "__main__":
    report = json.loads((OUT/"results.json").read_text())
    checked = {s: verify(s, report["scenes"][s]) for s in ("blurfactory","blurtanabata")}
    (OUT/"independent-relative-geometry.json").write_text(json.dumps(checked, indent=2) + "\n")
    print(json.dumps(checked, indent=1))
