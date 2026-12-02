"""Replay event-derived shutter triplets through native ORB, with midpoint frequency control."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from romo_gs.deblurnerf import robust_orientation_similarity
from romo_gs.evblender import ev_trajectory, llff
from scripts.prepare_evblender_event_frontend import CONTRAST, events_in_window, integrate, timestamp_chunks

WORK = Path(__file__).resolve().parent
VENDOR = WORK / "romo-sources"
BRIDGE = VENDOR / "orb-generation-bridge"
BINARY = BRIDGE / "romo_orb"
VOCAB = VENDOR / "ORB_SLAM3/Vocabulary/ORBvoc.txt"
RUNS = Path("runs/validation")
ROOT = RUNS / "evblender-event-shutter-triplet-frontend"
MID_ARCH = RUNS / "evblender-orb-shutter-phase/event-frontend-gamma22"
DATA = Path("/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender")
HOLD = [0, 8, 16, 24, 32]
SCENES = ("blurfactory", "blurtanabata")
MODES = ("midpoint", "repeat_midpoint", "shutter_triplet")
PHASES = (.25, .5, .75)
GAMMA = 2.2


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def angle(r):
    return float(np.rad2deg(Rotation.from_matrix(r).magnitude()))


def relative(a, b):
    return a[:3, :3].T @ b[:3, :3], a[:3, :3].T @ (b[:3, 3] - a[:3, 3])


def lex_median(values):
    if not len(values):
        return {"n": 0}
    bounds = np.quantile(values, [.1, .5, .9])
    return dict(n=len(values), p10=float(bounds[0]), median=float(bounds[1]), p90=float(bounds[2]))


def prepare(scene):
    archive_dir = MID_ARCH / scene
    audited = read(archive_dir / "event-image-audit.json")
    source = DATA / scene
    assert Path(audited["dataset"]).resolve() == source.resolve()
    assert audited["contrast"] == CONTRAST == .2 and audited["exposure_gamma"] == GAMMA and audited["delay_ns"] == 0
    timeline = source / "images_1/timestamps.npz"
    assert sha(timeline) == audited["exposure_metadata_sha256"]
    with np.load(timeline) as timing:
        opens, closes = [timing[f"timestamps_{key}"].astype(np.float64) * 1000.
                         for key in ("start", "end")]
    train = np.flatnonzero(opens < closes).tolist()
    assert len(train) == 29 and np.flatnonzero(opens == closes).tolist() == HOLD
    base = ROOT / scene
    base.mkdir()
    features = base / "features"
    features.mkdir()
    archived_frames = {r["dataset_index"]: r for r in audited["per_frame"]}
    assert set(train) == set(archived_frames)
    outputs = []
    with h5py.File(source / "events.h5", "r") as event:
        chunks = timestamp_chunks(event["t"])
        for i in train:
            record = archived_frames[i]
            lo, hi = opens[i], closes[i]
            assert (record["start_ns"], record["end_ns"]) == (lo, hi)
            values, _, _ = events_in_window(event, chunks, lo, hi)
            t, x, y, p = values
            assert np.all((lo <= t) & (t < hi)) and np.isin(p, (0, 1)).all() and len(t) == record["events"]
            raw = source / "images_1" / f"{i:02d}.png"
            assert raw.resolve() == Path(record["raw_blur"]).resolve()
            with Image.open(raw) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
            gray = rgb @ np.array([.299, .587, .114])
            h, w = gray.shape
            assert (h, w) == (400, 600) and np.all((x < w) & (y < h))
            idx = y.astype(np.int64) * w + x
            curve_mean, mid_mult = integrate(t, idx, p, h * w, lo, hi, CONTRAST, GAMMA)
            normal = curve_mean.reshape(h, w) ** (1 / GAMMA)
            start_encoded = gray / normal
            polarities = 2 * p.astype(np.int8) - 1
            frames = {}
            for k, f in enumerate(PHASES):
                instant = (lo + hi) / 2 if f == .5 else lo + (hi - lo) * f
                prefix = int(np.searchsorted(t, instant, side="right"))
                weight = np.exp(CONTRAST * np.bincount(idx[:prefix], weights=polarities[:prefix],
                                                        minlength=h * w)).reshape(h, w)
                if f == .5:
                    np.testing.assert_array_equal(weight.flatten(), mid_mult)
                    encoded = np.rint(np.clip(gray * weight / normal, 0, 255)).astype(np.uint8)
                    with Image.open(record["feature_image"]) as old:
                        np.testing.assert_array_equal(encoded, np.asarray(old))
                    archived_sha = sha(Path(record["feature_image"]))
                else:
                    encoded = np.rint(np.clip(start_encoded * weight, 0, 255)).astype(np.uint8)
                    archived_sha = None
                file = features / f"{i:02d}-{int(f*100):02d}.png"
                Image.fromarray(encoded).save(file)
                frames[k] = dict(path=str(file.resolve()), pixel_sha256=sha256(
                    encoded.tobytes()).hexdigest(), png_sha256=sha(file), archive_midpoint_png_sha256=archived_sha,
                    tracker_index=4 * i + k, phase=f, native_ns=float(instant))
            outputs.append(dict(frame=i, input_sha256=sha(raw), window_ns=[lo, hi], events=len(t), phases=frames))
    cfg = archive_dir / "track/camera.yaml"
    shutil.copyfile(cfg, base / "camera.yaml")
    report = dict(scene=scene, gamma=GAMMA, contrast=CONTRAST, offset=0, input_timing_sha256=sha(timeline),
                  tracker_config_sha256=sha(cfg), archived_midpoints_audit_sha256=sha(archive_dir / "event-image-audit.json"),
                  frames=outputs, midpoint_all_equal=True, baseline_clock_ns=float((opens[0] + closes[0]) / 2))
    save(base / "feature-evidence.json", report)
    print(scene, "prepared", len(outputs), "exposures, midpoint pixels exact", flush=True)
    return report


def native_run(scene, features, mode, repeat):
    base = ROOT / scene
    folder = base / mode / f"repeat-{repeat}"
    folder.mkdir(parents=True)
    schedule = []
    for row in features["frames"]:
        for k in ([1] if mode == "midpoint" else range(3)):
            entry = row["phases"][k]
            image = row["phases"][1 if mode == "repeat_midpoint" else k]["path"]
            t = (entry["native_ns"] - features["baseline_clock_ns"]) / 1e9
            schedule.append((entry["tracker_index"], t, image, row["frame"], k))
    assert np.all(np.diff([v[1] for v in schedule]) > 0)
    path = folder / "frames.tsv"
    path.write_text("".join(f"{i}\t{t:.12f}\t{p}\n" for i, t, p, _, _ in schedule))
    pose_path = folder / "orb_poses.tsv"
    point_path = folder / "orb_landmarks.tsv"
    native = [BINARY, VOCAB, base / "camera.yaml", path, pose_path, point_path,
              "--realtime", "--diagnostics", folder / "orb_final"]
    with (folder / "orb.log").open("w") as log:
        subprocess.run(native, env=os.environ | {"ROMO_ORB_CALIBRATED_BOOTSTRAP": "1"},
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    generation_path = pose_path.with_suffix(".tsv.generations.tsv")
    generations = [line.split("\t") for line in generation_path.read_text().splitlines()]
    raw_poses = [line.split("\t") for line in pose_path.read_text().splitlines()]
    point_count = Counter(int(line.split("\t", 1)[0]) for line in point_path.read_text().splitlines())
    records = []
    for item, pose, gen in zip(schedule, raw_poses, generations, strict=True):
        i, t, _, frame, phase = item
        assert int(pose[0]) == int(gen[0]) == i and float(pose[1]) == float(gen[1])
        assert abs(float(pose[1]) - t) < 1e-12 and pose[2] == gen[2]
        state, point_map = [int(x) for x in pose[2:4]]
        map_id, generation, active_resets = [int(x) for x in gen[3:6]]
        if point_map >= 0:
            assert point_map == map_id
        c2w = None
        values = np.array(pose[4:], dtype=float)
        if state == 2 and map_id >= 0 and len(values) == 7 and np.isfinite(values).all():
            out = np.eye(4)
            out[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
            out[:3, 3] = values[:3]
            c2w = out.tolist()
        records.append(dict(frame=frame, phase_index=phase, frame_id=i, timestamp=t, state=state,
                            map_id=map_id, generation=generation, active_resets=active_resets,
                            landmark_count=point_count[i], valid_pose=c2w))
    files = [path, pose_path, point_path, generation_path, folder / "orb_final.tracks.tsv", folder / "orb_final.events.tsv"]
    result = dict(records=records, hashes={str(p): sha(p) for p in files})
    save(folder / "first_seen.json", result)
    print(scene, mode, repeat, "midpoints", sum(r["valid_pose"] is not None and r["phase_index"] == 1 for r in records),
          "resets", max(r["active_resets"] for r in records), flush=True)
    return result


def groups(result):
    out = defaultdict(dict)
    for row in result["records"]:
        if row["phase_index"] != 1 or row["valid_pose"] is None:
            continue
        family = row["map_id"], row["generation"]
        out[family][row["frame"]] = np.array(row["valid_pose"])
    return out


def common_alignment(src, gt, ids):
    a = np.array([src[i] for i in ids])
    b = np.array([gt[i] for i in ids])
    if len(ids) < 3 or min(np.linalg.norm(np.ptp(a[:, :3, 3], axis=0)),
                           np.linalg.norm(np.ptp(b[:, :3, 3], axis=0))) < 1e-7:
        return None
    scale, rot, shift = robust_orientation_similarity(a, b)
    return (scale, rot, shift) if scale > 0 else None


def errors(poses, gt, ids, transform, train_order):
    rows = []
    relative_rows = []
    if transform is not None:
        s, R, t = transform
        for i in ids:
            a, b = poses[i], gt[i]
            rows.append(dict(frame=i, rotation_deg=angle(b[:3, :3].T @ R @ a[:3, :3]),
                             center_native=float(np.linalg.norm(s * R @ a[:3, 3] + t - b[:3, 3]))))
    for i, j in zip(ids, ids[1:]):
        if train_order.index(j) - train_order.index(i) != 1:
            continue
        R, T = relative(poses[i], poses[j])
        gR, gT = relative(gt[i], gt[j])
        norm = np.linalg.norm(gT) * np.linalg.norm(T)
        relative_rows.append(dict(frames=[i, j], rotation_deg=angle(gR.T @ R),
                                  displacement_direction_deg=float(np.rad2deg(np.arccos(np.clip(gT @ T / norm, -1., 1.))))
                                  if norm > 1e-12 else None,
                                  displacement_vector_native=float(np.linalg.norm(transform[0] * T - gT))
                                  if transform is not None else None))
    return dict(absolute=rows, adjacent=relative_rows,
                summary={key: lex_median([r[key] for r in data if r[key] is not None])
                         for data, fields in ((rows, ("rotation_deg", "center_native")),
                                              (relative_rows, ("displacement_direction_deg", "displacement_vector_native")))
                         for key in fields},
                adjacent_rotation_deg=lex_median([r["rotation_deg"] for r in relative_rows]))


def native_sweeps(result, features, source):
    if not result["records"] or len(result["records"]) == 29:
        return []
    _, trajectory = ev_trajectory(source, np.zeros(3), 1.)
    atlas = defaultdict(dict)
    for row in result["records"]:
        if row["valid_pose"] is not None:
            atlas[row["frame"]][row["phase_index"]] = row
    movement = []
    for item in features["frames"]:
        i = item["frame"]
        packed = atlas[i]
        if set(packed) != {0, 1, 2} or len({(v["map_id"], v["generation"]) for v in packed.values()}) != 1:
            continue
        time = [item["phases"][k]["native_ns"] / 1e9 for k in range(3)]
        r, c = trajectory(np.array(time))
        estimated = [np.array(packed[k]["valid_pose"]) for k in range(3)]
        turn, d = relative(estimated[0], estimated[2])
        ref_turn, ref_d = r[0].T @ r[2], r[0].T @ (c[2] - c[0])
        norm = np.linalg.norm(d) * np.linalg.norm(ref_d)
        movement.append(dict(frame=i, map_family=[packed[1]["map_id"], packed[1]["generation"]],
                             estimated_rotation_deg=angle(turn), gt_rotation_deg=angle(ref_turn),
                             relative_rotation_error_deg=angle(ref_turn.T @ turn),
                             estimated_delta_in_phase25_camera_raw_units=d.tolist(),
                             gt_delta_in_phase25_camera_native_units=ref_d.tolist(),
                             translation_direction_deg=float(np.rad2deg(np.arccos(np.clip(d @ ref_d / norm, -1, 1))))
                             if norm > 1e-12 else None))
    return movement


def evaluate(scene, features, runs):
    # Tracker and feature artifacts are frozen before reading any physical poses.
    gt, _, _ = llff(DATA / scene / "poses_bounds.npy")
    order = [row["frame"] for row in features["frames"]]
    per_run = {}
    for name, result in runs.items():
        mids = [r for r in result["records"] if r["phase_index"] == 1]
        per_run[name] = dict(
            midpoint_states=dict(Counter(r["state"] for r in mids)),
            all_states=dict(Counter(r["state"] for r in result["records"])),
            reset_count=max(r["active_resets"] for r in result["records"]),
            reset_increments=[dict(frame=b["frame"], phase=b["phase_index"],
                                   count=b["active_resets"] - a["active_resets"])
                              for a, b in zip(result["records"], result["records"][1:])
                              if b["active_resets"] > a["active_resets"]],
            same_generation_midpoint_coverage=[dict(map_id=k[0], generation=k[1], count=len(v), frames=list(v))
                                                for k, v in groups(result).items()],
            missing_midpoints=[r["frame"] for r in mids if r["valid_pose"] is None],
            first_seen_hashes=result["hashes"], within_exposure_25_to_75=native_sweeps(result, features, DATA / scene))
    comparisons = []
    for n in (1, 2):
        for a, b in combinations(MODES, 2):
            left, right = [f"{mode}/{n}" for mode in (a, b)]
            g1, g2 = groups(runs[left]), groups(runs[right])
            comparison = dict(arms=[left, right], common_generation_pairs=[])
            for (e, p), (f, q) in product(g1.items(), g2.items()):
                ids = sorted(set(p) & set(q))
                if not ids:
                    continue
                ap, aq = common_alignment(p, gt, ids), common_alignment(q, gt, ids)
                comparable = ap is not None and aq is not None
                fit = {k: dict(scale=v[0], rotation=v[1].tolist(), translation=v[2].tolist())
                       for k, v in ((left, ap), (right, aq)) if v is not None}
                measures = {left: errors(p, gt, ids, ap if comparable else None, order),
                            right: errors(q, gt, ids, aq if comparable else None, order)}
                scaled_sweeps = {}
                if comparable:
                    for arm, family, aligned in ((left, e, ap), (right, f, aq)):
                        usable = [row for row in per_run[arm]["within_exposure_25_to_75"]
                                  if row["frame"] in ids and row["map_family"] == list(family)]
                        for row in usable:
                            estimated = aligned[0] * np.asarray(row["estimated_delta_in_phase25_camera_raw_units"])
                            actual = np.asarray(row["gt_delta_in_phase25_camera_native_units"])
                            scaled_sweeps.setdefault(arm, []).append(dict(
                                frame=row["frame"], estimated_length_native=float(np.linalg.norm(estimated)),
                                actual_length_native=float(np.linalg.norm(actual)),
                                displacement_vector_error_native=float(np.linalg.norm(estimated - actual)),
                                relative_rotation_error_deg=row["relative_rotation_error_deg"],
                            ))
                comparison["common_generation_pairs"].append(dict(generations=[list(e), list(f)], ids=ids,
                                                                    comparable_absolute=comparable, fitted=fit,
                                                                    measures=measures, scaled_sweeps=scaled_sweeps))
            comparisons.append(comparison)
    return dict(feature_evidence_sha256=sha(ROOT / scene / "feature-evidence.json"), runs=per_run,
                native_pose_sha256=sha(DATA / scene / "poses_bounds.npy"), comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        ROOT.mkdir()
    frozen = {}
    for scene in SCENES:
        features = read(ROOT / scene / "feature-evidence.json") if args.score_only else prepare(scene)
        if args.score_only:
            for frame in features["frames"]:
                frame["phases"] = {int(key): phase for key, phase in frame["phases"].items()}
        runs = {}
        for repeat in (1, 2):
            for mode in MODES:
                runs[f"{mode}/{repeat}"] = (read(ROOT / scene / mode / f"repeat-{repeat}/first_seen.json")
                                            if args.score_only else native_run(scene, features, mode, repeat))
        frozen[scene] = features, runs
    save(ROOT / "results.json", dict(
        method="29 blurred training views only, within each exposure's native events; 25/50/75% grayscale rebuilt "
               "from the same exact full-window normalizer; fixed gamma 2.2, C=.2, zero offset. Native capture first "
               "and freeze both repeats of all arms; GT used only afterward on common actual midpoints. "
               "Report every map generation pair on its own common frames. No geometry stitched across resets.",
        within_exposure="Per-frame relative pose 25% to 75% only when all three poses are valid in the same generation; "
                        "rotation and translation direction are scale-free, translation vectors are in separate units.",
        binary_sha256=sha(BRIDGE / "romo_orb.bin"), loaded_orb_library_sha256=sha(BRIDGE / "lib/libORB_SLAM3.so"),
        vocabulary_sha256=sha(VOCAB), calibrated_bootstrap=True, wall_pacing="native timestamps with --realtime",
        availability="Every reconstructed gray image requires the complete blurred RGB exposure and its event window. "
                     "The replay uses physical timestamps for geometry, rather than claiming real-time delivery before exposure closes.",
        scenes={scene: evaluate(scene, *stage) for scene, stage in frozen.items()},
    ))


if __name__ == "__main__":
    main()
