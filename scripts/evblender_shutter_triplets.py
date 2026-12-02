"""Prepare, track and export EvBlender's 25/50/75% event feature images."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scripts.prepare_evblender_event_frontend import CONTRAST, events_in_window, integrate, timestamp_chunks

GAMMA = 2.2
PHASES = (.25, .5, .75)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def hash_file(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_images(scene, output, midpoint_reference=None):
    """Evaluate all phases directly from one full, unquantized exposure integral."""
    raw_dir = scene / "images_1"
    timeline = raw_dir / "timestamps.npz"
    with np.load(timeline, allow_pickle=False) as timing:
        start, end = (timing[f"timestamps_{k}"].astype(np.float64) * 1000 for k in ("start", "end"))
    if len(start) != len(end) or np.any(end < start):
        raise ValueError("Invalid EvBlender exposure timestamps")
    output.mkdir(parents=True, exist_ok=False)
    images = output / "features"
    images.mkdir()
    rows = []
    event_file = scene / "events.h5"
    with h5py.File(event_file, "r") as events:
        blocks = timestamp_chunks(events["t"])
        for i in np.flatnonzero(end > start):
            image_path = raw_dir / f"{i:02d}.png"
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
            gray = rgb @ np.array([.299, .587, .114])
            h, w = gray.shape
            (t, x, y, p), _, _ = events_in_window(events, blocks, start[i], end[i])
            if not (np.all((x >= 0) & (x < w) & (y >= 0) & (y < h))
                    and np.all((start[i] <= t) & (t < end[i])) and np.isin(p, (0, 1)).all()):
                raise ValueError(f"Unexpected event payload for frame {i}")
            xy = y.astype(np.int64) * w + x
            integral, midpoint = integrate(t, xy, p, h * w, start[i], end[i], CONTRAST, GAMMA)
            normalizer = integral.reshape(h, w) ** (1 / GAMMA)
            levels = 2 * p.astype(np.int8) - 1
            phases = []
            for k, phase in enumerate(PHASES):
                time = (start[i] + end[i]) / 2 if k == 1 else start[i] + (end[i] - start[i]) * phase
                latest = np.searchsorted(t, time, side="right")
                prefix = np.bincount(xy[:latest], weights=levels[:latest], minlength=h*w)
                factor = np.exp(CONTRAST * prefix).reshape(h, w)
                if k == 1:
                    np.testing.assert_array_equal(factor.ravel(), midpoint)
                    reconstructed = gray * factor / normalizer
                else:
                    reconstructed = (gray / normalizer) * factor
                pixels = np.rint(np.clip(reconstructed, 0, 255)).astype(np.uint8)
                if k == 1 and midpoint_reference is not None:
                    with Image.open(midpoint_reference / image_path.name) as image:
                        np.testing.assert_array_equal(pixels, np.asarray(image))
                path = images / f"{i:02d}-{int(phase*100):02d}.png"
                Image.fromarray(pixels).save(path)
                phases.append(dict(tracker_index=int(4*i + k), phase=phase, time_ns=float(time),
                                   path=str(path.resolve()), png_sha256=hash_file(path),
                                   pixel_sha256=sha256(pixels.tobytes()).hexdigest()))
            rows.append(dict(dataset_index=int(i), original_blur=str(image_path.resolve()),
                             original_blur_sha256=hash_file(image_path), exposure_ns=float(end[i] - start[i]),
                             events=len(t), phases=phases))
    if not rows:
        raise ValueError("No positive-exposure training frames")
    write_json(output / "features.json", dict(
        dataset=str(scene.resolve()), gamma=GAMMA, contrast=CONTRAST, offset_ns=0,
        event_file=str(event_file.resolve()), event_file_size=event_file.stat().st_size,
        exposure_metadata_sha256=hash_file(timeline), baseline_ns=float((start[0] + end[0]) / 2),
        comparison_midpoint_checked=midpoint_reference is not None, frames=rows,
    ))


def track(features_path, binary, vocab, config, output, mode):
    document = read_json(features_path)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in document["frames"]:
        for k in ([1] if mode == "midpoint" else range(3)):
            phase = row["phases"][k]
            image = row["phases"][1] if mode == "repeat-midpoint" else phase
            path = Path(image["path"])
            if hash_file(path) != image["png_sha256"]:
                raise ValueError(f"Feature changed: {path}")
            rows.append((phase["tracker_index"], (phase["time_ns"] - document["baseline_ns"]) / 1e9, path))
    if np.any(np.diff([r[1] for r in rows]) <= 0):
        raise ValueError("The shutter phase timestamps are not strictly increasing")
    schedule = output / "frames.tsv"
    schedule.write_text("".join(f"{i}\t{t:.12f}\t{p}\n" for i, t, p in rows))
    args = [binary, vocab, config, schedule, output / "orb_poses.tsv", output / "orb_landmarks.tsv",
            "--realtime", "--diagnostics", output / "orb_final"]
    with (output / "orb.log").open("w") as history:
        subprocess.run(args, stdout=history, stderr=subprocess.STDOUT,
                       env=os.environ | {"ROMO_ORB_CALIBRATED_BOOTSTRAP": "1"}, check=True)
    sidecar = output / "orb_poses.tsv.generations.tsv"
    if not sidecar.is_file():
        raise ValueError("Use an ORB bridge built with snapshot and map-generation diagnostics")
    write_json(output / "tracker_config.json", dict(mode=mode, timestamp_pacing=True,
               calibrated_bootstrap_requested=True, camera_config_sha256=hash_file(config),
               bridge_entry_sha256=hash_file(binary), vocabulary_sha256=hash_file(vocab),
               features_sha256=hash_file(features_path)))


def capture_rows(features, directory):
    phase_by_index = {p["tracker_index"]: (row["dataset_index"], p, row)
                      for row in features["frames"] for p in row["phases"]}
    paths = [directory / k for k in ("frames.tsv", "orb_poses.tsv", "orb_poses.tsv.generations.tsv")]
    frame_data = [path.read_text().splitlines() for path in paths]
    seen = set()
    image_hashes = {}
    nonmidpoint_modes = set()
    families = defaultdict(lambda: defaultdict(dict))
    for schedule, native, sidecar in zip(*frame_data, strict=True):
        i, time, image = schedule.split("\t", 2)
        i, time = int(i), float(time)
        native, sidecar = native.split("\t"), sidecar.split("\t")
        if i in seen or i not in phase_by_index or int(native[0]) != i or int(sidecar[0]) != i:
            raise ValueError("Unexpected or duplicate phase record")
        seen.add(i)
        j, phase, source = phase_by_index[i]
        expected_time = (phase["time_ns"] - features["baseline_ns"]) / 1e9
        if (abs(time - expected_time) >= 1e-12 or float(native[1]) != time or float(sidecar[1]) != time
                or native[2] != sidecar[2]):
            raise ValueError(f"Timestamp or state mismatch for ORB frame {i}")
        observed_image = Path(image).resolve()
        valid_images = [Path(phase["path"]).resolve(), Path(source["phases"][1]["path"]).resolve()]
        if observed_image not in image_hashes:
            with Image.open(observed_image) as frame:
                image_hashes[observed_image] = sha256(np.asarray(frame.convert("L")).tobytes()).hexdigest()
        actual = image_hashes[observed_image]
        real_hash, midpoint_hash = phase["pixel_sha256"], source["phases"][1]["pixel_sha256"]
        if actual not in {real_hash, midpoint_hash}:
            raise ValueError(f"Unexpected feature image for ORB frame {i}")
        if phase["phase"] != .5:
            if actual == real_hash and (actual != midpoint_hash or observed_image == valid_images[0]):
                nonmidpoint_modes.add("triplet")
            elif actual == midpoint_hash and (actual != real_hash or observed_image == valid_images[1]):
                nonmidpoint_modes.add("repeat-midpoint")
        state, map_id, generation = (int(v) for v in sidecar[2:5])
        values = np.array(native[4:], dtype=float)
        if state != 2 or int(native[3]) < 0 or len(values) != 7:
            continue
        if int(native[3]) != map_id or not np.isfinite(values).all():
            raise ValueError(f"Native ORB map-generation mismatch for {i}")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
        pose[:3, 3] = values[:3]
        families[map_id, generation][j][phase["phase"]] = dict(
            pose=pose, timestamp=expected_time, raw_frame=i, raw_pose=native, exposure=source["exposure_ns"] * 1e-9,
            rgb=source["original_blur"], rgb_sha256=source["original_blur_sha256"])
    if not any(phase_by_index[i][1]["phase"] != .5 for i in seen):
        inferred = "midpoint"
    elif len(nonmidpoint_modes) > 1:
        inferred = "mixed"
    else:
        inferred = next(iter(nonmidpoint_modes), "unknown")
    return families, inferred


def export(features_path, capture, output, family=None, frame_ids=None):
    features = read_json(features_path)
    families, inferred = capture_rows(features, capture)
    if family is None:
        if len(families) != 1:
            raise ValueError(f"Select one map generation explicitly. Available: {sorted(families)}")
        family = next(iter(families))
    if family not in families:
        raise ValueError(f"Map generation {family} has no valid native poses")
    captured = families[family]
    supported = {j for j, phases in captured.items() if set(phases) == set(PHASES)}
    use = sorted(supported if frame_ids is None else set(frame_ids))
    if len(use) < 3 or not supported.issuperset(use):
        raise ValueError(f"Need at least three requested valid triplets in one generation; available: {sorted(supported)}")
    # Set the ORB map scale exactly as the existing native midpoint prepare entry point.
    first = captured[use[0]][.5]
    native = np.loadtxt(capture / "orb_landmarks.tsv", ndmin=2)
    seed = native[(native[:, 0] == first["raw_frame"]) & (native[:, 1] == family[0]), 2:5]
    pivot = first["pose"][:3, 3]
    z = ((seed - pivot) @ first["pose"][:3, :3])[:, 2]
    units = float(np.median(z[z > 0]) / 2.)
    if not np.isfinite(units) or units <= 0:
        raise ValueError("No valid initialization depth in the first selected frame")
    output.mkdir(parents=True, exist_ok=False)
    ids = {captured[j][.5]["raw_frame"]: j for j in use}
    for name in ("orb_poses.tsv", "orb_landmarks.tsv", "orb_final.tracks.tsv"):
        raw = capture / name
        text = []
        for line in raw.read_text().splitlines():
            idx, fields = line.split("\t", 1)
            ix = int(idx)
            if ix in ids:
                text.append(f"{ids[ix]}\t{fields}\n")
        (output / name).write_text("".join(text))
    rows = []
    for j in use:
        early, mid, late = (captured[j][f] for f in PHASES)
        a, m, b = (v["pose"] for v in (early, mid, late))
        dt = late["timestamp"] - early["timestamp"]
        if abs(dt - mid["exposure"] / 2) >= 1e-12:
            raise ValueError(f"Unexpected phase separation for {j}")
        velocity = m[:3, :3].T @ (b[:3, 3] - a[:3, 3]) / units / dt
        angular = Rotation.from_matrix(m[:3, :3].T @ b[:3, :3] @ a[:3, :3].T @ m[:3, :3]).as_rotvec() / dt
        pose = m.copy()
        pose[:3, 3] = (pose[:3, 3] - pivot) / units
        rows.append(dict(dataset_index=j, split="train", timestamp=float(mid["timestamp"]), rgb=mid["rgb"],
                         rgb_sha256=mid["rgb_sha256"], exposure=mid["exposure"], c2w=pose.tolist(),
                         velocity=velocity.tolist(), angular=angular.tolist(),
                         native_frame_indices=[v["raw_frame"] for v in (early, mid, late)]))
    tracking = capture / "tracker_config.json"
    config = read_json(tracking) if tracking.exists() else {}
    declared = config.get("mode")
    if declared in ("triplet", "repeat-midpoint", "midpoint") and inferred not in (declared, "unknown"):
        raise ValueError(f"Tracker mode {declared} disagrees with delivered features ({inferred})")
    mode = declared if declared in ("triplet", "repeat-midpoint", "midpoint") else inferred
    write_json(output / "tracker_config.json", config | dict(
        mode=mode, native_midpoint_pose_capture=str(capture.resolve()), selected_generation=list(family)))
    write_json(output / "midpoint-motion.json", dict(
        map_id=family[0], map_generation=family[1], frame_ids=use, native_pivot=pivot.tolist(),
        tracker_mode=mode, tracker_mode_declared=declared, tracker_mode_inferred=inferred,
        raw_orb_units_per_map_unit=units, feature_metadata_sha256=hash_file(features_path),
        source_sha256={name: hash_file(capture / name) for name in (
            "frames.tsv", "orb_poses.tsv", "orb_landmarks.tsv", "orb_final.tracks.tsv",
            "orb_poses.tsv.generations.tsv")}, frames=rows))


def apply_motion(manifest, motion, output):
    sequence = read_json(manifest)
    capture = read_json(motion)
    motion_rows = {r["dataset_index"]: r for r in capture["frames"]}
    chosen = {r["dataset_index"] for r in sequence["frames"] if r["split"] == "train"}
    if chosen != set(motion_rows):
        raise ValueError("Prepared training IDs must equal the exported triplet IDs")
    if output.exists():
        raise FileExistsError(output)
    for row in sequence["frames"]:
        for key in ("rgb", "reference", "landmarks", "depth"):
            if key in row:
                row[key] = str((manifest.parent / row[key]).resolve())
        if row["split"] != "train":
            continue
        reference = motion_rows[row["dataset_index"]]
        if Path(reference["rgb"]).resolve() != Path(row["rgb"]) or hash_file(Path(row["rgb"])) != reference["rgb_sha256"]:
            raise ValueError("Prepared manifest does not use the original blurred RGB")
        np.testing.assert_allclose(row["c2w"], reference["c2w"], atol=1e-10, rtol=0)
        if abs(row["exposure"] - reference["exposure"]) >= 1e-12:
            raise ValueError("Exposure duration differs from the triplet capture")
        row["velocity"] = reference["velocity"]
        row["angular"] = reference["angular"]
    mode = capture.get("tracker_mode", "unknown")
    descriptions = {
        "triplet": "native ORB relative pose between real 25% and 75% feature images",
        "repeat-midpoint": "repeat-midpoint control: relative ORB pose between duplicate midpoint images",
        "mixed": "relative ORB pose between scheduled 25% and 75%; mixed feature inputs",
        "unknown": "relative ORB pose between scheduled 25% and 75%; feature inputs unverified",
    }
    sequence["shutter_initialization"] = dict(method=descriptions.get(mode, descriptions["unknown"]),
                                               tracker_mode=mode, motion_sha256=hash_file(motion))
    write_json(output, sequence)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="stage", required=True)
    stages = {
        "features": ("scene", "output"),
        "track": ("features", "binary", "vocab", "camera", "output"),
        "export": ("features", "capture", "output"),
        "apply-motion": ("manifest", "motion", "output"),
    }
    for name, fields in stages.items():
        stage = modes.add_parser(name)
        for field in fields:
            stage.add_argument(f"--{field}", type=Path, required=True)
        if name == "features":
            stage.add_argument("--midpoint-reference", type=Path, help="Verify generated 50% pixels against a saved directory")
        elif name == "track":
            stage.add_argument("--mode", choices=("triplet", "midpoint", "repeat-midpoint"), default="triplet")
        elif name == "export":
            stage.add_argument("--map-generation", nargs=2, type=int, metavar=("MAP_ID", "GENERATION"))
            stage.add_argument("--frame-ids", nargs="+", type=int)
    args = cli.parse_args()
    if args.stage == "features":
        feature_images(args.scene, args.output, args.midpoint_reference)
    elif args.stage == "track":
        track(args.features, args.binary, args.vocab, args.camera, args.output, args.mode)
    elif args.stage == "export":
        family = tuple(args.map_generation) if args.map_generation else None
        export(args.features, args.capture, args.output, family, args.frame_ids)
    else:
        apply_motion(args.manifest, args.motion, args.output)


if __name__ == "__main__":
    main()
