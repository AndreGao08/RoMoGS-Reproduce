"""Build and score paired Tanabata maps from archived midpoint and shutter-triplet tracking."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import os
import resource
import subprocess
import sys
from time import perf_counter, time_ns

import numpy as np
from scipy.spatial.transform import Rotation

from run_tanabata_shape_loss_pair import HOLD, RUNS, WORK, read, save, sha

OUT = RUNS / "evblender-tanabata-event-triplet-mapping"
FRONTEND = RUNS / "evblender-event-shutter-triplet-frontend"
SCENE = "blurtanabata"
DATA = Path("/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender")
TEMPLATE = RUNS / "evblender-modp-iteration-budget" / SCENE / "100-pose8"
TYPES = ("repeat_adjacent", "triplet_adjacent", "triplet_shutter")
CAPTURES = {"repeat": "repeat_midpoint", "triplet": "shutter_triplet"}


def captures():
    fit_summary = read(FRONTEND / "results.json")
    scene = fit_summary["scenes"][SCENE]
    source = FRONTEND / SCENE
    phase = read(source / "feature-evidence.json")
    assert sha(source / "feature-evidence.json") == scene["feature_evidence_sha256"]
    found = {}
    for repeat in (1, 2):
        for arm, folder in CAPTURES.items():
            directory = source / folder / f"repeat-{repeat}"
            capture = read(directory / "first_seen.json")
            assert capture["hashes"] == scene["runs"][f"{folder}/{repeat}"]["first_seen_hashes"]
            for f, h in capture["hashes"].items():
                assert sha(Path(f)) == h
            valid = {r["frame"]: r for r in capture["records"] if r["phase_index"] == 1 and r["valid_pose"] is not None}
            assert len({(r["map_id"], r["generation"]) for r in valid.values()}) == 1
            found[repeat, arm] = dict(directory=directory, pose=valid, source=capture)
    common = set.intersection(*(set(x["pose"]) for x in found.values()))
    phase_ready = []
    for repeat in (1, 2):
        ready = set()
        local = defaultdict(dict)
        for r in found[repeat, "triplet"]["source"]["records"]:
            if r["valid_pose"] is not None:
                local[r["frame"]][r["phase_index"]] = r
        for j, triplet in local.items():
            if len(triplet) == 3 and len({(r["map_id"], r["generation"]) for r in triplet.values()}) == 1:
                ready.add(j)
        phase_ready.append(ready)
        found[repeat, "triplet"]["within_exposure"] = local
    ids = sorted(common.intersection(*phase_ready))
    assert len(ids) >= 3 and not set(ids) & set(HOLD)
    evidence = dict(common_midpoints_before_phase_support=sorted(common), selected_training_ids=ids,
                    phase_available={r: sorted(v) for r, v in enumerate(phase_ready, 1)},
                    heldout_ids=HOLD, source_frozen_results_sha256=sha(FRONTEND / "results.json"),
                    phase_evidence_sha256=sha(source / "feature-evidence.json"),
                    original_training_rgb_sha256={str(r["frame"]): r["input_sha256"] for r in phase["frames"]
                                                 if r["frame"] in ids})
    return found, ids, evidence


def rewrite_midpoints(record, ids, output):
    directory = record["directory"]
    chosen = {record["pose"][j]["frame_id"]: j for j in ids}
    output.mkdir(parents=True)
    for name in ("orb_poses.tsv", "orb_landmarks.tsv", "orb_final.tracks.tsv"):
        lines = []
        for line in (directory / name).read_text().splitlines():
            first, fields = line.split("\t", 1)
            if int(first) in chosen:
                lines.append(f"{chosen[int(first)]}\t{fields}\n")
        assert lines
        (output / name).write_text("".join(lines))
    save(output / "tracker_config.json", dict(features=8500, fast_threshold=8, min_fast=3, clahe=False,
          timestamp_pacing=True, timestamp_source="archived actual midpoint",
          calibrated_bootstrap_requested=True))
    return output


def normalize_track(tracks, prepared):
    raw = np.loadtxt(tracks / "orb_landmarks.tsv", ndmin=2)
    first = next(row for row in prepared["frames"] if row["split"] == "train")
    fields = next(line.split("\t") for line in (tracks / "orb_poses.tsv").read_text().splitlines()
                  if int(line.split("\t", 1)[0]) == first["dataset_index"])
    pose = np.asarray(fields[4:], dtype=float)
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    seed = raw[(raw[:, 0] == first["dataset_index"]) & (raw[:, 1] == int(fields[3])), 2:5]
    z = ((seed - pose[:3]) @ rotation)[:, 2]
    units = float(np.median(z[z > 0.]) / 2.)
    assert units > 0.
    return units, pose[:3]


def phase_motion(local, row, units, pivot):
    i = row["dataset_index"]
    endpoints = local[i]
    a, m, b = (np.asarray(endpoints[k]["valid_pose"]) for k in (0, 1, 2))
    pose = np.asarray(row["c2w"])
    np.testing.assert_allclose(m[:3, :3], pose[:3, :3], atol=1e-10, rtol=0)
    np.testing.assert_allclose((m[:3, 3] - pivot) / units, pose[:3, 3], atol=1e-10, rtol=0)
    dt = endpoints[2]["timestamp"] - endpoints[0]["timestamp"]
    assert abs(dt - row["exposure"] / 2) < 1e-12
    local_d = m[:3, :3].T @ (b[:3, 3] - a[:3, 3]) / units
    local_w = Rotation.from_matrix(m[:3, :3].T @ b[:3, :3] @ a[:3, :3].T @ m[:3, :3]).as_rotvec()
    return (local_d / dt).tolist(), (local_w / dt).tolist()


def prepare():
    from argparse import Namespace

    from romo_gs.deblurnerf import prepare as prepare_input
    from scripts.fit_modp_reprojection_gauge import fit_scene

    for repeat in (1, 2):
        partial = OUT / f"repeat-{repeat}"
        if partial.exists():
            partial.rename(partial.with_name(f"{partial.name}.incomplete-preparation-{time_ns()}"))
    formed, ids, evidence = captures()
    print("Matched training frames", ids, flush=True)
    for (repeat, arm), record in formed.items():
        base = OUT / f"repeat-{repeat}" / arm
        tracks = rewrite_midpoints(record, ids, base / "midpoint-tracks")
        args = Namespace(scene=DATA / SCENE, output=base / "reference-input", fps=34.064516129032256,
                         evblender_metadata=True, tracks=tracks, depth_model=WORK / "romo-sources/MODP/DepthCov-Modified/models/scannet.ckpt",
                         depth_std=.06, train_frame_ids=ids, track_timestamps=False, known_cameras=False,
                         no_depth_cache=True, exposure_fraction=None, motion_init="adjacent", alignment="robust_orientation",
                         generator_translation_limit=None, generator_euler_limit=None, generator_samples=10)
        prepare_input(args)
        full = read(args.output / "sequence.json")
        assert [r["dataset_index"] for r in full["frames"] if r["split"] == "train"] == ids
        assert [r["dataset_index"] for r in full["frames"] if r["split"] == "test"] == HOLD
        path = args.output / "sequence.json"
        gauge = fit_scene(SCENE, tracks, None, DATA, manifest_path=path)
        assert [r["dataset_index"] for r in gauge["all_fitted"]["per_frame"]] == ids
        save(base / "training-pixel-gauge.json", gauge)
        # Mapper receives only the original train images with captured ORB geometry.
        document = deepcopy(full)
        document.pop("held_out_pose_alignment")
        document["frames"] = [r for r in document["frames"] if r["split"] == "train"]
        for row in document["frames"]:
            idx = row["dataset_index"]
            expected_rgb = DATA / SCENE / "images_1" / f"{idx:02d}.png"
            assert Path(row["rgb"]).resolve() == expected_rgb.resolve()
            assert sha(expected_rgb) == evidence["original_training_rgb_sha256"][str(idx)]
            assert row["exposure"] > 0 and "reference" not in row and "depth" not in row
            row["landmarks"] = str((args.output / row["landmarks"]).resolve())
        save(base / "training-adjacent.json", document)
        if arm == "triplet":
            units, pivot = normalize_track(tracks, full)
            updated = deepcopy(document)
            changed = {}
            for old, row in zip(document["frames"], updated["frames"], strict=True):
                row["velocity"], row["angular"] = phase_motion(record["within_exposure"], row, units, pivot)
                assert old | {"velocity": row["velocity"], "angular": row["angular"]} == row
                changed[row["dataset_index"]] = dict(estimate_velocity_map_units_per_second=row["velocity"],
                                                     estimate_camera_rad_per_second=row["angular"])
            save(base / "training-shutter.json", updated)
            save(base / "phase-initialization.json", dict(orb_raw_to_map_divisor=units, motions=changed))
        print("Frozen inputs and independent gauge", repeat, arm, flush=True)
    save(OUT / "input-evidence.json", evidence)


def locations(repeat, design):
    family, init = design.split("_", 1)
    base = OUT / f"repeat-{repeat}"
    reference = base / family
    return reference, reference / f"training-{init}.json", base / design


def train(repeat, design):
    _, manifest, output = locations(repeat, design)
    output.mkdir(exist_ok=True)
    run = output / "map"
    complete = ("summary.json", "point_cloud.ply", "adam-budget-trace.json", "tracked_info.json", "camera_motion.json")
    exec_file = output / "execution.json"
    if all((run / f).is_file() for f in complete) and exec_file.exists() and read(exec_file)["exit_code"] == 0:
        return
    log = output / "map.log"
    suffix = f".incomplete-{time_ns()}"
    for f in (run, log, exec_file):
        if f.exists():
            f.rename(f.with_name(f.name + suffix))
    archived = TEMPLATE / "execution.json"
    args = read(archived)["argv"].copy()
    for name, value in (("--manifest", manifest), ("--output", run), ("--steps", 25)):
        args[args.index(name) + 1] = str(value)
    start = perf_counter()
    save(OUT / "status.json", dict(state="training", repeat=repeat, design=design))
    with log.open("x") as stream:
        result = subprocess.run([sys.executable, "-u", str(WORK / "run_tanabata_shape_loss_pair.py"),
                                 "--train-entry", *args], stdout=stream, stderr=subprocess.STDOUT)
    save(exec_file, dict(argv=args, exit_code=result.returncode, wall_seconds=perf_counter()-start,
                         template_sha256=sha(archived)))
    if result.returncode or any(not (run / k).is_file() for k in complete):
        raise RuntimeError(f"Map incomplete {repeat} {design}, see {log}")
    print("Trained", repeat, design, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "queue", "score"), default="queue", nargs="?")
    args = parser.parse_args()
    assert os.sched_getaffinity(0) == set(range(24, 28))
    assert resource.getrlimit(resource.RLIMIT_STACK)[0] == 64 * 1024 * 1024
    OUT.mkdir(exist_ok=True)
    try:
        if args.stage != "score" and not (OUT / "input-evidence.json").exists():
            save(OUT / "status.json", dict(state="preparing"))
            prepare()
        if args.stage == "prepare":
            save(OUT / "status.json", dict(state="prepared"))
            return
        if args.stage == "queue":
            for repeat in (1, 2):
                for variant in TYPES:
                    train(repeat, variant)
        save(OUT / "status.json", dict(state="scoring"))
        from score_tanabata_event_triplet_maps import score

        score()
        save(OUT / "status.json", dict(state="complete", report=str(OUT / "Tanabata三时刻建图对照.md")))
    except Exception as e:
        save(OUT / "status.json", dict(state="stopped", reason=str(e)))
        raise


if __name__ == "__main__":
    main()
