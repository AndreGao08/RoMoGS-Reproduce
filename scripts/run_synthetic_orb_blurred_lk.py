"""Run an isolated blurred-RGB ORB correction and later score the frozen public MODP map."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import yaml

from romo_gs.deblurnerf import official_split
from scripts.fit_modp_reprojection_gauge import fit_scene, hash_file, load, save
from scripts.refine_orb_blurred_lk import SOURCE_FILES
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_orb_sharp_feature_control import checked_manifest, geometry
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm

HOLDOUT = [0, 8, 16, 24, 32]


def anchor(args, scene):
    if args.policy == "sharp-common":
        score = load(args.sharp_control / scene / "score.json")
        return score["common_training_ids"], score["blurred"]
    archive = args.archive / scene / "take-0"
    map_dir = args.projected_correct / scene / "projected-correct"
    path = Path(load(map_dir / "control.json")["manifest"])
    summaries = load(args.projected_correct / scene / "factorial-scores.json")
    return summaries["scores"]["projected-correct"]["training_frame_ids"], dict(
        manifest=str(path), map=str(map_dir), gauge=str(archive / "training-pixel-gauge.json"),
        score=summaries["scores"]["projected-correct"])


def isolated_capture(source, work, ids):
    sandbox = work / "blurred-only-input"
    sandbox.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        if name == "frames.tsv":
            continue
        if not (sandbox / name).exists():
            shutil.copyfile(source / name, sandbox / name)
        assert hash_file(source / name) == hash_file(sandbox / name)
    rows = []
    images = sandbox / "rgb"
    images.mkdir(exist_ok=True)
    for line in (source / "frames.tsv").read_text().splitlines():
        frame, stamp, path = line.split("\t", 2)
        index = int(frame)
        assert index not in HOLDOUT
        if index not in ids:
            continue
        target = images / f"{index:03d}.png"
        if not target.exists():
            shutil.copyfile(path, target)
        assert hash_file(Path(path)) == hash_file(target)
        rows.append(f"{frame}\t{stamp}\t{target.resolve()}\n")
    (sandbox / "frames.tsv").write_text("".join(rows))
    return sandbox


def estimate(source, target, ids, log):
    result = target / "lk-pose-decisions.json"
    if result.exists():
        existing = load(result)
        assert existing["ids"] == ids
        assert existing["source_sha256"] == {name: hash_file(source / name) for name in SOURCE_FILES}
        return existing
    move_partial(target)
    move_partial(log)
    exit_code = command("scripts.refine_orb_blurred_lk", [
        "--source", source, "--output", target, "--train-frame-ids", *ids, "--holdout-ids", *HOLDOUT,
    ], log)
    if exit_code:
        raise RuntimeError(f"LK subprocess failed ({exit_code}); see {log}")
    return load(result)


def run_scene(args, scene, metrics=None, device=None):
    work = args.output / args.policy / scene
    work.mkdir(parents=True, exist_ok=True)
    ids, baseline = anchor(args, scene)
    assert ids == sorted(set(ids)) and not set(ids).intersection(HOLDOUT)
    original = args.blurred_captures / scene / "after-fix/raw/take-0"
    # Four scenes have the same frames in the two policies. Reuse that exact corrected capture independently of sharp tracking.
    capture = work / "capture"
    manifest = work / "input/sequence.json"
    model = work / "map"
    gauge = work / "training-pixel-gauge.json"
    result = dict(policy=args.policy, train_frame_ids=ids, held_out_ids=HOLDOUT, baseline=baseline)
    if args.policy == "full-blurred":
        other = args.output / "sharp-common" / scene
        status = other / f"{args.stage}.json"
        if status.exists():
            saved = load(status)
            if saved["train_frame_ids"] == ids:
                previous_base = saved["baseline"]
                assert all(previous_base[key] == baseline[key] for key in ("map", "manifest", "gauge"))
                result.update(reused_from=str(status), **{k: v for k, v in saved.items() if k not in result})
                save(work / f"{args.stage}.json", result)
                return result
    sandbox = isolated_capture(original, work, ids)
    capture_result = estimate(sandbox, capture, ids, work / "estimate.log")
    result.update(capture=str(capture), accepted=capture_result["accepted"], attempts=capture_result["selected_edges"])
    if args.stage == "estimate":
        # Supplying only the real prefix to the same process must preserve all earlier decisions and poses.
        prefix_ids = ids[:min(8, len(ids) - 1)]
        prefix = estimate(sandbox, work / "prefix-capture", prefix_ids, work / "prefix.log")
        assert capture_result["pairs"][:len(prefix["pairs"])] == prefix["pairs"]
        full_poses = (capture / "orb_poses.tsv").read_text().splitlines()
        prefix_poses = (work / "prefix-capture/orb_poses.tsv").read_text().splitlines()
        assert full_poses[:len(prefix_ids)] == prefix_poses
        assert list(prefix["training_rgb_sha256"]) == list(map(str, prefix_ids))
        result.update(reference_free_estimator=True, verified_prefix_ids=prefix_ids)
    else:
        images, truth, _, _, _, holdout = official_split(args.dataset_root / scene)
        assert sorted(holdout) == HOLDOUT
        if not manifest.is_file():
            log = work / "prepare.log"
            move_partial(manifest.parent)
            move_partial(log)
            if command("romo_gs.deblurnerf", [
                "prepare", "--scene", args.dataset_root / scene, "--tracks", capture,
                "--output", manifest.parent, "--train-frame-ids", *ids, "--fps", 5, "--exposure-fraction", .1,
                "--track-timestamps", "--alignment", "orientation", "--motion-init", "adjacent",
                "--no-depth-cache", "--device", "cpu", "--depth-model", args.modp / "DepthCov-Modified/models/scannet.ckpt",
            ], log):
                result.update(reason=log.read_text().splitlines()[-1], status="prepare_failed")
                save(work / f"{args.stage}.json", result)
                return result
        doc = checked_manifest(manifest, images, ids, holdout)
        recorded_times = {int(i): float(t) for i, t, _ in
                          [line.split("\t", 2) for line in (capture / "frames.tsv").read_text().splitlines()]}
        train = [row for row in doc["frames"] if row["split"] == "train"]
        assert all(row["timestamp"] == recorded_times[row["dataset_index"]] for row in train)
        for previous, current in zip(train, train[1:]):
            prior, pose = [np.asarray(r["c2w"]) for r in (previous, current)]
            dt = current["timestamp"] - previous["timestamp"]
            np.testing.assert_allclose(current["velocity"], pose[:3, :3].T @ (pose[:3, 3] - prior[:3, 3]) / dt, atol=1e-12)
        result.update(manifest=str(manifest), manifest_sha256=hash_file(manifest))
        if args.stage in ("fit", "score"):
            if not gauge.is_file():
                try:
                    save(gauge, fit_scene(scene, capture, None, args.dataset_root, manifest_path=manifest))
                except (ValueError, RuntimeError, AssertionError, np.linalg.LinAlgError) as error:
                    result.update(status="fit_failed", reason=str(error) or type(error).__name__)
            if gauge.is_file():
                assert load(gauge)["recovery"]["manifest_sha256"] == hash_file(manifest)
                result.update(gauge_sha256=hash_file(gauge), gauge=str(gauge))
            tracked = model / "tracked_info.json"
            save(work / "geometry.json", geometry(doc, load(gauge) if gauge.is_file() else None, truth,
                                                   load(tracked) if tracked.is_file() else None))
        if args.stage == "map":
            if not (model / "summary.json").is_file() or not (model / "point_cloud.ply").is_file():
                log = work / "map.log"
                move_partial(model)
                move_partial(log)
                if command("scripts.run_modp_control", matched_map_arguments(args.modp, manifest, model, "pixel-index"), log):
                    result.update(status="map_failed", reason=log.read_text().splitlines()[-1])
                    save(work / f"{args.stage}.json", result)
                    return result
        if (model / "summary.json").is_file():
            assert load(model / "summary.json")["train_frames"] == len(ids)
            assert load(model / "control.json")["manifest"] == str(manifest)
            result.update(map=str(model), ply_sha256=hash_file(model / "point_cloud.ply"))
        if args.stage == "score" and gauge.is_file() and "map" in result:
            frozen = baseline["score"]
            model_scores = score_arm(model, gauge, work / "renders", metrics, device)
            for key in ("held_out_cameras_in_map_coordinates", "physical_reference_paths"):
                model_scores[key] = {str(idx): row for idx, row in model_scores[key].items()}
            assert model_scores["training_frame_ids"] == frozen["training_frame_ids"] == ids
            specs = [load(path / "control.json") for path in (Path(baseline["map"]), model)]
            for spec in specs:
                spec.pop("manifest")
                spec.setdefault("log_densification_weight", "dssim")
            assert specs[0] == specs[1]
            configs = [yaml.safe_load((path / "config.yaml").read_text()) for path in (Path(baseline["map"]), model)]
            for config in configs:
                config["Results"].pop("save_dir")
            assert configs[0] == configs[1]
            result["score"] = model_scores
            result["delta"], result["per_view_delta"] = pair_views(frozen, model_scores)
    save(work / f"{args.stage}.json", result)
    print(scene, args.policy, args.stage, len(ids), f"{result['accepted']}/{result['attempts']}", result.get("delta", ""), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("estimate", "fit", "map", "score"))
    parser.add_argument("--policy", choices=("sharp-common", "full-blurred"), required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    parser.add_argument("--sharp-control", type=Path, help="Required only for the sharp-common frame policy")
    for option in ("dataset-root", "blurred-captures", "projected-correct", "archive", "output", "modp"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.policy == "sharp-common" and args.sharp_control is None:
        parser.error("--policy sharp-common requires --sharp-control")
    scenes = args.scene or SCENES
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        with torch.inference_mode():
            result = {scene: run_scene(args, scene, metrics, device) for scene in scenes}
        if not args.scene:
            save(args.output / args.policy / "paired-scores.json", result)
    else:
        for scene in scenes:
            run_scene(args, scene)


if __name__ == "__main__":
    main()
