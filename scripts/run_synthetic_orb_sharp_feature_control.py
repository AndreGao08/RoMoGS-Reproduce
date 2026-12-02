"""Map paired blurred RGB sequences using blurred or sharp-feature ORB geometry."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from romo_gs.deblurnerf import official_split, read_orb
from scripts.capture_synthetic_orb_sharp_features import CAPTURE_OUTPUTS
from scripts.fit_modp_reprojection_gauge import fit_scene, hash_file, load, save, sim_values
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


def checked_manifest(path, images, ids, holdout):
    manifest = load(path)
    assert [r["dataset_index"] for r in manifest["frames"] if r["split"] == "train"] == ids
    assert [r["dataset_index"] for r in manifest["frames"] if r["split"] == "test"] == sorted(holdout)
    for row in manifest["frames"]:
        assert (path.parent / row["rgb"]).resolve() == images[row["dataset_index"]].resolve()
    return manifest


def inventory(folder, train):
    try:
        poses, landmarks, counts, states, selection = read_orb(folder, train, return_selection=True)
    except (ValueError, OSError, RuntimeError) as error:
        return dict(path=str(folder), usable_ids=[], reason=str(error))
    ordered = sorted(poses)
    return dict(path=str(folder), usable_ids=ordered, selected_map=selection,
                map_pose_counts={str(k): v for k, v in counts.items()}, landmarks_per_frame={str(i): int((landmarks[:, 0] == i).sum()) for i in ordered},
                file_sha256={name: hash_file(folder / name) for name in ("orb_poses.tsv", "orb_landmarks.tsv", "frames.tsv")})


def pose_errors(pose, official, alignment):
    scale, rotation, translation = sim_values(alignment)
    xyz = scale * (rotation @ pose[:3, 3]) + translation
    angle = Rotation.from_matrix((rotation @ pose[:3, :3]).T @ official[:3, :3]).magnitude()
    return dict(center_error=float(np.linalg.norm(xyz - official[:3, 3])), rotation_error_deg=float(np.degrees(angle)))


def geometry(manifest, gauge, truth, tracked=None):
    result = {"reference": "original Deblur-NeRF LLFF training cameras in scene units"}
    initial = {row["dataset_index"]: np.asarray(row["c2w"]) for row in manifest["frames"] if row["split"] == "train"}
    final = {}
    for camera in (tracked or {}).get("cameras", []):
        row = manifest["frames"][camera["uid"]]
        index = row["dataset_index"]
        assert row["split"] == "train" and index not in final
        np.testing.assert_allclose(np.linalg.inv(camera["raw_pose"]), initial[index], rtol=0, atol=1e-6)
        final[index] = np.linalg.inv(camera["pose"])
    if tracked:
        assert final.keys() == initial.keys()
    for label, alignment in (("nominal", manifest["held_out_pose_alignment"]),
                             ("training_pixel", gauge["fitted"] if gauge else None)):
        if alignment is None:
            continue
        for phase, poses in ((label, initial), (f"{label}_after_mapping", final)):
            if not poses:
                continue
            rows = [dict(dataset_index=index, **pose_errors(pose, truth[index], alignment))
                    for index, pose in sorted(poses.items())]
            result[phase] = dict(per_frame=rows, rmse={
                key: float(np.sqrt(np.mean([r[key]**2 for r in rows]))) for key in rows[0] if key != "dataset_index"})
    if gauge:
        result["native_observation_reprojection"] = dict(
            nominal=gauge["all_initial"], fitted=gauge["all_fitted"], folds=gauge["folds"])
    return result


def prepare(args, scene, folder, label, rec, ids, images, holdout):
    arm = folder / label
    arm.mkdir(parents=True, exist_ok=True)
    source_capture = Path(rec["path"])
    reuse = args.archive / scene / "take-0"
    old_projection = args.projected_correct / scene / "projected-correct"
    old_manifest = reuse / "input/sequence.json"
    if label == "blurred" and ids == [
            r["dataset_index"] for r in load(old_manifest)["frames"] if r["split"] == "train"]:
        manifest, mapping, gauge = old_manifest, old_projection, reuse / "training-pixel-gauge.json"
    else:
        manifest, mapping, gauge = arm / "input/sequence.json", arm / "map", arm / "training-pixel-gauge.json"
    proof = dict(source_capture=rec, training_ids=ids, manifest=str(manifest), map=str(mapping), gauge=str(gauge))
    prepare_proof = arm / "prepare-proof.json"
    if prepare_proof.exists():
        assert load(prepare_proof) == proof
    else:
        save(prepare_proof, proof)
    if not manifest.exists():
        log = arm / "prepare.log"
        move_partial(manifest.parent)
        move_partial(log)
        code = command("romo_gs.deblurnerf", [
            "prepare", "--scene", args.dataset_root / scene, "--tracks", source_capture,
            "--output", manifest.parent, "--train-frame-ids", *ids,
            "--fps", 5, "--exposure-fraction", .1, "--alignment", "orientation", "--motion-init", "adjacent",
            "--no-depth-cache", "--device", "cpu",
            "--depth-model", args.modp / "DepthCov-Modified/models/scannet.ckpt",
        ], log)
        if code:
            return proof | dict(prepare_status="failed", reason=log.read_text().splitlines()[-1], log=str(log))
    checked_manifest(manifest, images, ids, holdout)
    return proof | dict(prepare_status="complete", manifest_sha256=hash_file(manifest))


def run_scene(args, scene):
    folder = args.output / scene
    original = args.blurred_captures / scene / "after-fix/raw/take-0"
    captures = (original, folder / "sharp/take-0", folder / "sharp/take-1")
    if not all((capture / "capture-result.json").is_file() for capture in captures):
        return None
    images, truth, _, _, _, holdout = official_split(args.dataset_root / scene)
    source = load(folder / "input-provenance.json")
    assert source["holdout_ids"] == sorted(holdout)
    assert all(hash_file(Path(row["original_blurred"])) == row["blurred_sha256"] for row in source["input_frames"])
    training = set(range(len(images))) - holdout
    expected_schedule = [(row["dataset_index"], row["timestamp"]) for row in source["input_frames"]]
    assert {i for i, _ in expected_schedule} == training
    capture_audit = {}
    for label, capture in zip(("blurred", "sharp_take0", "sharp_take1"), captures, strict=True):
        paths = [row["original_blurred" if label == "blurred" else "sharp"] for row in source["input_frames"]]
        schedule = [line.split("\t", 2) for line in (capture / "frames.tsv").read_text().splitlines()]
        assert [(int(i), stamp) for i, stamp, _ in schedule] == expected_schedule
        assert [path for _, _, path in schedule] == paths
        native = [line.split("\t", 2) for line in (capture / "orb_poses.tsv").read_text().splitlines()]
        assert [int(row[0]) for row in native] == [idx for idx, _ in expected_schedule]
        np.testing.assert_allclose([float(row[1]) for row in native], [float(stamp) for _, stamp in expected_schedule],
                                   rtol=0, atol=1e-12)
        acquisition = load(capture / "capture-result.json")
        if label != "blurred":
            assert acquisition["exit_code"] == 0
            for filename in CAPTURE_OUTPUTS:
                assert hash_file(capture / filename) == acquisition["file_sha256"][filename]
        capture_audit[label] = dict(sent_and_native_pose_rows=len(native), no_holdout=True,
                                    native_timestamps_match=True, library_sha256=acquisition["library_sha256"])
    assert len({row["library_sha256"] for row in capture_audit.values()}) == 1
    save(folder / "schedule-audit.json", capture_audit)
    records = dict(zip(("blurred", "sharp_take0", "sharp_take1"),
                       (inventory(capture, training) for capture in captures), strict=True))
    ids = sorted(set.intersection(*(set(rec["usable_ids"]) for rec in records.values())))
    report = dict(common_training_ids=ids, held_out_ids=sorted(holdout), captures=records,
                  input_provenance_sha256=hash_file(folder / "input-provenance.json"))
    if len(ids) < 3:
        report["reason"] = "Fewer than three shared first-seen cameras in a single map"
        save(folder / f"{args.stage}.json", report)
        return report
    for label, capture in (("blurred", "blurred"), ("sharp", "sharp_take0")):
        proof = prepare(args, scene, folder, label, records[capture], ids, images, holdout)
        report[label] = proof
        if proof["prepare_status"] != "complete":
            continue
        manifest, target, gauge = map(Path, (proof["manifest"], proof["map"], proof["gauge"]))
        arm = folder / label
        if args.stage in ("fit", "score"):
            if not gauge.exists():
                try:
                    save(gauge, fit_scene(scene, Path(proof["source_capture"]["path"]), None,
                                          args.dataset_root, manifest_path=manifest))
                except (AssertionError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    proof.update(fit_status="failed", fit_reason=str(error) or type(error).__name__)
            if gauge.exists():
                assert load(gauge)["recovery"]["manifest_sha256"] == proof["manifest_sha256"]
                proof["fit_status"] = "complete"
            tracked_path = target / "tracked_info.json"
            save(arm / "geometry.json", geometry(load(manifest), load(gauge) if gauge.exists() else None, truth,
                                                   load(tracked_path) if tracked_path.exists() else None))
        if args.stage == "map":
            if not (target / "summary.json").exists() or not (target / "point_cloud.ply").exists():
                log = arm / "map.log"
                move_partial(target)
                move_partial(log)
                if command("scripts.run_modp_control", matched_map_arguments(args.modp, manifest, target, "pixel-index"), log):
                    proof.update(map_status="failed", map_reason=log.read_text().splitlines()[-1])
                    continue
            control = load(target / "control.json")
            assert control["manifest"] == str(manifest) and control["depthcov_coordinates"] == "pixel-index"
            assert control.get("log_densification_weight", "dssim") == "dssim"
            assert load(target / "summary.json")["train_frames"] == len(ids)
            proof.update(map_status="complete", ply_sha256=hash_file(target / "point_cloud.ply"))
        if args.stage == "score" and not (target / "point_cloud.ply").is_file():
            map_report = load(folder / "map.json") if (folder / "map.json").is_file() else {}
            proof.update(map_status="failed", map_reason=map_report.get(label, {}).get("map_reason", "Missing frozen PLY"))
        if args.stage == "score" and gauge.exists() and (target / "summary.json").exists() and (target / "point_cloud.ply").exists():
            report[label]["score"] = score_arm(target, gauge, arm / "renders", args.metrics, args.device)
            report[label]["ply_sha256"] = hash_file(target / "point_cloud.ply")
    if args.stage == "score" and all("score" in report[label] for label in ("blurred", "sharp")):
        a, b = [report[label]["score"] for label in ("blurred", "sharp")]
        assert a["physical_reference_paths"] == b["physical_reference_paths"]
        assert a["reference_metadata_sha256"] == b["reference_metadata_sha256"]
        maps = [Path(report[label]["map"]) for label in ("blurred", "sharp")]
        controls = [load(run / "control.json") for run in maps]
        for control in controls:
            control.pop("manifest")
            control.setdefault("log_densification_weight", "dssim")
            assert control["skip_held_out_evaluation"]
        assert controls[0] == controls[1]
        configs = [yaml.safe_load((run / "config.yaml").read_text()) for run in maps]
        for cfg in configs:
            cfg["Results"].pop("save_dir")
        assert configs[0] == configs[1]
        report["delta"], report["per_view_delta"] = pair_views(a, b)
    save(folder / f"{args.stage}.json", report)
    print(scene, args.stage, len(ids), report.get("delta", ""), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "map", "score"))
    parser.add_argument("--scene", choices=SCENES, action="append")
    for option in ("dataset-root", "blurred-captures", "projected-correct", "archive", "output", "modp"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "score":
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        args.device = torch.device("cuda")
        args.metrics = Metrics(True, args.device)
        with torch.inference_mode():
            results = {scene: run_scene(args, scene) for scene in args.scene or SCENES}
        if not args.scene:
            save(args.output / "paired-scores.json", results)
    else:
        for scene in args.scene or SCENES:
            run_scene(args, scene)


if __name__ == "__main__":
    main()
