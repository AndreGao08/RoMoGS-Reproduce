"""Compare alternate feature captures at the same physical held-out cameras."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from romo_gs.run import Metrics, average, save_rgb
from romo_gs.sequence import Sequence
from scripts.fit_modp_reprojection_gauge import fit_scene, hash_file, load, save, sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras, verify_held_out_cameras
from scripts.score_modp_reprojection_gauge import load_model, render_model


def score_arm(run, gauge_path, output, metrics, device, *, scoring_manifest=None,
              allow_training_pose_override=False):
    options = load(run / "control.json")
    model_manifest = Path(options["manifest"])
    manifest_path = model_manifest if scoring_manifest is None else Path(scoring_manifest)
    metadata = load(manifest_path)
    if scoring_manifest is not None:
        derived = load(model_manifest)
        for current, original in zip(derived["frames"], metadata["frames"], strict=True):
            if original["split"] == "train":
                current["landmarks"] = original["landmarks"]
                if allow_training_pose_override:
                    current["c2w"] = original["c2w"]
            for key in ("rgb", "reference", "depth"):
                if key in original:
                    assert (manifest_path.parent / original[key]).resolve() == (
                        model_manifest.parent / current[key]).resolve()
        assert derived == metadata
    gauge = load(gauge_path)
    assert gauge["recovery"]["manifest_sha256"] == hash_file(manifest_path)
    reference, provenance = read_reference_cameras(Path(gauge["official_pose_file"]).parent, metadata)
    assert provenance == gauge["reference_cameras"]
    verify_held_out_cameras(reference, sim_values(gauge["initial"]), metadata)
    seq = Sequence.manifest(manifest_path)
    model = load_model(run, device)
    antialias = yaml.safe_load((run / "config.yaml").read_text())["Model"]["use_anti_aliasing"]
    to_map = sim_values(gauge["fitted"])
    scores = {"nominal_pose_aligned": [], "training_pixel_aligned": []}
    physical_reference_paths = {}
    held_out_cameras = {}
    for i, row in enumerate(seq.records):
        if row["split"] != "test":
            continue
        sample = seq.load(i, 0, device)
        frame = row["dataset_index"]
        physical_reference_paths[frame] = str((manifest_path.parent / row.get("reference", row["rgb"])).resolve())
        pose = mapped_camera(reference[frame], to_map)
        original = replace(sample.camera, antialias=antialias)
        held_out_cameras[frame] = dict(nominal_pose_aligned_c2w=row["c2w"],
                                       training_pixel_aligned_c2w=pose.tolist())
        calibrated = replace(original, rotation=original.rotation.new_tensor(pose[:3, :3]),
                             center=original.center.new_tensor(pose[:3, 3]))
        for gauge_name, camera in zip(scores, (original, calibrated), strict=True):
            folder = output / gauge_name
            folder.mkdir(parents=True, exist_ok=True)
            rgb = render_model(model, camera, options["color_transfer"])
            save_rgb(folder / f"{frame:03d}.png", rgb)
            scores[gauge_name].append(dict(dataset_index=frame, **metrics.measure(rgb, sample.reference)))
    summary = load(run / "summary.json")
    if summary["per_view"]:
        archived = {row["dataset_index"]: row for row in summary["per_view"]}
        assert max(abs(v - archived[row["dataset_index"]][k]) for row in scores["nominal_pose_aligned"]
                   for k, v in row.items() if k != "dataset_index") < .002
    result = dict(gauge_sha256=hash_file(gauge_path), manifest_sha256=hash_file(manifest_path),
                physical_reference_paths=physical_reference_paths, reference_metadata_sha256=provenance["metadata_sha256"],
                held_out_cameras_in_map_coordinates=held_out_cameras,
                training_camera_path=str(run / "tracked_info.json"),
                training_initial_manifest=str(manifest_path),
                training_frame_ids=[row["dataset_index"] for row in metadata["frames"] if row["split"] == "train"],
                held_out={mode: dict(per_view=rows, mean=average([
                    {k: v for k, v in row.items() if k != "dataset_index"} for row in rows]))
                    for mode, rows in scores.items()})
    if scoring_manifest is not None:
        result["model_manifest_sha256"] = hash_file(model_manifest)
    return result


def verify_matched_backend(left, right):
    configs = [yaml.safe_load((p / "config.yaml").read_text()) for p in (left, right)]
    for spec in configs:
        spec["Results"].pop("save_dir")
    assert configs[0] == configs[1]
    controls = [load(p / "control.json") for p in (left, right)]
    exposures = []
    for control in controls:
        control.setdefault("log_densification_weight", "dssim")
        control.setdefault("depthcov_coordinates", "legacy")
        control.pop("manifest")
        control.pop("skip_held_out_evaluation", None)
        values = control.pop("recorded_training_exposure_ms")
        exposures.append([values["min"], values["max"]])
    assert controls[0] == controls[1]
    np.testing.assert_allclose(exposures[0], exposures[1], rtol=0, atol=1e-9)
    return dict(equal_mapper_config=True, exposure_range_ms=exposures,
                mapper_sizes={label: {key: row[key] for key in ("train_frames", "keyframes", "gaussians",
                            "lm_accepted", "dense_pixel_candidates")}
                              for label, path in (("blur", left), ("event", right))
                              for row in (load(path / "summary.json"),)})


def pair_views(left, right):
    assert left["physical_reference_paths"] == right["physical_reference_paths"]
    assert left["reference_metadata_sha256"] == right["reference_metadata_sha256"]
    differences, paired = {}, {}
    for mode, first in left["held_out"].items():
        last = right["held_out"][mode]
        differences[mode] = {key: last["mean"][key] - value for key, value in first["mean"].items()}
        fit = []
        for ordinary, event in zip(first["per_view"], last["per_view"], strict=True):
            idx = ordinary["dataset_index"]
            assert idx == event["dataset_index"]
            fit.append(dict(dataset_index=idx, delta={k: event[k] - v for k, v in ordinary.items()
                                                      if k != "dataset_index"}))
        paired[mode] = fit
    return differences, paired


def compare_common(root):
    device = torch.device("cuda")
    torch.set_num_threads(4)
    metrics = Metrics(True, device)
    first, last = (root / label for label in ("blur-orb", "event-orb"))
    settings = verify_matched_backend(first / "map", last / "map")
    with torch.inference_mode():
        left, right = [score_arm(arm / "map", arm / "training-pixel-gauge.json", arm / "renders", metrics, device)
                       for arm in (first, last)]
    frames = load(root / "common-frames.json")["common"]
    assert left["training_frame_ids"] == right["training_frame_ids"] == frames
    assert settings["mapper_sizes"]["blur"]["train_frames"] == settings["mapper_sizes"]["event"]["train_frames"] == len(frames)
    delta, paired = pair_views(left, right)
    result = dict(common_training_frame_ids=frames, ordinary_orb=left, event_orb=right,
                  delta=delta, per_view_delta=paired, independent_train_gauges=True,
                  source_semantics="first-seen geometry from each capture; tracker history before common frames retained",
                  backend=settings)
    save(root / "paired-scores.json", result)
    print("Common-frame Tanabata", delta, flush=True)


def main():
    import sys

    if sys.argv[1:2] == ["score-common"]:
        cli = argparse.ArgumentParser(description="Score the frozen common-frame Tanabata maps")
        cli.add_argument("phase", choices=("score-common",))
        cli.add_argument("--common-root", type=Path, required=True)
        compare_common(cli.parse_args().common_root)
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit-training-gauges", "score"))
    cli.add_argument("--dataset-root", type=Path, required=True)
    cli.add_argument("--event-root", type=Path, required=True)
    cli.add_argument("--scene", nargs=3, action="append", metavar=("NAME", "ARCHIVED_MAP", "ARCHIVED_GAUGE"),
                     required=True)
    args = cli.parse_args()
    if args.phase == "fit-training-gauges":
        for scene, _, _ in args.scene:
            run = args.event_root / scene
            manifest = run / "input/sequence.json"
            if not manifest.is_file():
                continue
            fit = fit_scene(scene, run / "track", None, args.dataset_root, manifest_path=manifest)
            save(run / "training-pixel-gauge.json", fit)
    else:
        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        result = {}
        with torch.inference_mode():
            for scene, archive, gauge in args.scene:
                run = args.event_root / scene
                if not (run / "input/sequence.json").is_file():
                    result[scene] = dict(no_map=True, reason="native ORB track did not pass positive-scale preparation",
                                         diagnostics=load(run / "feature-rgb-routing.json"))
                    continue
                left = score_arm(Path(archive), Path(gauge), run / "renders/blur_orb", metrics, device)
                right = score_arm(run / "map", run / "training-pixel-gauge.json",
                                  run / "renders/event_orb", metrics, device)
                deltas, paired = pair_views(left, right)
                result[scene] = dict(blur_orb=left, event_orb=right, delta=deltas, per_view_delta=paired,
                                     independent_train_gauges=True, same_physical_held_out_cameras=True,
                                     backend=verify_matched_backend(Path(archive), run / "map"))
                print(scene, deltas, flush=True)
        save(args.event_root / "diagnostic-scores.json", result)


if __name__ == "__main__":
    main()
