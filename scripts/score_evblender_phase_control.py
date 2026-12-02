"""Rescore a causal phase intervention at the two original frozen camera sets."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from romo_gs.run import Metrics, average, save_rgb
from romo_gs.sequence import Sequence
from scripts.fit_modp_reprojection_gauge import hash_file, load, save, sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras, verify_held_out_cameras
from scripts.score_modp_reprojection_gauge import load_model, render_model


def score(scene, baseline, gauge_path, phase_root, metrics, device):
    target = phase_root / scene
    candidate = target / "map"
    control = load(baseline / "control.json")
    changed = load(candidate / "control.json")
    for option in (control, changed):
        option.setdefault("log_densification_weight", "dssim")
        option.setdefault("depthcov_coordinates", "legacy")
    assert changed.pop("skip_held_out_evaluation")
    manifest_path = Path(control["manifest"])
    candidate_path = Path(changed.pop("manifest"))
    old_manifest = Path(control.pop("manifest"))
    assert manifest_path == old_manifest and changed == control
    proof = load(target / "input/phase-input-control.json")
    assert proof["source_manifest_sha256"] == hash_file(manifest_path)
    assert proof["manifest_sha256"] == hash_file(candidate_path) and proof["input_phase"] == .45
    assert load(target / "identity-input/phase-input-control.json")["identity_arm_exact"]
    config, new = [yaml.safe_load((path / "config.yaml").read_text()) for path in (baseline, candidate)]
    config["Results"]["save_dir"] = new["Results"]["save_dir"]
    assert config == new
    archives = {arm: load(location / "summary.json") for arm, location in (("baseline", baseline), ("phase_045", candidate))}
    for key in ("train_frames", "keyframes", "dense_pixel_candidates"):
        assert archives["baseline"][key] == archives["phase_045"][key]

    metadata, shifted = load(manifest_path), load(candidate_path)
    for first, second in zip(metadata["frames"], shifted["frames"], strict=True):
        assert all(first[key] == second[key] for key in ("dataset_index", "timestamp", "split", "exposure"))
        assert (manifest_path.parent / first["rgb"]).resolve() == (candidate_path.parent / second["rgb"]).resolve()
        if first["split"] == "test":
            assert first["c2w"] == second["c2w"]
    gauge = load(gauge_path)
    assert gauge["recovery"]["manifest_sha256"] == hash_file(manifest_path)
    reference, metadata_proof = read_reference_cameras(Path(gauge["official_pose_file"]).parent, metadata)
    assert metadata_proof == gauge["reference_cameras"]
    verify_held_out_cameras(reference, sim_values(gauge["initial"]), metadata)
    fitting = sim_values(gauge["fitted"])
    seq = Sequence.manifest(manifest_path)
    antialias = config["Model"]["use_anti_aliasing"]
    models = {label: load_model(path, device) for label, path in (("baseline", baseline), ("phase_045", candidate))}
    views = {mode: [] for mode in ("nominal", "training_reprojection")}
    for i, row in enumerate(seq.records):
        if row["split"] != "test":
            continue
        sample = seq.load(i, 0, device)
        frame = row["dataset_index"]
        original = replace(sample.camera, antialias=antialias)
        mapped = mapped_camera(reference[frame], fitting)
        second = replace(original, rotation=original.rotation.new_tensor(mapped[:3, :3]),
                         center=original.center.new_tensor(mapped[:3, 3]))
        for mode, camera in (("nominal", original), ("training_reprojection", second)):
            folder = target / "renders" / mode
            folder.mkdir(parents=True, exist_ok=True)
            output = dict(dataset_index=frame)
            for arm, model in models.items():
                image = render_model(model, camera, control["color_transfer"])
                output[arm] = metrics.measure(image, sample.reference)
                save_rgb(folder / f"{frame:03d}-{arm}.png", image)
            output["delta"] = {k: v - output["baseline"][k] for k, v in output["phase_045"].items()}
            views[mode].append(output)
    expected = {r["dataset_index"]: r for r in archives["baseline"]["per_view"]}
    assert len(expected) == 5
    assert max(abs(value - expected[r["dataset_index"]][key]) for r in views["nominal"]
               for key, value in r["baseline"].items()) < .002
    summary = {mode: dict(per_view=rows, means={arm: average([row[arm] for row in rows])
                                               for arm in ("baseline", "phase_045", "delta")})
               for mode, rows in views.items()}
    save(target / "scores.json", dict(scores=summary, baseline=str(baseline), gauge_sha256=hash_file(gauge_path),
                                      test_cameras_identical=True, exposure_protocol=control["exposure_source"],
                                      opt_summary=archives))
    print(scene, {mode: row["means"]["delta"] for mode, row in summary.items()}, flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase-root", type=Path, required=True)
    cli.add_argument("--phase-audit", type=Path, help="Record the other-scene-only phase rule")
    cli.add_argument("--scene", nargs=3, action="append", required=True,
                     metavar=("NAME", "ARCHIVED_MAP", "GAUGE"))
    args = cli.parse_args()
    if args.phase_audit is not None:
        profile = load(args.phase_audit)
        available = {scene: row["all_training_diagnostic"]["selected_phase"]
                     for scene, row in profile["scenes"].items()}
        assert len(available) == 4
        choices = {}
        for target, _, _ in args.scene:
            assert target in available
            others = {scene: phase for scene, phase in available.items() if scene != target}
            phase = float(np.median(list(others.values())))
            assert np.isclose(phase, .45, rtol=0, atol=1e-12)
            choices[target] = dict(other_scenes=others, input_phase=phase)
        save(args.phase_root / "phase-selection.json", dict(audit_path=str(args.phase_audit),
             audit_sha256=hash_file(args.phase_audit), validation_images_used=False, choices=choices))
    torch.set_num_threads(4)
    device = torch.device("cuda")
    metrics = Metrics(True, device)
    with torch.inference_mode():
        result = {name: score(name, Path(baseline), Path(gauge), args.phase_root, metrics, device)
                  for name, baseline, gauge in args.scene}
    save(args.phase_root / "paired-scores.json", result)


if __name__ == "__main__":
    main()
