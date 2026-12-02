"""Score causal historical-camera replay at fixed cameras from the transport audit."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch
import yaml

from romo_gs.run import Metrics, average, save_rgb
from romo_gs.sequence import Sequence
from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.modp.run_settings import load_control
from scripts.score_modp_reprojection_gauge import load_model, render_model


def read_controls(baseline, candidate, scored_transport):
    original = load_control(baseline)
    replay = load_control(candidate)
    assert replay.pop("skip_held_out_evaluation") is True
    original.setdefault("depthcov_coordinates", "legacy")
    replay.setdefault("depthcov_coordinates", "legacy")
    replay.pop("orb_pose_revisions")
    replay.pop("orb_revision_map_state", None)
    if "exposure_source" not in original:
        assert replay.pop("exposure_source", "explicit") == "explicit"
    assert original == replay
    config, changed = (yaml.safe_load((p / "config.yaml").read_text()) for p in (baseline, candidate))
    changed["Results"]["save_dir"] = config["Results"]["save_dir"]
    assert config == changed

    stats = {label: load(path / "summary.json") for label, path in (("baseline", baseline), ("causal", candidate))}
    for key in ("train_frames", "keyframes", "dense_pixel_candidates"):
        assert stats["baseline"][key] == stats["causal"][key]
    audit = load(candidate / "causal-orb-replay.json")
    mapper = config["Mapper"]
    camera = mapper["CameraOptimizer"]
    # These archived every-frame runs have one initialization iteration block.
    frames = stats["baseline"]["keyframes"]
    init_steps = mapper["initialization_iters"]
    frame_steps = mapper["optimization_iters"]
    init_index = mapper["initialization_frames"]
    assert stats["baseline"]["train_frames"] == frames > init_index
    budget = [init_steps if i == init_index else frame_steps for i in range(frames)]
    step_fields = (("gaussian_adam_steps", "gaussian_adam_steps_before_frame", budget),
                   ("pose_adam_steps", "pose_adam_steps_before_frame",
                    [min(camera["pose_opt_steps"], component) for component in budget]))
    for total, counter, expected in step_fields:
        observed = [row[counter] for row in audit["frames"]] + [audit[total]]
        assert len(observed) == len(expected) + 1 and observed[0] == 0
        assert [b - a for a, b in zip(observed, observed[1:])] == expected
    tracked = load(baseline / "tracked_info.json")["cameras"]
    manifest = Path(original["manifest"])
    rows = load(manifest)["frames"]
    assert [rows[row["uid"]]["dataset_index"] for row in tracked] == [
        row["dataset_index"] for row in audit["frames"]]
    exported = load(candidate / "tracked_info.json")["cameras"]
    assert [row["uid"] for row in exported] == [row["uid"] for row in tracked]
    for camera in exported:
        frame = rows[camera["uid"]]["dataset_index"]
        final = audit["final_cameras"][str(frame)]
        assert camera["raw_pose"] == final["final_raw_w2c"]
        assert camera["pose"] == final["final_refined_w2c"]
        assert "arrival_raw_pose" in camera
    provenance = load(scored_transport / "transport.json")
    assert provenance["manifest_sha256"] == hash_file(manifest)
    assert all(audit["input_hashes"][name] == provenance["hashes"][name] for name in audit["input_hashes"])
    return stats, audit, Sequence.manifest(manifest), original["color_transfer"], config


def score_scene(scene, baseline, candidate, transport, metrics, device):
    stats, audit, seq, transfer, config = read_controls(baseline, candidate, transport)
    proof = load(transport / "scores.json")
    antialias = config["Model"]["use_anti_aliasing"]
    held_out = {row["dataset_index"]: seq.load(i, 0, device)
                for i, row in enumerate(seq.records) if row["split"] == "test"}
    assert len(held_out) == 5 and {str(i) for i in held_out} == set(proof["cameras"])
    models = {label: load_model(path, device) for label, path in (("baseline", baseline), ("causal", candidate))}
    assert all(len(model[0]) == stats[label]["gaussians"] for label, model in models.items())
    archived = {row["dataset_index"]: row for row in stats["baseline"]["per_view"]}
    scores = {}
    for name, key in (("nominal", "original_c2w"), ("training_reprojection", "training_reprojection_c2w")):
        folder = candidate / "renders" / name
        folder.mkdir(parents=True, exist_ok=True)
        per_view = []
        for index, observation in held_out.items():
            pose = observation.camera.rotation.new_tensor(proof["cameras"][str(index)][key])
            camera = replace(observation.camera, rotation=pose[:3, :3], center=pose[:3, 3], antialias=antialias)
            record = dict(dataset_index=index)
            for label, model in models.items():
                image = render_model(model, camera, transfer)
                record[label] = metrics.measure(image, observation.reference)
                save_rgb(folder / f"{index:03d}-{label}.png", image)
            if name == "nominal":
                assert max(abs(record["baseline"][key] - archived[index][key])
                           for key in record["baseline"]) < .002
            record["delta"] = {k: v - record["baseline"][k] for k, v in record["causal"].items()}
            per_view.append(record)
        scores[name] = dict(per_view=per_view,
                            means={label: average([r[label] for r in per_view])
                                   for label in ("baseline", "causal", "delta")})
    summary = dict(scores=scores, cameras_source=str(transport / "scores.json"),
                   cameras_source_sha256=hash_file(transport / "scores.json"),
                   mapping_seconds={label: row["mapping_seconds"] for label, row in stats.items()},
                   gaussians={label: row["gaussians"] for label, row in stats.items()},
                   lm_accepted={label: row["lm_accepted"] for label, row in stats.items()},
                   touched_frames=sum(row["history_changed"] > 0 for row in audit["frames"]),
                   updated_historical_cameras=sum(row["history_changed"] for row in audit["frames"]),
                   update_max_per_frame=max(row["history_changed"] for row in audit["frames"]),
                   revision_seconds=sum(row["revision_seconds"] for row in audit["frames"]),
                   gaussian_adam_steps=audit["gaussian_adam_steps"], pose_adam_steps=audit["pose_adam_steps"],
                   max_local_delta_error=audit["max_preserved_local_pose_delta_error"],
                   tested_prefix_batches=audit.get("tested_prefix_batches"))
    save(candidate / "paired-scores.json", summary)
    print(scene, {mode: values["means"]["delta"] for mode, values in scores.items()}, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-root", type=Path, required=True)
    parser.add_argument("--causal-root", type=Path, required=True)
    parser.add_argument("--transport-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    metrics = Metrics(True, device)
    with torch.inference_mode():
        rows = {scene: score_scene(scene, args.archived_root / scene / "immediate/map",
                                   args.causal_root / scene, args.transport_root / scene, metrics, device)
                for scene in args.scene}
    means = {mode: {arm: {key: mean(row["scores"][mode]["means"][arm][key] for row in rows.values())
                          for key in ("psnr", "ssim", "lpips")}
                    for arm in ("baseline", "causal", "delta")}
             for mode in ("nominal", "training_reprojection")}
    save(args.causal_root / "paired-scores.json", dict(scenes=rows, scene_means=means))


if __name__ == "__main__":
    main()
