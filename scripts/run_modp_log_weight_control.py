"""Compare public MODP LoG × SSIM with the frozen projected-correct LoG × DSSIM maps."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.modp.run_settings import load_control
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm


def check_pair(baseline, candidate):
    old, new = [load_control(run) for run in (baseline, candidate)]
    assert old.pop("depth_based_init_weight", "dssim") == "dssim"
    assert new.pop("depth_based_init_weight") == "ssim"
    assert old == new and old["depth_based_init"] and old["depthcov_coordinates"] == "pixel-index"
    configs = [yaml.safe_load((run / "config.yaml").read_text()) for run in (baseline, candidate)]
    for config in configs:
        config["Results"].pop("save_dir")
    assert configs[0] == configs[1]
    model = configs[0]["Model"]
    assert model["densification_mode"] == "adaptive_semi-dense_extra-pts"
    summaries = [load(run / "summary.json") for run in (baseline, candidate)]
    for key in ("train_frames", "keyframes"):
        assert summaries[0][key] == summaries[1][key]
    cameras = [load(run / "tracked_info.json")["cameras"] for run in (baseline, candidate)]
    for left, right in zip(*cameras, strict=True):
        assert left["uid"] == right["uid"]
        np.testing.assert_array_equal(left["raw_pose"], right["raw_pose"])
    ids = [cam["uid"] for cam in cameras[0]]
    weighted = [load(run / "dense_pixel_candidates.json") for run in (baseline, candidate)]
    assert [(row["index"], row["level"]) for row in weighted[0]] == [
        (row["index"], row["level"]) for row in weighted[1]]
    assert all(0 <= row["candidates"] <= int(model["extra_pts_num"] // (2**row["level"])**1.5)
               for arm in weighted for row in arm)
    startup = load(candidate / "dense-pixel-startup.json")
    # The archived every-frame baseline logged only the calls with rendered inputs.
    # Its full camera order supplies the remaining calls, which used the native startup branch.
    assert ids == [row["index"] for row in startup + weighted[0]]
    assert len(ids) == summaries[0]["train_frames"] == summaries[0]["keyframes"]
    assert all(row["level"] == 0 and row["strategy"] == "native_uniform_without_replacement"
               and row["dense_pixel_budget"] == model["extra_pts_num"] for row in startup)
    baseline_startup = baseline / "dense-pixel-startup.json"
    if baseline_startup.is_file():
        assert load(baseline_startup) == startup
    first_queries = [load(run / "depthcov-coordinate-audit.json")["queries"] for run in (baseline, candidate)]
    assert first_queries[0] == first_queries[1]
    return dict(dssim=summaries[0], ssim=summaries[1], startup_frames=startup,
                baseline_startup_evidence=("recorded native calls" if baseline_startup.is_file()
                                           else "camera order minus weighted calls"),
                identical_first_depthcov_query=True)


def train(baseline, output, modp):
    candidate = output / "map"
    if not (candidate / "summary.json").is_file() or not (candidate / "point_cloud.ply").is_file():
        output.mkdir(parents=True, exist_ok=True)
        log = output / "map.log"
        move_partial(candidate)
        move_partial(log)
        args = matched_map_arguments(modp, load(baseline / "control.json")["manifest"], candidate, "pixel-index")
        if command("scripts.run_modp_control", args + ["--depth-based-init-weight", "ssim"], log):
            raise RuntimeError(f"{output.name}: mapping failed; see {log}")
    proof = check_pair(baseline, candidate)
    save(output / "matched-map-audit.json", proof)
    print(output.name, len(proof["startup_frames"]), "native startup frames",
          proof["ssim"]["gaussians"], "Gaussians", flush=True)


def score(baseline, gauge, output, metrics, device):
    candidate = output / "map"
    proof = check_pair(baseline, candidate)
    scores = {}
    for name, run in (("dssim", baseline), ("ssim", candidate)):
        scores[name] = score_arm(run, gauge, output / "renders" / name, metrics, device)
        scores[name]["point_cloud_sha256"] = hash_file(run / "point_cloud.ply")
        scores[name]["point_cloud"] = str((run / "point_cloud.ply").resolve())
    for key in ("manifest_sha256", "gauge_sha256", "held_out_cameras_in_map_coordinates", "physical_reference_paths"):
        assert scores["dssim"][key] == scores["ssim"][key]
    delta, per_view = pair_views(scores["dssim"], scores["ssim"])
    result = dict(scores=scores, delta=delta, per_view_delta=per_view, mapper=proof)
    save(output / "paired-scores.json", result)
    print(output.name, {mode: row["psnr"] for mode, row in delta.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Output of the sparse-depth factorial")
    parser.add_argument("--archive", type=Path, required=True, help="Maps containing the frozen take-0 gauges")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    scenes = args.scene or SCENES
    if args.stage == "map":
        for scene in scenes:
            train(args.baseline / scene / "projected-correct", args.output / scene, args.modp)
    else:
        import torch

        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        with torch.inference_mode():
            results = {scene: score(args.baseline / scene / "projected-correct",
                                    args.archive / scene / "take-0/training-pixel-gauge.json",
                                    args.output / scene, metrics, device) for scene in scenes}
        save(args.output / "paired-scores.json", dict(scenes=results))


if __name__ == "__main__":
    main()
