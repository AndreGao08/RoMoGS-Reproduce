"""Evaluate frozen forward-ORB maps and write the experiment JSON and Markdown report."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .mapping_io import ONLINE_DIR, load_native_sequence, write_json
from .metrics import Metrics, average
from .protocol import SCENES, TEST_IDS
from .pose_accuracy import aligned_rmse, fit_training, llff_truth
from .test_pose_eval import SCHEDULE, evaluate_stage

STAGES = ("online", "refined")
MODES = ("native_orb", "test_pose_opt")
METRICS = ("psnr", "ssim", "lpips")
PAPER = dict(psnr=25.148, ssim=.799, lpips=.179, gaussians=75813, training_seconds=41.68)
PAPER_URL = "https://arxiv.org/html/2610.24605v1#S4.T1"


def read(path):
    return json.loads(path.read_text())


def evaluate_scene(work, truth, metrics, device):
    doc = read(work / "input/sequence.json")
    run = work / "map"
    seq = load_native_sequence(work / "input/sequence.json")
    train = doc["physical_train_ids"]
    slots = doc["physical_dataset_indices"]
    initial = np.stack([seq.records[i]["c2w"] for i in seq.train_ids])
    initial_fit = fit_training(initial, truth[train])
    control = read(run / "control.json")
    summary = read(run / "summary.json")
    tracker = {k: doc["tracker"][k] for k in ("track_all_frames", "forward_capture", "schedule",
                                               "native_keyframe_fallback_ids", "missing_train_ids", "missing_test_ids")}
    if control.get("trainer") == "offline":
        keys = ("trainer", "pose_lr", "pose_rot_lr", "final_pose_lr_factor", "iterations", "snapshot_iteration",
                "sh_degree", "base_velocity_source", "pose_update", "refine_motion", "anchor_index",
                "densify_grad_threshold", "max_gaussians", "extent")
    else:
        keys = ("pose_lr", "pose_rot_lr", "pose_opt_steps", "steps", "post_refinement_steps", "post_refine_pose",
                "full_lm", "hessian_prune_ratio")
    result = dict(train_ids=train, test_ids=doc["physical_test_ids"], tracker=tracker, seed=control["seed"],
                  training_controls={k: control[k] for k in keys},
                  initial_training_pose_rmse=aligned_rmse(initial, truth, train, initial_fit), stages={})
    result["training_controls"].update(exposure_model=control.get("exposure_model", "linear"))
    result["training_controls"].update({k: v for k, v in control.items() if k.startswith("ode_")})
    if control.get("trainer") == "offline":
        for key in ("camera_extent", "opacity_reset_interval", "opacity_reset_value", "post_reset_camera_pause"):
            if key in control:
                result["training_controls"][key] = control[key]
    else:
        for key in ("global_window_size", "active_window_size", "coarse_active_window_size"):
            if key in control:
                result["training_controls"][key] = control[key]
    if control.get("pose_update") == "ode_compensator" and control.get("trainer") != "offline":
        result["training_controls"].update({k: control[k] for k in (
            "pose_update", "pose_refine_init_steps", "refine_motion", "post_refine_ode_dynamics",
            "base_velocity_source", "depthcov_pose", "anchor_index",
        )})
    for stage in STAGES:
        snapshot = run / ONLINE_DIR if stage == "online" else run
        poses = {slots[c["uid"]]: np.linalg.inv(c["pose"]) for c in read(snapshot / "tracked_info.json")["cameras"]}
        if sorted(poses) != train:
            raise ValueError(f"Training pose IDs disagree with manifest in {snapshot}")
        optimized = np.stack([poses[i] for i in train])
        fit = fit_training(optimized, truth[train])
        scored = evaluate_stage(snapshot, seq, metrics, device)
        scored["training_pose_rmse"] = aligned_rmse(optimized, truth, train, fit)
        scored["mapping_seconds"] = summary["online_seconds" if stage == "online" else "mapping_seconds"]
        for mode in MODES:
            # GT enters only after photometric scoring. Evaluate test pose errors
            # in the map's independently fitted training-camera gauge.
            for view in scored[mode]["per_view"]:
                view["pose_error_vs_gt"] = aligned_rmse(np.array([view["c2w"]]), truth, [view["dataset_index"]], fit)
        result["stages"][stage] = scored
        print(work.name, stage, scored["test_pose_opt"]["mean"], flush=True)
    return result


def aggregate(scenes):
    totals = {}
    for stage in STAGES:
        rows = [scene["stages"][stage] for scene in scenes.values()]
        totals[stage] = average([{k: r[k] for k in ("gaussians", "mapping_seconds")} for r in rows])
        for mode in MODES:
            totals[stage][mode] = dict(mean=average([r[mode]["mean"] for r in rows]),
                                       evaluation_seconds=float(np.mean([r[mode]["evaluation_seconds"] for r in rows])))
    return totals


def markdown(data, results_filename="results.json"):
    scenes = data["scenes"]
    labels = {}
    for name, scene in scenes.items():
        controls = scene.get("training_controls", {})
        labels[name] = (tuple(f"offline {controls[key]:,}" for key in ("snapshot_iteration", "iterations"))
                        if controls.get("trainer") == "offline" else STAGES)
    # Reports can also be assembled from checkpoints with different training budgets.
    schedules = set(labels.values())
    common = next(iter(schedules)) if len(schedules) == 1 else ("first snapshot", "final snapshot")
    covered = sum(len(s["test_ids"]) for s in scenes.values())
    offline_only = all(scene.get("training_controls", {}).get("trainer") == "offline" for scene in scenes.values())
    title = "# Native ORB-SLAM3 RoMo-GS validation"
    if offline_only:
        title += " · offline bundle adjustment"
    timing_note = "Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene."
    if offline_only:
        timing_note += " Offline stages give the number of shuffled single-frame training updates."
    lines = [title, "",
             f"Seed {data['seed']}. The forward tracker visited frames 0–33 in each scene. "
             f"The evaluation covers {covered} of {len(TEST_IDS) * len(scenes)} held-out sharp views. "
             "The mapper triangulated landmarks from covered training views and normalized their median depth "
             "in the first training camera to 2.", "", "## Frozen-map image quality", "",
             "Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score "
             "each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) "
             "at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest "
             "full-resolution loss, including the initial pose.", "",
             "Scores average covered views within each scene, then weight scenes equally. "
             + timing_note, "",
             "| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | "
             "Fitted PSNR | SSIM | LPIPS | Eval s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for idx, stage in enumerate(STAGES):
        rows = [(name, scene["stages"][stage]) for name, scene in scenes.items()]
        for name, row in [*rows, ("**Mean**", data["equal_weight_scene_means"][stage])]:
            cells = [labels.get(name, common)[idx], name, f"{row['gaussians']:,.0f}", f"{row['mapping_seconds']:.1f}"]
            for mode in MODES:
                cells.extend(f"{row[mode]['mean'][k]:.3f}" for k in METRICS)
                cells.append(f"{row[mode]['evaluation_seconds']:.2f}")
            lines.append("| " + " | ".join(cells) + " |")
    for name, scene in scenes.items():
        controls = scene.get("training_controls", {})
        if controls.get("exposure_model") == "ode":
            lines.extend(["", f"{name} used Neural ODE exposure integration with "
                          f"{controls['ode_quad_points']}-point quadrature and up to "
                          f"{controls['ode_max_segments']} segments per Gaussian."])
    paper = data["paper_table_1"]
    lines.extend(["", f"RoMo-GS reports five-scene means of {paper['psnr']:.3f} dB PSNR, "
                  f"{paper['ssim']:.3f} SSIM, {paper['lpips']:.3f} LPIPS and {paper['gaussians']:,} Gaussians. "
                  f"[Paper Table 1]({data['paper_source']})", "", "## Training pose RMSE", "",
                  "Each trajectory receives its own robust Sim(3) alignment on covered training cameras. "
                  "Center RMSE is a percentage of the bounding-box diagonal of all official training centers. "
                  "Rotation RMSE is in degrees.", "",
                  f"| Scene | Train / test | Initial center % | {common[0].capitalize()} center % | "
                  f"{common[1].capitalize()} center % | Initial ° | {common[0].capitalize()} ° | "
                  f"{common[1].capitalize()} ° |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, scene in scenes.items():
        stats = [scene["initial_training_pose_rmse"], *(scene["stages"][s]["training_pose_rmse"] for s in STAGES)]
        cells = [name, f"{len(scene['train_ids'])} / {len(scene['test_ids'])}"]
        cells.extend(f"{r[k]:.4f}" for k in ("center_span_percent", "rotation_rmse_deg") for r in stats)
        lines.append("| " + " | ".join(cells) + " |")
    for name, scene in scenes.items():
        missing = scene["tracker"]["missing_test_ids"]
        if missing:
            lines.extend(["", f"{name} lacks a native test pose for frame {', '.join(map(str, missing))}."])
    lines.extend(["", "The full-precision results include physical frame IDs, per-view scores, camera matrices "
                  f"and aligned pose errors. [Results JSON]({results_filename})"])
    return "\n".join(lines) + "\n"


def report(experiment, data, scene_names):
    device = torch.device("cuda")
    metrics = Metrics(device)
    scenes = {name: evaluate_scene(experiment / name, llff_truth(data / name / "poses_bounds.npy"), metrics, device)
              for name in scene_names}
    seeds = {scene["seed"] for scene in scenes.values()}
    if len(seeds) != 1:
        raise ValueError("Results must have a common mapping seed")
    schedule = [dict(downsampling=factor, steps=steps, rotation_lr=rot, depth_relative_translation_lr=shift)
                for factor, steps, rot, shift in SCHEDULE]
    environment = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(device), cuda_home=os.environ.get("CUDA_HOME"),
                       torch_cuda_arch_list=os.environ.get("TORCH_CUDA_ARCH_LIST"),
                       romo_vendor_dir=os.environ.get("ROMO_VENDOR_DIR"))
    result = dict(seed=seeds.pop(), environment=environment, paper_table_1=PAPER, paper_source=PAPER_URL,
                  test_pose_schedule=schedule, scenes=scenes, equal_weight_scene_means=aggregate(scenes))
    write_json(experiment / "results.json", result)
    (experiment / "summary.md").write_text(markdown(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/deblurnerf")
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    scenes = args.scene or [name for name in SCENES if (args.experiment / name).is_dir()]
    report(args.experiment.resolve(), args.data, scenes)


if __name__ == "__main__":
    main()
