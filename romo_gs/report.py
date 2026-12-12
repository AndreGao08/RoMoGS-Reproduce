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
from .test_pose_eval import SCHEDULE, evaluate_stage, score_transfer

STAGES = ("online", "refined")
MODES = ("native_orb", "test_pose_opt")
METRICS = ("psnr", "ssim", "lpips")
PAPER = dict(psnr=25.148, ssim=.799, lpips=.179, gaussians=75813, training_seconds=41.68)
BAD_GAUSSIANS = dict(psnr=28.367, ssim=.903, lpips=.055, gaussians=261602, training_seconds=2073.03)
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
    direct = doc["tracker"].get("pose_source") == "orb_poses.tsv"
    stages = ("online",) if direct and not (run / "summary.json").exists() else STAGES
    final = run / ONLINE_DIR if len(stages) == 1 else run
    control = read(final / "control.json")
    summary = read(final / "summary.json")
    tracker = {k: doc["tracker"][k] for k in ("track_all_frames", "forward_capture", "schedule",
                                               "native_keyframe_fallback_ids", "missing_train_ids", "missing_test_ids")}
    # Both checkpoints already record their training controls. Keep one source
    # of truth when trainers add settings or change their schedules.
    controls = {k: v for k, v in control.items() if k not in (
        "manifest", "training_dataset_indices", "test_dataset_indices")}
    controls.setdefault("exposure_model", "linear")
    result = dict(train_ids=train, test_ids=doc["physical_test_ids"], tracker=tracker, seed=control["seed"],
                  training_controls=controls,
                  initial_training_pose_rmse=aligned_rmse(initial, truth, train, initial_fit), stages={})
    if direct:
        result["online_timing"] = read(run / ONLINE_DIR / "summary.json")
        result["online_controls"] = read(run / ONLINE_DIR / "control.json")
        tracker["pose_source"] = doc["tracker"]["pose_source"]
        tracker["keyframe_updates"] = doc["tracker"].get("keyframe_updates")
    for stage in stages:
        snapshot = run / ONLINE_DIR if stage == "online" else run
        poses = {slots[c["uid"]]: np.linalg.inv(c["pose"]) for c in read(snapshot / "tracked_info.json")["cameras"]}
        if sorted(poses) != train:
            raise ValueError(f"Training pose IDs disagree with manifest in {snapshot}")
        optimized = np.stack([poses[i] for i in train])
        fit = fit_training(optimized, truth[train])
        scored = evaluate_stage(snapshot, seq, metrics, device)
        if direct and all(seq.train_ids[0] < i < seq.train_ids[-1] for i in seq.test_ids):
            scored["pose_transfer"] = score_transfer(snapshot, seq, metrics, device)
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
    stages = tuple(next(iter(scenes.values()))["stages"])
    if not all(tuple(scene["stages"]) == stages for scene in scenes.values()):
        raise ValueError("Select scenes with matching snapshot stages for an aggregate report")
    for stage in stages:
        rows = [scene["stages"][stage] for scene in scenes.values()]
        totals[stage] = average([{k: r[k] for k in ("gaussians", "mapping_seconds")} for r in rows])
        if all("pose_transfer" in row for row in rows):
            totals[stage]["pose_transfer"] = dict(mean=average([r["pose_transfer"]["mean"] for r in rows]))
        if stage == "online" and all("at_arrival" in s.get("online_timing", {}) for s in scenes.values()):
            totals[stage]["at_arrival"] = dict(mean=average(
                [s["online_timing"]["at_arrival"]["mean"] for s in scenes.values()]))
        for mode in MODES:
            totals[stage][mode] = dict(mean=average([r[mode]["mean"] for r in rows]),
                                       evaluation_seconds=float(np.mean([r[mode]["evaluation_seconds"] for r in rows])))
    return totals


def markdown(data, results_filename="results.json"):
    scenes = data["scenes"]
    stages = tuple(data["equal_weight_scene_means"])
    labels = {}
    for name, scene in scenes.items():
        controls = scene.get("training_controls", {})
        labels[name] = (tuple(f"offline {controls[key]:,}" for key in ("snapshot_iteration", "iterations"))
                        if controls.get("trainer") == "offline" else stages)
        if controls.get("trainer") == "refine":
            labels[name] = ("online", f"offline {controls['iterations']:,}")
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
    direct = all("online_timing" in scene for scene in scenes.values())
    geometry = ("The mapper started from per-frame ORB poses and points without trajectory completion. "
                "Tracking saw all inputs. Only blurred training images supplied mapping losses." if direct else
                "The mapper triangulated landmarks from covered training views and normalized their median depth "
                "in the first training camera to 2.")
    if direct:
        geometry += " Initial training pose errors use uncorrected ORB poses."
    lines = [title, "",
             f"Seed {data['seed']}. The forward tracker visited frames 0–33 in each scene. "
             f"The evaluation covers {covered} of {len(TEST_IDS) * len(scenes)} held-out sharp views. "
             + geometry, "", "## Frozen-map image quality", "",
             "Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score "
             "each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) "
             "at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest "
             "full-resolution loss, including the initial pose.", "",
             "Scores average covered views within each scene, then weight scenes equally. "
             + timing_note, "",
             "| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | "
             "Fitted PSNR | SSIM | LPIPS | Eval s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for idx, stage in enumerate(stages):
        rows = [(name, scene["stages"][stage]) for name, scene in scenes.items()]
        for name, row in [*rows, ("**Mean**", data["equal_weight_scene_means"][stage])]:
            cells = [labels.get(name, common)[idx], name, f"{row['gaussians']:,.0f}", f"{row['mapping_seconds']:.1f}"]
            for mode in MODES:
                cells.extend(f"{row[mode]['mean'][k]:.3f}" for k in METRICS)
                cells.append(f"{row[mode]['evaluation_seconds']:.2f}")
            lines.append("| " + " | ".join(cells) + " |")
    if direct:
        online = [s.get("online_controls", {}) for s in scenes.values()]
        if all(c.get("exposure_model") == "time_shutter" for c in online):
            lines.extend(["", "The shared network evaluated nine shutter times in one batch using a frame code. "
                          "Simpson integration produced five poses around the midpoint. Online mapping used "
                          "one depth order for the exposure, so it could not represent changes in that order."])
            if all(c.get("online_approximation") == "regressed_motion_shared_ellipse" for c in online):
                lines.append("Online mapping fitted a linear velocity to each Gaussian's five projected centers. "
                             "Four samples along that line shared an ellipse whose shape accounted for depth "
                             "variation and residual motion. One traversal tracked four transmittances and "
                             "averaged the composited colors.")
            elif all(c.get("shared_depth_order") and not c.get("online_approximation") for c in online):
                lines.append("Online mapping used four interval ellipses per Gaussian and tracked four "
                             "transmittances in one traversal.")
            elif all(c.get("shutter_intervals") == 1 for c in online):
                lines.append("Online mapping combined the projected centers, depths and covariances "
                             "into one ellipse per Gaussian.")
                if all(c.get("transmissions") == 2 for c in online):
                    lines.append("One traversal maintained early and late transmittance. The two alpha values "
                                 "shared a footprint and their mean equaled its opacity at each pixel.")
        else:
            lines.extend(["", "Online mapping matched the mass and covariance of a swept Gaussian."])
        if all(s.get("online_controls", {}).get("sweep_init") == "image_structure_tensor"
               for s in scenes.values()):
            lines.append("The current blurred training image supplied the initial shutter direction. "
                         "Optimization then updated all six components of camera motion.")
        if all(scene["tracker"].get("keyframe_updates") for scene in scenes.values()):
            lines.append("The original TrackMonocular records and native test poses stayed unchanged. "
                         "When the mapper accepted a keyframe revision, its camera and the Gaussian centers "
                         "seeded in it moved together.")
            if all("recovered_training_slots" in s.get("online_controls", {}) for s in scenes.values()):
                count = sum(len(s["online_controls"]["recovered_training_slots"]) for s in scenes.values())
                lines.append(f"For {count} weak training poses, sparse optical flow from earlier training "
                             "views and PnP supplied the mapper's initialization. These cameras ignored "
                             "later ORB promotion and retained their training reference.")
            if all(s.get("online_controls", {}).get("relative_to") == "latest_visible_training_keyframe"
                   for s in scenes.values()):
                lines.append("Non-keyframes retained their transform relative to the latest available "
                             "training keyframe until the mapper accepted a new pose.")
        if "refined" in stages:
            models = {scene["training_controls"]["exposure_model"] for scene in scenes.values()}
            lines.append("Offline photometric bundle adjustment continued the saved map, midpoints and motion.")
            if models == {"analytic_chord"}:
                lines.append("Each exposure used one constant body twist. The rasterizer integrated each "
                             "Gaussian along the straight line between its projected shutter endpoints, "
                             "centered at the midpoint projection.")
                if all(s["training_controls"].get("loss_reductions") for s in scenes.values()):
                    lines.append("BA compared pooled images first and finished at full resolution.")
            elif models == {"time_shutter"}:
                lines.append("BA continued the saved field and frame codes.")
                if all(s["training_controls"].get("shared_depth_order") for s in scenes.values()):
                    lines.append("BA computed a separate ellipse for each of four exposure intervals. "
                                 "One traversal of a shared depth order tracked four transmittances and "
                                 "averaged the composited colors.")
                elif all(s["training_controls"].get("transmissions") == 2 for s in scenes.values()):
                    lines.append("Each BA update used the same single traversal with two transmittances.")
                elif all(s["training_controls"].get("shutter_intervals") == 4 for s in scenes.values()):
                    lines.append("BA sorted and composited four exposure intervals independently "
                                 "and averaged their colors.")
            elif models == {"ode"}:
                lines.append("Offline exposure integration used the Neural ODE.")
        if "pose_transfer" in data["equal_weight_scene_means"]["online"]:
            lines.extend(["", "## Post-run pose transfer", "",
                          "Apply the two bracketing training pose corrections to the native test camera. "
                          "Interpolate the corrected centers linearly and orientations by SLERP. "
                          "This diagnostic needs a later training frame. It uses no test-image pose fitting.",
                          "", "| Stage | Scene | PSNR | SSIM | LPIPS |", "|---|---|---:|---:|---:|"])
            for idx, stage in enumerate(stages):
                rows = [(name, scene["stages"][stage]) for name, scene in scenes.items()]
                for name, row in [*rows, ("**Mean**", data["equal_weight_scene_means"][stage])]:
                    values = [f"{row['pose_transfer']['mean'][k]:.3f}" for k in METRICS]
                    lines.append("| " + " | ".join([labels.get(name, common)[idx], name, *values]) + " |")
    else:
        for name, scene in scenes.items():
            controls = scene.get("training_controls", {})
            if controls.get("exposure_model") == "ode":
                if controls.get("ode_midpoint", True):  # Historical snapshots predate this flag.
                    method = (f"{controls['ode_quad_points']}-point quadrature and up to "
                              f"{controls['ode_max_segments']} segments per Gaussian")
                else:
                    method = "five camera poses and four independently depth-sorted intervals"
                field = "stateful RK4" if controls.get("ode_stateful", True) else "time and code only"
                lines.extend(["", f"{name} used Neural ODE exposure integration ({field}) with {method}."])
    if direct:
        if "at_arrival" in data["equal_weight_scene_means"]["online"]:
            lines.extend(["", "## Predictions at frame arrival", "",
                          "Render at the current TrackMonocular pose with zero exposure before consuming the "
                          "next packet. Only previous training views have updated the map. Timing includes rendering. "
                          "Scoring reads the sharp images after mapping. The tracker saw those images at arrival.",
                          "", "| Scene | Views | PSNR | SSIM | LPIPS |", "|---|---:|---:|---:|---:|"])
            predictions = [(name, s["online_timing"]["at_arrival"]) for name, s in scenes.items()]
            for name, row in [*predictions, ("**Mean**", data["equal_weight_scene_means"]["online"]["at_arrival"])]:
                count = len(row["per_view"]) if "per_view" in row else sum(len(p["per_view"]) for _, p in predictions)
                values = [f"{row['mean'][k]:.3f}" for k in METRICS]
                lines.append("| " + " | ".join([name, str(count), *values]) + " |")
        lines.extend(["", "## Online throughput", "",
                      "Live time runs from the first input request through the last synchronized update. "
                      "Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. "
                      "P95 measures inter-completion intervals over all visits.", "",
                      "| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        timings = [scene["online_timing"] for scene in scenes.values()]
        for name, scene in scenes.items():
            t = scene["online_timing"]
            lines.append(f"| {name} | {t['source']} | {len(t['frame_ms'])} | {t['train_frames']} | "
                         f"{t['input_fps']:.2f} | {t['mapped_fps']:.2f} | {t['p95_ms']:.1f} |")
        if len({t["source"] for t in timings}) == 1:
            seconds = sum(t["online_seconds"] for t in timings)
            count = sum(t["train_frames"] for t in timings)
            visits = [ms for t in timings for ms in t["frame_ms"]]
            lines.append(f"| **Pooled** | {timings[0]['source']} | {len(visits)} | {count} | "
                         f"{len(visits)/seconds:.2f} | {count/seconds:.2f} | {np.percentile(visits, 95):.1f} |")
    lines.extend(["", "## Published references", "",
                  f"[RoMo-GS Table 1]({data['paper_source']}) reports these five-scene means on Deblur-NeRF "
                  "synthetic. Camera alignment and view coverage may differ from this run.", "",
                  "| Stage | Reference | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |",
                  "|---|---|---:|---:|---:|---:|"])
    refs = [("Online", "RoMo-GS", data["paper_table_1"])]
    if "refined" in stages and "bad_gaussians_table_1" in data:
        refs.append(("Offline", "BAD-Gaussians", data["bad_gaussians_table_1"]))
    for stage, name, ref in refs:
        lines.append(f"| {stage} | {name} | {ref['psnr']:.3f} | {ref['ssim']:.3f} | "
                     f"{ref['lpips']:.3f} | {ref['gaussians']:,} |")
    lines.extend(["", "## Training pose RMSE", "",
                  "Each trajectory receives its own robust Sim(3) alignment on covered training cameras. "
                  "Center RMSE is a percentage of the bounding-box diagonal of all official training centers. "
                  "Rotation RMSE is in degrees.", "",
                  "| Scene | Train / test | " + " | ".join(
                      f"{label.capitalize()} {metric}" for metric in ("center %", "°")
                      for label in ("initial", *common)) + " |",
                  "|---|" + "---:|" * (1 + 2*(len(stages)+1))])
    for name, scene in scenes.items():
        stats = [scene["initial_training_pose_rmse"], *(scene["stages"][s]["training_pose_rmse"] for s in stages)]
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
                  bad_gaussians_table_1=BAD_GAUSSIANS,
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
