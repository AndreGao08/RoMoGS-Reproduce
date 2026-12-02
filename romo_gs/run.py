"""Run a sequential mapper and evaluate the final map on held-out sharp views."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from .geometry import SH0, so3_exp
from .losses import image_metrics
from .mapper import Mapper, Settings
from .render import render
from .sequence import Sequence


def save_rgb(path, rgb):
    array = (255 * rgb.detach().clamp(0, 1)).round().byte().cpu().numpy()
    Image.fromarray(array).save(path)


def export_ply(path, theta, *, native_sh0=False):
    values = theta.detach().cpu()
    quat = Rotation.from_matrix(so3_exp(values[:, 6:9]).numpy()).as_quat()[:, [3, 0, 1, 2]]
    colors = values[:, 10:]
    sh = (colors if native_sh0 else (colors.sigmoid() - 0.5) / SH0).numpy()
    columns = np.column_stack([values[:, :3], np.zeros((len(values), 3)), sh, values[:, 9],
                               values[:, 3:6].clamp(-9, 1), quat]).astype("<f4")
    names = ("x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
             "rot_0 rot_1 rot_2 rot_3").split()
    properties = "".join(f"property float {key}\n" for key in names)
    with path.open("wb") as out:
        out.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(values)}\n"
                   f"{properties}end_header\n").encode())
        columns.tofile(out)


def trajectory(path, states):
    with path.open("w") as out:
        out.write("# timestamp tx ty tz qx qy qz qw\n")
        for time, center, rotation in states:
            q = Rotation.from_matrix(rotation).as_quat()
            out.write(f"{time:.9f} " + " ".join(f"{number:.9f}" for number in [*center, *q]) + "\n")


class Metrics:
    def __init__(self, use_lpips, device):
        self.lpips = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def measure(self, prediction, target):
        result = image_metrics(prediction, target)
        if self.lpips is not None:
            scale = lambda image: image.permute(2, 0, 1)[None] * 2 - 1
            result["lpips"] = float(self.lpips(scale(prediction), scale(target)))
        return result


def average(rows):
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def run(args):
    device = torch.device(args.device)
    cv2.setNumThreads(2)
    torch.set_num_threads(args.cpu_threads)
    if args.manifest:
        seq = Sequence.manifest(args.manifest, args.exposure_ms / 1000 if args.exposure_ms is not None else None)
    else:
        if args.exposure_ms is None:
            raise ValueError("RGB-D mode requires --exposure-ms (zero for a sharp-only experiment)")
        seq = Sequence.rgbd(args.rgbd, args.exposure_ms / 1000, args.pose_file, args.intrinsics, args.depth_scale)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = Settings(mode=args.mode, samples=args.samples, steps=args.steps, bootstrap_steps=args.bootstrap_steps,
                        bootstrap_frames=args.bootstrap_frames, window=args.window, initial_points=args.initial_points, spawn_points=args.spawn_points,
                        prune_ratio=args.prune_ratio, prune_interval=args.prune_interval,
                        lm_points=args.lm_points, refine_camera=not args.fixed_camera, seed=args.seed,
                        color_transfer=args.color_transfer, backend=args.backend,
                        camera_refinement=args.camera_refinement, lm_solver=args.lm_solver,
                        lm_residual=args.lm_residual,
                        lm_cg_iterations=args.lm_cg_iterations, lm_views=args.lm_views, pose_step_scale=args.pose_step_scale,
                        pose_opt_steps=args.pose_opt_steps,
                        lm_view_policy=args.lm_view_policy,
                        lm_average_residuals=args.lm_average_residuals,
                        motion_step_scale=args.motion_step_scale, camera_offset_penalty=args.camera_offset_penalty,
                        position_step_scale=args.position_step_scale, refine_anchor_velocity=args.refine_anchor_velocity,
                        initialize_motion_from_map=args.initialize_motion_from_map,
                        optimization_profile=args.optimization_profile, modp_density=args.modp_density,
                        multiresolution=args.multiresolution, views_per_step=args.views_per_step,
                        antialias=args.antialias, spawn_coverage_weight=args.spawn_coverage_weight,
                        keyframe_policy=args.keyframe_policy, keyframe_interval=args.keyframe_interval,
                        keyframe_overlap=args.keyframe_overlap, replay_policy=args.replay_policy,
                        densify_after_optimization=args.densify_after_optimization, occupancy=args.occupancy,
                        keyframe_pyramid=args.keyframe_pyramid, spawn_use_ssim=args.spawn_use_ssim,
                        native_sh0=args.native_sh0)
    config = {key: str(item) if isinstance(item, Path) else item for key, item in vars(args).items()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    depth_provider = None
    if args.depthcov_model:
        from .depthcov import OnlineDepthCov
        depth_provider = OnlineDepthCov(args.depthcov_model, device, args.depthcov_std, args.depthcov_history,
                                        preserve_aspect=args.depthcov_preserve_aspect)
    mapper = Mapper(settings, device, depth_provider)
    train, test = [], []
    for i, rec in enumerate(seq.records):
        if rec.get("split") == "test" or (args.holdout_every and (i + 1) % args.holdout_every == 0):
            test.append(i)
        else:
            train.append(i)
    if args.holdout_every:
        seq.estimate_motion(train)
    train = train[::args.stride]
    if args.max_frames:
        train = train[:args.max_frames]
    if len(train) < args.bootstrap_frames:
        raise ValueError("Too few available training frames for the startup window")
    metrics = Metrics(args.lpips, device)
    history = []
    fit_metrics = []
    for step, index in enumerate(train, start=1):
        obs = seq.load(index, args.width, device, args.reference_dir)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        stats = mapper.ingest(obs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = perf_counter() - start
        row = {"step": step, "index": index, "dataset_index": seq.records[index].get("dataset_index", index),
               "timestamp": obs.timestamp, "seconds": duration, **stats}
        history.append(row)
        with (args.output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f'{step:3}/{len(train)} frame={index:3} count={stats["count"]:6} '
              f'pruned={stats["pruned"]:4} loss={stats["loss"]!s:20} '
              f'KF={int(stats["keyframe"])} LM={int(stats["lm_accepted"])} {duration:.2f}s', flush=True)
        if step in {args.bootstrap_frames, len(train) // 2, len(train)} and step >= args.bootstrap_frames:
            with torch.no_grad():
                pose = mapper.last_frame.camera()
                fitted = mapper.render(pose).rgb
                sharp = render(mapper.map.theta, pose, "sharp", color_transfer=args.color_transfer, backend=args.backend,
                               native_sh0=args.native_sh0).rgb
                save_rgb(args.output / f"train_{index:03d}.png", torch.cat([obs.rgb, fitted, sharp], dim=1))
                fit_metrics.append({"index": index, **image_metrics(fitted, obs.rgb)})

    report_rows = []
    with torch.no_grad():
        for index in test:
            obs = seq.load(index, args.width, device, args.reference_dir)
            eval_camera = replace(obs.camera, antialias=args.antialias)
            prediction = render(mapper.map.theta, eval_camera, "sharp", color_transfer=args.color_transfer,
                                backend=args.backend, native_sh0=args.native_sh0).rgb
            target = obs.reference
            if target is None and obs.camera.exposure == 0:
                target = obs.rgb
            if target is None:
                continue
            values = metrics.measure(prediction, target)
            report_rows.append({"index": index, "dataset_index": seq.records[index].get("dataset_index", index), **values})
            save_rgb(args.output / f"sharp_{index:03d}.png", torch.cat([target, prediction], dim=1))
    sharp_summary = average([{k: v for k, v in row.items() if k not in {"index", "dataset_index"}} for row in report_rows])
    raw = [(seq.timestamps[i], seq.centers[i], seq.rotations[i]) for i in train]
    states = mapper.camera_states()
    fused = [state[:3] for state in states]
    motion = [{"dataset_index": seq.records[i].get("dataset_index", i), "timestamp": t, "exposure": exposure,
               "velocity": v, "angular_velocity": w}
              for i, (t, _, _, v, w, exposure) in zip(train, states)]
    (args.output / "refined_motion.json").write_text(json.dumps(motion, indent=2) + "\n")
    trajectory(args.output / "input.tum", raw)
    trajectory(args.output / "refined.tum", fused)
    theta = mapper.map.theta.detach().cpu()
    torch.save({"theta": theta, "settings": settings.__dict__, "intrinsics": seq.intrinsics.tolist()},
               args.output / "map.pt")
    export_ply(args.output / "map.ply", theta, native_sh0=args.native_sh0)
    time = sum(row["seconds"] for row in history)
    summary = {"source": seq.source, "mode": args.mode, "samples": args.samples if args.mode == "sampled" else None,
               "train_frames": len(train), "keyframes": mapper.keyframe_count,
               "held_out_measured": len(report_rows), "held_out_sharp": sharp_summary,
               "per_view": report_rows, "train_fit_examples": fit_metrics, "mapping_seconds": time,
               "mapping_keyframes_per_second": mapper.keyframe_count / time,
               "pixels": [mapper.last_frame.obs.camera.width, mapper.last_frame.obs.camera.height],
               "gaussians": len(theta), "total_pruned": sum(r["pruned"] for r in history),
               "lm_accepted": sum(r["lm_accepted"] for r in history)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"per_view", "train_fit_examples"}},
                     indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--rgbd", type=Path)
    p.add_argument("--pose-file", type=Path, help="TUM trajectory for RGB-D input")
    p.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    p.add_argument("--depth-scale", type=float, default=5000)
    p.add_argument("--depthcov-model", type=Path, help="Query public MODP DepthCov at sampled pixels online")
    p.add_argument("--depthcov-std", type=float, default=0.06)
    p.add_argument("--depthcov-history", type=int, default=1,
                   help="Pool this many tracker views for the online depth queries")
    p.add_argument("--depthcov-preserve-aspect", action="store_true",
                   help="Keep height and width in their original order in the DepthCov encoder")
    p.add_argument("--spawn-coverage-weight", type=float, default=0.10,
                   help="Extra spawn weight for under-covered pixels")
    p.add_argument("--spawn-use-ssim", action="store_true",
                   help="Weight later dense insertions by nonnegative SSIM as in the paper's formula")
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--exposure-ms", type=float)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mode", choices=("analytic", "sharp", "sampled"), default="analytic")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--width", type=int, default=300, help="0 for source resolution")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--holdout-every", type=int, default=0)
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--views-per-step", type=int, default=1)
    p.add_argument("--bootstrap-steps", type=int, default=75)
    p.add_argument("--bootstrap-frames", type=int, default=1)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--keyframe-policy", choices=("all", "overlap_mixed"), default="all")
    p.add_argument("--keyframe-interval", type=int, default=5,
                   help="Force selection once this many tracked steps separate two dense keyframes")
    p.add_argument("--keyframe-overlap", type=float, default=0.95,
                   help="Insert a dense keyframe below this bidirectional landmark overlap")
    p.add_argument("--replay-policy", choices=("round_robin", "err_idx_diff"), default="round_robin",
                   help="Select past active keyframes by latest L1 error and age during multi-view steps")
    p.add_argument("--densify-after-optimization", action="store_true",
                   help="Insert dense Gaussians after optimizing each keyframe, following the public MODP loop")
    p.add_argument("--occupancy", choices=("live", "persistent"), default="live",
                   help="Use current centers or MODP-style persistent birth voxels to filter insertions")
    p.add_argument("--initial-points", type=int, default=3200)
    p.add_argument("--spawn-points", type=int, default=400)
    p.add_argument("--prune-ratio", type=float, default=0)
    p.add_argument("--prune-interval", type=int, default=4)
    p.add_argument("--lm-points", type=int, default=6, help="maximum number of Gaussians in the LM block, 0 disables it")
    p.add_argument("--lm-solver", choices=("local", "full", "none"), default="local")
    p.add_argument("--lm-residual", choices=("rgb", "photometric", "huber_ssim", "huber_ssim_spatial"), default="rgb",
                   help="Full LM residual, including Huber RGB with center or full-window DSSIM derivatives")
    p.add_argument("--lm-cg-iterations", type=int, default=8)
    p.add_argument("--lm-views", type=int, default=1)
    p.add_argument("--lm-view-policy", choices=("recent", "parallax"), default="recent",
                   help="Select past LM views by recency or by shared landmark parallax")
    p.add_argument("--lm-average-residuals", action="store_true",
                   help="Average LM residual weights over pixel channels before initializing the damping")
    p.add_argument("--fixed-camera", action="store_true")
    p.add_argument("--camera-refinement", choices=("joint", "pose", "velocity", "none"), default="joint")
    p.add_argument("--pose-step-scale", type=float, default=1.0)
    p.add_argument("--pose-opt-steps", type=int,
                   help="Refine camera poses during only this many initial Adam steps per keyframe update")
    p.add_argument("--motion-step-scale", type=float, default=1.0)
    p.add_argument("--camera-offset-penalty", type=float, default=0.001,
                   help="Squared camera-offset weight, zero for the paper's photometric Adam objective")
    p.add_argument("--position-step-scale", type=float, default=1.0,
                   help="Multiplier on the Gaussian center learning rate")
    p.add_argument("--refine-anchor-velocity", action="store_true")
    p.add_argument("--initialize-motion-from-map", action="store_true",
                   help="Compare shutter-motion initializations against the existing map before keyframe insertion")
    p.add_argument("--optimization-profile", choices=("legacy", "modp", "modp-batch"), default="legacy")
    p.add_argument("--antialias", action="store_true", help="Use mass compensation for screen-space low-pass filtering")
    p.add_argument("--modp-density", action="store_true",
                   help="Use MODP-style isotropic seeds and voxel occupancy before adding splats")
    p.add_argument("--multiresolution", action="store_true",
                   help="Warm up the startup window at quarter, half, then full resolution")
    p.add_argument("--keyframe-pyramid", action="store_true",
                   help="Use MODP's per-keyframe scale distribution for online Adam updates")
    p.add_argument("--color-transfer", choices=("encoded", "srgb", "gamma22"), default="encoded",
                   help="Display transfer applied after radiance compositing")
    p.add_argument("--native-sh0", action="store_true",
                   help="Optimize degree-zero spherical harmonics and clamp RGB after compositing")
    p.add_argument("--linear-rgb", dest="color_transfer", action="store_const", const="srgb",
                   help="Alias for --color-transfer srgb")
    p.add_argument("--backend", choices=("torch", "cuda"), default="torch")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if (not 0 <= args.prune_ratio < 1 or (args.mode == "sampled" and args.samples < 2) or
            min(args.stride, args.steps, args.views_per_step, args.bootstrap_steps, args.window, args.initial_points,
                args.prune_interval, args.cpu_threads) < 1 or
            min(args.width, args.spawn_points, args.lm_points, args.max_frames, args.holdout_every) < 0 or
            (args.exposure_ms is not None and (not np.isfinite(args.exposure_ms) or args.exposure_ms < 0))):
        p.error("Invalid mapping settings")
    if (not 1 <= args.bootstrap_frames <= args.window
            or args.bootstrap_steps < args.bootstrap_frames):
        p.error("Startup frames must fit inside the mapping window and Adam budget")
    if not all(np.isfinite(x) and x > 0 for x in (args.pose_step_scale, args.motion_step_scale, args.position_step_scale)):
        p.error("Camera and Gaussian position step scales must be finite and positive")
    if args.pose_opt_steps is not None and args.pose_opt_steps < 0:
        p.error("The pose optimization step limit must be non-negative")
    if not np.isfinite(args.camera_offset_penalty) or args.camera_offset_penalty < 0:
        p.error("Camera offset penalty must be finite and non-negative")
    if not np.isfinite(args.spawn_coverage_weight) or args.spawn_coverage_weight < 0:
        p.error("Spawn coverage weight must be finite and non-negative")
    if args.keyframe_interval < 0 or not 0 <= args.keyframe_overlap <= 1:
        p.error("Keyframe interval must be non-negative and overlap must be in [0, 1]")
    if args.replay_policy == "err_idx_diff" and min(args.window, args.views_per_step) < 2:
        p.error("Error-based replay requires at least two active views per step")
    if args.occupancy == "persistent" and not args.modp_density:
        p.error("Persistent occupancy requires --modp-density")
    if args.optimization_profile == "modp-batch" and not 1 <= args.views_per_step <= 10:
        p.error("MODP batch statistics require between one and ten views per update")
    if not np.isfinite(args.depthcov_std) or args.depthcov_std <= 0 or args.depthcov_history < 1:
        p.error("DepthCov standard-deviation threshold must be finite and positive")
    if args.depthcov_preserve_aspect and args.depthcov_model is None:
        p.error("Preserving DepthCov aspect requires --depthcov-model")
    if min(args.lm_cg_iterations, args.lm_views) < 1:
        p.error("LM requires a positive number of iterations and views")
    if (args.lm_residual != "rgb" or args.lm_average_residuals) and args.lm_solver != "full":
        p.error("The LM residual and normalization options require the full LM solver")
    if args.lm_view_policy != "recent" and (args.lm_solver != "full" or args.lm_views < 2):
        p.error("Parallax selection requires full LM and at least two views")
    if args.lm_solver == "full" and args.backend != "cuda":
        p.error("Full LM requires the CUDA renderer")
    if args.mode == "sampled" and args.backend == "cuda" and args.prune_ratio:
        p.error("Sampled CUDA rendering does not support Hessian pruning")
    run(args)


if __name__ == "__main__":
    main()
