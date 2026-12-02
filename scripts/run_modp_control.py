"""Exercise the public MODP backend on the same data, without offline post-refinement."""
import argparse
from functools import partial
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from romo_gs.run import Metrics, average, save_rgb
from romo_gs.sequence import Sequence
from scripts.modp.reference_cameras import uses_recorded_evblender_exposure


def resolve_exposure(metadata, override_ms):
    """Return the renderer override in seconds and its effective training durations."""
    frames = metadata["frames"]
    training = [frame for frame in frames if frame.get("split") != "test"]
    if override_ms is not None:
        if not isfinite(override_ms) or override_ms < 0:
            raise ValueError("--exposure-ms must be finite and non-negative")
        return override_ms / 1000, "explicit", [override_ms / 1000] * len(training)

    if not uses_recorded_evblender_exposure(metadata):
        return .020, "legacy_default", [.020] * len(training)
    values = []
    for frame in training:
        duration = frame.get("exposure")
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not isfinite(duration) or duration < 0):
            raise ValueError(f"Invalid recorded exposure for training frame {frame.get('dataset_index')}")
        values.append(float(duration))
    return None, "evblender_metadata", values


class InputFrames:
    def __init__(self, sequence, width, observed_sparse_depth=None, fixed_sparse_projection=None):
        self.seq = sequence
        self.width = width
        self.observed_sparse_depth = observed_sparse_depth
        self.fixed_sparse_projection = fixed_sparse_projection
        self.indices = [i for i, rec in enumerate(sequence.records) if rec.get("split") != "test"]
        self.get_vignette = None
        self.dataset = self

    def camera(self, index, testing=False, world_to_camera=None, *, width=None):
        from utils_new.camera_utils import Camera
        from utils_new.tool_utils import focal2fov

        frame = self.seq.load(index, self.width if width is None else width, "cpu")
        cam = frame.camera
        fx, fy, cx, cy = cam.intrinsics.tolist()
        pose = torch.eye(4)
        pose[:3, :3] = cam.rotation.T
        pose[:3, 3] = -(pose[:3, :3] @ cam.center)
        if world_to_camera is not None:
            pose = torch.as_tensor(world_to_camera, dtype=pose.dtype)
        pts = None if testing or frame.landmarks is None else frame.landmarks[:, :3].numpy()
        result = Camera.init_from_dataset(
            int(index), frame.rgb, frame.rgb.numpy(), pose, pts, fx, fy, cx + 0.5, cy + 0.5,
            focal2fov(fx, cam.width), focal2fov(fy, cam.height), cam.height, cam.width,
            0.01, 100, 1.0, 0., name=f"frame_{index:03d}",
        )
        if self.observed_sparse_depth is not None and not testing and frame.landmarks is not None:
            self.observed_sparse_depth.place(index, result, pts)
        if self.fixed_sparse_projection is not None and not testing and pts is not None:
            self.fixed_sparse_projection.place(index, result, pts, frame.rgb.numpy())
        return result

    def get_sample_cam(self):
        return self.camera(self.indices[0], testing=True)

    def __iter__(self):
        return (self.camera(i) for i in self.indices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modp", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--orb-measured-depths", type=Path,
                   help="Verified ORB measured-pixel sidecar for an optional sparse-depth location control")
    p.add_argument("--fixed-camera", action="store_true")
    p.add_argument("--pose-update", choices=("modp", "paper"), default="modp",
                   help="Use public MODP poses or the rotation and center update of RoMo-GS §3.2")
    p.add_argument("--pose-opt-steps", type=int,
                   help="Override the number of Adam iterations with pose gradients per optimization window")
    p.add_argument("--pose-lr", type=float,
                   help="Override the camera Adam learning rate in the MODP configuration")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--current-keyframe-insertion", action="store_true",
                   help="Insert native keyframe Gaussians immediately before that keyframe's optimizer window")
    p.add_argument("--audit-gaussian-births", action="store_true",
                   help="Export admitted Gaussian XYZ and exact final PLY row lineage")
    p.add_argument("--audit-adam-budget", action="store_true",
                   help="Record actual MODP Gaussian and pose optimizer calls by window")
    p.add_argument("--extra-points", type=int)
    renderer = p.add_mutually_exclusive_group()
    renderer.add_argument("--analytic", action="store_true")
    renderer.add_argument("--sampled", action="store_true", help="Average uniformly spaced shutter samples")
    p.add_argument("--samples", type=int, default=5, help="Number of samples with --sampled")
    p.add_argument("--native-static", action="store_true",
                   help="Use native batching for ordinary zero-exposure rendering")
    p.add_argument("--refine-motion", action="store_true")
    p.add_argument("--motion-adam", choices=("shared", "per-camera"),
                   help="Keep shared Adam state or update velocity only for cameras with gradients. "
                        "Defaults to per-camera for blur rendering with motion refinement and --pose-update paper.")
    p.add_argument("--gaussian-shape-loss", choices=("modp", "none", "log-ratio"), default="modp",
                   help="Use MODP's scale penalty, disable it, or penalize excess log axis ratio")
    p.add_argument("--full-lm", action="store_true")
    p.add_argument("--lm-residual", choices=("rgb", "photometric", "huber_ssim"), default="rgb",
                   help="Residual for full LM: RGB, robust L1 and SSIM terms, or Huber RGB and DSSIM")
    p.add_argument("--lm-average-residuals", action="store_true",
                   help="Normalize the full LM objective by the number of image channels and pixels")
    p.add_argument("--log-densification", action="store_true")
    p.add_argument("--log-densification-weight", choices=("dssim", "ssim"),
                   help="Structural factor for LoG sampling (default dssim). SSIM uses the equation in §3.3.")
    p.add_argument("--fixed-sparse-projection", type=Path,
                   help="Use a matching original sparse projection for a frozen-pose diagnostic")
    p.add_argument("--depthcov-preserve-aspect", action="store_true",
                   help="Use height-width order when resizing images for DepthCov")
    p.add_argument("--depthcov-history", type=int, default=1,
                   help="Number of keyframes for DepthCov anchors, including the current keyframe")
    p.add_argument("--dense-init-pose", choices=("raw", "refined", "consistent"), default="raw",
                   help="Use the tracker pose, use the refined pose for dense points, or use it for anchors too")
    p.add_argument("--hessian-prune-ratio", type=float, default=0.0)
    p.add_argument("--hessian-prune-interval", type=int,
                   help="Run Hessian pruning every N input frames, independently of opacity pruning")
    p.add_argument("--keyframe-interval", type=int)
    p.add_argument("--startup-keyframes", type=int,
                   help="Number of initial keyframe optimizations before enabling dense insertion")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--evaluation-width", type=int,
                   help="Override scoring width separately from training; 0 uses source resolution")
    p.add_argument("--full-resolution-optimization", action="store_true",
                   help="Disable MODP's training image pyramid, as in its published TUM protocol")
    p.add_argument("--training-evaluation-stride", type=int, default=0,
                   help="Also evaluate final renders at this stride of original training views")
    p.add_argument("--modp-evaluation", action="store_true",
                   help="Use public MODP's pose interpolation and image metrics for input RGB scoring")
    p.add_argument("--exposure-ms", type=float,
                   help="Override recorded shutter duration; legacy inputs default to 20 ms")
    p.add_argument("--color-transfer", choices=("encoded", "srgb", "gamma22"), default="gamma22")
    p.add_argument("--orb-pose-revisions", type=Path,
                   help="Replay a same-recording ORB pose revision capture for historical cameras")
    p.add_argument("--orb-revision-map-state", choices=("refresh-camera", "refresh-joint"),
                   help="Refresh native occupancy with either camera-only or joint revision replay")
    p.add_argument("--skip-held-out-evaluation", action="store_true",
                   help="Export the online map without opening or scoring held-out images")
    p.add_argument("--depthcov-coordinates", choices=("pixel-index", "legacy"), default="pixel-index",
                   help="Convert MODP raster centers to image indices, or replay the old estimator boundary")
    p.add_argument("--audit-depthcov-coordinates", action="store_true",
                   help="Record one actual estimator query per input resolution")
    args = p.parse_args()
    if args.log_densification_weight is not None and not args.log_densification:
        p.error("--log-densification-weight requires --log-densification")
    log_weight = args.log_densification_weight or "dssim"
    if args.fixed_sparse_projection and (not args.fixed_camera or args.orb_measured_depths):
        p.error("--fixed-sparse-projection needs --fixed-camera and the native projected landmarks")
    custom_renderer = args.analytic or args.sampled
    if args.motion_adam is None:
        paper_motion = custom_renderer and args.refine_motion and args.pose_update == "paper"
        args.motion_adam = "per-camera" if paper_motion else "shared"
    render_mode = "sampled" if args.sampled else "analytic"
    if (args.width < 0 or args.training_evaluation_stride < 0
            or (args.evaluation_width is not None and args.evaluation_width < 0)):
        p.error("Image widths and training evaluation stride must be non-negative")
    if args.sampled and args.samples < 2:
        p.error("Sampled rendering requires at least two samples")
    if args.full_lm and not custom_renderer:
        p.error("Full LM requires --analytic or --sampled")
    if (args.lm_residual != "rgb" or args.lm_average_residuals) and not args.full_lm:
        p.error("The LM residual options require --full-lm")
    if args.motion_adam != "shared" and not (args.refine_motion and custom_renderer):
        p.error("Per-camera Adam requires motion refinement and a blur renderer")
    if args.pose_opt_steps is not None and args.pose_opt_steps < 1:
        p.error("Pose steps must be positive")
    if args.orb_revision_map_state is not None and args.orb_pose_revisions is None:
        p.error("--orb-revision-map-state requires --orb-pose-revisions")
    if args.orb_pose_revisions is not None and (args.pose_update != "paper" or args.depthcov_history != 1):
        p.error("Causal ORB revisions require paper pose Adam and the single-frame DepthCov estimator")
    if args.pose_lr is not None and (not isfinite(args.pose_lr) or args.pose_lr <= 0):
        p.error("--pose-lr must be positive and finite")
    if args.startup_keyframes is not None and args.startup_keyframes < 1:
        p.error("Startup keyframes must be positive")
    if args.depthcov_history < 1:
        p.error("DepthCov history must include the current keyframe")
    if args.fixed_camera and (args.pose_update != "modp" or args.pose_opt_steps is not None
                              or args.pose_lr is not None):
        p.error("Pose update options require camera optimization")
    if not 0 <= args.hessian_prune_ratio < 1 or (args.hessian_prune_ratio and not args.analytic):
        p.error("Hessian pruning requires a ratio in [0, 1) and the analytic renderer")
    if args.hessian_prune_interval is not None and (args.hessian_prune_interval < 1 or not args.hessian_prune_ratio):
        p.error("An independent Hessian interval requires a positive frame count and pruning ratio")
    metadata = json.loads(args.manifest.read_text())
    try:
        exposure_override, exposure_source, training_exposures = resolve_exposure(metadata, args.exposure_ms)
    except ValueError as error:
        p.error(str(error))
    has_training_exposure = any(training_exposures)
    if args.native_static and (not args.analytic or has_training_exposure or args.color_transfer != "encoded"):
        p.error("Native static batching requires analytic mode, zero exposure and encoded RGB")
    module_path = args.modp.resolve()
    sys.path[:0] = [str(module_path), str(module_path / "DepthCov-Modified")]
    from utils_new import scene_mapper

    np.random.seed(7)
    torch.manual_seed(7)
    torch.set_num_threads(4)
    seq = Sequence.manifest(args.manifest)
    motion_optimizer = None
    pruning = None
    if custom_renderer:
        from utils_new import gaussian_models
        from romo_gs.modp_render_control import PublicHessianPruning, use_analytic_renderer

        if args.hessian_prune_ratio:
            pruning = PublicHessianPruning(args.hessian_prune_ratio)
        motion_optimizer, exposure_camera, camera_motion = use_analytic_renderer(
            gaussian_models, seq, exposure_override, args.color_transfer, args.refine_motion,
            pruning=pruning, native_static=args.native_static, mode=render_mode, samples=args.samples,
            motion_adam=args.motion_adam)
    measured_depth = None
    if args.orb_measured_depths is not None:
        from scripts.modp.observed_sparse_depth import ObservedSparseDepth

        measured_depth = ObservedSparseDepth(args.orb_measured_depths, args.manifest, seq.records)
    sparse_projection = None
    if args.fixed_sparse_projection:
        from scripts.modp.fixed_sparse_projection import FixedSparseProjection
        sparse_projection = FixedSparseProjection(args.fixed_sparse_projection, seq.records)
    frames = InputFrames(seq, args.width, measured_depth, sparse_projection)
    scene_mapper.load_dataset = lambda configs: frames
    config_file = module_path / "configs/aria/orb_tracking/aria_base.yaml"
    configs = yaml.safe_load(config_file.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    configs["Results"]["save_dir"] = str(args.output)
    configs["Dataset"] = {}
    configs["Mapper"]["scene_exposure_gain"] = 1.0
    configs["Mapper"]["optimization_iters"] = args.steps
    if args.full_resolution_optimization:
        configs["Mapper"]["use_multi_reso"] = False
    if args.extra_points is not None:
        configs["Model"]["extra_pts_num"] = args.extra_points
    if args.keyframe_interval is not None:
        configs["Mapper"]["KFGraph"]["kf_interval"] = args.keyframe_interval
    if args.startup_keyframes is not None:
        configs["Mapper"]["initialization_frames"] = args.startup_keyframes
    configs["Mapper"]["CameraOptimizer"]["use_camera_opt"] = not args.fixed_camera
    if args.pose_opt_steps is not None:
        configs["Mapper"]["CameraOptimizer"]["pose_opt_steps"] = args.pose_opt_steps
    if args.pose_lr is not None:
        configs["Mapper"]["CameraOptimizer"]["lr"] = args.pose_lr
    configs["Mapper"]["post_refinement"]["max_steps"] = 0
    configs["Model"]["DepthCovEstimator"]["model_path"] = str(module_path / "DepthCov-Modified/models/scannet.ckpt")
    if args.gaussian_shape_loss == "none":
        configs["Loss"]["lambda_g"] = 0.0
    elif args.gaussian_shape_loss == "log-ratio":
        configs["Loss"]["g_loss_type"] = "log_ratio"
    (args.output / "config.yaml").write_text(yaml.safe_dump(configs))
    control = dict(analytic=args.analytic, sampled=args.sampled,
        samples=args.samples if args.sampled else None, native_static=args.native_static,
        exposure_ms=(None if exposure_override is None else
                     args.exposure_ms if args.exposure_ms is not None else 20.0),
        exposure_source=exposure_source, manifest=str(args.manifest), color_transfer=args.color_transfer,
        refine_motion=args.refine_motion, full_lm=args.full_lm, lm_residual=args.lm_residual,
        log_densification=args.log_densification,
        hessian_prune_ratio=args.hessian_prune_ratio, hessian_prune_interval=args.hessian_prune_interval, width=args.width,
        evaluation_width=args.evaluation_width,
        full_resolution_optimization=args.full_resolution_optimization,
        training_evaluation_stride=args.training_evaluation_stride, modp_evaluation=args.modp_evaluation)
    if args.fixed_sparse_projection:
        control["fixed_sparse_projection"] = str(args.fixed_sparse_projection)
    if args.current_keyframe_insertion:
        control["current_keyframe_insertion"] = True
    if args.log_densification:
        control["log_densification_weight"] = log_weight
    if exposure_override is None and training_exposures:
        control["recorded_training_exposure_ms"] = {
            "min": 1000 * min(training_exposures), "max": 1000 * max(training_exposures),
        }
    if args.motion_adam != "shared":
        control["motion_adam"] = args.motion_adam
    if args.pose_update != "modp":
        control["pose_update"] = args.pose_update
    if args.pose_lr is not None:
        control["pose_lr"] = args.pose_lr
    if args.skip_held_out_evaluation:
        control["skip_held_out_evaluation"] = True
    if args.lm_average_residuals:
        control["lm_average_residuals"] = True
    if args.gaussian_shape_loss != "modp":
        control["gaussian_shape_loss"] = args.gaussian_shape_loss
    control["depthcov_coordinates"] = args.depthcov_coordinates
    if args.depthcov_preserve_aspect:
        control["depthcov_preserve_aspect"] = True
    if args.depthcov_history > 1:
        control["depthcov_history"] = args.depthcov_history
    if args.dense_init_pose != "raw":
        control["dense_init_pose"] = args.dense_init_pose
    if args.orb_measured_depths is not None:
        control["orb_measured_depths"] = str(args.orb_measured_depths)
    if args.orb_pose_revisions is not None:
        control["orb_pose_revisions"] = str(args.orb_pose_revisions)
    if args.orb_revision_map_state is not None:
        control["orb_revision_map_state"] = args.orb_revision_map_state
    (args.output / "control.json").write_text(json.dumps(control, indent=2) + "\n")
    mapper = scene_mapper.SceneMapper(configs)
    depth_history_queries = None
    if args.dense_init_pose != "raw":
        if not hasattr(mapper.gaussians, "refined_dense_pose"):
            raise RuntimeError("Apply scripts/modp/romo-dense-pose.patch to the pinned MODP checkout")
        mapper.gaussians.refined_dense_pose = True
    if args.depthcov_preserve_aspect:
        from romo_gs.depthcov import query_preserving_aspect

        estimator = mapper.gaussians.depth_cov_estimator
        estimator.query_tensor = partial(query_preserving_aspect, estimator)
    from romo_gs.depthcov import modp_depthcov_boundary

    depth_queries = {} if args.audit_depthcov_coordinates else None
    estimator = mapper.gaussians.depth_cov_estimator
    estimator.query_tensor = modp_depthcov_boundary(estimator.query_tensor, args.depthcov_coordinates,
                                                   audit=depth_queries)
    if args.depthcov_history > 1 or args.dense_init_pose == "consistent":
        from romo_gs.depthcov import use_modp_depth_history

        depth_history_queries = use_modp_depth_history(
            mapper.gaussians, args.depthcov_history, refined=args.dense_init_pose == "consistent",
        )
    if args.gaussian_shape_loss == "log-ratio":
        from romo_gs.modp_render_control import LogScaleRatioLoss

        mapper.gaussian_loss = LogScaleRatioLoss(configs["Loss"])
    if args.pose_update == "paper":
        from romo_gs.modp_render_control import PaperPoseOptimizer

        mapper.camera_optimizer = PaperPoseOptimizer(len(seq), configs["Mapper"]["CameraOptimizer"])
    finish_deferred_hessian = None
    if pruning is not None:
        pruning.attach(gaussian_models, mapper.gaussians,
                       prune_with_opacity=args.hessian_prune_interval is None and not args.current_keyframe_insertion)
        if args.current_keyframe_insertion:
            from scripts.modp.current_frame_insertion import defer_hessian_pruning

            finish_deferred_hessian = defer_hessian_pruning(mapper, pruning, args.hessian_prune_interval)
        elif args.hessian_prune_interval is not None:
            update_keyframe = mapper.update_kf

            def update_with_hessian_pruning():
                result = update_keyframe()
                if not result[0] and mapper.processed_frames % args.hessian_prune_interval == 0:
                    pruning.prune(mapper.gaussians, frame=mapper.processed_frames)
                return result

            mapper.update_kf = update_with_hessian_pruning
    if args.log_densification:
        from romo_gs.modp_render_control import use_log_densification

        density_startup = []
        density_candidates = use_log_densification(mapper.gaussians, log_weight, startup=density_startup)
    if motion_optimizer is not None or pruning is not None:
        upstream_update = mapper.gaussians.update

        def joint_step(*args, **kwargs):
            result = upstream_update(*args, **kwargs)
            if motion_optimizer is not None:
                motion_optimizer.step()
                motion_optimizer.zero_grad(set_to_none=True)
            if pruning is not None:
                pruning.after_step()
            return result

        mapper.gaussians.update = joint_step
    mapper.post_refinement = lambda: None
    accepted_lm = 0
    insertion = None
    if args.full_lm or pruning is not None:
        from romo_gs.modp_render_control import refine_public_map

        optimize = mapper.optimize

        def optimize_keyframe(*opt_args, **opt_kwargs):
            nonlocal accepted_lm
            keyframe = opt_kwargs.get("is_key_frame") and not opt_kwargs.get("is_last_frame")
            if keyframe and pruning is not None:
                iterations = opt_kwargs.get("steps", -1)
                if iterations < 0:
                    iterations = mapper.intialization_iters if mapper.initialization_frames == 0 else mapper.optimization_iters
                pruning.begin(mapper.cur_view, iterations)
            result = optimize(*opt_args, **opt_kwargs)
            if keyframe and pruning is not None:
                pruning.finish(mapper.gaussians)
            if keyframe and args.full_lm:
                frame = mapper.cur_view
                with torch.no_grad():
                    pose = frame.get_pose()
                    K = pose.new_tensor([frame.fx, frame.fy, frame.cx - .5, frame.cy - .5])
                    camera = exposure_camera(frame, pose, K, frame.height, frame.width,
                                             mapper.gaussians.use_anti_aliasing)
                    birth_before_lm = insertion.begin_lm() if insertion is not None and insertion.current is not None else None
                    accepted = refine_public_map(mapper.gaussians, camera, frame.get_gt_image(),
                                                 args.color_transfer, 8, residual_kind=args.lm_residual,
                                                 mode=render_mode, samples=args.samples,
                                                 average_pixels=args.lm_average_residuals)
                    accepted_lm += accepted
                    if birth_before_lm is not None:
                        insertion.finish_lm(birth_before_lm, accepted)
            if keyframe and finish_deferred_hessian is not None:
                event = finish_deferred_hessian()
                if event is not None:
                    insertion.current["hessian_after_lm_audit" if args.full_lm else "hessian_after_adam"] = event
            return result

        mapper.optimize = optimize_keyframe
    if args.current_keyframe_insertion:
        from scripts.modp.current_frame_insertion import CurrentFrameInsertion

        insertion = CurrentFrameInsertion(mapper)
    adam_trace = None
    if args.audit_adam_budget:
        from scripts.modp.optimizer_budget import observe_optimizer_budget

        adam_trace = observe_optimizer_budget(mapper)
    revision_replay = None
    if args.orb_pose_revisions is not None:
        from scripts.modp.orb_revisions import CausalOrbRevisionReplay, synchronize_exported_poses

        revision_replay = CausalOrbRevisionReplay(mapper, seq.records, args.orb_pose_revisions,
                                                  args.orb_revision_map_state)
    birth_observer = None
    if args.audit_gaussian_births:
        from scripts.modp.gaussian_birth_observer import GaussianBirthObserver

        birth_observer = GaussianBirthObserver(mapper, seq.records, camera_motion if custom_renderer else None)
    start = perf_counter()
    state, _ = mapper.run()
    mapping_time = perf_counter() - start
    if insertion is not None:
        assert insertion.replay_index is None
        (args.output / "current-keyframe-insertion.json").write_text(json.dumps(insertion.events, indent=2) + "\n")
    if adam_trace is not None:
        (args.output / "adam-budget-trace.json").write_text(json.dumps(adam_trace, indent=2) + "\n")
    if measured_depth is not None:
        measured_depth.save_audit(args.output / "measured-sparse-depths.json")
    if revision_replay is not None:
        revision_replay.save(args.output / "causal-orb-replay.json")
        synchronize_exported_poses(args.output)
    if birth_observer is not None:
        birth_observer.save(args.output)
    device = torch.device("cuda")
    if motion_optimizer is not None and has_training_exposure:
        motion_records = []
        with torch.no_grad():
            reference = torch.empty(0, device=device)
            for index in frames.indices:
                velocity, angular, exposure = camera_motion(index, reference)
                motion_records.append(dict(
                    dataset_index=seq.records[index].get("dataset_index", index),
                    velocity=velocity.tolist(), angular=angular.tolist(), exposure_seconds=exposure,
                ))
        (args.output / "camera_motion.json").write_text(json.dumps(motion_records, indent=2) + "\n")
    tests = ([] if args.skip_held_out_evaluation
             else [i for i, entry in enumerate(seq.records) if entry.get("split") == "test"])
    metric = Metrics(True, device) if tests or (args.training_evaluation_stride and not args.modp_evaluation) else None
    training_metric = metric
    if args.training_evaluation_stride and args.modp_evaluation:
        from scripts.modp.evaluation import ModpMetrics, corrected_poses

        training_metric = ModpMetrics(device)
        evaluated_poses = corrected_poses(mapper.opt_log["poses_pair"])
    else:
        refined = mapper.opt_log["tracked_poses"]
        evaluated_poses = {i: refined.get(f"frame_{i:03d}") for i in frames.indices}
    data = []
    training_views = []
    with torch.no_grad():
        for i in tests:
            cam = frames.camera(i, testing=True, width=args.evaluation_width)
            cam.to_device("cuda:0")
            result = mapper.gaussians.render(cam)["render"].clamp(0, 1)
            reference = cam.get_gt_image()
            data.append(dict(dataset_index=seq.records[i].get("dataset_index", i), **metric.measure(result, reference)))
            save_rgb(args.output / f"sharp_{i:03d}.png", torch.cat((reference, result), dim=1))
        if args.training_evaluation_stride:
            for i in frames.indices[::args.training_evaluation_stride]:
                cam = frames.camera(i, testing=True, world_to_camera=evaluated_poses.get(i), width=args.evaluation_width)
                cam.to_device("cuda:0")
                result = mapper.gaussians.render(cam)["render"].clamp(0, 1)
                training_views.append(training_metric.measure(result, cam.get_gt_image()))
    method = "Public MODP at its pinned revision, online stage only"
    if args.sampled:
        method = f"Public MODP, online stage, with {args.samples} shutter samples"
    elif args.analytic:
        method = "Public MODP, online stage, plus RoMo-GS opacity integration"
    summary = dict(source=seq.source, method=method,
                   per_view=data, held_out_sharp=average([{k: v for k, v in item.items() if k != "dataset_index"}
                                                           for item in data]),
                   mapping_seconds=mapping_time, gaussians=int(state["num_gaussians"]),
                   train_frames=int(state["num_processed_frames"]), keyframes=int(state["num_keyframes"]))
    if training_views:
        summary.update(evaluated_training_views=len(training_views), training_rgb_as_reference=average(training_views))
        if args.modp_evaluation:
            summary["training_evaluation_protocol"] = "public MODP keyframe interpolation and metrics"
    if args.full_lm:
        summary["lm_accepted"] = accepted_lm
    if args.log_densification:
        summary["dense_pixel_candidates"] = sum(row["candidates"] for row in density_candidates)
        (args.output / "dense_pixel_candidates.json").write_text(json.dumps(density_candidates, indent=2) + "\n")
        (args.output / "dense-pixel-startup.json").write_text(json.dumps(density_startup, indent=2) + "\n")
    if depth_queries is not None:
        (args.output / "depthcov-coordinate-audit.json").write_text(json.dumps(dict(
            coordinates=args.depthcov_coordinates, preserve_aspect=args.depthcov_preserve_aspect,
            queries=list(depth_queries.values())), indent=2) + "\n")
    if depth_history_queries is not None:
        (args.output / "depthcov_history_anchors.json").write_text(json.dumps(depth_history_queries, indent=2) + "\n")
    if pruning is not None:
        summary["hessian_pruned"] = sum(event["removed"] for event in pruning.pruned)
        (args.output / "hessian_pruning.json").write_text(json.dumps({"frames": pruning.frames,
            "pruning": pruning.pruned}, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
