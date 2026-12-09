"""Map a Deblur-NeRF sequence with RoMo-GS pose and exposure optimization."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

from .depthcov import modp_depthcov_boundary, query_preserving_aspect
from .keyframe_insertion import defer_hessian_pruning, insert_current_keyframe
from .pose_optimization import CameraPoseOptimizer
from .exposure_mapping import (
    HessianOnlinePruning,
    LogScaleRatioLoss,
    attach_exposure_integrated_renderer,
    online_lm_refinement,
    use_depth_based_initialization,
)
from .ode import ODECameraCompensator, ODEConfig, residual_penalty
from .protocol import TRAIN_IDS
from .sequence import Sequence, verify_tracking_only_holdout

ONLINE_DIR = "online-before-global"
EXPOSURE_SECONDS = .020
GLOBAL_STEPS = 400
COLOR_TRANSFER = "encoded"
SNAPSHOT_FILES = ("point_cloud.ply", "tracked_info.json", "control.json", "config.yaml")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_native_sequence(path):
    """Validate a frozen native-ORB split without opening its RGB or depth files."""
    doc = json.loads(path.read_text())
    train, test = verify_tracking_only_holdout(doc, path.parent)
    rows = doc["frames"]
    native = doc.get("orb_test_poses", {})
    poses = native.get("c2w", {})
    if native.get("source") != "orb" or set(poses) != {str(i) for i in test}:
        raise ValueError("Expected the original ORB test cameras for every covered test frame")
    if [r["dataset_index"] for r in rows] != list(range(len(train) + len(test))):
        raise ValueError("Expected consecutive sequence slots in capture order")
    for row in rows:
        frame = row["dataset_index"]
        if frame in test:
            if (row["split"] != "test" or row["exposure"] != 0 or not row.get("reference")
                    or not np.array_equal(row["c2w"], poses[str(frame)])):
                raise ValueError(f"Frame {frame} is not the frozen native-ORB test camera")
        elif (row["split"] != "train" or row["exposure"] != EXPOSURE_SECONDS
              or not row.get("landmarks") or "depth" in row or "reference" in row):
            raise ValueError(f"Frame {frame} is not a 20 ms RGB and ORB-landmark training observation")
    return Sequence(path.parent, rows, doc["intrinsics"], doc.get("exposure", 0.0),
                    doc.get("depth_scale", 1.0), doc["source"])


class TrainingFrames:
    """MODP dataset adapter restricted to covered blurred training frames."""

    def __init__(self, sequence, compensator=None):
        self.compensator = compensator
        self.seq = sequence
        self.indices = sequence.train_ids
        self.get_vignette = None
        self.dataset = self

    def camera(self, index, *, with_landmarks=True):
        if index not in self.indices:
            raise ValueError("The mapper requested a held-out frame")
        from utils_new.camera_utils import Camera
        from utils_new.tool_utils import focal2fov

        observation = self.seq.load(index, 0, "cpu")
        cam = observation.camera
        fx, fy, cx, cy = cam.intrinsics.tolist()
        pose = torch.eye(4)
        pose[:3, :3] = cam.rotation.T
        pose[:3, 3] = -(pose[:3, :3] @ cam.center)
        pts = observation.landmarks[:, :3].numpy() if with_landmarks else None
        return Camera.init_from_dataset(
            index, observation.rgb, observation.rgb.numpy(), pose, pts, fx, fy, cx + .5, cy + .5,
            focal2fov(fx, cam.width), focal2fov(fy, cam.height), cam.height, cam.width,
            .01, 100, 1., 0., name=f"frame_{index:03d}",
        )

    def get_sample_cam(self):
        return self.camera(self.indices[0], with_landmarks=False)

    def __iter__(self):
        for i in self.indices:
            cam = self.camera(i)
            # MODP only calls add_cam for keyframes, but local windows may also
            # render ordinary training frames. Give both the same midpoint source.
            if self.compensator is not None:
                self.compensator.add_cam(cam)
            yield cam


def mapping_config(modp, output, *, pose_lr=1.5e-4, pose_rot_lr=7.5e-5, pose_opt_steps=25,
                   optimization_iters=100):
    """Configure the photometric optimizer in MODP's internal learning-rate units."""
    config = yaml.safe_load((modp / "configs/aria/orb_tracking/aria_base.yaml").read_text())
    config["Results"]["save_dir"] = str(output)
    config["Dataset"] = {}
    model, mapper, loss = (config[k] for k in ("Model", "Mapper", "Loss"))
    mapper.update(scene_exposure_gain=1., optimization_iters=optimization_iters, use_multi_reso=False)
    mapper["KFGraph"].update(global_window_size=8, kf_interval=0)
    mapper["CameraOptimizer"].update(use_camera_opt=True, pose_opt_steps=pose_opt_steps, lr=pose_lr,
                                     rot_lr=pose_rot_lr, anchor_first=True)
    mapper["post_refinement"]["max_steps"] = 0
    model["extra_pts_num"] = 2600
    model["DepthCovEstimator"]["model_path"] = str(modp / "DepthCov-Modified/models/scannet.ckpt")
    batch_scale = sqrt(8 + mapper["active_window_size"] + mapper["coarse_active_window_size"])
    init = model["init_gaussian_config"]
    means = 2.4e-4 / (model["scene_scale"] * batch_scale)
    init.update(means_lr_init=means, means_lr_final=means, opacities_lr=.05 / batch_scale)
    loss.update(color_loss_type="l1", lambda_ssim=.2, use_tonemap=False,
                lambda_depth=0., lambda_distortion=0., lambda_normal=0., lambda_normal_reg=0.,
                min_scale_ratio=10., lambda_g=1., g_loss_type="log_ratio")
    return config


def save_control(output, manifest, mapper, seed, full_lm, hessian_prune_ratio,
                 sequence, global_steps, post_refine_pose, exposure_model="linear", ode_config=None, ode_base_velocity="orb"):
    cfg = mapper.configs
    pose = cfg["Mapper"]["CameraOptimizer"]
    control = dict(
        protocol="native_orb_photometric", manifest=str(manifest),
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        seed=seed, training_dataset_indices=list(sequence.train_ids), test_dataset_indices=list(sequence.test_ids),
        held_out_camera_source="native_orb", analytic=True, width=0, color_transfer=COLOR_TRANSFER,
        exposure_ms=20., exposure_source="30 Hz, 60% shutter assumption", steps=cfg["Mapper"]["optimization_iters"],
        depthcov_coordinates="pixel-index", depthcov_preserve_aspect=True,
        depth_based_init=True, depth_based_init_weight="dssim", current_keyframe_insertion=True,
        extra_points=2600, full_resolution_optimization=True, global_window_size=8,
        pose_update="romo", anchor_first_pose=True, pose_lr=pose["lr"], pose_rot_lr=pose["rot_lr"],
        pose_opt_steps=pose["pose_opt_steps"], refine_motion=True, motion_adam="per-camera",
        motion_lr=.04, motion_linear_scale=.08, motion_angular_scale=.04, post_refinement_steps=global_steps,
        post_refine_pose=post_refine_pose, post_refine_motion=True, global_sampling_seed=seed, gaussian_shape_loss="log-ratio",
        min_scale_ratio=cfg["Loss"]["min_scale_ratio"], lambda_g=cfg["Loss"]["lambda_g"],
        full_lm=full_lm, hessian_prune_ratio=hessian_prune_ratio,
    )
    control.update(exposure_model=exposure_model, analytic=exposure_model == "linear")
    if exposure_model == "ode":
        for key in ("motion_adam", "motion_lr", "motion_linear_scale", "motion_angular_scale"):
            del control[key]
        control.update(asdict(ode_config), pose_update="ode_compensator", refine_motion=False,
                       post_refine_motion=False, post_refine_ode_dynamics=True,
                       pose_refine_init_steps=pose["pose_refine_init_steps"],
                       anchor_index=sequence.train_ids[0], base_velocity_source=("orb_finite_difference" if ode_base_velocity == "orb" else "zero"),
                       depthcov_pose="raw_orb")
    optimizers = mapper.gaussians.gaussian_groups[0].optimizers
    for name in ("means", "scales", "opacities"):
        control[f"{name}_lr"] = optimizers[name].param_groups[0]["lr"]
    write_json(output / "control.json", control)


@contextmanager
def restore_vendor_hooks(scene_mapper, gaussian_models):
    """Restore process-wide MODP integration hooks after each mapping call."""
    model = gaussian_models.GaussianModel
    dataset = scene_mapper.load_dataset
    render = model.render_3dgs, model.render_batch_3dgs, gaussian_models.rasterization
    extend = gaussian_models.Gaussians.extend_gaussians
    try:
        yield
    finally:
        scene_mapper.load_dataset = dataset
        model.render_3dgs, model.render_batch_3dgs, gaussian_models.rasterization = render
        gaussian_models.Gaussians.extend_gaussians = extend


def configure_online(mapper, gaussian_models, motion_optimizer, exposure_camera, pruning, full_lm):
    estimator = mapper.gaussians.depth_cov_estimator
    estimator.query_tensor = modp_depthcov_boundary(partial(query_preserving_aspect, estimator))
    use_depth_based_initialization(mapper.gaussians)

    update = mapper.gaussians.update

    def joint_step(*args, **kwargs):
        result = update(*args, **kwargs)
        motion_optimizer.step()
        motion_optimizer.zero_grad(set_to_none=True)
        if pruning is not None:
            pruning.after_step()
        return result

    mapper.gaussians.update = joint_step
    mapper.post_refinement = lambda: None
    if pruning is not None:
        pruning.attach(gaussian_models, mapper.gaussians, prune_with_opacity=False)
        finish_prune = defer_hessian_pruning(mapper, pruning)

    if pruning is not None or full_lm:
        optimize = mapper.optimize

        def optimize_keyframe(*args, **kwargs):
            keyframe = kwargs.get("is_key_frame") and not kwargs.get("is_last_frame")
            if keyframe and pruning is not None:
                steps = kwargs.get("steps", -1)
                if steps < 0:
                    steps = (mapper.intialization_iters if mapper.initialization_frames == 0
                             else mapper.optimization_iters)
                pruning.begin(mapper.cur_view, steps)
            result = optimize(*args, **kwargs)
            if keyframe and pruning is not None:
                pruning.finish(mapper.gaussians)
            if keyframe and full_lm:
                frame = mapper.cur_view
                with torch.no_grad():
                    pose = frame.get_pose()
                    intrinsics = pose.new_tensor([frame.fx, frame.fy, frame.cx - .5, frame.cy - .5])
                    camera = exposure_camera(frame, pose, intrinsics, frame.height, frame.width,
                                             mapper.gaussians.use_anti_aliasing)
                    online_lm_refinement(mapper.gaussians, camera, frame.get_gt_image(), COLOR_TRANSFER, 8)
            if keyframe and pruning is not None:
                finish_prune()
            return result

        mapper.optimize = optimize_keyframe
    return insert_current_keyframe(mapper)


def exported_cameras(output):
    return json.loads((output / "tracked_info.json").read_text())


def verify_export(tracked, train_ids=TRAIN_IDS):
    ids = sorted(row["uid"] for row in tracked["cameras"])
    if ids != list(train_ids):
        raise ValueError("The mapper did not export exactly the distinct training cameras")


def save_online_snapshot(output):
    staging = output / f".{ONLINE_DIR}.partial"
    staging.mkdir()
    try:
        for name in SNAPSHOT_FILES:
            shutil.copyfile(output / name, staging / name)
        staging.rename(output / ONLINE_DIR)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def refine_map_and_motion(mapper, output, seed, train_ids, global_steps, post_refine_pose):
    """Sample training keyframes for joint Gaussian and exposure updates."""
    cameras = mapper.kf_graph.kf_cameras
    ids = [cam.cam_idx for cam in cameras]
    if not ids or not set(ids).issubset(train_ids):
        raise ValueError("Global refinement requires training keyframes only")
    rng = np.random.default_rng(seed)
    visits = dict.fromkeys(ids, 0)
    for cam in cameras:
        cam.to_device(mapper.device)
        cam.set_opt_pose(post_refine_pose)

    for _ in range(global_steps):
        indices = rng.choice(len(cameras), size=min(5, len(cameras)), replace=False)
        batch = [cameras[i] for i in indices]
        rendered = mapper.gaussians.render_batch_3dgs(batch)["render"]
        reference = torch.stack([cam.get_gt_image() for cam in batch])
        reference = torch.where(reference.sum(dim=-1, keepdim=True) <= 1e-7, rendered, reference)
        image_loss, _ = mapper.image_loss(rendered, reference)
        (image_loss + mapper.gaussian_loss(mapper.gaussians)).backward()
        mapper.gaussians.update()
        if post_refine_pose:
            mapper.camera_optimizer.step()
        for cam in batch:
            visits[cam.cam_idx] += 1

    tracked = exported_cameras(output)
    by_uid = {row["uid"]: row for row in tracked["cameras"]}
    with torch.no_grad():
        for cam in cameras:
            pose = cam.get_pose().cpu().numpy()
            row = by_uid[cam.cam_idx]
            if not post_refine_pose:
                np.testing.assert_allclose(pose, row["pose"], atol=2e-6, rtol=0,
                                           err_msg=f"Global refinement changed the frozen pose {cam.cam_idx}")
            row["pose"] = pose.tolist()
            row["post_refinement_visits"] = visits[cam.cam_idx]
    write_json(output / "tracked_info.json", tracked)
    mapper.gaussians.save_as_ply(str(output / "point_cloud.ply"))


@torch.no_grad()
def save_motion(output, camera_motion, train_ids, ode=None):
    ref = torch.empty(0, device="cuda")
    rows = []
    for uid in train_ids:
        linear, angular, exposure = camera_motion(uid, ref)
        rows.append(dict(dataset_index=uid, velocity=linear.tolist(), angular=angular.tolist(),
                         exposure_seconds=exposure))
        if ode is not None:
            residual = ode.motion(uid, ode.initial(uid, False))
            rows[-1].update(node_times=[0., .25, .5, .75, 1.], residual_body_twists=residual.tolist(),
                            condition_code=ode.motion.codes[uid].tolist(), residual_penalty=residual_penalty(residual).item())
    write_json(output / "camera_motion.json", rows)


def map_sequence(*, modp=None, manifest, output, seed=7, full_lm=False,
                 hessian_prune_ratio=0., pose_lr=None, pose_rot_lr=None,
                 pose_opt_steps=25, optimization_iters=100, global_steps=GLOBAL_STEPS, post_refine_pose=False,
                 exposure_model="linear", trainer="online", iterations=30000, sh_degree=None, ode_base_velocity=None,
                 max_gaussians=300000, densify_grad_threshold=.0002, opacity_reset_interval=0, **ode_options):
    """Train one prepared scene and save its online and refined maps for evaluation."""
    ode_config = ODEConfig(**ode_options)
    if exposure_model not in ("linear", "ode"):
        raise ValueError("Expected a linear or ode exposure model")
    if full_lm and exposure_model == "ode":
        raise ValueError("--full-lm requires the linear rasterizer's analytic JVP and diagonal")
    if not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    if not isfinite(hessian_prune_ratio) or not 0 <= hessian_prune_ratio < 1:
        raise ValueError("Expected a Hessian pruning ratio in [0, 1)")
    manifest, output = (Path(p).resolve() for p in (manifest, output))
    offline = trainer == "offline"
    if trainer not in ("online", "offline") or (offline and exposure_model != "ode"):
        raise ValueError("Offline training requires --exposure-model ode")
    if ode_base_velocity is None:
        ode_base_velocity = "zero" if offline else "orb"
    if ode_base_velocity not in ("orb", "zero") or (exposure_model == "linear" and ode_base_velocity != "orb"):
        raise ValueError("Invalid ODE base velocity for selected exposure model")
    if sh_degree is None:
        sh_degree = 3 if offline else 0
    if not offline and sh_degree != 0:
        raise ValueError("Online mapping supports degree-zero SH")
    pose_rot_lr = (5e-4 if offline else 7.5e-5) if pose_rot_lr is None else pose_rot_lr
    if not offline and pose_lr is None:
        pose_lr = 1.5e-4
    if not all(isfinite(lr) and lr >= 0 for lr in (pose_lr, pose_rot_lr) if lr is not None) or min(
            pose_opt_steps, global_steps) < 0 or optimization_iters <= 0:
        raise ValueError("Invalid mapping learning rate or step count")
    if output.exists():
        raise FileExistsError(output)
    sequence = load_native_sequence(manifest)
    if offline:
        from .offline_ode import train
        return train(sequence, manifest, output, ode_config, seed=seed, iterations=iterations,
                     sh_degree=sh_degree, base_velocity=ode_base_velocity, pose_lr=pose_lr,
                     pose_rot_lr=pose_rot_lr, max_gaussians=max_gaussians,
                     densify_grad_threshold=densify_grad_threshold,
                     opacity_reset_interval=opacity_reset_interval)
    if modp is None:
        raise ValueError("Online mapping requires --modp")
    modp = Path(modp).resolve()
    local_deps = Path(__file__).resolve().parents[1] / ".local-deps"
    vendor_paths = [str(p) for p in (modp, modp / "DepthCov-Modified", modp.parent / "fused-ssim",
                                      local_deps) if p.is_dir()]
    sys.path[:0] = vendor_paths
    try:
        from utils_new import gaussian_models, scene_mapper

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        config = mapping_config(modp, output, pose_lr=pose_lr, pose_rot_lr=pose_rot_lr,
                                pose_opt_steps=pose_opt_steps, optimization_iters=optimization_iters)
        pose_config = config["Mapper"]["CameraOptimizer"]
        if exposure_model == "ode":
            # Disable MODP's own embedding allocation. The compensator owns every camera update.
            pose_config["use_camera_opt"] = False
        output.mkdir(parents=True)
        (output / "config.yaml").write_text(yaml.safe_dump(config))
        pruning = HessianOnlinePruning(hessian_prune_ratio) if hessian_prune_ratio else None
        with restore_vendor_hooks(scene_mapper, gaussian_models):
            ode = ODECameraCompensator(len(sequence), ode_config, pose_config) if exposure_model == "ode" else None
            motion, exposure_camera, camera_motion = attach_exposure_integrated_renderer(
                gaussian_models, sequence, EXPOSURE_SECONDS, COLOR_TRANSFER,
                pruning=pruning, motion_lr=.04, motion_linear_scale=.08,
                motion_angular_scale=.04, ode=ode, ode_config=ode_config, ode_base_velocity=ode_base_velocity,
            )
            frames = TrainingFrames(sequence, ode)
            scene_mapper.load_dataset = lambda _: frames
            mapper = scene_mapper.SceneMapper(config)
            save_control(output, manifest, mapper, seed, full_lm, hessian_prune_ratio,
                         sequence, global_steps, post_refine_pose, exposure_model, ode_config, ode_base_velocity)
            mapper.gaussian_loss = LogScaleRatioLoss(config["Loss"], ode_config.ode_reg_weight if ode is not None else 0.)
            if ode is None:
                mapper.camera_optimizer = CameraPoseOptimizer(len(sequence), pose_config)
            else:
                mapper.camera_optimizer = ode
            check_insertion = configure_online(mapper, gaussian_models, motion, exposure_camera, pruning, full_lm)
            start = perf_counter()
            state, _ = mapper.run()
            check_insertion()
            verify_export(exported_cameras(output), sequence.train_ids)
            save_online_snapshot(output)
            save_motion(output / ONLINE_DIR, camera_motion, sequence.train_ids, ode)
            online_seconds = perf_counter() - start
            refine_map_and_motion(mapper, output, seed, sequence.train_ids, global_steps, post_refine_pose)
            mapping_seconds = perf_counter() - start
            verify_export(exported_cameras(output), sequence.train_ids)
            save_motion(output, camera_motion, sequence.train_ids, ode)
        summary = dict(source=sequence.source, seed=seed, method="RoMo-GS native ORB photometric",
                       training_dataset_indices=list(sequence.train_ids), train_frames=len(sequence.train_ids),
                       keyframes=int(state["num_keyframes"]), mapping_seconds=mapping_seconds, online_seconds=online_seconds)
        write_json(output / "summary.json", summary)
        return summary
    finally:
        del sys.path[:len(vendor_paths)]


def add_training_arguments(parser):
    parser.add_argument("--exposure-model", choices=("linear", "ode"), default="linear")
    parser.add_argument("--trainer", choices=("online", "offline"), default="online")
    parser.add_argument("--iterations", type=int, default=30000, help="Offline single-view updates")
    parser.add_argument("--sh-degree", type=int, choices=range(4), default=argparse.SUPPRESS,
                        help="SH degree (online 0, offline 3)")
    parser.add_argument("--ode-base-velocity", choices=("orb", "zero"), default=argparse.SUPPRESS,
                        help="Frozen shutter velocity (online orb, offline zero)")
    parser.add_argument("--max-gaussians", type=int, default=300000, help="Offline density control cap")
    parser.add_argument("--densify-grad-threshold", type=float, default=.0002, help="Offline density control threshold")
    parser.add_argument("--opacity-reset-interval", type=int, default=0,
                        help="Offline opacity reset interval (0 disables resets)")
    defaults = ODEConfig()
    parser.add_argument("--ode-hidden-dim", type=int, default=defaults.ode_hidden_dim)
    parser.add_argument("--ode-cond-dim", type=int, default=defaults.ode_cond_dim)
    parser.add_argument("--ode-lr", type=float, default=defaults.ode_lr, help="Shared ODE vector field learning rate")
    parser.add_argument("--ode-code-lr", type=float, default=defaults.ode_code_lr,
                        help="Per-frame ODE condition code learning rate")
    parser.add_argument("--ode-reg-weight", type=float, default=defaults.ode_reg_weight)
    parser.add_argument("--ode-quad-points", type=int, choices=(5, 7), default=defaults.ode_quad_points)
    parser.add_argument("--ode-b-thresh", type=float, default=defaults.ode_b_thresh,
                        help="Maximum midpoint deviation in midpoint ellipse standard deviations before splitting")
    parser.add_argument("--ode-max-segments", type=int, default=defaults.ode_max_segments)
    parser.add_argument("--ode-radius", type=float, default=defaults.ode_radius)
    parser.add_argument("--seed", type=int, default=7, help="Unsigned 32-bit mapping seed (default: 7)")
    parser.add_argument("--pose-lr", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--pose-rot-lr", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--pose-opt-steps", type=int, default=25)
    parser.add_argument("--optimization-iters", type=int, default=100)
    parser.add_argument("--global-steps", type=int, default=GLOBAL_STEPS)
    parser.add_argument("--post-refine-pose", action="store_true")
    parser.add_argument("--full-lm", action="store_true", help="Enable the linear exposure model's optional keyframe Gaussian LM update")
    parser.add_argument("--hessian-prune-ratio", type=float, default=0.,
                        help="Optional fraction pruned by the Hessian criterion at scheduled pruning events")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--modp", required=False, type=Path, help="Pinned public MODP checkout")
    parser.add_argument("--manifest", required=True, type=Path, help="Prepared native ORB sequence manifest")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    print(json.dumps(map_sequence(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
