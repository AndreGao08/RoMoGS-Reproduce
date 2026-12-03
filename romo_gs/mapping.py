"""Map a Deblur-NeRF sequence with RoMo-GS pose and exposure optimization."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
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
from .protocol import TEST_IDS, TRAIN_IDS
from .sequence import Sequence, verify_tracking_only_holdout

ONLINE_DIR = "online-before-global"
EXPOSURE_SECONDS = .020
GLOBAL_STEPS = 400
POSE_ORB_WEIGHT = .02
COLOR_TRANSFER = "encoded"
SNAPSHOT_FILES = ("point_cloud.ply", "tracked_info.json", "control.json", "config.yaml")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_native_sequence(path):
    """Validate a frozen native-ORB split without opening its RGB or depth files."""
    doc = json.loads(path.read_text())
    if not doc.get("tracker", {}).get("track_all_frames"):
        raise ValueError("The Deblur-NeRF mapping protocol requires a 34-frame ORB capture")
    verify_tracking_only_holdout(doc, path.parent)
    rows = doc["frames"]
    native = doc.get("orb_test_poses", {})
    poses = native.get("c2w", {})
    if native.get("source") != "orb" or set(poses) != {str(i) for i in TEST_IDS}:
        raise ValueError("Expected the five original ORB test cameras")
    if [r["dataset_index"] for r in rows] != list(range(34)):
        raise ValueError("Expected all 34 physical frames in capture order")
    for row in rows:
        frame = row["dataset_index"]
        if frame in TEST_IDS:
            if (row["split"] != "test" or row["exposure"] != 0 or not row.get("reference")
                    or not np.array_equal(row["c2w"], poses[str(frame)])):
                raise ValueError(f"Frame {frame} is not the frozen native-ORB test camera")
        elif (row["split"] != "train" or row["exposure"] != EXPOSURE_SECONDS
              or not row.get("landmarks") or "depth" in row or "reference" in row):
            raise ValueError(f"Frame {frame} is not a 20 ms RGB and ORB-landmark training observation")
    return Sequence(path.parent, rows, doc["intrinsics"], doc.get("exposure", 0.0),
                    doc.get("depth_scale", 1.0), doc["source"])


class TrainingFrames:
    """MODP dataset adapter that exposes only the 29 blurred RGB frames."""

    def __init__(self, sequence):
        self.seq = sequence
        self.indices = TRAIN_IDS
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
        return (self.camera(i) for i in self.indices)


def mapping_config(modp, output):
    """Configure the common P2g optimizer in MODP's internal learning-rate units."""
    config = yaml.safe_load((modp / "configs/aria/orb_tracking/aria_base.yaml").read_text())
    config["Results"]["save_dir"] = str(output)
    config["Dataset"] = {}
    model, mapper, loss = (config[k] for k in ("Model", "Mapper", "Loss"))
    mapper.update(scene_exposure_gain=1., optimization_iters=100, use_multi_reso=False)
    mapper["KFGraph"].update(global_window_size=8, kf_interval=0)
    mapper["CameraOptimizer"].update(use_camera_opt=True, pose_opt_steps=25, lr=1.5e-4,
                                     rot_lr=7.5e-5, anchor_first=True)
    mapper["post_refinement"]["max_steps"] = 0
    model["extra_pts_num"] = 2600
    model["DepthCovEstimator"]["model_path"] = str(modp / "DepthCov-Modified/models/scannet.ckpt")
    batch_scale = sqrt(8 + mapper["active_window_size"] + mapper["coarse_active_window_size"])
    init = model["init_gaussian_config"]
    means = 2.4e-4 / (model["scene_scale"] * batch_scale)
    init.update(means_lr_init=means, means_lr_final=means, opacities_lr=.05 / batch_scale)
    loss.update(min_scale_ratio=10., lambda_g=1., g_loss_type="log_ratio")
    return config


def save_control(output, manifest, observations, pose_orb, mapper, seed, full_lm, hessian_prune_ratio):
    from scripts.modp.pose_orb_observations import HUBER_PIXELS

    cfg = mapper.configs
    pose = cfg["Mapper"]["CameraOptimizer"]
    control = dict(
        protocol="P2g", manifest=str(manifest), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        seed=seed, training_dataset_indices=list(TRAIN_IDS), test_dataset_indices=list(TEST_IDS),
        held_out_camera_source="native_orb", analytic=True, width=0, color_transfer=COLOR_TRANSFER,
        exposure_ms=20., exposure_source="30 Hz, 60% shutter assumption", steps=100,
        depthcov_coordinates="pixel-index", depthcov_preserve_aspect=True,
        depth_based_init=True, depth_based_init_weight="dssim", current_keyframe_insertion=True,
        extra_points=2600, full_resolution_optimization=True, global_window_size=8,
        pose_update="romo", anchor_first_pose=True, pose_lr=pose["lr"], pose_rot_lr=pose["rot_lr"],
        pose_opt_steps=pose["pose_opt_steps"], pose_orb_observations=str(observations),
        pose_orb_observations_sha256=pose_orb.sha256, pose_orb_weight=POSE_ORB_WEIGHT,
        pose_orb_huber_pixels=HUBER_PIXELS, refine_motion=True, motion_adam="per-camera",
        motion_lr=.04, motion_linear_scale=.08, motion_angular_scale=.04, post_refinement_steps=GLOBAL_STEPS,
        post_refine_pose=False, post_refine_motion=True, global_sampling_seed=seed, gaussian_shape_loss="log-ratio",
        min_scale_ratio=cfg["Loss"]["min_scale_ratio"], lambda_g=cfg["Loss"]["lambda_g"],
        full_lm=full_lm, hessian_prune_ratio=hessian_prune_ratio,
    )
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


def verify_export(tracked):
    ids = sorted(row["uid"] for row in tracked["cameras"])
    if ids != list(TRAIN_IDS):
        raise ValueError("The mapper did not export exactly 29 distinct training cameras")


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


def refine_map_and_motion(mapper, output, seed):
    """Sample training keyframes for 400 joint Gaussian and exposure updates."""
    cameras = mapper.kf_graph.kf_cameras
    ids = [cam.cam_idx for cam in cameras]
    if not ids or not set(ids).issubset(TRAIN_IDS):
        raise ValueError("Global refinement requires training keyframes only")
    rng = np.random.default_rng(seed)
    visits = dict.fromkeys(ids, 0)
    for cam in cameras:
        cam.to_device(mapper.device)
        cam.set_opt_pose(False)

    for _ in range(GLOBAL_STEPS):
        indices = rng.choice(len(cameras), size=min(5, len(cameras)), replace=False)
        batch = [cameras[i] for i in indices]
        rendered = mapper.gaussians.render_batch_3dgs(batch)["render"]
        reference = torch.stack([cam.get_gt_image() for cam in batch])
        reference = torch.where(reference.sum(dim=-1, keepdim=True) <= 1e-7, rendered, reference)
        image_loss, _ = mapper.image_loss(rendered, reference)
        (image_loss + mapper.gaussian_loss(mapper.gaussians)).backward()
        mapper.gaussians.update()
        for cam in batch:
            visits[cam.cam_idx] += 1

    tracked = exported_cameras(output)
    by_uid = {row["uid"]: row for row in tracked["cameras"]}
    with torch.no_grad():
        for cam in cameras:
            pose = cam.get_pose().cpu().numpy()
            row = by_uid[cam.cam_idx]
            np.testing.assert_allclose(pose, row["pose"], atol=2e-6, rtol=0,
                                       err_msg=f"Global refinement changed the frozen pose {cam.cam_idx}")
            row["pose"] = pose.tolist()
            row["post_refinement_visits"] = visits[cam.cam_idx]
    write_json(output / "tracked_info.json", tracked)
    mapper.gaussians.save_as_ply(str(output / "point_cloud.ply"))


@torch.no_grad()
def save_motion(output, camera_motion):
    ref = torch.empty(0, device="cuda")
    rows = []
    for uid in TRAIN_IDS:
        linear, angular, exposure = camera_motion(uid, ref)
        rows.append(dict(dataset_index=uid, velocity=linear.tolist(), angular=angular.tolist(),
                         exposure_seconds=exposure))
    write_json(output / "camera_motion.json", rows)


@torch.no_grad()
def score_native_maps(sequence, output):
    """Score both exported PLYs through the same renderer and native ORB cameras."""
    from .frozen_map import load_model, render_model
    from .metrics import Metrics, average, save_rgb

    device = torch.device("cuda")
    metrics = Metrics(True, device)
    results = {}
    for name, run in (("online", output / ONLINE_DIR), ("refined", output)):
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        model = load_model(run, device)
        per_view = []
        for i in TEST_IDS:
            observation = sequence.load(i, 0, device)
            camera = replace(observation.camera, antialias=cfg["Model"]["use_anti_aliasing"])
            image = render_model(model, camera, COLOR_TRANSFER)
            per_view.append(dict(dataset_index=i, **metrics.measure(image, observation.reference)))
            save_rgb(run / f"sharp_{i:03d}.png", torch.cat((observation.reference, image), dim=1))
        result = dict(camera_source="native_orb", held_out_dataset_indices=list(TEST_IDS), per_view=per_view,
                      held_out_sharp=average([{k: v for k, v in row.items() if k != "dataset_index"}
                                              for row in per_view]), gaussians=len(model[0]))
        write_json(run / "score.json", result)
        results[name] = result
        del model
    return results


def map_sequence(*, modp, manifest, orb_observations, output, seed=7, full_lm=False,
                 hessian_prune_ratio=0.):
    """Train one prepared scene and score its online and globally refined maps."""
    if seed not in (7, 17) or not isfinite(hessian_prune_ratio) or not 0 <= hessian_prune_ratio < 1:
        raise ValueError("Expected seed 7 or 17 and a Hessian pruning ratio in [0, 1)")
    modp, manifest, orb_observations, output = (Path(p).resolve() for p in
                                               (modp, manifest, orb_observations, output))
    if output.exists():
        raise FileExistsError(output)
    sequence = load_native_sequence(manifest)
    from scripts.modp.pose_orb_observations import PoseORBObservations

    vendor_paths = [str(modp), str(modp / "DepthCov-Modified")]
    sys.path[:0] = vendor_paths
    try:
        from utils_new import gaussian_models, scene_mapper

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        pose_orb = PoseORBObservations(orb_observations, sequence)
        frames = TrainingFrames(sequence)
        config = mapping_config(modp, output)
        output.mkdir(parents=True)
        (output / "config.yaml").write_text(yaml.safe_dump(config))
        pruning = HessianOnlinePruning(hessian_prune_ratio) if hessian_prune_ratio else None
        with restore_vendor_hooks(scene_mapper, gaussian_models):
            motion, exposure_camera, camera_motion = attach_exposure_integrated_renderer(
                gaussian_models, sequence, EXPOSURE_SECONDS, COLOR_TRANSFER,
                pruning=pruning, motion_lr=.04, motion_linear_scale=.08,
                motion_angular_scale=.04,
            )
            scene_mapper.load_dataset = lambda _: frames
            mapper = scene_mapper.SceneMapper(config)
            save_control(output, manifest, orb_observations, pose_orb, mapper, seed, full_lm, hessian_prune_ratio)
            mapper.gaussian_loss = LogScaleRatioLoss(config["Loss"])
            mapper.camera_optimizer = CameraPoseOptimizer(
                len(sequence), config["Mapper"]["CameraOptimizer"],
                orb_observations=pose_orb, orb_weight=POSE_ORB_WEIGHT,
            )
            check_insertion = configure_online(mapper, gaussian_models, motion, exposure_camera, pruning, full_lm)
            start = perf_counter()
            state, _ = mapper.run()
            check_insertion()
            verify_export(exported_cameras(output))
            save_online_snapshot(output)
            save_motion(output / ONLINE_DIR, camera_motion)
            refine_map_and_motion(mapper, output, seed)
            mapping_seconds = perf_counter() - start
            verify_export(exported_cameras(output))
            save_motion(output, camera_motion)
        del mapper, motion, exposure_camera, camera_motion, check_insertion, pruning
        scores = score_native_maps(sequence, output)
        summary = dict(source=sequence.source, seed=seed, method="RoMo-GS P2g",
                       training_dataset_indices=list(TRAIN_IDS), train_frames=len(TRAIN_IDS),
                       keyframes=int(state["num_keyframes"]), mapping_seconds=mapping_seconds,
                       online=scores["online"], refined=scores["refined"], **scores["refined"])
        write_json(output / "summary.json", summary)
        return summary
    finally:
        del sys.path[:len(vendor_paths)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--modp", required=True, type=Path, help="Pinned public MODP checkout")
    parser.add_argument("--manifest", required=True, type=Path, help="Prepared 29-train/5-native-test sequence")
    parser.add_argument("--orb-observations", required=True, type=Path, help="Training-only ORB XYZ/XY archive")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--seed", choices=(7, 17), type=int, default=7)
    parser.add_argument("--full-lm", action="store_true", help="Enable the optional keyframe Gaussian LM update")
    parser.add_argument("--hessian-prune-ratio", type=float, default=0.,
                        help="Optional fraction pruned by the Hessian criterion at scheduled pruning events")
    args = parser.parse_args(argv)
    print(json.dumps(map_sequence(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
