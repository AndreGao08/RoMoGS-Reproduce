"""Offline photometric bundle adjustment from training-only ORB landmarks."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import yaml

from .cuda_renderer import project_ode, rasterize_ode
from .frozen_map import load_splats, save_model
from .geometry import SH0, basis_from_quaternion, eval_sh
from .losses import photometric
from .mapping_io import COLOR_TRANSFER, ONLINE_DIR, save_motion, write_json
from .ode import ODECameraCompensator, ODEConfig, build_segments, residual_penalty


class Frame:
    opt_pose = True

    def __init__(self, index, view):
        self.cam_idx = index
        self.raw = torch.eye(4, device=view.center.device)
        self.raw[:3, :3] = view.rotation.T
        self.raw[:3, 3] = -(view.rotation.T @ view.center)

    def get_raw_pose(self):
        return self.raw

    def set_embeds_trainable(self, optimizer, index):
        self.camera_opt = optimizer


@torch.no_grad()
def initialize(observations, degree, max_gaussians):
    """Merge train landmarks in world coordinates and color from all covered train images."""
    centers = torch.stack([o.camera.center for o in observations])
    origin = centers.mean(0)
    cam_extent = max(1e-4, 1.1 * float((centers - origin).norm(dim=-1).max()))
    points = torch.cat([o.landmarks[:, :3] for o in observations]).cpu().numpy()
    if not len(points):
        raise ValueError("Training frames contain no triangulated ORB landmarks")
    # Forward-facing cameras can sit in a narrow patch relative to scene depth.
    # Anchor Gaussian scale thresholds and position LR to landmark distance as well.
    landmark_extent = float(np.median(np.linalg.norm(points - origin.cpu().numpy(), axis=1)))
    extent = max(cam_extent, landmark_extent)
    _, groups = np.unique(np.rint(points / (extent * 1e-5)), axis=0, return_inverse=True)
    counts = np.bincount(groups)
    xyz = np.column_stack([np.bincount(groups, weights=axis) / counts for axis in points.T])
    if len(xyz) > max_gaussians:
        raise ValueError("Initial ORB landmark count exceeds --max-gaussians")
    means = centers.new_tensor(xyz)
    rgb = torch.zeros_like(means)
    hits = torch.zeros_like(means[:, :1])
    for obs in observations:
        view = obs.camera
        xyz_cam = (means - view.center) @ view.rotation
        z = xyz_cam[:, 2]
        uv = xyz_cam[:, :2] / z.clamp_min(1e-8)[:, None] * view.intrinsics[:2] + view.intrinsics[2:]
        x, y = uv.round().long().unbind(-1)
        valid = (z > 0) & (x >= 0) & (x < view.width) & (y >= 0) & (y < view.height)
        rgb[valid] += obs.rgb[y[valid], x[valid]]
        hits += valid[:, None]
    rgb = torch.where(hits > 0, rgb / hits.clamp_min(1), 0.5)
    if len(xyz) > 1:
        distances = cKDTree(xyz).query(xyz, k=min(len(xyz), 4))[0][:, 1:].mean(axis=1)
    else:
        distances = [extent * .01]
    scales = means.new_tensor(distances).clamp(extent * 1e-5, extent).log()
    quats = torch.zeros_like(means[:, :1]).expand(-1, 4).clone()
    quats[:, 0] = 1
    values = dict(means=means, sh0=((rgb - .5) / SH0)[:, None],
                  sh_rest=means.new_zeros(len(means), (degree + 1)**2 - 1, 3),
                  scales=scales[:, None].repeat(1, 3), quats=quats,
                  opacities=means.new_full((len(means),), math.log(.1/.9)))
    return torch.nn.ParameterDict(values), extent


def scene_optimizer(splats, extent):
    rates = dict(means=1.6e-4 * extent, sh0=.0025, sh_rest=.000125, opacities=.05, scales=.005, quats=.001)
    return torch.optim.Adam([dict(name=k, params=[splats[k]], lr=v) for k, v in rates.items()], eps=1e-15)


def ndc_position_gradient(pixel_grads, width, height):
    """Gradient norm for a common NDC displacement of all five shutter nodes."""
    factor = pixel_grads.new_tensor((0.5 * width, 0.5 * height))
    return (pixel_grads.sum(dim=1) * factor).norm(dim=-1)


@torch.no_grad()
def density_control(splats, optimizer, avg_grad, extent, threshold, cap, prune_large):
    scale = splats["scales"].amax(dim=1).exp()
    opacity = splats["opacities"].sigmoid()
    prune = opacity < .005
    if prune_large:
        prune |= scale > .1 * extent
    if prune.all():
        prune[opacity.argmax()] = False
    candidates = torch.where(~prune & (avg_grad >= threshold))[0]
    budget = cap - int((~prune).sum())
    if len(candidates) > budget:
        candidates = candidates[avg_grad[candidates].topk(budget).indices]
    large = scale[candidates] > .01 * extent
    split, clone = candidates[large], candidates[~large]
    stats = dict(cloned=len(clone), split=len(split), pruned=int(prune.sum()),
                 max_avg_grad=float(avg_grad.max()))
    if not (len(candidates) or stats["pruned"]):
        return stats
    keep = ~prune
    keep[split] = False
    parents = torch.cat([clone, split.repeat_interleave(2)])
    children = {k: p[parents] for k, p in splats.items()}
    if len(split):
        daughters = slice(len(clone), None)
        bases = basis_from_quaternion(children["quats"][daughters], children["scales"][daughters].exp())
        noise = torch.randn_like(children["means"][daughters])
        children["means"][daughters] += (bases @ noise[..., None]).squeeze(-1)
        children["scales"][daughters] -= math.log(1.6)
    for group in optimizer.param_groups:
        key = group["name"]
        old = splats[key]
        new = torch.nn.Parameter(torch.cat((old[keep], children[key])))
        state = optimizer.state.pop(old, {})
        for name in ("exp_avg", "exp_avg_sq"):
            if name in state:
                state[name] = torch.cat([state[name][keep], torch.zeros_like(children[key])])
        splats[key] = new
        group["params"] = [new]
        if state:
            optimizer.state[new] = state
    return stats


OPACITY_RESET_VALUE = .05
POST_RESET_CAMERA_PAUSE = 300


@torch.no_grad()
def reset_opacities(splats, optimizer, target=OPACITY_RESET_VALUE):
    opacity = splats["opacities"]
    opacity.clamp_(max=math.log(target / (1. - target)))
    for key in ("exp_avg", "exp_avg_sq"):
        if key in optimizer.state[opacity]:
            optimizer.state[opacity][key].zero_()


def render_training(splats, frame, view, ode, cfg, degree):
    twists, (rotations, centers) = ode.trajectory([frame], [view])
    mid = replace(view, rotation=rotations[0, 2], center=centers[0, 2])
    means = splats["means"]
    coeffs = torch.cat((splats["sh0"], splats["sh_rest"][:, :(degree+1)**2-1]), dim=1)
    colors = eval_sh(degree, coeffs, F.normalize(means - mid.center, dim=-1))
    pixels, valid, conic, depth, opacity, cov = project_ode(
        means, splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(),
        rotations[0], centers[0], mid.intrinsics, mid.height, mid.width, mid.antialias)
    projection = (None, conic, None, depth, opacity, colors, cov)
    segments = build_segments(pixels, conic, cfg)
    render = rasterize_ode(projection, segments, valid, mid, cfg, None, COLOR_TRANSFER)
    return render, pixels, twists


def refine(sequence, manifest, output, iterations):
    """Continue a direct ORB stream. Keep the online checkpoint immutable."""
    source = output / ONLINE_DIR
    control = json.loads((source / "control.json").read_text())
    if (control.get("trainer") != "stream" or control["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest()
            or control["training_dataset_indices"] != list(sequence.train_ids)):
        raise ValueError("Online snapshot does not match the training sequence")
    if any(p.name != ONLINE_DIR for p in output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing refinement in {output}")
    return train(sequence, manifest, output, ODEConfig(), seed=control["seed"], iterations=iterations,
                 sh_degree=3, base_velocity="online", pose_lr=None, pose_rot_lr=5e-4,
                 max_gaussians=300000, densify_grad_threshold=.0002)


def train(sequence, manifest, output, cfg, *, seed, iterations, sh_degree, base_velocity, pose_lr,
          pose_rot_lr, max_gaussians, densify_grad_threshold, opacity_reset_interval=0):
    if iterations < 2 or sh_degree not in range(4) or max_gaussians < 1 or opacity_reset_interval < 0:
        raise ValueError("Expected at least two iterations, a positive Gaussian cap, SH degree 0..3 and non-negative reset interval")
    if not math.isfinite(densify_grad_threshold) or densify_grad_threshold < 0:
        raise ValueError("Invalid density gradient threshold")
    try:
        from fused_ssim import fused_ssim
    except ImportError:
        fused_ssim = None
    warm = base_velocity == "online"
    if not warm:
        output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    indices = sequence.train_ids
    observations = [sequence.load(i, 0, "cuda") for i in indices]
    centers = torch.stack([o.camera.center for o in observations])
    cam_extent = max(1e-4, 1.1 * float((centers - centers.mean(0)).norm(dim=-1).max()))
    if warm:
        source = output / ONLINE_DIR
        poses = json.loads((source / "tracked_info.json").read_text())["cameras"]
        motion = json.loads((source / "camera_motion.json").read_text())
        if ([r["uid"] for r in poses] != list(indices) or [r["dataset_index"] for r in motion] != list(indices)):
            raise ValueError("Online poses and motion must cover the same training frames in order")
        values = load_splats(source, "cuda")
        if values["sh_rest"].numel() or len(values["means"]) > max_gaussians:
            raise ValueError("Expected a degree-zero online map within the density budget")
        means = values["means"]
        values["sh_rest"] = means.new_zeros(len(means), (sh_degree + 1)**2 - 1, 3)
        splats = torch.nn.ParameterDict(values)
        extent = max(cam_extent, float((means - centers.mean(0)).norm(dim=-1).median()))
    else:
        splats, extent = initialize(observations, sh_degree, max_gaussians)
    initial_count = len(splats["means"])
    optimizer = scene_optimizer(splats, extent)
    pose_lr = .001 * cam_extent if pose_lr is None else pose_lr
    ode = ODECameraCompensator(len(sequence), cfg, dict(device="cuda", lr=pose_lr, rot_lr=pose_rot_lr,
                                                        anchor_first=True))
    views, frames, targets = {}, {}, {}
    for slot, (i, obs) in enumerate(zip(indices, observations)):
        view = obs.camera
        frames[i] = Frame(i, view)
        if warm:
            # The online pose is the new base, so the ODE starts with zero
            # correction. Keep the native input separately for diagnostics.
            frames[i].raw = view.center.new_tensor(poses[slot]["pose"])
            linear, angular = (view.center.new_tensor(motion[slot][k]) for k in ("velocity", "angular"))
        elif base_velocity == "zero":
            linear, angular = view.center.new_zeros(3), view.center.new_zeros(3)
        else:
            linear, angular = (view.center.new_tensor(arr[i]) for arr in (sequence.velocity, sequence.angular))
        views[i] = replace(view, antialias=True, velocity=linear, angular=angular)
        ode.add_cam(frames[i])
        targets[i] = obs.rgb.permute(2, 0, 1)[None].contiguous() if fused_ssim else obs.rgb
    del observations
    middle = min(15000, iterations // 2)
    control = dict(trainer="offline", exposure_model="ode", pose_update="ode_compensator",
                   refine_motion=False, depth_based_init=False, anchor_index=indices[0],
                   base_velocity_source=base_velocity, iterations=iterations, snapshot_iteration=middle,
                   seed=seed, pose_lr=pose_lr, pose_rot_lr=pose_rot_lr, final_pose_lr_factor=.02,
                   sh_degree=sh_degree, color_transfer=COLOR_TRANSFER, extent=extent,
                   camera_extent=cam_extent, min_scale_ratio=10.,
                   lambda_g=1., densify_grad_threshold=densify_grad_threshold, max_gaussians=max_gaussians,
                   opacity_reset_interval=opacity_reset_interval,
                   opacity_reset_value=OPACITY_RESET_VALUE, post_reset_camera_pause=POST_RESET_CAMERA_PAUSE,
                   manifest=str(manifest), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                   training_dataset_indices=list(indices), **asdict(cfg))
    events, stack = [], []
    visits = dict.fromkeys(indices, 0)
    grad_sum = torch.zeros_like(splats["opacities"])
    denom = torch.zeros_like(grad_sum)
    online_seconds = json.loads((source / "summary.json").read_text())["online_seconds"] if warm else None
    if warm:
        control.update(trainer="refine", snapshot_iteration=0, initialization=ONLINE_DIR)
    adc_end = middle if warm else 15000
    camera_pause_until = 0
    for step in range(1, iterations + 1):
        if not stack:
            stack = rng.permutation(indices).tolist()
        i = stack.pop()
        visits[i] += 1
        progress = (step - 1) / (iterations - 1)
        decay = .02 ** progress
        optimizer.param_groups[0]["lr"] = 1.6e-4 * extent * .01**progress
        for group, lr in zip(ode.dynamics_optimizer.param_groups, (cfg.ode_lr, cfg.ode_code_lr)):
            group["lr"] = lr * decay
        if i in ode.optimizers:
            for group, lr in zip(ode.optimizers[i].param_groups, (pose_lr, pose_rot_lr)):
                group["lr"] = lr * decay
        degree = min(sh_degree, step // 1000)
        render, pixels, twists = render_training(splats, frames[i], views[i], ode, cfg, degree)
        if step <= adc_end:
            pixels.retain_grad()
        if fused_ssim:
            image = render.rgb.permute(2, 0, 1)[None].contiguous()
            image_loss = .8 * (image - targets[i]).abs().mean() + .2 * (1 - fused_ssim(image, targets[i]))
        else:
            image_loss = photometric(render.rgb, targets[i])
        scales = splats["scales"]
        ratio_loss = (scales.amax(1) - scales.amin(1) - math.log(10.)).clamp_min(0).square().mean()
        loss = image_loss + ratio_loss + cfg.ode_reg_weight * residual_penalty(twists)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step > camera_pause_until:
            ode.dynamics_optimizer.step()
            ode.step()
        else:
            ode.dynamics_optimizer.zero_grad(set_to_none=True)
            if i in ode.optimizers:
                ode.optimizers[i].zero_grad(set_to_none=True)
        with torch.no_grad():
            if step <= adc_end:
                grad = ndc_position_gradient(pixels.grad, views[i].width, views[i].height)
                grad_sum += grad * render.visible
                denom += render.visible
                if step >= 500 and step % 100 == 0:
                    avg = grad_sum / denom.clamp_min(1)
                    event = density_control(splats, optimizer, avg.masked_fill(denom == 0, -1),
                                            extent, densify_grad_threshold, max_gaussians, step > 3000)
                    events.append(dict(step=step, **event))
                    grad_sum = torch.zeros_like(splats["opacities"])
                    denom = torch.zeros_like(grad_sum)
            if step % 500 == 0 or step in (middle, iterations):
                print(f"Step {step}/{iterations} frame {i} splats {len(splats['means'])} "
                      f"loss {float(loss):.6f}", flush=True)
            if step == iterations or (step == middle and not warm):
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if step == middle:
                    online_seconds = elapsed
                dest = output / ONLINE_DIR if step == middle else output
                dest.mkdir(exist_ok=True)
                save_model(dest, splats)
                write_json(dest / "tracked_info.json", {"cameras": [
                    dict(uid=j, pose=frames[j].get_pose().tolist(),
                         raw_pose=poses[k]["raw_pose"] if warm else frames[j].raw.tolist())
                    for k, j in enumerate(indices)]})
                save_motion(dest, lambda j, _: (views[j].velocity, views[j].angular, views[j].exposure),
                            indices, ode)
                write_json(dest / "control.json", dict(control, completed_iterations=step, active_sh_degree=degree))
                (dest / "config.yaml").write_text(yaml.safe_dump({"Model": {"use_anti_aliasing": True},
                                                                  "Offline": control}))
                summary = dict(source=sequence.source, seed=seed, training_dataset_indices=list(indices),
                               train_frames=len(indices), visits=visits, completed_iterations=step,
                               online_seconds=online_seconds, mapping_seconds=elapsed + (online_seconds if warm else 0),
                               initial_gaussians=initial_count, gaussians=len(splats["means"]), adc=events)
                write_json(dest / "summary.json", summary)
            # Optional opacity reset; disabled by default because sudden transparency
            # shocks drive exposure-integrated ODE trajectories to over-smear.
            if opacity_reset_interval and step < 15000 and step % opacity_reset_interval == 0:
                reset_opacities(splats, optimizer)
                camera_pause_until = step + POST_RESET_CAMERA_PAUSE
    return summary
