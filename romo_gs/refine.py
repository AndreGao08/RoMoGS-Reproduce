"""Global photometric BA starting from the online map and its shutter model."""
from dataclasses import replace
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .cuda_renderer import rasterize
from .density import density_control, ndc_position_gradient, scene_optimizer
from .frozen_map import load_splats, save_model
from .geometry import eval_sh, se3_exp
from .losses import fused_photometric
from .mapping_io import COLOR_TRANSFER, ONLINE_DIR, save_motion, write_json
from .ode import ODEConfig, residual_penalty
from .render import tile_lists
from .shutter import render_ode
from .stream_mapping import midpoint, project_shutter, render_visibility, w2c
from .time_shutter import TimeShutter

CAP = 300000
THRESHOLD = .0002
POSE_LR = .003
SWEEP_LR = .0015
TIME_CONFIG = ODEConfig(ode_lr=.0001)
REDUCTIONS = (8, 4, 2, 1)


def image_reduction(progress):
    """Use one tenth of BA at each coarse scale, then finish at full resolution."""
    return REDUCTIONS[min(int(progress * 10), len(REDUCTIONS) - 1)]


class CameraBA:
    """An online midpoint, a local pose correction and per-frame shutter parameters."""
    def __init__(self, obs, record, motion, pivot, anchor, *, time_shutter=False, visibility=False):
        self.index = obs.index
        self.visibility = visibility
        self.pivot = pivot
        view = obs.camera
        pose = view.center.new_tensor(record["pose"])
        rotation = pose[:3, :3].T
        self.view = replace(view, rotation=rotation, center=-rotation @ pose[:3, 3], antialias=True)
        self.delta = pose.new_zeros(6, requires_grad=not anchor)
        if time_shutter:
            code = np.asarray(motion.get("condition_code"), dtype=float)
            if code.shape != (TIME_CONFIG.ode_cond_dim,) or not np.isfinite(code).all():
                raise ValueError(f"Invalid time shutter code for training frame {self.index}")
            self.sweep, self.condition = pose.new_tensor(code).split([6, len(code)-6])
        else:
            self.sweep = pose.new_tensor(motion["velocity"] + motion["angular"]) * view.exposure
            self.condition = None
        params = [(self.delta, POSE_LR), (self.sweep.requires_grad_(), SWEEP_LR)]
        if self.condition is not None:
            params.append((self.condition.requires_grad_(), TIME_CONFIG.ode_code_lr))
        self.optimizer = torch.optim.Adam([dict(params=[p], lr=lr, initial_lr=lr) for p, lr in params],
                                          foreach=False)

    def pose(self):
        return midpoint(self.view.rotation, self.view.center, self.delta, self.pivot)

    def motion(self):
        return *(self.sweep / self.view.exposure).chunk(2), self.view.exposure

    def code(self):
        return torch.cat((self.sweep, self.condition))

    def step(self, decay):
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * decay
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


def render_training(splats, camera, trajectory, degree):
    """Use five integrated twists for a time shutter, or normalized ticks for a legacy chord."""
    view = camera.view
    rotation, center = camera.pose()
    means = splats["means"]
    coeffs = torch.cat((splats["sh0"], splats["sh_rest"][:, :(degree+1)**2-1]), dim=1)
    colors = eval_sh(degree, coeffs, F.normalize(means - center, dim=-1))
    if camera.condition is not None:
        # TimeShutter already includes the linear sweep and is zero at the midpoint.
        rb, tb = se3_exp(trajectory)
        poses = rotation @ rb, center + tb @ rotation.T
        if camera.visibility:
            return render_visibility(splats, colors, poses, view, intervals=True)
        return render_ode(means, splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(),
                          colors, poses, view, TIME_CONFIG, COLOR_TRANSFER)
    projection, pixels = project_shutter(rotation, center, view.intrinsics, view.height, view.width,
                                         trajectory, camera.sweep, means, splats["quats"], splats["scales"],
                                         splats["opacities"], colors, moments=False)
    xy, _, sweep, z, _, _, bound = projection
    # The displacement already spans the whole exposure, so shutter duration is one.
    tiles = tile_lists(xy, sweep, z, bound, 1., view.height, view.width, 8, compact=True)
    render = rasterize(projection, tiles, view.height, view.width, 1., "analytic", 5, None, COLOR_TRANSFER)
    return render, pixels


def refine(sequence, manifest, output, iterations):
    """Jointly refine the saved splats and training cameras. Never overwrite a snapshot."""
    source = output / ONLINE_DIR
    control = json.loads((source / "control.json").read_text())
    indices = sequence.train_ids
    if iterations < 2:
        raise ValueError("Offline BA needs at least two steps")
    if (control.get("trainer") != "stream" or control["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest()
            or control["training_dataset_indices"] != list(indices)):
        raise ValueError("Online snapshot does not match the training sequence")
    if any(p.name != ONLINE_DIR for p in output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing refinement in {output}")
    start = perf_counter()
    seed = control["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    online = json.loads((source / "summary.json").read_text())["online_seconds"]
    poses = json.loads((source / "tracked_info.json").read_text())["cameras"]
    motion = json.loads((source / "camera_motion.json").read_text())
    if [r["uid"] for r in poses] != list(indices) or [r["dataset_index"] for r in motion] != list(indices):
        raise ValueError("Online poses and motion must cover the training frames in order")
    values = load_splats(source, "cuda")
    initial_count = len(values["means"])
    if values["sh_rest"].numel() or initial_count > CAP:
        raise ValueError("Expected a degree-zero online map within the density budget")
    values["sh_rest"] = values["means"].new_zeros(initial_count, 15, 3)
    splats = torch.nn.ParameterDict(values)
    centers = values["means"].new_tensor(sequence.centers[list(indices)])
    origin = centers.mean(0)
    extent = max(1e-4, 1.1 * float((centers - origin).norm(dim=-1).max()),
                 float((values["means"] - origin).norm(dim=-1).median()))
    optimizer = scene_optimizer(splats, extent)
    device = splats["means"].device
    visibility = control.get("transmissions", 1) in (2, 4)
    shutter = None
    if control.get("exposure_model") == "time_shutter":
        shutter = TimeShutter.load(source, device)
        field_optimizer = torch.optim.Adam(shutter.field.parameters(), lr=TIME_CONFIG.ode_lr)
    ticks = torch.arange(-2, 3, device=device)[:, None] * .25
    cameras, targets = {}, {}
    for i, record, movement in zip(indices, poses, motion):
        obs = sequence.load(i, 0, "cuda")
        cameras[i] = CameraBA(obs, record, movement, extent, i == indices[0],
                              time_shutter=shutter is not None, visibility=visibility)
        targets[i] = obs.rgb.permute(2, 0, 1)[None].contiguous()

    visits = dict.fromkeys(indices, 0)
    events, stack = [], []
    adc_end = min(15000, iterations // 2)
    grad_sum = torch.zeros_like(splats["opacities"])
    denom = torch.zeros_like(grad_sum)
    for step in range(1, iterations + 1):
        if not stack:
            stack = rng.permutation(indices).tolist()
        i = stack.pop()
        visits[i] += 1
        progress = (step - 1) / (iterations - 1)
        optimizer.param_groups[0]["lr"] = 1.6e-4 * extent * .01**progress
        degree = min(3, step // 1000)
        camera = cameras[i]
        trajectory = shutter(camera.code()) if shutter is not None else ticks
        render, pixels = render_training(splats, camera, trajectory, degree)
        if step <= adc_end:
            pixels.retain_grad()
        image = render.rgb.permute(2, 0, 1)[None].contiguous()
        image_loss = fused_photometric(image, targets[i], image_reduction(progress))
        scales = splats["scales"]
        ratio_loss = (scales.amax(1) - scales.amin(1) - math.log(10.)).clamp_min(0).square().mean()
        loss = image_loss + ratio_loss
        if shutter is not None:
            loss = loss + TIME_CONFIG.ode_reg_weight * residual_penalty(trajectory)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        decay = .02**progress
        camera.step(decay)
        if shutter is not None:
            field_optimizer.param_groups[0]["lr"] = TIME_CONFIG.ode_lr * decay
            field_optimizer.step()
            field_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            if step <= adc_end:
                grad = ndc_position_gradient(pixels.grad, camera.view.width, camera.view.height)
                grad_sum += grad * render.visible
                denom += render.visible
                if step >= 500 and step % 100 == 0:
                    event = density_control(splats, optimizer, grad_sum / denom.clamp_min(1),
                                            extent, THRESHOLD, CAP, step > 3000)
                    events.append(dict(step=step, **event))
                    grad_sum = torch.zeros_like(splats["opacities"])
                    denom = torch.zeros_like(grad_sum)
            if step % 500 == 0 or step == iterations:
                print(f"Step {step}/{iterations} frame {i} splats {len(splats['means'])} "
                      f"loss {float(loss):.6f}", flush=True)

    torch.cuda.synchronize()
    summary = dict(source=sequence.source, seed=seed, training_dataset_indices=list(indices),
                   train_frames=len(indices), visits=visits, completed_iterations=iterations,
                   online_seconds=online, mapping_seconds=online + perf_counter() - start,
                   initial_gaussians=initial_count, gaussians=len(splats["means"]), adc=events)
    config = dict(trainer="refine", exposure_model="analytic_chord", pose_update="photometric_ba",
                  anchor_index=indices[0], iterations=iterations, completed_iterations=iterations,
                  initialization=ONLINE_DIR, seed=seed, pose_lr=POSE_LR, sweep_lr=SWEEP_LR,
                  loss_reductions=REDUCTIONS, coarse_fraction_per_level=.1,
                  final_pose_lr_factor=.02, active_sh_degree=degree, extent=extent, max_gaussians=CAP,
                  densify_grad_threshold=THRESHOLD, adc_end=adc_end, manifest_sha256=control["manifest_sha256"],
                  training_dataset_indices=list(indices), color_transfer=COLOR_TRANSFER)
    with torch.no_grad():
        save_model(output, splats)
        write_json(output / "tracked_info.json", {"cameras": [
            dict(uid=i, pose=w2c(*cameras[i].pose()).tolist(), raw_pose=record["raw_pose"])
            for i, record in zip(indices, poses)]})
        if shutter is None:
            save_motion(output, lambda i, _: cameras[i].motion(), indices)
        else:
            config.update(exposure_model="time_shutter", shutter_intervals=4, ode_lr=TIME_CONFIG.ode_lr,
                          ode_code_lr=TIME_CONFIG.ode_code_lr, ode_reg_weight=TIME_CONFIG.ode_reg_weight)
            if visibility:
                config.update(transmissions=4, shared_depth_order=True)
            shutter.save_motion(output, {i: c.code() for i, c in cameras.items()},
                                {i: c.view.exposure for i, c in cameras.items()})
    write_json(output / "control.json", config)
    (output / "config.yaml").write_text(yaml.safe_dump({"Model": {"use_anti_aliasing": True}, "Offline": config}))
    write_json(output / "summary.json", summary)
    return summary
