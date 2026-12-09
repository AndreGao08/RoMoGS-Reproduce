"""Exposure-integrated rendering and online Gaussian density control for MODP."""
from contextvars import ContextVar
from inspect import signature
import math

import torch
import torch.nn.functional as F

from .cuda_renderer import rasterize, rasterize_ode
from .full_lm import full_lm_step
from .geometry import Camera, project_parameters, sh0_rgb
from .losses import log_response, ssim_map
from .ode import build_segments, projected_nodes, residual_penalty
from .render import opacity_score_buffer, tile_lists


def active_groups(model):
    return [model.gaussian_groups[i] for level in range(model.MAX_LEVEL) for i in model.active_gaussian_groups[level]]


class LogScaleRatioLoss(torch.nn.Module):
    """Penalize axis ratios independently of a Gaussian's absolute size."""

    def __init__(self, config, ode_reg_weight=0.):
        super().__init__()
        self.weight = config["lambda_g"]
        self.ode_reg_weight = ode_reg_weight
        self.log_limit = math.log(config["min_scale_ratio"])

    def forward(self, model, level=-1):
        if level == -1:
            groups = active_groups(model)
        else:
            groups = [model.gaussian_groups[i] for i in model.active_gaussian_groups[level]]
        log_scales = torch.cat([group.splats["scales"] for group in groups])
        if len(log_scales) == 0:
            return log_scales.sum()
        log_ratios = log_scales.amax(dim=1) - log_scales.amin(dim=1)
        penalty = self.weight * (log_ratios - self.log_limit).clamp_min(0).square().mean()
        if self.ode_reg_weight:
            penalty = penalty + self.ode_reg_weight * model.ode_residual_penalty
        return penalty


class HessianOnlinePruning:
    """Keep one opacity score and one visibility event per optimized keyframe."""

    score_key = "romo_opacity_score"
    views_key = "romo_observed_keyframes"

    def __init__(self, ratio):
        self.ratio = ratio
        self.frames = []
        self.pruned = []
        self.current = None

    def attach(self, gaussian_models, model, *, prune_with_opacity=True):
        name = self.score_key
        visits = self.views_key
        cls = gaussian_models.Gaussians
        if not hasattr(cls, "prune_by_mask"):
            raise RuntimeError("Apply scripts/modp/romo-hooks.patch to the pinned MODP checkout")
        extend = cls.extend_gaussians

        @torch.no_grad()
        def extend_with_score(group, values):
            # MODP's mask pruning slices all of these registered fields along
            # with the corresponding parameters and Adam moments.
            stats = group.non_trainable_params
            points = values["means"]
            if name not in stats:
                stats[name] = points.new_zeros(group.get_num)
                stats[visits] = points.new_zeros(group.get_num, dtype=torch.int32)
            extend(group, values)
            for key in (name, visits):
                stats[key] = torch.cat((stats[key], stats[key].new_zeros(len(points))))

        cls.extend_gaussians = extend_with_score
        for group in active_groups(model):
            points = group.splats["means"]
            group.non_trainable_params[name] = points.new_zeros(len(points))
            group.non_trainable_params[visits] = points.new_zeros(len(points), dtype=torch.int32)
        if prune_with_opacity:
            opacity_prune = model.prune_w_opacity

            @torch.no_grad()
            def prune():
                opacity_prune()
                self.prune(model)

            model.prune_w_opacity = prune

    @torch.no_grad()
    def prune(self, model, *, frame=None):
        groups = active_groups(model)
        if not groups:
            return
        eligible = torch.cat([g.non_trainable_params[self.views_key] > 10 for g in groups]).nonzero().flatten()
        count = math.floor(self.ratio * len(eligible))
        event = {"eligible": len(eligible), "removed": count}
        if frame is not None:
            event["processed_frames"] = frame
        self.pruned.append(event)
        if not count:
            return
        score = torch.cat([g.non_trainable_params[self.score_key] for g in groups])
        remove = eligible[score[eligible].topk(count, largest=False).indices]
        keep = torch.ones_like(score, dtype=torch.bool)
        keep[remove] = False
        for group, mask in zip(groups, keep.split([g.get_num for g in groups])):
            if not bool(mask.all()):
                group.prune_by_mask(mask)

    def begin(self, camera, iterations):
        self.current = int(camera.cam_idx)
        self.remaining = iterations
        self.score = None
        self.observed = None

    def after_step(self):
        if self.current is not None:
            self.remaining -= 1

    def score_for(self, means, camera_count):
        if self.score is None:
            self.score = means.new_zeros(len(means))
            self.observed = means.new_zeros(len(means), dtype=torch.int32)
        else:
            self.score.zero_()
            self.observed.zero_()
        self.camera_count = camera_count
        return self.score

    @torch.no_grad()
    def finish(self, model):
        if self.score is not None and self.observed is not None:
            groups = active_groups(model)
            sizes = [g.get_num for g in groups]
            for g, score, observed in zip(groups, self.score.split(sizes), self.observed.split(sizes)):
                g.non_trainable_params[self.score_key].add_(score, alpha=self.camera_count**2)
                g.non_trainable_params[self.views_key].add_(observed)
            self.frames.append({"index": self.current, "visible": int(self.observed.sum())})
        self.current = None
        self.score = self.observed = None


def depth_based_init_weights(target, rendered, sparse_depth):
    similarity = ssim_map(rendered, target)
    structure = (1 - similarity) / 2
    weights = log_response(target).clamp(0, 1) * structure.clamp(0, 1)
    return weights.masked_fill(sparse_depth.reshape_as(weights) > 0, 0)


def use_depth_based_initialization(model):
    """Replace MODP's dense pixel selection while retaining DepthCov and voxel admission."""
    add = model.add_new_gaussians
    if "dense_pixels" not in signature(add).parameters:
        raise RuntimeError("Apply scripts/modp/romo-hooks.patch to the pinned MODP checkout")
    random = torch.Generator(device=model.device).manual_seed(71)

    @torch.no_grad()
    def add_with_detail(cam, create_new_group=False, render_pkg=None, level=0):
        dense_pixels = None
        if render_pkg is not None:
            target = cam.get_gt_image(level)
            rendered = render_pkg["render"].clamp(0, 1)
            weights = depth_based_init_weights(target, rendered, cam.get_sparse_depth(level)).flatten()
            count = min(int(model.extra_pts_num // (2**level)**1.5), int((weights > 0).sum()))
            dense_pixels = (weights.multinomial(count, replacement=False, generator=random)
                            if count else weights.new_empty(0, dtype=torch.long))
        return add(cam, create_new_group=create_new_group, render_pkg=render_pkg, level=level,
                   dense_pixels=dense_pixels)

    model.add_new_gaussians = add_with_detail


@torch.no_grad()
def online_lm_refinement(model, camera, reference, color_transfer, iterations, *,
                         residual_kind="rgb", mode="analytic", samples=5, average_pixels=False):
    """Apply an accepted full LM update to active Gaussians with the camera frozen."""
    if not model.get_num_gaussians:
        return False
    groups = [group.splats for group in active_groups(model)]
    rows = []
    for splats in groups:
        q = F.normalize(splats["quats"], dim=1)
        q = torch.where(q[:, :1] < 0, -q, q)
        length = q[:, 1:].norm(dim=1, keepdim=True)
        angle = 2 * torch.atan2(length, q[:, :1])
        rotation = (2 / torch.sinc(angle / (2 * math.pi))) * q[:, 1:]
        rows.append(torch.cat((splats["means"], splats["scales"], rotation,
                               splats["opacities"].reshape(-1, 1), splats["sh0"][:, 0]), dim=1))
    update, accepted = full_lm_step(torch.cat(rows), camera, reference, mode, color_transfer, iterations,
                                    native_sh0=True, clamp_scales=False,
                                    residual_kind=residual_kind, samples=samples,
                                    average_pixels=average_pixels, backtrack=False)
    if accepted:
        for splats, values in zip(groups, update.split([len(part) for part in rows])):
            mean, scale, rotation, opacity, color = values.split((3, 3, 3, 1, 3), dim=1)
            half = rotation.norm(dim=1, keepdim=True) / 2
            q = torch.cat((half.cos(), .5 * torch.sinc(half / math.pi) * rotation), dim=1)
            splats["means"].copy_(mean)
            splats["scales"].copy_(scale)
            # Preserve each parameter's quaternion sign, which the optimizer's
            # first moment uses, even though q and -q represent one rotation.
            splats["quats"].copy_(torch.where((splats["quats"] * q).sum(1, keepdim=True) < 0, -q, q))
            splats["opacities"].copy_(opacity.reshape(splats["opacities"].shape))
            splats["sh0"].copy_(color[:, None])
    return accepted


def basis_from_quaternion(rotation, scale):
    q = F.normalize(rotation, dim=-1)
    w, x, y, z = q.unbind(-1)
    u = q[..., 1:]
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    identity = torch.eye(3, device=q.device, dtype=q.dtype)
    matrix = ((w.square() - u.square().sum(-1))[:, None, None] * identity
              + 2 * u[..., None] * u[:, None, :] + 2 * w[:, None, None] * skew)
    return matrix * scale[:, None, :]


def attach_exposure_integrated_renderer(
    gaussian_models, sequence, exposure_seconds, color_transfer, *,
    pruning=None, motion_lr=.04, motion_linear_scale=.08, motion_angular_scale=.04,
    ode=None, ode_config=None, ode_base_velocity="orb",
):
    """Optimize per-camera shutter motion with independent Adam step counters."""
    if ode is None:
        motion = [torch.nn.Parameter(torch.zeros(6, device="cuda")) for _ in range(len(sequence))]
        optimizer = torch.optim.Adam(motion, lr=motion_lr)
    else:
        optimizer = ode.dynamics_optimizer
    active = ContextVar("active_modp_cameras")
    original_single = gaussian_models.GaussianModel.render_3dgs
    original_batch = gaussian_models.GaussianModel.render_batch_3dgs

    def camera_motion(index, reference):
        record = sequence.records[index]
        exposure = 0.0 if record["split"] == "test" else exposure_seconds
        if ode is not None:
            if ode_base_velocity == "zero":
                return reference.new_zeros(3), reference.new_zeros(3), exposure
            return (reference.new_tensor(sequence.velocity[index]), reference.new_tensor(sequence.angular[index]),
                    exposure)
        velocity = reference.new_tensor(record.get("velocity", sequence.velocity[index]))
        angular = reference.new_tensor(record.get("angular", sequence.angular[index]))
        if exposure > 0:
            linear_delta, angular_delta = motion[index].split(3)
            velocity = velocity + (motion_linear_scale / exposure) * linear_delta
            angular = angular + (motion_angular_scale / exposure) * angular_delta
        return velocity, angular, exposure

    def exposure_camera(cam, world_to_camera, intrinsics, height, width, antialias):
        velocity, angular, exposure = camera_motion(int(cam.cam_idx), world_to_camera)
        rotation = world_to_camera[:3, :3].T
        center = -(rotation @ world_to_camera[:3, 3])
        return Camera(intrinsics, rotation, center, velocity, angular, exposure, height, width, antialias)

    def one(self, camera, *args, **kwargs):
        restore = active.set((self, [camera]))
        try:
            return original_single(self, camera, *args, **kwargs)
        finally:
            active.reset(restore)

    def batch(self, cameras, *args, **kwargs):
        restore = active.set((self, cameras))
        try:
            return original_batch(self, cameras, *args, **kwargs)
        finally:
            active.reset(restore)

    def rasterization(*, means, quats, scales, opacities, colors, viewmats, Ks, width, height,
                      rasterize_mode, render_mode, sh_degree, **options):
        model, cameras = active.get()
        penalty = 0.
        score_index = None
        if (pruning is not None and pruning.current is not None
                and pruning.remaining == 1 and torch.is_grad_enabled()):
            score_index = next((i for i, cam in enumerate(cameras) if int(cam.cam_idx) == pruning.current), None)

        if sh_degree != 0 or render_mode not in ("RGB", "RGB+ED"):
            raise ValueError("The MODP renderer control uses degree-zero SH and RGB or RGB+ED")

        basis = basis_from_quaternion(quats, scales)
        colors = sh0_rgb(colors[:, 0])
        views = []
        for i in range(len(cameras)):
            cam, world_to_camera, K = cameras[i], viewmats[i], Ks[i]
            intrinsics = torch.stack((K[0, 0], K[1, 1], K[0, 2] - 0.5, K[1, 2] - 0.5))
            camera = exposure_camera(cam, world_to_camera, intrinsics, height, width, rasterize_mode == "antialiased")
            views.append(camera)

        trajectories = {}
        if ode is not None:
            blurred = [i for i, camera in enumerate(views) if camera.exposure > 0]
            if blurred:
                residuals, (rotations, centers) = ode.trajectory(
                    [cameras[i] for i in blurred], [views[i] for i in blurred]
                )
                trajectories = dict(zip(blurred, zip(rotations.unbind(), centers.unbind())))
                if ode_config.ode_reg_weight and torch.is_grad_enabled():
                    penalty = residual_penalty(residuals)
        output = []
        alpha = []
        for i, camera in enumerate(views):
            exposure = camera.exposure
            proj = project_parameters(means, basis, opacities, colors, camera)
            record_score = i == score_index
            score = opacity_score_buffer(proj, camera, pruning.score_for(means, len(cameras))) if record_score else None
            options = dict(expected_depth=render_mode == "RGB+ED",
                           observed=pruning.observed if record_score else None)
            if i in trajectories:
                nodes, valid = projected_nodes(means, camera, trajectories[i])
                segments = build_segments(nodes, proj[1], ode_config)
                rgb = rasterize_ode(proj, segments, valid, camera, ode_config, score, color_transfer, **options)
            else:
                tiles = tile_lists(proj[0], proj[2], proj[3], proj[6], exposure, height, width, 8, compact=True)
                mode = "analytic" if exposure > 0 else "sharp"
                rgb = rasterize(proj, tiles, height, width, exposure, mode, 5, score, color_transfer, **options)
            rgba = rgb.rgb
            if render_mode == "RGB+ED":
                rgba = torch.cat((rgba, rgb.expected_depth[..., None]), -1)
            output.append(rgba)
            alpha.append(rgb.coverage[..., None])
        if ode is not None:
            model.ode_residual_penalty = penalty
        output = torch.stack(output)
        alpha = torch.stack(alpha)
        return output, alpha, {}

    gaussian_models.GaussianModel.render_3dgs = one
    gaussian_models.GaussianModel.render_batch_3dgs = batch
    gaussian_models.rasterization = rasterization

    return optimizer, exposure_camera, camera_motion
