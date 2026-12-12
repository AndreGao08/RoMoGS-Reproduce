"""Midpoint-anchored body motion and differentiable screen-space exposure geometry."""

from dataclasses import dataclass
from functools import lru_cache, partial
from math import isfinite

import numpy as np
import torch
from torch import nn

from .geometry import se3_exp
from .render import quadratic


@dataclass(frozen=True)
class ODEConfig:
    ode_hidden_dim: int = 32
    ode_cond_dim: int = 16
    ode_lr: float = 1e-3
    ode_reg_weight: float = 1e-3
    ode_quad_points: int = 5
    ode_b_thresh: float = 0.35
    ode_max_segments: int = 8
    ode_radius: float = 3.5
    ode_code_lr: float = 5e-3
    ode_midpoint: bool = False
    ode_stateful: bool = False

    def __post_init__(self):
        if self.ode_hidden_dim < 1 or self.ode_cond_dim < 1 or self.ode_quad_points not in (5, 7):
            raise ValueError("Invalid Neural ODE dimensions or quadrature order")
        if not 2 <= self.ode_max_segments <= 16:
            raise ValueError("Expected 2 to 16 exposure segments")
        if not all(
            isfinite(v) for v in (self.ode_b_thresh, self.ode_radius, self.ode_lr, self.ode_code_lr, self.ode_reg_weight)
        ):
            raise ValueError("ODE controls must be finite")
        if min(self.ode_b_thresh, self.ode_radius) <= 0 or min(self.ode_lr, self.ode_code_lr, self.ode_reg_weight) < 0:
            raise ValueError("Invalid ODE radius, subdivision threshold, rate or regularization weight")


def _make_field(config, state_dim):
    width = config.ode_hidden_dim
    field = nn.Sequential(
        nn.Linear(state_dim + 1 + config.ode_cond_dim, width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6),
    )
    nn.init.zeros_(field[-1].weight)
    nn.init.zeros_(field[-1].bias)
    return field


def make_time_field(config):
    """Predict a six-dimensional twist rate from normalized time and frame code."""
    return _make_field(config, 0)


def integrate_rates(field, code, times):
    """Integrate from u=1/2 to five shutter nodes for codes shaped [..., C].

    For a state-independent rate, RK4 reduces to Simpson's rule on each
    quarter. All four intervals share a single evaluation on the nine ticks.
    """
    batch = code.shape[:-1]
    inputs = torch.cat((times.expand(*batch, 9, 1), code.unsqueeze(-2).expand(*batch, 9, -1)), -1)
    rates = field(inputs)
    steps = (rates[..., :-2:2, :] + 4 * rates[..., 1::2, :] + rates[..., 2::2, :]) / 24
    a, b, c, d = steps.unbind(-2)
    return torch.stack((-(a + b), -b, torch.zeros_like(b), c, c + d), -2)


class ResidualMotion(nn.Module):
    def __init__(self, frames, config):
        super().__init__()
        cond = config.ode_cond_dim
        # Independent parameters keep Adam moments and step counts local to visited frames.
        self.codes = nn.ParameterList([nn.Parameter(torch.zeros(cond)) for _ in range(frames)])
        self.register_buffer("step_sizes", torch.tensor([[-0.25], [0.25]]), persistent=False)
        self.register_buffer("times", torch.linspace(0, 1, 9)[:, None], persistent=False)
        self.stateful = config.ode_stateful
        self.field = _make_field(config, 6) if self.stateful else make_time_field(config)

    def forward(self, index, initial=None):
        if not self.stateful:
            code = self.codes[index] if isinstance(index, int) else torch.stack([self.codes[i] for i in index])
            nodes = integrate_rates(self.field, code, self.times)
            return nodes if initial is None else nodes + initial.reshape(*code.shape[:-1], 1, 6)

        # Both RK4 directions and all active frames share the eight MLP calls.
        if isinstance(index, int):
            code = self.codes[index].expand(2, -1)
        else:
            code = torch.stack([self.codes[i] for i in index]).repeat_interleave(2, dim=0)
        if initial is None:
            initial = code.new_zeros(len(code) // 2, 6)
        y0 = initial.reshape(-1, 6).repeat_interleave(2, dim=0)
        h = self.step_sizes.expand(len(code) // 2, -1, -1).reshape(-1, 1)
        mid = torch.full_like(h, 0.5)

        def field(y, u):
            return self.field(torch.cat((y, u, code), dim=-1))

        def step(y, u):
            k1 = field(y, u)
            k2 = field(y + h * k1 / 2, u + h / 2)
            k3 = field(y + h * k2 / 2, u + h / 2)
            k4 = field(y + h * k3, u + h)
            return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        inner = step(y0, mid)
        outer = step(inner, mid + h)
        outer = outer.reshape(-1, 2, 6)
        inner = inner.reshape(-1, 2, 6)
        nodes = torch.stack((outer[:, 0], inner[:, 0], y0[::2], inner[:, 1], outer[:, 1]), dim=1)
        return nodes[0] if isinstance(index, int) else nodes


def residual_penalty(nodes):
    # Second differences in normalized shutter time leave affine twists unpenalized.
    acceleration = nodes.diff(n=2, dim=-2) * 16
    return acceleration.square().mean()


class ODECameraCompensator:
    """Shared online/offline compensator for midpoint poses and intra-exposure motion."""

    def __init__(self, frames, config, pose_config):
        self.motion = ResidualMotion(frames, config).to(pose_config["device"])
        self.dynamics_optimizer = torch.optim.Adam([
            {"params": list(self.motion.field.parameters()), "lr": config.ode_lr},
            {"params": list(self.motion.codes.parameters()), "lr": config.ode_code_lr},
        ])
        self.pose_lr = pose_config["lr"]
        self.pose_rot_lr = pose_config["rot_lr"]
        self.anchor_first = pose_config["anchor_first"]
        self.anchor_index = None
        self.midpoints = {}
        self.optimizers = {}
        self.frozen_poses = {}

    def add_cam(self, cam):
        if getattr(cam, "camera_opt", None) is self:
            return
        index = int(cam.cam_idx)
        if self.anchor_first and self.anchor_index is None:
            self.anchor_index = index
        if index != self.anchor_index and index not in self.midpoints:
            trans, rot = (nn.Parameter(self.motion.step_sizes.new_zeros(3)) for _ in range(2))
            self.midpoints[index] = (trans, rot)
            self.optimizers[index] = torch.optim.Adam([
                {"params": [trans], "lr": self.pose_lr}, {"params": [rot], "lr": self.pose_rot_lr}
            ])
        cam.set_embeds_trainable(self, index)
        cam.get_pose = partial(self.get_pose, cam)

    def initial(self, index, opt_pose):
        if index not in self.midpoints:
            return self.motion.step_sizes.new_zeros(6)
        parts = self.midpoints[index]
        return torch.cat(parts if opt_pose else [p.detach() for p in parts])

    def get_pose(self, cam):
        index, raw = int(cam.cam_idx), cam.get_raw_pose()
        if index not in self.midpoints:
            return raw.detach().clone()

        def transformed():
            # (T_orb exp(y0))^-1 = exp(y0)^-1 W_orb, with W_orb read-only.
            r, t = se3_exp(self.initial(index, cam.opt_pose).to(raw))
            top = raw.detach()[:3]
            return torch.cat((r.T @ torch.cat((top[:, :3], top[:, 3:] - t[:, None]), 1), raw.detach()[3:]))

        if cam.opt_pose and torch.is_grad_enabled():
            return transformed()
        with torch.no_grad():
            if (torch.is_inference_mode_enabled() or raw.is_inference() or
                    torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
                return transformed()
            versions = (raw._version, *(p._version for p in self.midpoints[index]))
            cached = self.frozen_poses.get(index)
            if cached is None or cached[0] is not raw or cached[1] != versions:
                cached = self.frozen_poses[index] = (raw, versions, transformed())
            return cached[2].clone()

    def trajectory(self, cams, views):
        indices = [int(cam.cam_idx) for cam in cams]
        initial = torch.stack([self.initial(i, cam.opt_pose) for i, cam in zip(indices, cams)])
        nodes = self.motion(indices, initial)
        # Node 2 contains the learned midpoint. Start from the input pose
        # so its learned correction is applied exactly once.
        raw = torch.stack([cam.get_raw_pose().detach() for cam in cams]).to(nodes)
        rotation = raw[:, :3, :3].transpose(1, 2)
        center = -(rotation @ raw[:, :3, 3:]).squeeze(-1)
        poses = _compose_nodes(rotation, center, torch.stack([v.velocity for v in views]),
                               torch.stack([v.angular for v in views]),
                               nodes.new_tensor([v.exposure for v in views]), nodes)
        return nodes, poses

    def step(self):
        for index, opt in self.optimizers.items():
            if any(p.grad is not None for p in self.midpoints[index]):
                opt.step()
                opt.zero_grad(set_to_none=True)
        # Gaussian updates already consumed the dynamics gradients in a joint step.
        # A pose-only alignment step must discard them without advancing Adam.
        self.dynamics_optimizer.zero_grad(set_to_none=True)


def pose_nodes(camera, residual):
    if camera.exposure == 0:
        r, t = se3_exp(residual[2])
        return (camera.rotation @ r).expand(5, -1, -1), (camera.center + camera.rotation @ t).expand(5, -1)
    return _compose_nodes(
        camera.rotation,
        camera.center,
        camera.velocity,
        camera.angular,
        residual.new_tensor(camera.exposure),
        residual,
    )


def batch_pose_nodes(cameras, residual):
    """Compose the five shared poses for each blurred camera in an optimization window."""
    return _compose_nodes(
        *(
            torch.stack([getattr(c, key) for c in cameras])
            for key in ("rotation", "center", "velocity", "angular")
        ),
        residual.new_tensor([c.exposure for c in cameras]),
        residual,
    )


def _compose_nodes(rotation, center, velocity, angular, exposure, residual):
    ticks = torch.arange(-2, 3, device=residual.device, dtype=residual.dtype)
    dt = (exposure[..., None] * 0.25 * ticks)[..., None]
    rb, tb = se3_exp(dt * torch.cat((velocity, angular), -1)[..., None, :])
    rr, tr = se3_exp(residual)
    rotation = rotation[..., None, :, :]
    base_rotation = rotation @ rb
    centers = center[..., None, :] + (rotation @ tb[..., None] + base_rotation @ tr[..., None]).squeeze(-1)
    return base_rotation @ rr, centers


def projected_nodes(means, camera, poses):
    rotations, centers = poses
    points = (means[None] - centers[:, None]) @ rotations
    z = points[..., 2:]
    valid = (z[..., 0] > 0.02).all(0)
    xy = points[..., :2] / z.clamp_min(0.02)
    pixels = xy * camera.intrinsics[:2] + camera.intrinsics[2:]
    return torch.where(valid[None, :, None], pixels, 0).transpose(0, 1), valid


def curve(p0, pm, p1, u):
    r = pm - (p0 + p1) * 0.5
    return p0 + u * (p1 - p0) + 4 * u * (1 - u) * r


@torch.no_grad()
def subdivision_intervals(nodes, conic, config):
    """Allocate a fixed split budget to the largest remaining Mahalanobis deviations.

    A De Casteljau half split reduces the exact deviation of both children by four.
    Thus the priority of the nth breadth-first split in a half is known a priori.
    Only this discrete topology is detached. Returned intervals use local half-time.
    """
    limit = config.ode_max_segments
    slots = torch.arange(limit, device=nodes.device)
    r = nodes[:, (1, 3)] - (nodes[:, (0, 2)] + nodes[:, (2, 4)]) * 0.5
    b = quadratic(r, conic[:, None], r).clamp_min(0).sqrt()
    counts = torch.ones_like(b, dtype=torch.long)
    if limit > 2:
        level = (slots[: limit - 2] + 1).float().log2().floor()
        curvature = b[..., None] * (0.25**level) / config.ode_b_thresh
        # A straight but long chord can also undersample a narrow Gaussian.
        # |H'(u)|_A <= |d|_A + 4B. Its bound scales with the child duration.
        chord = nodes[:, (2, 4)] - nodes[:, (0, 2)]
        speed_bound = quadratic(chord, conic[:, None], chord).clamp_min(0).sqrt() + 4 * b
        travel = speed_bound[..., None] * (0.5**level) / config.ode_quad_points
        # Curvature takes precedence when both criteria compete for the cap.
        priority = torch.where(
            curvature > 1, 1 + curvature, torch.where(travel > 1, travel / (1 + travel), 0.0)
        )
        # Resolve a tied split at the cap in favor of the first half, as on CUDA.
        values, index = priority.flatten(1).sort(descending=True, stable=True)
        values, index = values[:, : limit - 2], index[:, : limit - 2]
        chosen = values > 0
        left = (chosen & (index < limit - 2)).sum(1)
        counts = counts + torch.stack((left, chosen.sum(1) - left), 1)
    half = (slots >= counts[:, :1]).long()
    n = counts.gather(1, half)
    local = (slots - half * counts[:, :1]).clamp_min(0)
    coarse = 1 << n.float().log2().floor().long()
    fine = 2 * (n - coarse)
    # The first 'fine' leaves are children on the deepest level.
    width = torch.where(local < fine, 0.5, 1.0) / coarse
    start = (0.5 * local.minimum(fine) + (local - fine).clamp_min(0)) / coarse
    valid = local < n
    return half, torch.where(valid, start, 0), torch.where(valid, width, 0)


class _RestrictSegments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nodes, conic, config):
        from .cuda_renderer import extension

        segments = extension().ode_segments(
            nodes.contiguous(),
            conic.contiguous(),
            config.ode_max_segments,
            config.ode_b_thresh,
            config.ode_quad_points,
        )
        ctx.save_for_backward(segments)
        return segments

    @staticmethod
    def backward(ctx, gradient):
        from .cuda_renderer import extension

        (segments,) = ctx.saved_tensors
        return extension().ode_segments_backward(segments, gradient.contiguous()), None, None


def build_segments(nodes, conic, config):
    """Packed fields per leaf: P0.xy, chord.xy, midpoint deviation.xy, duration, B, a."""
    if nodes.is_cuda and nodes.dtype == torch.float32 and conic.dtype == torch.float32:
        return _RestrictSegments.apply(nodes, conic, config)
    half, start, width = subdivision_intervals(nodes, conic, config)
    rows = torch.arange(len(nodes), device=nodes.device)[:, None]
    p0, pm, p1 = (nodes[rows, 2 * half + i] for i in range(3))
    start, width = start[..., None], width[..., None]
    # Exact quadratic restriction to [start, start+width], in De Casteljau form.
    # r_child = width^2 r_parent avoids subtracting nearly coincident pixel centers.
    r = pm - 0.5 * (p0 + p1)
    origin = torch.where(width > 0, curve(p0, pm, p1, start), 0.0)
    chord = width * ((p1 - p0) + 4 * (1 - 2 * start - width) * r)
    deviation = r * width.square()
    with torch.no_grad():
        b = quadratic(deviation, conic[:, None], deviation).clamp_min(0).sqrt()
        a = quadratic(chord, conic[:, None], chord).clamp_min(0)
    return torch.cat((origin, chord, deviation, 0.5 * width, b[..., None], a[..., None]), -1)


@lru_cache(maxsize=8)
def legendre(order):
    return np.polynomial.legendre.leggauss(order)


def segment_integral(segments, conic, pixels, order=5, radius=4.5, *, lock=True):
    """Broadcastable PyTorch reference, including detached lock-window boundaries."""
    delta = segments[..., :2] - pixels
    d, r = segments[..., 2:4], segments[..., 4:6]
    with torch.no_grad():
        a = segments[..., 8]
        b = quadratic(d, conic, delta)
        c = quadratic(delta, conic, delta)
        safe = torch.where(a > 1e-6, a, 1.0)
        radius2 = (radius + segments[..., 7]).square()
        cross = d[..., 0] * delta[..., 1] - d[..., 1] * delta[..., 0]
        determinant = conic[..., 0] * conic[..., 2] - conic[..., 1].square()
        perp = (determinant * (cross / safe) * cross).clamp_min(0)
        span = ((radius2 - perp).clamp_min(0) / safe).sqrt()
        lo = torch.where(a > 1e-6, -b / safe - span, 0.0).clamp(0, 1)
        hi = torch.where(a > 1e-6, -b / safe + span, (c < radius2).to(c)).clamp(0, 1)
        if not lock:
            lo, hi = torch.zeros_like(lo), torch.ones_like(hi)
        half = (hi - lo).clamp_min(0) / 2
        xs, ws = (segments.new_tensor(x) for x in legendre(order))
        u = ((hi + lo)[..., None] / 2 + half[..., None] * xs)[..., None]
    diff = delta[..., None, :] + u * (d[..., None, :] + 4 * (1 - u) * r[..., None, :])
    value = (-0.5 * quadratic(diff, conic[..., None, :], diff)).exp()
    return (value * ws).sum(-1) * half * segments[..., 6]
