"""Bounded single-view online updates with moment-matched shutter footprints."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .cuda_renderer import (exposure_moments_cuda, extension, pack_temporal, project_ode, project_shutter_nodes,
                            render_ellipses, render_temporal)
from .frozen_map import save_model
from .geometry import SH0, se3_exp, shutter_ellipse, so3_exp
from .losses import fused_photometric
from .mapping_io import ONLINE_DIR, write_json
from .protocol import FRAME_COUNT, TRAIN_IDS
from .relocalize import Recovery
from .shutter import shutter_moments
from .time_shutter import TimeShutter, temporal_slope


INITIAL_POINTS = 16000
POINTS_PER_FRAME = 1350
DEPTH_RATIO = 12.
SSIM_WEIGHT = .45
POSE_LR = .001
SWEEP_LR = .0026
FIELD_LR = .0001
INITIAL_SWEEP_PX = 8.


@torch.no_grad()
def update_bases(bases, relatives, obs):
    """Use direct poses on arrival, then propagate ORB's local BA in camera coordinates."""
    for index, pose in obs.keyframes.items():
        bases[index].copy_(pose)
        relatives.pop(index, None)  # A promoted keyframe now has its own native pose.

    # For each revised parent k, reconstruct T_i = T_k (T_k^-1 T_i)_arrival.
    # Use the saved offset each time so repeated updates cannot accumulate drift.
    changed = [i for i, (k, _) in relatives.items() if k in obs.keyframes]
    if changed:
        parents = torch.stack([obs.keyframes[relatives[i][0]] for i in changed])
        offsets = torch.stack([relatives[i][1] for i in changed])
        poses = parents[:, :, :3] @ offsets
        poses[:, :, 3] += parents[:, :, 3]
        bases[changed] = poses

    view = obs.camera
    base = bases[obs.index]
    base[:, :3].copy_(view.rotation)
    base[:, 3].copy_(view.center)
    if obs.keyframes:
        k = max(obs.keyframes)
        parent = obs.keyframes[k]
        local = base.clone()
        local[:, 3] -= parent[:, 3]
        relatives[obs.index] = k, parent[:, :3].T @ local
    return replace(view, rotation=base[:, :3], center=base[:, 3])


def world_centers(rays, bases, owners):
    """Unproject a normalized image coordinate and log depth in its source camera."""
    z = (rays[:, 2:] * DEPTH_RATIO).exp()
    local = torch.cat((rays[:, :2], torch.ones_like(z)), dim=-1) * z
    pose = bases[owners]
    return (pose[:, :, :3] * local[:, None]).sum(-1) + pose[:, :, 3]


def midpoint(rotation, center, pose, pivot):
    # Rotate around a point at representative scene depth. A small translation
    # then controls image shift while rotation mostly controls parallax.
    return _correct(rotation, center, pose, pivot, so3_exp(pose[3:]))


def _correct(rotation, center, pose, pivot, delta):
    corrected = rotation @ delta
    shift = rotation @ pose[:3] + (rotation[:, 2] - corrected[:, 2]) * pivot
    return corrected, center + shift


def shutter_poses(rotation, center, pose, pivot, twists):
    # Batch the six rotations. The midpoint still uses the pivot translation.
    rb, tb = se3_exp(torch.cat((pose[None], twists)))
    r, c = _correct(rotation, center, pose, pivot, rb[0])
    return r @ rb[1:], c + tb[1:] @ r.T


def w2c(rotation, center):
    matrix = torch.eye(4, device=center.device, dtype=center.dtype)
    matrix[:3, :3] = rotation.T
    matrix[:3, 3] = -rotation.T @ center
    return matrix


def project_shutter(rotation, center, intrinsics, height, width, ticks, motion,
                    means, quats, scales, opacities, rgb, *, moments):
    """Both stages use the same midpoint and projected endpoint displacement."""
    rb, tb = se3_exp(ticks * motion)
    pixels, valid, conic, z, a, cov = project_ode(
        means, quats, scales.exp(), opacities.sigmoid(), rotation @ rb,
        center + tb @ rotation.T, intrinsics, height, width, True)
    sweep = pixels[:, 4] - pixels[:, 0]
    if moments:
        cov, conic, a = shutter_ellipse(cov, a, sweep)
        sweep = sweep.detach()
    # Only shorten the tile bound. Outside this radius even the peak
    # instantaneous contribution is below the rasterizer's 1/255 cutoff.
    with torch.no_grad():
        z = torch.where(valid & (a >= 1/255), z, 0.)
        r2 = (2*(255*a).clamp_min(1.).log()).clamp(min=.01, max=3.5**2)
        bound = cov * (r2[:, None] / 3.5**2)
    return (pixels[:, 2].contiguous(), conic, sweep, z, a, rgb, bound), pixels


def pack_visibility(nodes, opacities, rgb):
    """One ellipse and a two-component temporal slope per splat."""
    xy, z, cov, conic, gain = exposure_moments_cuda(*nodes)
    a = opacities.sigmoid() * gain
    with torch.no_grad():
        z = torch.where(a >= 1/255, z, 0.)
        r2 = (2*(255*a).clamp_min(1.).log()).clamp(min=.01, max=3.5**2)
        bound = cov * (r2[:, None] / 3.5**2)
    h = temporal_slope(nodes[0], nodes[1], conic)
    packed = torch.cat((xy, conic, h, a[:, None], rgb.clamp_min(0)), dim=1)
    return packed, xy.detach(), z, bound


def pack_intervals(nodes, opacities, rgb):
    """Keep all four interval ellipses in one record with one depth key."""
    xy, z, cov, conic, gain = shutter_moments(*nodes, antialias=True)
    a = opacities.sigmoid()[:, None] * gain
    layers = torch.cat((xy, conic, a[..., None]), -1)
    packed = torch.cat((layers.flatten(1), rgb.clamp_min(0)), -1)
    with torch.no_grad():
        depth = z.sum(1) / (z > 0).sum(1).clamp_min(1)
        keep = a >= 1/255
        depth = torch.where(keep.any(1), depth, 0.)
        # Enclose the union of the four supports in a single tile bound.
        r2 = (2*(255*a).clamp_min(1.).log()).clamp(max=3.5**2)
        radius = (cov[..., ::2] * r2[..., None]).clamp_min(0.).sqrt()
        low = torch.where(keep[..., None], xy - radius, torch.inf).amin(1)
        high = torch.where(keep[..., None], xy + radius, -torch.inf).amax(1)
        center = torch.where(depth[:, None] > 0, (low + high)*.5, 0.)
        # A circumscribed ellipse passes through all four corners of the box.
        xx, yy = ((high - low).clamp_min(.01).square() * (.5 / 3.5**2)).unbind(1)
        bound = torch.stack((xx, torch.zeros_like(xx), yy), 1)
    return packed, center, depth, bound


def render_visibility(splats, rgb, poses, view, *, intervals=False, temporal=False):
    """Offline BA and diagnostic replays share one sort and one traversal."""
    h, w = view.height, view.width
    nodes = project_shutter_nodes(splats["means"], splats["quats"], splats["scales"].exp(),
                                  *poses, view.intrinsics, h, w)
    if temporal and intervals:
        raise ValueError("Choose a shared ellipse or interval-specific shapes")
    pack = pack_temporal if temporal else pack_intervals if intervals else pack_visibility
    rasterize = render_temporal if temporal else render_ellipses
    packed = pack(nodes, splats["opacities"], rgb)
    tiles = ((h + 7) // 8) * ((w + 7) // 8)
    edges = torch.arange(tiles + 1, device=rgb.device) << 32
    result = rasterize(*packed, edges, h, w, details=True)
    return result, nodes[0]


def projection_graph(splats, height, width, shutter, pivot, bases, owners):
    """Capture motion, fixed-size projection and their VJP. Tile lists remain dynamic."""
    class Project(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shutter = shutter

        def forward(self, rotation, center, intrinsics, exposed, pose, code, rays, quats, scales, opacities, rgb):
            means = world_centers(rays, bases, owners)
            rotations, shifts = shutter_poses(rotation, center, pose, pivot, self.shutter(code) * exposed)
            nodes = project_shutter_nodes(means, quats, scales.exp(), rotations, shifts, intrinsics, height, width)
            return pack_temporal(nodes, opacities, rgb)

    ref = splats["rays"]
    on, off = ref.new_ones(()), ref.new_zeros(())
    # CUDA graph copies replay inputs into sample storage. Keep the on/off constants separate.
    sample = (torch.eye(3, device=ref.device), ref.new_zeros(3), ref.new_ones(4), on.clone(),
              ref.new_zeros(6, requires_grad=True), ref.new_zeros(16, requires_grad=True))
    graph = torch.cuda.make_graphed_callables(Project(), (*sample, *splats.values()))
    tiles = ((height + 7) // 8) * ((width + 7) // 8)
    edges = torch.arange(tiles + 1, device=ref.device) << 32

    def render(view, camera):
        exposed = on if view.exposure else off
        projection = graph(view.rotation, view.center, view.intrinsics, exposed, *camera, *splats.values())
        return render_temporal(*projection, edges, height, width)

    return render


def sparse_depth(obs, uv, color):
    view, points = obs.camera, obs.landmarks
    xyz = (points[:, :3] - view.center) @ view.rotation
    xy = xyz[:, :2] / xyz[:, 2:] * view.intrinsics[:2] + view.intrinsics[2:]
    distance, index = torch.cdist(uv.float(), xy).topk(min(6, len(xyz)), largest=False)
    difference = (points[index, 3:6] - color[:, None]).norm(dim=-1)
    weight = (distance + 1).pow(-2) * torch.exp(-6*difference)
    # Inverse depth varies affinely over a plane in normalized image coordinates.
    return weight.sum(1) / (weight / xyz[index, 2]).sum(1)


@torch.no_grad()
def with_previous_landmarks(obs, previous, base):
    """Reproject the previous training landmarks after the latest local BA update."""
    points, view = previous.landmarks, previous.camera
    local = (points[:, :3] - view.center) @ view.rotation
    xyz = local @ base[:, :3].T + base[:, 3]
    keep = (xyz - obs.camera.center) @ obs.camera.rotation[:, 2] > .02
    prior = torch.cat((xyz, points[:, 3:]), dim=1)[keep]
    return replace(obs, landmarks=torch.cat((obs.landmarks, prior)))


@torch.no_grad()
def initial_sweep(detail, intrinsics):
    """Seed the shutter along the weakest gradient of the current image's fine detail."""
    gray = detail.mean(-1)
    dx = gray[1:-1, 2:] - gray[1:-1, :-2]
    dy = gray[2:, 1:-1] - gray[:-2, 1:-1]
    # Minor eigenvector of the 2x2 structure tensor. Its sign is immaterial
    # under uniform exposure. A nonzero seed avoids the stationary point at zero.
    theta = .5 * torch.atan2(-2 * (dx * dy).sum(), dy.square().sum() - dx.square().sum())
    x, y = INITIAL_SWEEP_PX * torch.stack((theta.cos(), theta.sin())) / intrinsics[:2]
    # A small rotation produces this displacement at the principal point.
    # All six components, including translation, are free from the first step.
    motion = detail.new_zeros(6)
    motion[3:5] = torch.stack((-y, x))
    return motion


@torch.no_grad()
def seed_points(obs, prediction, detail, count):
    """Spend the insertion budget on pixels the map does not yet explain."""
    rgb, view = obs.rgb, obs.camera
    h, w = rgb.shape[:2]
    count = min(count, h*w)
    if prediction is None:
        idx = torch.randperm(h*w, device=rgb.device)[:count]
    else:
        residual = (prediction - rgb).abs().mean(-1)
        weights = (residual + .005) * (detail.abs().mean(-1) + .01)
        idx = torch.multinomial(weights.flatten(), count)
    x, y = idx % w, idx // w
    uv = torch.stack((x, y), -1)
    color = rgb[y, x]
    depth = sparse_depth(obs, uv, color)
    rays = (uv - view.intrinsics[2:]) / view.intrinsics[:2]
    rays = torch.cat((rays, depth.log()[:, None] / DEPTH_RATIO), dim=1)
    radius = 4. if prediction is None else 1.25
    scale = (depth * radius / view.intrinsics[0]).log()[:, None].repeat(1, 3)
    q = rgb.new_zeros(count, 4)
    q[:, 0] = 1
    a = rgb.new_full((count,), 0. if prediction is None else -2.)
    return dict(rays=rays, quats=q, scales=scale, opacities=a, rgb=color)


class OnlineAdam:
    """One update per tensor. An inactive camera keeps its own moments and clock."""

    def __init__(self, params, rates, *, betas=(.9, .999), eps=1e-8):
        self.params = list(params)
        self.rates = list(rates)
        self.betas, self.eps = betas, eps
        self.first = [torch.zeros_like(p) for p in self.params]
        self.second = [torch.zeros_like(p) for p in self.params]
        self.steps = 0

    @torch.no_grad()
    def step(self, factor=1.):
        gradients = [p.grad.contiguous() for p in self.params]
        extension().online_adam(self.params, gradients, self.first, self.second, [rate * factor for rate in self.rates],
                                self.steps + 1, *self.betas, self.eps)
        self.steps += 1
        for p in self.params:
            torch.autograd.graph.increment_version(p)
            p.grad = None


def warmup():
    """Load the CUDA extension and optimizer before accepting the first packet."""
    extension()
    img = torch.zeros((1, 3, 32, 32), device="cuda", requires_grad=True)
    opt = OnlineAdam([img], [.001])
    fused_photometric(img, img.detach()).backward()
    opt.step()
    torch.cuda.synchronize()


class OnlineMap:
    def __init__(self, seed, steps, size):
        if steps < 1:
            raise ValueError("Expected a positive number of updates per observation")
        self.seed, self.steps = seed, steps
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.shutter = TimeShutter().cuda()
        self.recovery = Recovery()
        self.frames = {}
        self.original = {}
        self.relatives = {}
        self.count = 0
        capacity = INITIAL_POINTS + POINTS_PER_FRAME * (len(TRAIN_IDS) - 1)
        # Keep these tensors at stable addresses. Local BA updates their values
        # between graph replays. No image or tracker output is needed for setup.
        self.pivot = torch.ones((), device="cuda")
        self.bases = torch.zeros((FRAME_COUNT, 3, 4), device="cuda")
        self.owners = torch.zeros(capacity, device="cuda", dtype=torch.long)
        self.splats = {key: torch.full((capacity, *shape), -20. if key == "opacities" else 0.,
                                       device="cuda", requires_grad=True)
                       for key, shape in (("rays", (3,)), ("quats", (4,)), ("scales", (3,)),
                                          ("opacities", ()), ("rgb", (3,)))}
        with torch.no_grad():
            self.splats["quats"][:, 0] = 1
        rates = dict(rays=.00025, quats=.01, scales=.04, opacities=.16, rgb=.023)
        params = list(self.shutter.parameters())
        self.optimizer = OnlineAdam([*self.splats.values(), *params], [*rates.values(), *([FIELD_LR] * len(params))],
                                    betas=(.6, .9), eps=1e-15)

        # All buckets share parameter and Adam storage. Distinct leaf views
        # keep autograd from allocating full-length gradients for a prefix.
        self.buckets = []
        self.active_capacity = 0
        k = len(self.splats)
        for frames in (*range(7, len(TRAIN_IDS) - 1, 7), len(TRAIN_IDS)):
            n = INITIAL_POINTS + POINTS_PER_FRAME * (frames - 1)
            active = {key: p.detach()[:n].requires_grad_() for key, p in self.splats.items()}
            render = projection_graph(active, *size, self.shutter, self.pivot, self.bases, self.owners[:n])
            moments = [[m[:n] for m in buf[:k]] + buf[k:]
                       for buf in (self.optimizer.first, self.optimizer.second)]
            self.buckets.append((n, render, [*active.values(), *params], *moments))

    def update(self, obs):
        if obs.index in self.frames or len(self.frames) >= len(TRAIN_IDS) or obs.reference is not None:
            raise ValueError("Expected a new blurred training observation")
        self.original[obs.index] = obs.camera
        obs = self.recovery(obs, self.bases)
        view = update_bases(self.bases, self.relatives, obs)
        if not self.frames:
            self.pivot.copy_(((obs.landmarks[:, :3] - view.center) @ view.rotation[:, 2]).median())
        pose = view.center.new_zeros(6, requires_grad=True)
        target = obs.rgb.permute(2, 0, 1)[None].contiguous()
        mean = F.avg_pool2d(target, 5, 1, 2, count_include_pad=False)
        detail = obs.rgb - mean[0].permute(1, 2, 0)
        motion = F.pad(initial_sweep(detail, view.intrinsics), (0, 10))
        camera = pose, motion.requires_grad_()
        camera_opt = OnlineAdam(camera, [POSE_LR if self.frames else 0., SWEEP_LR])
        with torch.no_grad():
            predicted = self.render(view, camera) if self.frames else None
            if self.frames:
                last = next(reversed(self.frames))
                obs = with_previous_landmarks(obs, self.recovery.frames[last], self.bases[last])
        new = seed_points(obs, predicted, detail, POINTS_PER_FRAME if self.frames else INITIAL_POINTS)
        end = self.count + len(new["rays"])
        with torch.no_grad():
            self.owners[self.count:end].fill_(obs.index)
            for k, values in new.items():
                self.splats[k][self.count:end].copy_(values)
        self.count = end
        if end > self.active_capacity:
            opt = self.optimizer
            self.active_capacity, self.render, opt.params, opt.first, opt.second = next(
                bucket for bucket in self.buckets if bucket[0] >= end)
        self.frames[obs.index] = (view, target, camera, camera_opt)
        ids = list(self.frames)
        # Cover the whole history before repeating views in the replay slots.
        replay = []
        for step in range(self.steps):
            if not replay:
                replay = self.rng.permutation(ids).tolist()
            i = obs.index if step % 6 == 0 else replay.pop()
            v, ref, params, opt = self.frames[i]
            pred = self.render(v, params).permute(2, 0, 1)[None].contiguous()
            fused_photometric(pred, ref, ssim_weight=SSIM_WEIGHT).backward()
            # End each frame with smaller map and camera updates to limit replay jitter.
            decay = min(1., .08 + 1.7 * (self.steps - step - 1) / self.steps)
            self.optimizer.step(decay)
            opt.step(decay)

    @torch.no_grad()
    def sharp(self, view, *, transfer=False):
        """Render a new ORB camera, optionally retaining its motion from the last training view."""
        if not self.frames:
            raise ValueError("A sharp prediction needs an initialized map")
        if transfer:
            # T_new = T_last_optimized @ inv(T_last_raw) @ T_new_raw.
            i = next(reversed(self.frames))
            base, _, (pose, _), _ = self.frames[i]
            rotation, center = midpoint(base.rotation, base.center, pose, self.pivot)
            last = self.original[i]
            shift = rotation @ last.rotation.T
            view = replace(view, rotation=shift @ view.rotation, center=center + shift @ (view.center - last.center))
        zero = view.center.new_zeros(6)
        return self.render(replace(view, exposure=0.), (zero, zero.new_zeros(16))).clamp(0, 1)

    @torch.no_grad()
    def save(self, output, manifest, timing):
        dest = output / ONLINE_DIR
        dest.mkdir(parents=True)
        active = {k: p[:self.count] for k, p in self.splats.items()}
        active["means"] = world_centers(active.pop("rays"), self.bases, self.owners[:self.count])
        rgb = active["rgb"]
        save_model(dest, dict(active, sh0=((rgb - .5) / SH0)[:, None], sh_rest=rgb.new_empty(len(rgb), 0, 3)))

        codes = {i: row[2][1] for i, row in self.frames.items()}
        self.shutter.save_motion(dest, codes, {i: row[0].exposure for i, row in self.frames.items()})
        write_json(dest / "tracked_info.json", {"cameras": [
            dict(uid=i, raw_pose=w2c(self.original[i].rotation, self.original[i].center).tolist(),
                 base_pose=w2c(v.rotation, v.center).tolist(),
                 pose=w2c(*midpoint(v.rotation, v.center, pose, self.pivot)).tolist())
            for i, (v, _, (pose, _), _) in self.frames.items()]})
        write_json(dest / "control.json", dict(
            trainer="stream", exposure_model="time_shutter", seed=self.seed, steps=self.steps,
            shutter_intervals=4, transmissions=4, shared_depth_order=True, field_lr=FIELD_LR,
            online_approximation="regressed_motion_shared_ellipse",
            recovered_training_slots=self.recovery.recovered, final_step_lr_factor=.08,
            ssim_weight=SSIM_WEIGHT, depth_init="inverse_depth_current_and_previous",
            center_parameters="source_ray_log_depth", depth_ratio=DEPTH_RATIO,
            relative_to="latest_visible_training_keyframe", pose_lr=POSE_LR, sweep_lr=SWEEP_LR,
            sweep_init="image_structure_tensor", initial_sweep_px=INITIAL_SWEEP_PX,
            replay="shuffled", map_betas=self.optimizer.betas,
            initial_points=INITIAL_POINTS, points_per_frame=POINTS_PER_FRAME,
            anchor_index=next(iter(self.frames)), training_dataset_indices=list(self.frames),
            manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
        (dest / "config.yaml").write_text(yaml.safe_dump({"Model": {"use_anti_aliasing": True}}))
        write_json(dest / "summary.json", dict(timing, gaussians=len(rgb), train_frames=len(self.frames)))
