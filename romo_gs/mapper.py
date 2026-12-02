"""Incremental keyframe mapping with camera refinement and map density control."""
from collections import deque
from dataclasses import dataclass, replace
import math

import torch
import torch.nn.functional as F

from .geometry import SH0, so3_exp
from .lm import lm_step
from .losses import log_response, photometric, ssim_map
from .render import render


@dataclass(frozen=True)
class Settings:
    mode: str = "analytic"
    samples: int = 5
    steps: int = 18
    bootstrap_steps: int = 75
    bootstrap_frames: int = 1
    window: int = 5
    initial_points: int = 3200
    spawn_points: int = 400
    prune_ratio: float = 0
    prune_interval: int = 4
    lm_points: int = 6
    refine_camera: bool = True
    seed: int = 7
    color_transfer: str = "encoded"
    backend: str = "torch"
    camera_refinement: str = "joint"
    lm_solver: str = "local"
    lm_residual: str = "rgb"
    lm_cg_iterations: int = 8
    lm_views: int = 1
    lm_view_policy: str = "recent"
    lm_average_residuals: bool = False
    pose_step_scale: float = 1.0
    pose_opt_steps: int | None = None
    motion_step_scale: float = 1.0
    camera_offset_penalty: float = 0.001
    position_step_scale: float = 1.0
    refine_anchor_velocity: bool = False
    initialize_motion_from_map: bool = False
    optimization_profile: str = "legacy"
    modp_density: bool = False
    multiresolution: bool = False
    views_per_step: int = 1
    antialias: bool = False
    spawn_coverage_weight: float = 0.10
    keyframe_policy: str = "all"
    keyframe_interval: int = 5
    keyframe_overlap: float = 0.95
    replay_policy: str = "round_robin"
    densify_after_optimization: bool = False
    occupancy: str = "live"
    keyframe_pyramid: bool = False
    spawn_use_ssim: bool = False
    native_sh0: bool = False


class Keyframe:
    def __init__(self, observation, refinement, pose_scale, motion_scale, antialias):
        self.obs = observation
        self.pose_scale = pose_scale
        self.motion_scale = motion_scale
        self.pyramid = {}
        self.antialias = antialias
        self.refine_pose = refinement in ("joint", "pose")
        self.refine_motion = refinement in ("joint", "velocity")
        # A separate parameter lets Adam skip the pose even with stored momentum.
        self.pose_offset = torch.nn.Parameter(observation.rgb.new_zeros(6), requires_grad=self.refine_pose)
        self.motion_offset = torch.nn.Parameter(observation.rgb.new_zeros(6), requires_grad=self.refine_motion)
        parameters = [value for value in (self.pose_offset, self.motion_offset) if value.requires_grad]
        self.optimizer = torch.optim.Adam(parameters, lr=0.03) if parameters else None
        self.replay_error = None

    def camera(self, *, pose_grad=True):
        pose_offset = self.pose_offset if pose_grad else self.pose_offset.detach()
        p, rot = pose_offset.split(3)
        v, omega = self.motion_offset.split(3)
        camera = self.obs.camera
        return replace(camera, antialias=self.antialias,
                       rotation=so3_exp(rot * (0.055 * self.pose_scale)) @ camera.rotation if self.refine_pose else camera.rotation,
                       center=camera.center + p * (0.05 * self.pose_scale) if self.refine_pose else camera.center,
                       velocity=camera.velocity + v * (0.4 * self.motion_scale) if self.refine_motion else camera.velocity,
                       angular=camera.angular + omega * (0.25 * self.motion_scale) if self.refine_motion else camera.angular)

    def offset_penalty(self, pose_grad):
        pose_offset = self.pose_offset if pose_grad else self.pose_offset.detach()
        return torch.cat((pose_offset, self.motion_offset)).square().mean()

    def image_at(self, factor, *, pose_grad=True):
        camera = self.camera(pose_grad=pose_grad)
        if factor == 1:
            return camera, self.obs.rgb
        height, width = max(1, camera.height // factor), max(1, camera.width // factor)
        if factor not in self.pyramid:
            image = F.interpolate(self.obs.rgb.permute(2, 0, 1)[None], (height, width), mode="area")
            self.pyramid[factor] = image[0].permute(1, 2, 0).contiguous()
        resize = camera.intrinsics.new_tensor([width / camera.width, height / camera.height] * 2)
        center_offset = camera.intrinsics.new_tensor([0, 0, .5, .5])
        intrinsics = (camera.intrinsics + center_offset) * resize - center_offset
        return replace(camera, intrinsics=intrinsics, height=height, width=width), self.pyramid[factor]


class GaussianMap:
    def __init__(self, device, profile, views_per_step=1, position_step_scale=1.0, *, native_sh0=False):
        rate = 0.055
        adam = {}
        if profile != "legacy":
            # Convert the public MODP parameter learning rates into per-component
            # scaling of the single optimizer. The legacy color logit gain
            # corresponds to the SH coefficient gain near mid-gray.
            color_gain = 0.0025 if native_sh0 else 0.00282
            gains = [4e-5] * 3 + [0.003] * 3 + [0.001] * 3 + [0.05] + [color_gain] * 3
            if profile == "modp-batch":
                batch = views_per_step
                gains[:3] = [0.4 * value for value in gains[:3]]
                gains = [math.sqrt(batch) * gain for gain in gains]
                adam = {"betas": (1 - 0.1 * batch, 1 - 0.001 * batch), "eps": 1e-15 / math.sqrt(batch)}
            gains = [gain / rate for gain in gains]
        else:
            color_gain = 0.25 / SH0 if native_sh0 else 1.0
            gains = [0.045] * 3 + [0.55] * 3 + [0.45] * 3 + [1.2] + [color_gain] * 3
        gains[:3] = [value * position_step_scale for value in gains[:3]]
        self.gains = torch.tensor(gains, device=device)
        self.parameters = torch.nn.Parameter(self.gains.new_empty((0, len(self.gains))))
        self.optimizer = torch.optim.Adam([self.parameters], lr=rate, **adam)
        self.score = self.gains.new_empty(0)
        self.hits = torch.empty(0, device=device, dtype=torch.long)

    @property
    def theta(self):
        return self.parameters * self.gains

    @torch.no_grad()
    def resize(self, keep, added):
        old = self.parameters
        new = torch.nn.Parameter(torch.cat((old[keep], added / self.gains)))
        state = self.optimizer.state.pop(old, {})
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and value.shape == old.shape:
                state[key] = torch.cat((value[keep], torch.zeros_like(added)))
        if state:
            self.optimizer.state[new] = state
        self.optimizer.param_groups[0]["params"] = [new]
        self.parameters = new
        self.score = torch.cat((self.score[keep], self.score.new_zeros(len(added))))
        self.hits = torch.cat((self.hits[keep], self.hits.new_zeros(len(added))))

    @torch.no_grad()
    def add(self, added):
        if len(added):
            self.resize(torch.arange(len(self.parameters), device=added.device), added)

    @torch.no_grad()
    def prune(self, ratio, modp_density):
        theta = self.theta
        opacity = theta[:, 9].sigmoid()
        mature = self.hits > 10
        remove = (opacity < 0.01) if modp_density else mature & (opacity < 0.02)
        candidates = (mature & ~remove).nonzero().flatten()
        number = min(len(candidates), math.floor(ratio * len(candidates)))
        if number:
            worst = candidates[self.score[candidates].topk(number, largest=False).indices]
            remove[worst] = True
        if remove.any() and (~remove).any():
            self.resize((~remove).nonzero().flatten(), theta[:0])
            return int(remove.sum())
        return 0


def make_gaussians(points, rgb, scales, camera, opacity, isotropic=False, *, native_sh0=False):
    scale = scales.clamp(0.001, 0.45)
    # Initialize flattened blobs facing the new observation. The rotation becomes
    # unconstrained during optimization through the map's axis-angle parameters.
    if isotropic:
        basis = points.new_zeros((len(points), 3))
        shape = scale.log()[:, None].expand(-1, 3)
    else:
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_matrix(camera.rotation.detach().cpu().numpy()).as_rotvec()
        basis = points.new_tensor(rot).expand(len(points), 3)
        shape = torch.stack((scale, scale, 0.6 * scale), -1).log()
    color = (rgb - 0.5) / SH0 if native_sh0 else rgb.clamp(0.01, 0.99).logit()
    alpha = points.new_full((len(points), 1), math.log(opacity / (1 - opacity)))
    return torch.cat((points, shape, basis, alpha, color), -1)

def novel_voxels(existing, candidates, camera, max_count, starting):
    if not len(candidates):
        return candidates
    z = ((candidates[:, :3] - camera.center) @ camera.rotation)[:, 2]
    width = (z.clamp_min(0.03).median() / camera.intrinsics[:2].mean()) * (2 if starting else 1)
    # Restrict the voxel size to one of the discrete MODP levels.
    levels = width.new_tensor([20 * 2**i for i in range(8)])
    cells_per_unit = torch.maximum(torch.where(levels * width <= 1, levels, 0).max(), levels[0])
    positions = torch.cat((existing[:, :3], candidates[:, :3]))
    keys = (positions * cells_per_unit).floor().to(torch.int32)
    unique, ids = torch.unique(keys, dim=0, return_inverse=True)
    ranked = torch.arange(len(keys), device=keys.device)
    first = torch.full((len(unique),), len(keys), device=keys.device, dtype=torch.long)
    first.scatter_reduce_(0, ids, ranked, reduce="amin", include_self=True)
    keep = ranked[len(existing):] == first[ids[len(existing):]]
    return candidates[keep][:max_count]


class PersistentOccupancy:
    """Multiscale occupancy at insertion positions, as in the MODP hash grid."""

    def __init__(self):
        self.cells = [None] * 8

    @torch.no_grad()
    def admit(self, candidates, observation, camera, budget):
        if not len(candidates):
            return candidates
        points = candidates[:, :3]
        landmarks = observation.landmarks
        if landmarks is not None and len(landmarks):
            valid, depths = in_frustum(landmarks[:, :3], observation.camera)
            depths = depths[valid]
        else:
            depths = points.new_empty(0)
        if not len(depths):
            depths = ((points - camera.center) @ camera.rotation)[:, 2].clamp_min(.03)
        width = float(depths.median().clamp_min(.03) / camera.intrinsics[:2].mean())
        levels = min(len(self.cells), max(1, 1 + math.floor(math.log2(1 / (20 * width)))))
        occupied = torch.ones(len(points), device=points.device, dtype=torch.bool)
        keys_by_level = []
        for level in range(levels):
            grid = (points * (20 << level)).trunc().long()
            address = (grid ^ (grid * 2654435761) ^ (grid * 805459861)) % 512
            x, y, z = address.unbind(1)
            key = (x * 512 + y) * 512 + z
            keys_by_level.append(key)
            known = self.cells[level]
            if known is None:
                occupied.zero_()
            else:
                index = torch.searchsorted(known, key).clamp_max(len(known) - 1)
                occupied &= known[index] == key
        accepted = (~occupied).nonzero().flatten()[:budget]
        if len(accepted):
            for level, key in enumerate(keys_by_level):
                known = self.cells[level]
                appended = key[accepted]
                if known is not None:
                    appended = torch.cat((known, appended))
                self.cells[level] = appended.unique()
        return candidates[accepted]


def in_frustum(points, camera):
    local = (points - camera.center) @ camera.rotation
    z = local[:, 2]
    xy = local[:, :2] / z.clamp_min(torch.finfo(z.dtype).tiny)[:, None]
    xy = xy * camera.intrinsics[:2] + camera.intrinsics[2:]
    inside = ((z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] <= camera.width - 1)
              & (xy[:, 1] >= 0) & (xy[:, 1] <= camera.height - 1))
    return inside, z


@torch.no_grad()
def landmark_overlap(first, second):
    if first.landmarks is None or second.landmarks is None:
        return 0.1
    first_points, second_points = first.landmarks[:, :3], second.landmarks[:, :3]
    own_first, z_first = in_frustum(first_points, first.camera)
    own_second, z_second = in_frustum(second_points, second.camera)
    first_points, second_points = first_points[own_first], second_points[own_second]
    if not len(first_points) or not len(second_points):
        return 0.1
    cross_first, projected_first = in_frustum(first_points, second.camera)
    cross_second, projected_second = in_frustum(second_points, first.camera)
    hits = (cross_first & (projected_first < z_second[own_second].max())).sum()
    hits += (cross_second & (projected_second < z_first[own_first].max())).sum()
    hits = int(hits)
    return hits / (2 * (len(first_points) + len(second_points)) - hits)


class Mapper:
    def __init__(self, settings, device, depth_provider=None):
        self.settings = settings
        self.depth_provider = depth_provider
        self.map = GaussianMap(device, settings.optimization_profile, settings.views_per_step,
                               position_step_scale=settings.position_step_scale, native_sh0=settings.native_sh0)
        self.random = torch.Generator(device=device).manual_seed(settings.seed)
        self.lm_random = torch.Generator(device=device).manual_seed(settings.seed + 1)
        self.replay_random = torch.Generator(device=device).manual_seed(settings.seed + 2)
        self.pyramid_random = torch.Generator(device="cpu").manual_seed(settings.seed + 3)
        self.window = deque(maxlen=settings.window)
        self.occupancy = PersistentOccupancy() if settings.occupancy == "persistent" else None
        self.seen = {}
        self.processed_frames = 0
        self.keyframe_count = 0
        self.last_keyframe_step = 0
        self.last_frame = None

    def render(self, camera, score=None):
        return render(self.map.theta, camera, self.settings.mode, self.settings.samples, score=score,
                      color_transfer=self.settings.color_transfer, backend=self.settings.backend,
                      native_sh0=self.settings.native_sh0)

    @torch.no_grad()
    def replay(self, count):
        # MODP's public err_idx_diff distribution on the active keyframes.
        past = list(self.window)[:-1]
        errors = torch.stack([frame.replay_error for frame in past])
        ages = torch.arange(len(past), 0, -1, dtype=errors.dtype, device=errors.device)
        weights = (50 * errors - 0.001 * ages).softmax(dim=0)
        indices = torch.multinomial(weights, count, replacement=False, generator=self.replay_random).tolist()
        return [past[i] for i in indices]

    @torch.no_grad()
    def lm_frames(self):
        frames = list(self.window)
        count = self.settings.lm_views
        recent = frames[-count:]
        if self.settings.lm_view_policy == "recent" or count == 1 or len(frames) <= count:
            return recent

        current = frames[-1]
        landmarks = current.obs.landmarks
        if landmarks is None or not len(landmarks):
            return recent
        anchor = current.camera()
        points = landmarks[:, :3]
        visible, _ = in_frustum(points, anchor)
        points = points[visible]
        if not len(points):
            return recent

        direction = F.normalize(points - anchor.center, dim=-1)
        past = frames[-2::-1]
        scores = []
        for frame in past:
            camera = frame.camera()
            shared, _ = in_frustum(points, camera)
            candidate = F.normalize(points - camera.center, dim=-1)
            sin_squared = 1 - (direction * candidate).sum(-1).square().clamp(max=1)
            scores.append((sin_squared * shared).mean())
        order = torch.stack(scores).argsort(descending=True, stable=True)[:count - 1].tolist()
        return [past[i] for i in order] + [current]

    @torch.no_grad()
    def initialize_motion(self, keyframe):
        camera, target = keyframe.image_at(2)
        sharp = self.render(replace(camera, exposure=0.0))
        covered = sharp.coverage > 0.75
        if covered.float().mean() < 0.05:
            return False

        original = keyframe.obs.camera
        direction = original.angular.new_tensor([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, -1, 0]])
        direction = F.normalize(direction, dim=1)
        candidates = [(original.velocity, original.angular)]
        for multiplier in (2, 4):
            candidates.append((multiplier * original.velocity, multiplier * original.angular))
        for sweep in (6, 12, 24):
            angular_rate = sweep / (original.intrinsics[:2].mean() * original.exposure)
            candidates.extend((torch.zeros_like(original.velocity), axis * angular_rate) for axis in direction)

        losses = []
        for velocity, angular in candidates:
            result = self.render(replace(camera, velocity=velocity, angular=angular))
            l1 = (result.rgb - target).abs()[covered].mean()
            dssim = (1 - ssim_map(result.rgb, target))[covered].mean()
            losses.append(0.8 * l1 + 0.2 * dssim)
        best = int(torch.stack(losses).argmin())
        if best:
            velocity, angular = candidates[best]
            keyframe.obs = replace(keyframe.obs, camera=replace(original, velocity=velocity, angular=angular))
        return best != 0

    @torch.no_grad()
    def spawn(self, keyframe, initial, starting=False, sparse_only=False):
        budget = self.settings.initial_points if initial else self.settings.spawn_points
        target_count = budget
        if self.settings.modp_density:
            budget *= 2
        obs = keyframe.obs
        cam = keyframe.camera()
        added = self.map.theta[:0]
        depth = obs.depth
        lm = obs.landmarks
        current = None if initial or sparse_only else self.render(cam)
        if lm is not None and len(lm):
            if sparse_only:
                inside, _ = in_frustum(lm[:, :3], cam)
                lm = lm[inside]
            elif current is not None:
                point = (lm[:, :3] - cam.center) @ cam.rotation
                fx, fy, cx, cy = cam.intrinsics
                pix = (point[:, :2] / point[:, 2:].clamp_min(0.01)
                       * torch.stack((fx, fy)) + torch.stack((cx, cy))).round().long()
                x, y = pix.T
                inside = ((point[:, 2] > 0.02) & (x >= 0) & (x < cam.width) & (y >= 0) & (y < cam.height))
                x, y = x[inside], y[inside]
                weak = current.coverage[y, x] < 0.75
                mismatch = (current.rgb[y, x] - obs.rgb[y, x]).abs().mean(-1) > 0.17
                lm = lm[inside][weak | mismatch]
            sparse_budget = budget if sparse_only or (depth is None and self.depth_provider is None) else budget // 4
            n = min(len(lm), sparse_budget)
            lm = lm[torch.randperm(len(lm), device=added.device, generator=self.random)[:n]]
            if len(lm):
                # The input landmark scales are defined at the source focal length.
                scales = lm[:, 6]
                if self.settings.optimization_profile != "legacy":
                    # Project the landmarks selected above, in their current camera.
                    scales = ((lm[:, :3] - cam.center) @ cam.rotation)[:, 2] * (0.5 * math.exp(0.5))
                    scales = scales / cam.intrinsics[:2].mean() * (2 if starting else 1)
                added = make_gaussians(lm[:, :3], lm[:, 3:6], scales, cam,
                                       0.5 if self.settings.modp_density else 0.52, self.settings.modp_density,
                                       native_sh0=self.settings.native_sh0)
        budget -= len(added)
        if not sparse_only and (depth is not None or self.depth_provider is not None) and budget > 0:
            if self.depth_provider is None:
                valid = torch.isfinite(depth) & (depth > 0.03)
            else:
                valid = torch.ones_like(obs.rgb[..., 0], dtype=torch.bool)
            detail = log_response(obs.rgb).clamp(0, 1)
            if initial:
                weights = detail + 0.20
            else:
                similarity = ssim_map(current.rgb, obs.rgb)
                # Section 3.3 multiplies by SSIM in the formula and favors
                # underfit pixels in the prose. Allow both interpretations.
                structure = similarity if self.settings.spawn_use_ssim else (1 - similarity) / 2
                weights = detail * structure.clamp(0, 1)
                weights = weights + self.settings.spawn_coverage_weight * (1 - current.coverage)
            weights = torch.where(valid, weights, 0).flatten()
            candidates = budget if self.depth_provider is None else 2 * budget
            n = min(candidates, int((weights > 0).sum()))
            if n:
                pixels = torch.multinomial(weights, n, replacement=False, generator=self.random)
                y, x = torch.div(pixels, cam.width, rounding_mode="floor"), pixels % cam.width
                if self.depth_provider is None:
                    z = depth[y, x]
                else:
                    z = self.depth_provider.query(obs, cam, x, y)
                    good = (z > 0).nonzero().flatten()[:budget]
                    x, y, z = x[good], y[good], z[good]
                fx, fy, cx, cy = cam.intrinsics
                local = torch.stack(((x - cx) * z / fx, (y - cy) * z / fy, z), -1)
                xyz = local @ cam.rotation.T + cam.center
                spacing = math.sqrt(cam.width * cam.height / max(1, budget))
                if self.settings.optimization_profile != "legacy":
                    px_radius = 0.5 * math.exp(0.5) * (2 if starting else 1)
                else:
                    px_radius = max(1.3, (0.62 if initial else 0.36) * spacing)
                scales = px_radius * z / (fx * fy).sqrt()
                opacity = 0.5 if self.settings.modp_density else (0.61 if initial else 0.43)
                dense = make_gaussians(xyz, obs.rgb[y, x], scales, cam, opacity, self.settings.modp_density,
                                       native_sh0=self.settings.native_sh0)
                added = torch.cat((added, dense))
        if self.occupancy is not None:
            added = self.occupancy.admit(added, obs, cam, target_count)
        elif self.settings.modp_density:
            added = novel_voxels(self.map.theta, added, cam, target_count, starting)
        self.map.add(added)
        return len(added)

    def ingest(self, observation):
        self.processed_frames += 1
        count = self.processed_frames
        initial = count == 1
        starting = count <= self.settings.bootstrap_frames
        keyframe_selected = True
        overlap = None
        if self.settings.keyframe_policy == "overlap_mixed" and not starting:
            overlap = landmark_overlap(self.window[-1].obs, observation)
            keyframe_selected = (overlap < self.settings.keyframe_overlap
                                 or count - self.last_keyframe_step > self.settings.keyframe_interval)
        refinement = self.settings.camera_refinement if self.settings.refine_camera else "none"
        if not keyframe_selected:
            refinement = "none"
        elif initial:
            refinement = ("velocity" if self.settings.refine_anchor_velocity
                          and refinement in ("joint", "velocity") else "none")
        keyframe = Keyframe(observation, refinement, self.settings.pose_step_scale,
                            self.settings.motion_step_scale, self.settings.antialias)
        self.last_frame = keyframe
        use_motion_init = (self.settings.initialize_motion_from_map and self.settings.mode != "sharp"
                           and keyframe.refine_motion and not starting and observation.camera.exposure > 0)
        changed_motion = self.initialize_motion(keyframe) if use_motion_init else False
        densify_later = self.settings.densify_after_optimization and keyframe_selected and not starting
        added = 0 if densify_later else self.spawn(keyframe, initial, starting, sparse_only=not keyframe_selected)
        if not len(self.map.parameters):
            raise ValueError("Initialization needs valid depth or sparse tracker landmarks")
        selection = {"keyframe": keyframe_selected, "keyframe_overlap": overlap}
        if use_motion_init:
            selection["motion_reinitialized"] = changed_motion
        if not keyframe_selected:
            self.seen[observation.index] = self.freeze_state(keyframe)
            return {**selection, "added": added, "pruned": 0, "count": len(self.map.parameters),
                    "loss": None, "lm_accepted": False, "visible": None}
        self.last_keyframe_step = count
        self.keyframe_count += 1
        if len(self.window) == self.window.maxlen:
            oldest = self.window[0]
            self.seen[oldest.obs.index] = self.freeze_state(oldest)
        use_replay = self.settings.replay_policy == "err_idx_diff"
        if use_replay:
            keyframe.replay_error = (torch.stack([frame.replay_error for frame in self.window]).mean()
                                     if self.window else observation.rgb.new_ones(()))
        self.window.append(keyframe)
        if count < self.settings.bootstrap_frames:
            return {**selection, "added": added, "pruned": 0, "count": len(self.map.parameters),
                    "loss": None, "lm_accepted": False, "visible": None}
        steps = self.settings.bootstrap_steps if starting else self.settings.steps
        loss_value = None
        score = torch.zeros_like(self.map.score) if self.settings.prune_ratio else None
        warm_window = starting and len(self.window) > 1
        window_length = len(self.window)
        keyframe_factor = 1
        if self.settings.keyframe_pyramid and not starting:
            level = torch.multinomial(torch.tensor([0.4, 0.3, 0.2, 0.1]), 1, generator=self.pyramid_random).item()
            keyframe_factor = 2 ** level
        final_current_step = (steps // window_length * window_length - 1
                              if warm_window else 2 * ((steps - 1) // 2))
        for step in range(steps):
            pose_grad = self.settings.pose_opt_steps is None or step < self.settings.pose_opt_steps
            if self.settings.views_per_step == 1:
                if warm_window:
                    frames = [self.window[step % window_length]]
                else:
                    frames = [keyframe if step % 2 == 0 else self.window[(step // 2) % window_length]]
            else:
                views = min(self.settings.views_per_step, window_length)
                if warm_window:
                    frames = [self.window[(step * views + k) % window_length] for k in range(views)]
                else:
                    frames = [keyframe]
                    if use_replay and views > 1:
                        frames.extend(self.replay(views - 1))
                    else:
                        frames.extend(self.window[(step * (views - 1) + k) % (window_length - 1)]
                                      for k in range(views - 1))
                if step == steps - 1 and keyframe not in frames:
                    frames[-1] = keyframe
            if self.settings.multiresolution and starting:
                phase = 3 * step // steps
                factor = 2 ** (2 - phase)
            else:
                factor = keyframe_factor
            self.map.optimizer.zero_grad(set_to_none=True)
            losses = []
            optimized = []
            for frame in frames:
                if frame.optimizer:
                    frame.optimizer.zero_grad(set_to_none=True)
                score_step = final_current_step if self.settings.views_per_step == 1 else steps - 1
                step_score = score if step == score_step and frame is keyframe else None
                cam, target = frame.image_at(factor, pose_grad=pose_grad)
                result = self.render(cam, step_score)
                if not result.rgb.requires_grad:
                    continue
                if use_replay:
                    frame.replay_error = (result.rgb.detach() - target).abs().mean()
                loss = photometric(result.rgb, target)
                if frame.optimizer:
                    if self.settings.camera_offset_penalty:
                        loss = loss + self.settings.camera_offset_penalty * frame.offset_penalty(pose_grad)
                    optimized.append(frame.optimizer)
                losses.append(loss)
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            if self.settings.optimization_profile == "modp-batch":
                scales = self.map.theta[:, 3:6].clamp(-9, 1).exp()
                imbalance = scales.amax(dim=1) - 10 * scales.amin(dim=1)
                loss = loss + imbalance.clamp_min(0).square().mean()
            loss.backward()
            self.map.optimizer.step()
            for optimizer in optimized:
                optimizer.step()
            loss_value = loss.detach()
        camera = keyframe.camera()
        with torch.no_grad():
            camera = replace(camera, rotation=camera.rotation.detach(), center=camera.center.detach(),
                             velocity=camera.velocity.detach(), angular=camera.angular.detach())
        if self.settings.lm_solver == "full":
            from .full_lm import full_lm_multiview
            with torch.no_grad():
                lm_frames = self.lm_frames()
                lm_window = [(frame.camera(), frame.obs.rgb) for frame in lm_frames]
            if self.settings.lm_views > 1:
                selection["lm_view_indices"] = [frame.obs.index for frame in lm_frames]
            new, accepted = full_lm_multiview(self.map.theta.detach(), lm_window,
                                              self.settings.mode, self.settings.color_transfer,
                                              self.settings.lm_cg_iterations,
                                              native_sh0=self.settings.native_sh0,
                                              residual_kind=self.settings.lm_residual,
                                              average_pixels=self.settings.lm_average_residuals,
                                              samples=self.settings.samples)
        elif self.settings.lm_solver == "local":
            new, accepted = lm_step(self.map.theta.detach(), camera, observation.rgb, self.settings.mode,
                                    self.settings.samples, self.settings.lm_points, self.lm_random,
                                    color_transfer=self.settings.color_transfer, backend=self.settings.backend,
                                    native_sh0=self.settings.native_sh0)
        else:
            new, accepted = None, False
        if accepted:
            with torch.no_grad():
                self.map.parameters.copy_(new / self.map.gains)
        # The current keyframe contributed one opacity score in the Adam backward.
        with torch.no_grad():
            result = self.render(camera)
        self.map.hits += result.visible
        if warm_window:
            with torch.no_grad():
                for frame in list(self.window)[:-1]:
                    self.map.hits += self.render(frame.camera()).visible
        if score is not None:
            self.map.score += score
        pruned = (self.map.prune(self.settings.prune_ratio, self.settings.modp_density)
                  if self.keyframe_count % self.settings.prune_interval == 0 else 0)
        if densify_later:
            added = self.spawn(keyframe, initial=False)
        return {**selection, "added": added, "pruned": pruned, "count": len(self.map.parameters),
                "optimization_downsample": keyframe_factor,
                "loss": None if loss_value is None else float(loss_value), "lm_accepted": accepted,
                "visible": int(result.visible.sum())}

    @staticmethod
    @torch.no_grad()
    def freeze_state(keyframe):
        cam = keyframe.camera()
        return (keyframe.obs.timestamp, cam.center.cpu().numpy().copy(), cam.rotation.cpu().numpy().copy(),
                cam.velocity.cpu().tolist(), cam.angular.cpu().tolist(), cam.exposure)

    def camera_states(self):
        states = self.seen | {frame.obs.index: self.freeze_state(frame) for frame in self.window}
        return [states[index] for index in sorted(states)]
