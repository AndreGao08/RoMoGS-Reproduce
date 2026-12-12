"""Bounded single-view online updates with moment-matched shutter footprints."""
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .cuda_renderer import extension, project_ode, rasterize
from .frozen_map import save_model
from .geometry import SH0, so3_exp
from .mapping_io import COLOR_TRANSFER, ONLINE_DIR, save_motion, write_json
from .ode import se3_exp
from .protocol import TRAIN_IDS
from .render import tile_lists


INITIAL_POINTS = 8000
POINTS_PER_FRAME = 2000


def shutter_ellipse(cov, opacity, sweep):
    """Match mass and covariance of an ellipse swept uniformly along a chord."""
    x, b, y = cov.unbind(-1)
    u, v = sweep.unbind(-1)
    xx, xy, yy = x + u*u/12, b + u*v/12, y + v*v/12
    det = (xx*yy - xy*xy).clamp_min(1e-8)
    opacity = opacity * ((x*y - b*b).clamp_min(1e-8) / det).sqrt()
    conic = torch.stack((yy, -xy, xx), -1) / det[:, None]
    return torch.stack((xx, xy, yy), -1), conic, opacity


def midpoint(rotation, center, pose, pivot):
    # Rotate around a point at representative scene depth. A small translation
    # then controls image shift while rotation mostly controls parallax.
    corrected = rotation @ so3_exp(pose[3:])
    shift = rotation @ pose[:3] + (rotation[:, 2] - corrected[:, 2]) * pivot
    return corrected, center + shift


def projection_graph(splats, height, width, ticks, pivot):
    """Capture the fixed-size projection and its VJP. Tile lists remain dynamic."""
    def project(rotation, center, intrinsics, pose, motion, means, quats, scales, opacities, rgb):
        rotation, center = midpoint(rotation, center, pose, pivot)
        rb, tb = se3_exp(ticks * motion)
        pixels, valid, _, z, a, cov = project_ode(
            means, quats, scales.exp(), opacities.sigmoid(), rotation @ rb,
            center + tb @ rotation.T, intrinsics, height, width, True)
        sweep = pixels[:, 4] - pixels[:, 0]
        cov, conic, a = shutter_ellipse(cov, a, sweep)
        # Match the rasterizer's 1/255 cutoff. Shrink only the tile bound,
        # leaving the differentiable footprint and its mass unchanged.
        with torch.no_grad():
            z = torch.where(valid & (a >= 1/255), z, 0.)
            r2 = (2*(255*a).clamp_min(1.).log()).clamp(min=.01, max=3.5**2)
            cov = cov * (r2[:, None] / 3.5**2)
        return pixels[:, 2].contiguous(), conic, sweep.detach(), z.detach(), a, rgb.clamp_min(0), cov.detach()

    ref = splats["means"]
    sample = (torch.eye(3, device=ref.device), ref.new_zeros(3), ref.new_ones(4),
              ref.new_zeros(6, requires_grad=True), ref.new_zeros(6, requires_grad=True))
    return torch.cuda.make_graphed_callables(project, (*sample, *splats.values()))


def render(project, splats, view, camera):
    projection = project(view.rotation, view.center, view.intrinsics, *camera, *splats.values())
    xy, _, sweep, z, _, _, cov = projection
    tiles = tile_lists(xy, sweep, z, cov, 0., view.height, view.width, 8, compact=True)
    return rasterize(projection, tiles, view.height, view.width, 0., "sharp", 5, None, COLOR_TRANSFER).rgb


def sparse_depth(obs, uv, color):
    view, points = obs.camera, obs.landmarks
    xyz = (points[:, :3] - view.center) @ view.rotation
    xy = xyz[:, :2] / xyz[:, 2:] * view.intrinsics[:2] + view.intrinsics[2:]
    distance, index = torch.cdist(uv.float(), xy).topk(min(6, len(xyz)), largest=False)
    difference = (points[index, 3:6] - color[:, None]).norm(dim=-1)
    weight = (distance + 1).pow(-2) * torch.exp(-6*difference)
    return (weight * xyz[index, 2]).sum(1) / weight.sum(1)


@torch.no_grad()
def seed_points(obs, prediction, count):
    """Spend the insertion budget on pixels the map does not yet explain."""
    rgb, view = obs.rgb, obs.camera
    h, w = rgb.shape[:2]
    count = min(count, h*w)
    if prediction is None:
        idx = torch.randperm(h*w, device=rgb.device)[:count]
    else:
        residual = (prediction - rgb).abs().mean(-1)
        mean = F.avg_pool2d(rgb.permute(2, 0, 1)[None], 5, 1, 2, count_include_pad=False)
        detail = (rgb - mean[0].permute(1, 2, 0)).abs().mean(-1)
        weights = (residual + .005) * (detail + .01)
        idx = torch.multinomial(weights.flatten(), count)
    x, y = idx % w, idx // w
    uv = torch.stack((x, y), -1)
    color = rgb[y, x]
    depth = sparse_depth(obs, uv, color)
    rays = (uv - view.intrinsics[2:]) / view.intrinsics[:2]
    means = (F.pad(rays, (0, 1), value=1.) * depth[:, None]) @ view.rotation.T + view.center
    radius = 5. if prediction is None else 2.2
    scale = (depth * radius / view.intrinsics[0]).log()[:, None].repeat(1, 3)
    q = rgb.new_zeros(count, 4)
    q[:, 0] = 1
    a = rgb.new_full((count,), 0. if prediction is None else -1.5)
    return dict(means=means, quats=q, scales=scale, opacities=a, rgb=color)


def warmup():
    """Load the CUDA extension and optimizer before accepting the first packet."""
    from fused_ssim import fused_ssim
    extension()
    img = torch.zeros((1, 3, 32, 32), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([img])
    fused_ssim(img, img.detach()).backward()
    opt.step()
    torch.cuda.synchronize()


class OnlineMap:
    def __init__(self, seed, steps):
        if steps < 1:
            raise ValueError("Expected a positive number of updates per observation")
        self.seed, self.steps = seed, steps
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.ticks = torch.arange(-2, 3, device="cuda")[:, None] * .25
        self.frames = {}
        self.count = 0
        capacity = INITIAL_POINTS + POINTS_PER_FRAME * (len(TRAIN_IDS) - 1)
        self.splats = {key: torch.full((capacity, *shape), -20. if key == "opacities" else 0.,
                                       device="cuda", requires_grad=True)
                       for key, shape in (("means", (3,)), ("quats", (4,)), ("scales", (3,)),
                                          ("opacities", ()), ("rgb", (3,)))}
        with torch.no_grad():
            self.splats["quats"][:, 0] = 1

    def update(self, obs):
        from fused_ssim import fused_ssim
        if obs.index in self.frames or len(self.frames) >= len(TRAIN_IDS) or obs.reference is not None:
            raise ValueError("Expected a new blurred training observation")
        view = obs.camera
        if not self.frames:
            self.pivot = float(((obs.landmarks[:, :3] - view.center) @ view.rotation[:, 2]).median())
        pose = view.center.new_zeros(6, requires_grad=True)
        motion = torch.cat((view.velocity, view.angular)) * (.15 * view.exposure)
        # The blur footprint is even in motion. Avoid a stationary point at zero.
        if not self.frames:
            motion[3] = .001
        camera = pose, motion.requires_grad_()
        camera_opt = torch.optim.Adam([dict(params=[pose], lr=.00085 if self.frames else 0.),
                                       dict(params=[motion], lr=.0015)], foreach=False)
        if not self.frames:
            self.project = projection_graph(self.splats, view.height, view.width, self.ticks, self.pivot)
            predicted = None
            rates = dict(means=.000225*self.pivot, quats=.01, scales=.025, opacities=.08, rgb=.012)
            self.optimizer = torch.optim.Adam([dict(name=k, params=[p], lr=rates[k])
                                               for k, p in self.splats.items()], eps=1e-15, foreach=False)
        else:
            with torch.no_grad():
                predicted = render(self.project, self.splats, view, camera)
        new = seed_points(obs, predicted, POINTS_PER_FRAME if self.frames else INITIAL_POINTS)
        end = self.count + len(new["means"])
        with torch.no_grad():
            for k, values in new.items():
                self.splats[k][self.count:end].copy_(values)
        self.count = end
        self.frames[obs.index] = (view, obs.rgb.permute(2, 0, 1)[None].contiguous(), camera, camera_opt)
        ids = list(self.frames)
        for step in range(self.steps):
            i = obs.index if step % 6 == 0 else ids[self.rng.integers(len(ids))]
            v, ref, params, opt = self.frames[i]
            pred = render(self.project, self.splats, v, params).permute(2, 0, 1)[None].contiguous()
            loss = .8 * (pred - ref).abs().mean() + .2 * (1 - fused_ssim(pred, ref))
            loss.backward()
            for optimizer in (self.optimizer, opt):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def save(self, output, manifest, timing):
        dest = output / ONLINE_DIR
        dest.mkdir(parents=True)
        active = {k: p[:self.count] for k, p in self.splats.items()}
        rgb = active["rgb"]
        save_model(dest, dict(active, sh0=((rgb - .5) / SH0)[:, None], sh_rest=rgb.new_empty(len(rgb), 0, 3)))

        def w2c(rotation, center):
            matrix = torch.eye(4, device=center.device)
            matrix[:3, :3] = rotation.T
            matrix[:3, 3] = -rotation.T @ center
            return matrix.tolist()

        def motion(i, _):
            view, _, (_, sweep), _ = self.frames[i]
            return *(sweep / view.exposure).chunk(2), view.exposure

        save_motion(dest, motion, list(self.frames))
        write_json(dest / "tracked_info.json", {"cameras": [
            dict(uid=i, raw_pose=w2c(v.rotation, v.center),
                 pose=w2c(*midpoint(v.rotation, v.center, pose, self.pivot)))
            for i, (v, _, (pose, _), _) in self.frames.items()]})
        write_json(dest / "control.json", dict(
            trainer="stream", exposure_model="shutter_moments", seed=self.seed, steps=self.steps,
            anchor_index=next(iter(self.frames)), training_dataset_indices=list(self.frames),
            manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
        (dest / "config.yaml").write_text(yaml.safe_dump({"Model": {"use_anti_aliasing": True}}))
        write_json(dest / "summary.json", dict(timing, gaussians=len(rgb), train_frames=len(self.frames)))
