"""Depth-aware ODE shutter. Integrate visibility before averaging radiance."""

import torch

from .color import decode_display, encode_display
from .cuda_renderer import extension, project_ode, project_shutter_nodes, rasterize_ode
from .geometry import opacity_compensation, shutter_ellipse
from .ode import build_segments
from .render import Render, opacity_score_buffer


def shutter_moments(pixels, valid, depth, cov, antialias):
    """Five ODE samples define four adjacent, equal-duration sub-exposures."""
    left, right = pixels[:, :-1], pixels[:, 1:]
    # For linear z(t), the interval mean of 1/z(t)^2 is 1/(z0*z1).
    # This depth-weighted average is exact for that scale law, including
    # a constant AA variance. The projection Jacobian may also rotate.
    z0, z1 = depth[:, :-1].clamp_min(.02), depth[:, 1:].clamp_min(.02)
    footprint = torch.lerp(cov[:, :-1], cov[:, 1:], (z1 / (z0 + z1))[..., None])
    peak = opacity_compensation(footprint) if antialias else torch.ones_like(z0)
    spread, conic, gain = shutter_ellipse(footprint, peak, right - left)
    # Only discard intervals that cross or fall behind the near plane.
    keep = valid[:, :-1] & valid[:, 1:]
    z = torch.where(keep, (z0 + z1)*.5, 0.)
    return (left + right)*.5, z, spread, conic, torch.where(keep, gain, 0.)


class _Layers(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, ids, offsets, height, width, gain, score, observed, expected_depth):
        state, last = extension().shutter_forward(packed, ids, offsets, height, width, expected_depth)
        ctx.save_for_backward(packed, ids, offsets, state, last, gain)
        ctx.size = height, width
        ctx.score, ctx.observed = score, observed
        return state

    @staticmethod
    def backward(ctx, grad):
        packed, ids, offsets, state, last, gain = ctx.saved_tensors
        score = packed.new_zeros(len(packed)) if ctx.score is not None else packed.new_empty(0)
        seen = ids.new_zeros(len(packed)) if ctx.observed is not None else ids.new_empty(0)
        dp = extension().shutter_backward(packed, ids, offsets, state, last, grad.contiguous(),
                                          score, seen, *ctx.size)
        if ctx.score is not None:
            # Sum diagonal sensitivities of the individual time layers after AA.
            ctx.score.add_((score.view_as(gain) * gain.square()).sum(0))
        if ctx.observed is not None:
            ctx.observed.copy_(torch.maximum(ctx.observed, seen.view_as(gain).amax(0)))
        return dp, None, None, None, None, None, None, None, None


def render_layers(nodes, opacity, colors, camera, config, transfer, *, expected_depth=False,
                  score=None, observed=None):
    xy, z, spread, conic, gain = (v.transpose(0, 1).contiguous() for v in
                                  shutter_moments(*nodes, camera.antialias))
    bins = z.shape[0]
    peak = opacity * gain
    height, width = camera.height, camera.width
    with torch.no_grad():
        # Tighten the tile radius using the largest alpha this ellipse can contribute.
        radius = config.ode_radius
        factor = (2*(255*peak).clamp_min(1.).log() / radius**2).clamp(.001, 1.)
        bounds = (spread * factor[..., None]).flatten(0, 1)
        centers = xy.flatten(0, 1)
        depths = torch.where(peak >= 1/255, z, 0.)
        keys, ids = extension().swept_tiles(centers, centers, depths, bounds, 0., height, width, 8, radius)
        count = bins * ((height+7)//8) * ((width+7)//8)
        offsets = torch.searchsorted(keys, torch.arange(count+1, device=keys.device) << 32, out_int32=True)
        visible = torch.zeros_like(z, dtype=torch.bool)
        visible.view(-1)[ids] = True
    radiance = decode_display(colors, transfer).expand(bins, -1, -1)
    packed = torch.cat((xy, conic, z[..., None], z.new_zeros((*z.shape, 1)), peak[..., None], radiance), -1)
    state = _Layers.apply(packed.flatten(0, 1), ids, offsets, height, width, gain.detach(), score, observed,
                          expected_depth)
    coverage = (1 - state[..., 3]).mean(0)
    depth = state[..., 4].mean(0) / coverage.clamp_min(1e-8) if expected_depth else None
    rgb = encode_display(state[..., :3].mean(0), transfer)
    return Render(rgb, coverage, visible.any(0), depth)


def render_ode(means, quats, scales, opacity, colors, poses, camera, config, transfer, *,
               expected_depth=False, score=None, observed=None):
    calibration = camera.intrinsics, camera.height, camera.width
    if config.ode_midpoint:
        pixels, valid, conic, depth, peak, cov = project_ode(
            means, quats, scales, opacity, *poses, *calibration, camera.antialias)
        projection = (None, conic, None, depth, peak, colors, cov)
        score = opacity_score_buffer(projection, camera, score)
        result = rasterize_ode(projection, build_segments(pixels, conic, config), valid, camera, config,
                               score, transfer, expected_depth=expected_depth, observed=observed)
    else:
        nodes = project_shutter_nodes(means, quats, scales, *poses, *calibration)
        pixels = nodes[0]
        result = render_layers(nodes, opacity, colors, camera, config, transfer, expected_depth=expected_depth,
                               score=score, observed=observed)
    return result, pixels
