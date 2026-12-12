"""Autograd binding for one-pass CUDA exposure integration."""
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .color import decode_display, encode_display
from .render import MOTION_TOLERANCE, Render


@lru_cache(maxsize=1)
def extension():
    src = Path(__file__).resolve().with_name("cuda")
    return load(
        name="romo_gs_exposure_cuda",
        sources=[str(src / source) for source in ("bindings.cpp", "rasterize.cu", "swept_tiles.cu", "online_adam.cu",
                                                  "ode_tiles.cu", "ode_rasterize.cu", "ode_segments.cu", "ode_project.cu",
                                                  "shutter_moments.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3"],
    )


def compact_tile_indices(tiles):
    ids = tiles.ids
    if ids.ndim == 2:
        ids = ids[ids >= 0]
    if ids.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("CUDA tile entries exceed the supported 32-bit index range")
    offsets = torch.cat((tiles.counts.new_zeros(1), tiles.counts.cumsum(0))).to(torch.int32)
    return ids.to(torch.int32).contiguous(), offsets.contiguous()


def sample_offsets(samples):
    if samples < 2:
        raise ValueError("sampled rendering requires >=2 samples")
    return tuple(step / (samples - 1) - 0.5 for step in range(samples))


def shift_packed(packed, offset):
    return torch.cat((packed[:, :2] + packed[:, 5:7] * offset, packed[:, 2:]), dim=-1)


class _Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, splats, ids, offsets, score, shape, minimum_a, analytic, depths, observed):
        height, width, tile = shape
        state, last, *depth_sum = extension().forward(splats, ids, offsets, height, width, tile,
                                                      minimum_a, analytic, depths)
        ctx.save_for_backward(splats, ids, offsets, state, last)
        ctx.score = score
        ctx.args = (*shape, minimum_a, analytic)
        ctx.observed = observed
        if depth_sum:
            ctx.mark_non_differentiable(depth_sum[0])
            return state, depth_sum[0]
        return state

    @staticmethod
    def backward(ctx, gradient, _depth=None):
        value = extension().backward(*ctx.saved_tensors, gradient.contiguous(), ctx.score,
                                     *ctx.args, ctx.observed)
        return value, None, None, None, None, None, None, None, None


class _TemporalProjection(torch.autograd.Function):
    """Fit projected velocity and subtract the variance explained by the four centers."""

    @staticmethod
    def forward(ctx, pixels, valid, depth, cov, logits, rgb):
        inputs = pixels, valid, depth, cov, logits, rgb
        rows, xy, speed, z, bound, shape, base = extension().pack_forward(*inputs)
        ctx.save_for_backward(*inputs, rows, xy, shape, base)
        ctx.mark_non_differentiable(xy, speed, z, bound)
        ctx.set_materialize_grads(False)
        return rows, xy, speed, z, bound

    @staticmethod
    def backward(ctx, grad, *unused):
        dp, dz, dc, dl, dr = extension().pack_backward(*ctx.saved_tensors, grad.contiguous())
        return dp, None, dz, dc, dl, dr


def pack_temporal(nodes, opacities, rgb):
    return _TemporalProjection.apply(*nodes, opacities, rgb)


class _Visibility(torch.autograd.Function):
    """One sorted traversal with a shared shape, full intervals, or a legacy split."""
    @staticmethod
    def forward(ctx, packed, ids, offsets, height, width, temporal=False):
        cuda = extension()
        if temporal:
            op, ctx.adjoint = cuda.taps_forward, cuda.taps_backward
        elif packed.shape[1] == 27:  # four (xy, conic, peak) records and shared RGB
            op, ctx.adjoint = cuda.intervals_forward, cuda.intervals_backward
        else:
            op, ctx.adjoint = cuda.visibility_forward, cuda.visibility_backward
        state, last = op(packed, ids, offsets, height, width)
        ctx.save_for_backward(packed, ids, offsets, state, last)
        ctx.size = height, width
        return state

    @staticmethod
    def backward(ctx, gradient):
        grad = ctx.adjoint(*ctx.saved_tensors, gradient.contiguous(), *ctx.size)
        return grad, None, None, None, None, None


def render_temporal(packed, xy, speed, z, bound, edges, height, width, *, details=False):
    # swept_tiles uses centers at 0 and ±exposure/2 plus a pad of exposure/4
    # per axis. At 1/2 these bounds enclose all samples at ±1/8 and ±3/8.
    return render_ellipses(packed, xy, z, bound, edges, height, width, details=details, speed=speed)


def render_ellipses(packed, xy, z, bound, edges, height, width, *, details=False, speed=None):
    """One tile list per frame. Return coverage and active IDs when fitting density."""
    temporal = speed is not None
    keys, ids = extension().swept_tiles(xy, speed if temporal else xy, z, bound, .5 if temporal else 0.,
                                        height, width, 8, 3.5)
    offsets = torch.searchsorted(keys, edges, out_int32=True)
    state = _Visibility.apply(packed, ids, offsets, height, width, temporal)
    if details:
        visible = torch.zeros_like(z, dtype=torch.bool)
        visible[ids] = True
        return Render(state[..., :3], 1 - state[..., 3:].mean(-1), visible)
    return state[..., :3]


def rasterize(projection, tiles, height, width, exposure, mode, samples, score, color_transfer,
              *, expected_depth=False, observed=None):
    mean, conic, speed, depth, opacity, color, _ = projection
    if not mean.is_cuda or mean.dtype != torch.float32 or tiles.size not in (8, 16):
        raise ValueError("CUDA renderer requires float32 CUDA tensors and 8x8 or 16x16 tiles")
    if mode not in {"sharp", "analytic", "sampled"}:
        raise ValueError(f"Unsupported rendering mode {mode}")
    ids, offsets = compact_tile_indices(tiles)
    visible = torch.zeros(len(mean), device=mean.device, dtype=torch.bool)
    visible[ids] = True
    radiance = decode_display(color, color_transfer)
    shape = (height, width, tiles.size)
    args = (ids, offsets, mean.new_empty(0) if score is None else score, shape,
            MOTION_TOLERANCE * exposure**2)
    sweep = speed * exposure
    depths = depth.detach().contiguous() if expected_depth else None

    packed = torch.cat((mean, conic, sweep, opacity[:, None], radiance), dim=-1)
    coverage = None

    if mode == "sampled":
        if score is not None or observed is not None:
            raise ValueError("Sampled CUDA rendering does not support Hessian scoring")
        nodes = sample_offsets(samples)
        views = (_Composite.apply(shift_packed(packed, offset), *args, False, depths, observed)
                 for offset in nodes)
        if expected_depth:
            colors, depth_sums = zip(*views)
            # Average depth numerators and coverage before normalizing.
            state = sum(colors) / samples, sum(depth_sums) / samples
            coverage = sum(1 - color[..., 3] for color in colors) / samples
        else:
            state = sum(views) / samples
    else:
        state = _Composite.apply(packed, *args, mode == "analytic" and exposure > 0, depths, observed)
    depth_image = None
    if expected_depth:
        state, depth_sum = state
    if coverage is None:
        coverage = 1 - state[..., 3]
    if expected_depth:
        depth_image = depth_sum / coverage.detach().clamp_min(1e-8)
    rgb = state[..., :3]
    return Render(encode_display(rgb, color_transfer), coverage, visible, depth_image)


class _ProjectODE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, quats, scales, opacities, rotations, centers, intrinsics, height, width, antialias):
        inputs = tuple(x.contiguous() for x in (means, quats, scales, opacities, rotations, centers, intrinsics))
        settings = (height, width, antialias)
        pixels, valid, conic, depth, opacity, cov = extension().ode_project_forward(*inputs, *settings)
        ctx.save_for_backward(*inputs, valid, cov)
        ctx.settings = settings
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(valid)
        return pixels, valid, conic, depth, opacity, cov

    @staticmethod
    def backward(ctx, pixels, _valid, conic, depth, opacity, cov):
        grads = [x.contiguous() if x is not None else None for x in (pixels, conic, depth, opacity, cov)]
        values = extension().ode_project_backward(*ctx.saved_tensors, *grads[:4], *ctx.settings, grads[4])
        return *values, None, None, None, None


def project_ode(means, quats, scales, opacities, rotations, centers, intrinsics, height, width, antialias):
    """Project five c2w shutter poses and the midpoint ellipse with fixed calibration."""
    if intrinsics.requires_grad:
        raise ValueError("ODE projection requires fixed camera intrinsics")
    return _ProjectODE.apply(means, quats, scales, opacities, rotations, centers, intrinsics, height, width, antialias)


class _ShutterNodes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, quats, scales, rotations, centers, intrinsics, height, width):
        inputs = tuple(x.contiguous() for x in (means, quats, scales, rotations, centers, intrinsics))
        pixels, valid, depth, cov = extension().shutter_nodes_forward(*inputs, height, width)
        ctx.save_for_backward(*inputs, valid)
        ctx.settings = height, width
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(valid)
        return pixels, valid, depth, cov

    @staticmethod
    def backward(ctx, pixels, _valid, depth, cov):
        grads = [x.contiguous() if x is not None else None for x in (pixels, depth, cov)]
        values = extension().shutter_nodes_backward(*ctx.saved_tensors, *grads, *ctx.settings)
        return *values, None, None, None


def project_shutter_nodes(means, quats, scales, rotations, centers, intrinsics, height, width):
    """Project centers, validity, depth and EWA covariance at five independent poses.

    Clipped nodes retain their signed depth for diagnostics and have zero VJP.
    """
    if intrinsics.requires_grad:
        raise ValueError("Shutter projection requires fixed camera intrinsics")
    return _ShutterNodes.apply(means, quats, scales, rotations, centers, intrinsics, height, width)


class _ExposureMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pixels, valid, z, cov):
        nodes = tuple(x.contiguous() for x in (pixels, valid, z, cov))
        xy, depth, spread, conic, gain, base = extension().moments_forward(*nodes)
        ctx.save_for_backward(*nodes, xy, spread, base)
        ctx.set_materialize_grads(False)
        return xy, depth, spread, conic, gain

    @staticmethod
    def backward(ctx, *grads):
        grads = [g.contiguous() if g is not None else None for g in grads]
        pixels, z, cov = extension().moments_backward(*ctx.saved_tensors, *grads)
        return pixels, None, z, cov


def exposure_moments_cuda(pixels, valid, z, cov):
    """Match the mean, depth, footprint, conic and gain of five projected shutter nodes."""
    return _ExposureMoments.apply(pixels, valid, z, cov)


ODE_TILE_SIZE = 8


@torch.no_grad()
def ode_tile_list(segments, depth, covariance, height, width, radius, tile=ODE_TILE_SIZE):
    keys, ids, masks = extension().ode_tiles(segments, depth.contiguous(), covariance.contiguous(),
                                            height, width, radius, tile)
    keys, order = keys.sort(stable=True)
    count = ((height + tile - 1) // tile) * ((width + tile - 1) // tile)
    edges = torch.arange(count + 1, device=keys.device) << 32
    offsets = torch.searchsorted(keys, edges, out_int32=True)
    return ids[order], masks[order], offsets


class _ODEComposite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, splats, segments, ids, masks, offsets, score, observed, settings):
        out, transmission, last = extension().ode_forward(splats, segments, ids, masks, offsets, *settings)
        ctx.save_for_backward(splats, segments, ids, masks, offsets, transmission, last)
        ctx.score, ctx.observed, ctx.settings = score, observed, settings
        return out

    @staticmethod
    def backward(ctx, gradient):
        dg, ds = extension().ode_backward(*ctx.saved_tensors, gradient.contiguous(), ctx.score,
                                         ctx.observed, *ctx.settings)
        return dg, ds, None, None, None, None, None, None


def rasterize_ode(projection, segments, valid, camera, config, score, color_transfer,
                  *, expected_depth=False, observed=None):
    _, conic, _, depth, opacity, color, covariance = projection
    depth = torch.where(valid, depth, 0.)
    records = ode_tile_list(segments, depth, covariance, camera.height, camera.width, config.ode_radius)
    radiance = decode_display(color, color_transfer)
    splats = torch.cat((conic, opacity[:, None], radiance, depth[:, None]), dim=-1)
    settings = (camera.height, camera.width, config.ode_radius, config.ode_quad_points, expected_depth, ODE_TILE_SIZE)
    if score is None:
        score = depth.new_empty(0)
    if observed is None:
        observed = records[0].new_empty(0)
    image = _ODEComposite.apply(splats, segments, *records, score, observed, settings)
    coverage = image[..., 3]
    depth_image = image[..., 4] / coverage.clamp_min(1e-8) if expected_depth else None
    visible = torch.zeros_like(valid)
    visible[records[0]] = True
    return Render(encode_display(image[..., :3], color_transfer), coverage, visible, depth_image)
