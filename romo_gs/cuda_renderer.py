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
        sources=[str(src / source) for source in ("bindings.cpp", "rasterize.cu", "swept_tiles.cu")],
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
