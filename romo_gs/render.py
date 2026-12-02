"""Differentiable tile renderer with the exposure integral inside compositing."""
from dataclasses import dataclass, replace
import math

import torch

from .color import decode_display, encode_display
from .geometry import opacity_compensation, project


MOTION_TOLERANCE = 1e-6


def quadratic(a, conic, b):
    xx, xy, yy = conic.unbind(-1)
    ax, ay = a.unbind(-1)
    bx, by = b.unbind(-1)
    return ax * (xx * bx + xy * by) + ay * (xy * bx + yy * by)


def integrated_kernel(delta, conic, speed, exposure):
    """Eq. 4, parameterized on a normalized exposure interval [-1/2, 1/2]."""
    c = quadratic(delta, conic, delta)
    static = (-c.clamp_min(0) / 2).exp()
    if exposure <= 0:
        return static
    sweep = speed * exposure
    a = quadratic(sweep, conic, sweep)
    b = quadratic(sweep, conic, delta)
    # The paper thresholds velocity. Convert that threshold to a sweep over
    # this shutter interval. Use the integral's series before the ERF arguments
    # get close enough for float32 subtraction to lose significant digits.
    moving = a > MOTION_TOLERANCE * exposure**2
    short = a <= 1e-4
    safe_a = torch.where(moving & ~short, a, 1.0)
    ab = torch.where(short, a, 0)
    bb = torch.where(short, b, 0).square()
    series = static * (1 + (bb - ab) / 24 + (3 * ab.square() - 6 * ab * bb + bb.square()) / 1920)
    root = (safe_a / 2).sqrt()
    mid = b / (2 * safe_a).sqrt()
    hi, lo = mid + root / 2, mid - root / 2
    # erfc retains useful precision for two arguments in the same tail.
    erf_delta = torch.where(
        lo > 0, torch.erfc(lo) - torch.erfc(hi),
        torch.where(hi < 0, torch.erfc(-hi) - torch.erfc(-lo), torch.erf(hi) - torch.erf(lo)),
    )
    perp = (c - b.square() / safe_a).clamp_min(0)
    result = (math.pi / (2 * safe_a)).sqrt() * (-perp / 2).exp() * erf_delta
    return torch.where(c < 0, 0, torch.where(moving, torch.where(short, series, result), static))


@dataclass(frozen=True)
class Tiles:
    ids: torch.Tensor
    counts: torch.Tensor
    size: int
    rows: int
    columns: int


@dataclass(frozen=True)
class Render:
    rgb: torch.Tensor
    coverage: torch.Tensor
    visible: torch.Tensor
    expected_depth: torch.Tensor | None = None


@torch.no_grad()
def tile_lists(center, speed, depth, cov, exposure, height, width, size, radius=3.5, *, compact=False, use_cuda=True):
    """Bound the swept ellipse per tile row, and depth-sort the tile lists."""
    rows = math.ceil(height / size)
    columns = math.ceil(width / size)
    device = depth.device
    if use_cuda and compact and center.is_cuda and center.dtype == torch.float32 and size in (8, 16):
        from .cuda_renderer import extension
        keys, ids = extension().swept_tiles(center.contiguous(), speed.contiguous(), depth.contiguous(),
                                           cov.contiguous(), exposure, height, width, size, radius)
        sorted_keys, order = keys.sort(stable=True)
        tile_edges = torch.arange(rows * columns + 1, device=device, dtype=torch.long) << 32
        counts = torch.searchsorted(sorted_keys, tile_edges).diff()
        return Tiles(ids[order], counts, size, rows, columns)
    sweep = speed * exposure
    # Cull splats outside the image before expanding over all tile rows.
    # The row sweep below uses endpoints at half exposure plus a quarter
    # exposure of padding between samples.
    extent = radius * cov[:, (0, 2)].sqrt() + 0.75 * sweep.abs() + 1e-4
    possible = ((depth > 0.02) & ((center + extent) >= 0).all(-1)
                & ((center - extent) <= center.new_tensor((width - 1, height - 1))).all(-1))
    active = possible.nonzero().squeeze(-1)
    if not len(active):
        ids = (torch.empty(0, device=device, dtype=torch.int32) if compact
               else torch.empty((rows * columns, 0), device=device, dtype=torch.long))
        return Tiles(ids,
                     torch.zeros(rows * columns, device=device, dtype=torch.long), size, rows, columns)
    center, sweep, depth, cov = center[active], sweep[active], depth[active], cov[active]

    # For a moving shutter, the nearest sample is at most te/4 away.
    # Expanding each row slab and horizontal extent covers that motion.
    time = depth.new_tensor([-0.5, 0, 0.5] if exposure else [0.0])
    cx, cy = (center[:, None, :] + sweep[:, None, :] * time[None, :, None]).unbind(-1)
    xx, xy, yy = cov.unbind(-1)
    ry = radius * yy.sqrt()
    slope = xy / yy
    conditional = (xx - xy.square() / yy).clamp_min(0)
    y_at_xmax = radius * xy / xx.sqrt()
    pad_x, pad_y = (sweep.abs() / 4).unbind(-1)
    row_y = torch.arange(rows, device=device, dtype=depth.dtype) * size
    low = row_y[None, :, None] - pad_y[:, None, None] - cy[:, None, :]
    high = low + size - 1 + 2 * pad_y[:, None, None]
    low = low.maximum(-ry[:, None, None])
    high = high.minimum(ry[:, None, None])
    intersects = low <= high
    spans = []
    for sign in (-1, 1):
        y = (sign * y_at_xmax[:, None, None]).maximum(low).minimum(high)
        x = slope[:, None, None] * y + sign * (
            conditional[:, None, None] * (radius**2 - y.square() / yy[:, None, None]).clamp_min(0)
        ).sqrt()
        bound = cx[:, None, :] + x + sign * pad_x[:, None, None]
        bound = torch.where(intersects, bound, -sign * torch.inf)
        spans.append(bound.amin(-1) if sign < 0 else bound.amax(-1))
    minimum, maximum = spans
    hit_row = intersects.any(-1) & (minimum <= width - 1) & (maximum >= 0)
    gid, row = hit_row.nonzero(as_tuple=True)
    start = (minimum[gid, row] / size).floor().long().clamp(0, columns - 1)
    end = (maximum[gid, row] / size).floor().long().clamp(0, columns - 1)
    length = end - start + 1
    record = torch.arange(len(length), device=device).repeat_interleave(length)
    offset = torch.arange(len(record), device=device) - (length.cumsum(0) - length)[record]
    tile = row[record] * columns + start[record] + offset
    gid = gid[record]

    counts = torch.bincount(tile, minlength=rows * columns)
    # Depth order is global and shared between temporal samples.
    depth_rank = torch.argsort(torch.argsort(depth, stable=True))
    order = (tile * len(active) + depth_rank[gid]).argsort()
    if compact:
        return Tiles(active[gid[order]].to(torch.int32), counts, size, rows, columns)
    tile, gid = tile[order], gid[order]
    slot = torch.arange(len(tile), device=device) - (counts.cumsum(0) - counts)[tile]
    ids = torch.full((rows * columns, int(counts.max())), -1, dtype=torch.long, device=device)
    ids[tile, slot] = active[gid]
    return Tiles(ids, counts, size, rows, columns)


def pixel_grid(tiles, indices, dtype):
    axis = torch.arange(tiles.size, device=indices.device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    ox = (indices % tiles.columns) * tiles.size
    oy = (indices // tiles.columns) * tiles.size
    return torch.stack((ox[:, None] + xx.ravel(), oy[:, None] + yy.ravel()), -1)


def composite(projection, ids, pixels, exposure, mode, samples=5, score=None, color_transfer="encoded"):
    """Render a batch of pixel lists, padded splat IDs use -1."""
    center, conic, speed, _, opacity, color, _ = projection
    valid = ids >= 0
    idx = ids.clamp_min(0)
    delta = center[idx, None, :] - pixels[:, None, :, :]
    conic = conic[idx, None, :]
    speed = speed[idx, None, :]
    opacity_pixels = opacity[idx, None].expand(delta.shape[:-1])
    colors = decode_display(color, color_transfer)[idx]
    eps = 1 / 255

    if score is not None and opacity_pixels.requires_grad:
        # Receive each per-pixel gradient before summing across pixels.
        def accumulate(gradient):
            contribution = gradient.detach().square().sum(-1)
            score.scatter_add_(0, idx[valid], contribution[valid])
        opacity_pixels.register_hook(accumulate)

    def blend(kernel):
        raw_alpha = opacity_pixels * kernel
        alpha = torch.where(valid[:, :, None] & (raw_alpha >= eps), raw_alpha.clamp(max=0.999), 0)
        stay = 1 - alpha
        prefix = torch.cumprod(stay, dim=1)
        transmittance = torch.cat((torch.ones_like(prefix[:, :1]), prefix[:, :-1]), dim=1)
        weights = (alpha * transmittance).transpose(1, 2)
        return weights @ colors, 1 - prefix[:, -1]

    if mode == "sharp" or exposure == 0:
        rgb, coverage = blend(integrated_kernel(delta, conic, speed, 0.0))
    elif mode == "analytic":
        rgb, coverage = blend(integrated_kernel(delta, conic, speed, exposure))
    elif mode == "sampled" and samples >= 2:
        rgb, coverage = 0, 0
        for step in range(samples):
            shifted = delta + speed * (exposure * (step / (samples - 1) - 0.5))
            sub_rgb, sub_coverage = blend(integrated_kernel(shifted, conic, speed, 0.0))
            rgb = rgb + sub_rgb
            coverage = coverage + sub_coverage
        rgb, coverage = rgb / samples, coverage / samples
    else:
        raise ValueError("sampled rendering requires >=2 samples")
    return encode_display(rgb, color_transfer), coverage

def opacity_score_buffer(projection, camera, score):
    if score is not None and camera.antialias and projection[4].requires_grad:
        # The rasterizer sees compensated opacity. Apply the chain rule to
        # report sensitivity to the parameter's original unit opacity.
        output_score = score
        score = torch.zeros_like(output_score)
        squared_gain = opacity_compensation(projection[6].detach()).square()

        def scale_score(gradient):
            output_score.add_(score * squared_gain)
            return gradient

        projection[4].register_hook(scale_score)
    return score


def render(theta, camera, mode="analytic", samples=5, tile_size=8, score=None, work_budget=350_000,
           *, color_transfer="encoded", backend="torch", native_sh0=False, clamp_scales=True):
    proj = project(theta, camera, native_sh0=native_sh0, clamp_scales=clamp_scales)
    score = opacity_score_buffer(proj, camera, score)
    h, w = camera.height, camera.width
    exposure = 0.0 if mode == "sharp" else camera.exposure
    tiles = tile_lists(*proj[:4:2], proj[3], proj[6], exposure, h, w, tile_size, compact=backend == "cuda")
    if backend == "cuda":
        from .cuda_renderer import rasterize
        result = rasterize(proj, tiles, h, w, exposure, mode, samples, score, color_transfer)
        return replace(result, rgb=result.rgb.clamp(0, 1)) if native_sh0 else result
    if backend != "torch":
        raise ValueError(f"Unsupported renderer backend {backend}")
    order = torch.argsort(tiles.counts)
    lengths = tiles.counts[order].cpu().tolist()
    ntiles = len(order)
    pixel_count = tile_size**2
    rgb = theta.new_zeros((ntiles, pixel_count, 3))
    coverage = theta.new_zeros((ntiles, pixel_count))
    visible = torch.zeros(len(theta), device=theta.device, dtype=torch.bool)
    visible[tiles.ids[tiles.ids >= 0]] = True

    start = 0
    while start < ntiles and lengths[start] == 0:
        start += 1
    while start < ntiles:
        end = start + 1
        while end < ntiles and (end + 1 - start) * lengths[end] * pixel_count <= work_budget:
            end += 1
        indices = order[start:end]
        ids = tiles.ids[indices, :lengths[end - 1]]
        pixels = pixel_grid(tiles, indices, theta.dtype)
        color_tile, alpha_tile = composite(proj, ids, pixels, exposure, mode, samples, score, color_transfer)
        rgb[indices] = color_tile
        coverage[indices] = alpha_tile
        start = end

    def unstitch(field):
        trailing = field.shape[2:]
        tiled = field.reshape(tiles.rows, tiles.columns, tile_size, tile_size, *trailing)
        stitched = tiled.transpose(1, 2).reshape(tiles.rows * tile_size, tiles.columns * tile_size, *trailing)
        return stitched[:h, :w]

    rgb = unstitch(rgb)
    return Render(rgb.clamp(0, 1) if native_sh0 else rgb, unstitch(coverage), visible)
