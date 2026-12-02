"""Huber IRLS, damped normal equations and PCG for a local Gaussian block."""
import torch

from .geometry import project
from .render import composite, pixel_grid, render, tile_lists


def pcg(operator, rhs, diagonal, iterations=16):
    value = torch.zeros_like(rhs)
    residual = rhs.clone()
    z = residual / diagonal
    direction = z
    rz = residual.dot(z)
    eps = torch.finfo(rhs.dtype).tiny
    for _ in range(iterations):
        product = operator(direction)
        alpha = rz / direction.dot(product).clamp_min(eps)
        value = value + alpha * direction
        residual = residual - alpha * product
        z = residual / diagonal
        new_rz = residual.dot(z)
        direction = z + (new_rz / rz.clamp_min(eps)) * direction
        rz = new_rz
    return value


def huber(residual, delta=0.1):
    absolute = residual.abs()
    return torch.where(absolute <= delta, residual.square() / 2, delta * (absolute - delta / 2))


def lm_step(theta, camera, target, mode, samples, count, generator, tile_size=8, *,
            color_transfer="encoded", backend="torch", native_sh0=False):
    """Select a local splat block, build its exact subsampled Jacobian, then refine."""
    if count <= 0:
        return theta, False
    with torch.no_grad():
        exposure = 0.0 if mode == "sharp" else camera.exposure
        proj = project(theta, camera, native_sh0=native_sh0)
        tiles = tile_lists(proj[0], proj[2], proj[3], proj[6], exposure,
                           camera.height, camera.width, tile_size)
        eligible = (tiles.counts > 0).nonzero().flatten()
        if not len(eligible):
            return theta, False
        # Rotate through the image over time. Render all splats in the sampled tiles.
        chosen = eligible[torch.randperm(len(eligible), device=theta.device, generator=generator)[:3]]
        ids = tiles.ids[chosen, :int(tiles.counts[chosen].max())]
        pixels = pixel_grid(tiles, chosen, theta.dtype)[:, ::2]
        coords = pixels.long()
        in_frame = ((coords[..., 0] < camera.width) & (coords[..., 1] < camera.height))
        coords = coords[in_frame]
        expected = target[coords[:, 1], coords[:, 0]]
        if not len(expected):
            return theta, False
        pool = ids[ids >= 0].unique()
        selected = pool[torch.randperm(len(pool), device=theta.device, generator=generator)[:count]]
        used, inverse = ids.clamp_min(0).unique(return_inverse=True)
        local = theta[used]
        slots = torch.searchsorted(used, selected)
        ids = torch.where(ids >= 0, inverse, -1)
        x0 = local[slots].flatten()

    def residual_at(value):
        updated = local.index_copy(0, slots, value.reshape(-1, theta.shape[1]))
        image, _ = composite(project(updated, camera, native_sh0=native_sh0), ids, pixels, exposure, mode, samples,
                             color_transfer=color_transfer)
        if native_sh0:
            image = image.clamp(0, 1)
        return (image[in_frame] - expected).flatten()

    residual = residual_at(x0)
    jacobian = torch.func.jacfwd(residual_at)(x0)
    weights = (0.1 / residual.abs().clamp_min(0.1)).sqrt()
    matrix = jacobian * weights[:, None]
    diagonal = matrix.square().sum(0)
    floor = torch.maximum(diagonal.max() * 1e-7, diagonal.new_tensor(1e-8))
    diagonal = diagonal.clamp_min(floor)
    damping = (1e-3 * diagonal.max()).clamp_min(1e-6)
    rhs = -(matrix.T @ (residual * weights))
    base_loss = huber(residual).sum()
    with torch.no_grad():
        for _ in range(3):
            update = pcg(lambda p: matrix.T @ (matrix @ p) + damping * diagonal * p,
                         rhs, diagonal * (1 + damping))
            update = update.reshape(-1, theta.shape[1])
            # The visibility/order is fixed while linearizing. Limit displacement
            # and confirm an accepted block against the rerasterized full image.
            limits = theta.new_tensor([0.025] * 3 + [0.20] * 3 + [0.15] * 3 + [0.30] * 4)
            trial = (x0 + update.clamp(-limits, limits).flatten()).detach()
            if torch.isfinite(trial).all() and huber(residual_at(trial)).sum() < base_loss:
                updated = theta.index_copy(0, selected, trial.reshape(-1, theta.shape[1]))
                before = render(theta, camera, mode, samples, tile_size, color_transfer=color_transfer,
                                backend=backend, native_sh0=native_sh0).rgb
                after = render(updated, camera, mode, samples, tile_size, color_transfer=color_transfer,
                               backend=backend, native_sh0=native_sh0).rgb
                if huber(after - target).mean() < huber(before - target).mean():
                    return updated, True
            damping = damping * 4
    return theta, False
