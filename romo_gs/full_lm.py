"""Matrix-free diagonally damped LM over every active Gaussian."""
import torch
from torch.nn import functional as F

from .color import decode_display, encode_display, transfer_slope
from .cuda_renderer import compact_tile_indices, extension, sample_offsets, shift_packed
from .geometry import project
from .lm import huber, pcg
from .losses import ssim_channels, ssim_kernel
from .render import MOTION_TOLERANCE, render, tile_lists


def pack(projection, exposure, color_transfer):
    mean, conic, speed, _, alpha, color, _ = projection
    radiance = decode_display(color, color_transfer)
    return torch.cat((mean, conic, speed * exposure, alpha[:, None], radiance), dim=-1)


class Linearization:
    """With camera frozen, each projected splat depends on only one parameter row."""
    def __init__(self, theta, camera, mode, color_transfer, tile_size=8, *,
                 native_sh0=False, clamp_scales=True, samples=5):
        exposure = camera.exposure if mode != "sharp" else 0.0
        proj = project(theta, camera, native_sh0=native_sh0, clamp_scales=clamp_scales)
        tiles = tile_lists(proj[0], proj[2], proj[3], proj[6], exposure,
                           camera.height, camera.width, tile_size, compact=True)
        self.packed = pack(proj, exposure, color_transfer)
        self.ids, self.offsets = compact_tile_indices(tiles)
        self.args = (camera.height, camera.width, tile_size,
                     MOTION_TOLERANCE * exposure**2, mode == "analytic" and exposure > 0)
        self.ext = extension()
        self.nodes = sample_offsets(samples) if mode == "sampled" else ()
        if self.nodes:
            self.sampled_packed = tuple(shift_packed(self.packed, offset) for offset in self.nodes)
            renders = [self.ext.forward(p, self.ids, self.offsets, *self.args) for p in self.sampled_packed]
            states, lasts = zip(*renders)
            self.state, self.last = torch.stack(states), torch.stack(lasts)
            radiance = sum(state[..., :3] for state in states) / len(self.nodes)
        else:
            self.state, self.last = self.ext.forward(self.packed, self.ids, self.offsets, *self.args)
            radiance = self.state[..., :3]
        self.color = encode_display(radiance, color_transfer)
        self.transfer_jacobian = transfer_slope(radiance, color_transfer)
        if native_sh0:
            self.transfer_jacobian = self.transfer_jacobian * ((self.color >= 0) & (self.color <= 1))
            self.color = self.color.clamp(0, 1)

        def projected(offset):
            proj = project(theta + offset, camera, native_sh0=native_sh0, clamp_scales=clamp_scales)
            return pack(proj, exposure, color_transfer)

        # A 13-dimensional shared offset probes each independent Gaussian
        # block simultaneously. No image-sized dense Jacobian is formed.
        self.camera_jacobian = torch.func.jacfwd(projected)(theta.new_zeros(theta.shape[1])).contiguous()
        self.empty = theta.new_empty(0)

    def jvp(self, value):
        tangent = torch.bmm(self.camera_jacobian, value.unsqueeze(-1)).squeeze(-1).contiguous()
        if self.nodes:
            jv = sum(self.ext.jvp(p, shift_packed(tangent, offset), self.ids, self.offsets, *self.args)
                     for offset, p in zip(self.nodes, self.sampled_packed)) / len(self.nodes)
        else:
            jv = self.ext.jvp(self.packed, tangent, self.ids, self.offsets, *self.args)
        return self.transfer_jacobian * jv

    def vjp(self, value):
        gradient = torch.cat((value * self.transfer_jacobian, torch.zeros_like(value[..., :1])), -1).contiguous()
        if self.nodes:
            output = 0
            for offset, p, state, last in zip(self.nodes, self.sampled_packed, self.state, self.last):
                shifted = self.ext.backward(p, self.ids, self.offsets, state, last, gradient, self.empty, *self.args)
                output = output + torch.cat((shifted[:, :5], offset * shifted[:, :2], shifted[:, 7:]), -1)
            output = output / len(self.nodes)
        else:
            output = self.ext.backward(self.packed, self.ids, self.offsets, self.state, self.last,
                                       gradient, self.empty, *self.args)
        return torch.bmm(self.camera_jacobian.transpose(-1, -2), output.unsqueeze(-1)).squeeze(-1)

    def diagonal(self, weights):
        weights = (weights * self.transfer_jacobian**2).contiguous()
        if self.nodes:
            return self.ext.sampled_diagonal(self.packed, self.camera_jacobian, self.ids, self.offsets,
                                             self.state, self.last, weights, self.packed.new_tensor(self.nodes),
                                             *self.args[:3])
        return self.ext.diagonal(self.packed, self.camera_jacobian, self.ids, self.offsets,
                                 self.state, self.last, weights, *self.args)


def photometric_terms(prediction, target, *, derivatives=False, huber_rgb=False):
    error = prediction - target
    if derivatives:
        similarity, ssim_slope = ssim_channels(prediction, target, center_derivative=True)
    else:
        similarity = ssim_channels(prediction, target)
    squared_absolute = huber(error) if huber_rgb else 0.8 * error.abs()
    squared_structure = 0.2 * (1 - similarity).clamp_min(0)
    squared = (squared_absolute, squared_structure)
    residuals = tuple(term.sqrt() for term in squared)
    if not derivatives:
        return residuals
    absolute_slope = error.clamp(-0.1, 0.1) if huber_rgb else 0.8 * error.sign()
    slopes = tuple(torch.where(term > 1e-8, slope / (2 * residual.clamp_min(1e-4)), 0)
                   for term, slope, residual in zip(squared, (absolute_slope, -0.2 * ssim_slope), residuals))
    return residuals, slopes


class SpatialSSIM:
    """Jacobian products for sqrt(0.2 * DSSIM) through the entire SSIM window."""

    def __init__(self, prediction, target):
        similarity, moments = ssim_channels(prediction, target, moment_derivatives=True)
        squared = 0.2 * (1 - similarity).clamp_min(0)
        self.residual = squared.sqrt()
        scale = torch.where(squared > 1e-8, -0.1 / self.residual.clamp_min(1e-4), 0)
        self.coefficients = torch.stack(tuple(scale * moment for moment in moments))
        self.factors = torch.stack((torch.ones_like(prediction), 2 * prediction, target))
        kernel = ssim_kernel(prediction)
        self.horizontal = kernel.reshape(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous()
        self.vertical = self.horizontal.transpose(-1, -2).contiguous()

    def smooth(self, values):
        values = values.permute(0, 3, 1, 2)
        values = F.conv2d(values, self.horizontal, padding=(0, 5), groups=3)
        values = F.conv2d(values, self.vertical, padding=(5, 0), groups=3)
        return values.permute(0, 2, 3, 1)

    def jvp(self, direction):
        return (self.coefficients * self.smooth(self.factors * direction)).sum(dim=0)

    def vjp(self, direction):
        return (self.factors * self.smooth(self.coefficients * direction)).sum(dim=0)

    def gaussian_diagonal(self, image_vjp, generator, probes=8):
        # E[(J^T z)^2] = diag(J^T J) for independent Rademacher z.
        # This retains cross-pixel contributions without materializing J.
        diagonal = 0
        for _ in range(probes):
            sign = self.residual.new_empty(self.residual.shape).bernoulli_(0.5, generator=generator)
            sign.mul_(2).sub_(1)
            diagonal = diagonal + image_vjp(self.vjp(sign)).square()
        return diagonal / probes


def spatial_residual_linearization(prediction, target):
    error = prediction - target
    color = huber(error).sqrt()
    slope = torch.where(color > 1e-4, error.clamp(-0.1, 0.1) / (2 * color.clamp_min(1e-4)), 0)
    structure = SpatialSSIM(prediction, target)
    gradient = color * slope + structure.vjp(structure.residual)
    return gradient, slope.square(), residual_cost((color, structure.residual), "huber_ssim"), structure


def residual_linearization(prediction, target, residual_kind):
    if residual_kind != "rgb":
        huber_rgb = residual_kind == "huber_ssim"
        residuals, slopes = photometric_terms(prediction, target, derivatives=True, huber_rgb=huber_rgb)
        weights = (1.0,) * len(residuals) if huber_rgb else tuple(0.1 / r.clamp_min(0.1) for r in residuals)
        # The two residuals of each channel share the same image Jacobian.
        # Collapse J_r^T W r and J_r^T W J_r in image space before rasterization.
        gradient = sum(w * r * slope for w, r, slope in zip(weights, residuals, slopes))
        curvature = sum(w * slope.square() for w, slope in zip(weights, slopes))
    else:
        residual = prediction - target
        residuals = (residual,)
        curvature = 0.1 / residual.abs().clamp_min(0.1)
        gradient = curvature * residual
    return gradient, curvature, residual_cost(residuals, residual_kind)


def residual_cost(residuals, residual_kind):
    if residual_kind in ("huber_ssim", "huber_ssim_spatial"):
        return sum(r.square().sum() / 2 for r in residuals)
    return sum(huber(r).sum() for r in residuals)


def full_lm_step(theta, camera, target, mode, color_transfer, cg_iterations, *, native_sh0=False,
                 clamp_scales=True, residual_kind="rgb", average_pixels=False, samples=5,
                 backtrack=None):
    return full_lm_multiview(theta, [(camera, target)], mode, color_transfer, cg_iterations,
                             native_sh0=native_sh0, clamp_scales=clamp_scales,
                             residual_kind=residual_kind, average_pixels=average_pixels, samples=samples,
                             backtrack=backtrack)


@torch.no_grad()
def full_lm_multiview(theta, cameras_and_targets, mode, color_transfer, cg_iterations, *, native_sh0=False,
                      clamp_scales=True, residual_kind="rgb", average_pixels=False, samples=5,
                      backtrack=None):
    shape = theta.shape
    view_count = len(cameras_and_targets)
    weights_and_gradients = []
    systems = []
    structures = []
    base = 0
    spatial = residual_kind == "huber_ssim_spatial"
    robust_color = residual_kind in ("huber_ssim", "huber_ssim_spatial")
    if spatial:
        generator = torch.Generator(device=theta.device).manual_seed(97713)
    if backtrack is None:
        backtrack = average_pixels
    trial_steps = (1.0, 0.5, 0.25) if backtrack else (1.0,)
    normalizers = [view_count * (target.numel() if average_pixels else 1) for _, target in cameras_and_targets]
    for (camera, target), normalizer in zip(cameras_and_targets, normalizers):
        system = Linearization(theta, camera, mode, color_transfer,
                               native_sh0=native_sh0, clamp_scales=clamp_scales, samples=samples)
        if spatial:
            rhs, weights, loss, structure = spatial_residual_linearization(system.color, target)
            structures.append(structure)
        else:
            rhs, weights, loss = residual_linearization(system.color, target, residual_kind)
        systems.append(system)
        weights_and_gradients.append((weights / normalizer, rhs / normalizer))
        base = base + loss / normalizer
    gradient = sum(system.vjp(rhs)
                   for system, (_, rhs) in zip(systems, weights_and_gradients)).flatten()
    diagonal = sum(system.diagonal(weights)
                   for system, (weights, _) in zip(systems, weights_and_gradients)).flatten()
    if spatial:
        diagonal = diagonal + sum(structure.gaussian_diagonal(system.vjp, generator) / norm
                                  for structure, system, norm in zip(structures, systems, normalizers)).flatten()
    maximum = diagonal.max()
    floor = (maximum * 1e-8).clamp_min(1e-10)
    diagonal = diagonal.clamp_min(floor)
    damping = (1e-3 * maximum).clamp_min(1e-6)

    def normal_product(direction):
        vector = direction.reshape(shape)
        result = 0
        for index, (system, (weights, _)) in enumerate(zip(systems, weights_and_gradients)):
            change = system.jvp(vector)
            right = weights * change
            if spatial:
                structure = structures[index]
                right = right + structure.vjp(structure.jvp(change)) / normalizers[index]
            result = result + system.vjp(right)
        return result.flatten()

    retry = 2.0
    for _ in range(3):
        update = pcg(lambda v: normal_product(v) + damping * diagonal * v,
                     -gradient, (1 + damping) * diagonal, iterations=cg_iterations)
        # A single linearization holds tile order and visibility fixed. Bound
        # large trial steps and evaluate the real rendered objective.
        limit = theta.new_tensor([0.025] * 3 + [0.20] * 3 + [0.15] * 3 + [0.30] * 4)
        update = update.reshape(shape).clamp(-limit, limit).flatten()
        linear_change = -gradient.dot(update)
        quadratic_change = 0.5 * update.dot(normal_product(update))
        for step in trial_steps:
            model_change = step * (linear_change - step * quadratic_change)
            if not torch.isfinite(model_change) or model_change <= 0:
                continue
            trial = theta + step * update.reshape(shape)
            trial_loss = 0
            for (camera, target), normalizer in zip(cameras_and_targets, normalizers):
                prediction = render(trial, camera, mode, samples=samples, color_transfer=color_transfer, backend="cuda",
                                    native_sh0=native_sh0, clamp_scales=clamp_scales).rgb
                residuals = ((prediction - target,) if residual_kind == "rgb" else
                             photometric_terms(prediction, target, huber_rgb=robust_color))
                trial_loss = trial_loss + residual_cost(residuals, residual_kind) / normalizer
            ratio = (base - trial_loss) / model_change
            if torch.isfinite(ratio) and ratio > 0:
                return trial, True
        damping = damping * retry
        retry *= 2
    return theta, False
