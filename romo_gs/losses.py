import torch
import torch.nn.functional as F


def ssim_kernel(reference):
    axis = torch.arange(-5, 6, device=reference.device, dtype=reference.dtype)
    kernel = (-axis.square() / (2 * 1.5**2)).exp()
    return kernel / kernel.sum()


def ssim_channels(prediction, target, *, center_derivative=False, moment_derivatives=False):
    # Gaussian-weighted 3DGS SSIM with a channelwise 11x11 window.
    a, b = prediction.permute(2, 0, 1), target.permute(2, 0, 1)
    kernel = ssim_kernel(a)
    weights = (kernel[:, None] * kernel[None, :]).expand(3, 1, 11, 11)
    moments = torch.stack((a, b, a * a, b * b, a * b))
    ma, mb, ea2, eb2, eab = F.conv2d(moments, weights, padding=5, groups=3).unbind(0)
    cov = eab - ma * mb
    var_a, var_b = ea2 - ma.square(), eb2 - mb.square()
    luminance_num, structure_num = 2 * ma * mb + 0.01**2, 2 * cov + 0.03**2
    luminance_den = ma.square() + mb.square() + 0.01**2
    structure_den = var_a.clamp_min(0) + var_b.clamp_min(0) + 0.03**2
    denominator = luminance_den * structure_den
    value = luminance_num * structure_num / denominator
    if moment_derivatives:
        # Derivatives with respect to the smoothed mean, second moment and
        # cross moment of the prediction. The target moments stay fixed.
        active = (var_a >= 0)
        mean = (2 * mb * (structure_num - luminance_num)
                - 2 * ma * value * (structure_den - luminance_den * active)) / denominator
        second = -value * luminance_den * active / denominator
        cross = 2 * luminance_num / denominator
        return value.permute(1, 2, 0), tuple(d.permute(1, 2, 0) for d in (mean, second, cross))
    if not center_derivative:
        return value.permute(1, 2, 0)

    # 3DGS-LM uses the center sample of each SSIM window to keep rays independent.
    variance_slope = (a - ma) * (var_a >= 0)
    numerator_slope = mb * structure_num + luminance_num * (b - mb)
    denominator_slope = ma * structure_den + luminance_den * variance_slope
    slope = (2 * kernel[5].square()) * (numerator_slope - value * denominator_slope) / denominator
    return value.permute(1, 2, 0), slope.permute(1, 2, 0)


def ssim_map(prediction, target):
    return ssim_channels(prediction, target).mean(-1)


def photometric(prediction, target):
    return 0.8 * (prediction - target).abs().mean() + 0.2 * (1 - ssim_map(prediction, target).mean())


def fused_photometric(prediction, target, reduction=1, *, ssim_weight=.2):
    """Shared NCHW training loss, optionally comparing coarser image structure."""
    from fused_ssim import fused_ssim

    if reduction > 1:
        prediction = F.avg_pool2d(prediction, reduction, ceil_mode=True)
        target = F.avg_pool2d(target, reduction, ceil_mode=True)
    return (1 - ssim_weight) * (prediction - target).abs().mean() + ssim_weight * (1 - fused_ssim(prediction, target))


def image_metrics(prediction, target):
    return {
        "psnr": float(-10 * torch.log10((prediction - target).square().mean().clamp_min(1e-12))),
        "ssim": float(ssim_map(prediction, target).mean()),
    }


def log_response(rgb):
    gray = rgb.mean(-1)[None, None]
    x = torch.arange(-3, 4, device=rgb.device, dtype=rgb.dtype)
    r2 = x.square()[:, None] + x.square()[None, :]
    weights = (r2 - 2) * (-r2 / 2).exp()
    weights = weights - weights.mean()
    return F.conv2d(F.pad(gray, (3, 3, 3, 3), mode="replicate"), weights[None, None])[0, 0].abs()
