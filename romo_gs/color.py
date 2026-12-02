"""Standard sRGB transfer for mixing scene radiance before display encoding."""
import torch


def srgb_to_linear(value):
    return torch.where(value <= 0.04045, value / 12.92,
                       ((value.clamp_min(0) + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(value):
    # torch.where evaluates both branches, including the zero-light pixels.
    safe = value.clamp_min(0.0031308)
    return torch.where(value <= 0.0031308, 12.92 * value, 1.055 * safe.pow(1 / 2.4) - 0.055)


def decode_display(value, transfer):
    if transfer == "gamma22":
        return value.clamp_min(0).pow(2.2)
    return srgb_to_linear(value) if transfer == "srgb" else value


def encode_display(value, transfer):
    if transfer == "gamma22":
        # The limiting slope of the ideal power law is unbounded at zero.
        # Continue linearly over a sub-quantization radiance interval.
        floor = 1e-8
        return torch.where(value > floor, value.clamp_min(floor).pow(1 / 2.2),
                           value * floor**(1 / 2.2 - 1))
    return linear_to_srgb(value) if transfer == "srgb" else value


def transfer_slope(value, transfer):
    if transfer == "gamma22":
        floor = 1e-8
        return torch.where(value > floor, value.clamp_min(floor).pow(1 / 2.2 - 1) / 2.2,
                           floor**(1 / 2.2 - 1))
    if transfer == "srgb":
        return torch.where(value <= 0.0031308, 12.92,
                           (1.055 / 2.4) * value.clamp_min(0.0031308).pow(1 / 2.4 - 1))
    return 1.0
