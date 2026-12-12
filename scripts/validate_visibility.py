"""CPU visibility counterexamples on the central row of a pinhole camera.

Static isotropic 3D Gaussians, linear RGB (red and cyan), black background,
uniform exposure, no raster cutoffs. The idealized midpoint method gets the
exact moving centers, freezes covariance and depth, then composites mean
alphas once. Compare this with the old early/late split, a shared moving
ellipse and four independent shapes. All errors are synthetic.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from romo_gs.geometry import opacity_compensation
from romo_gs.shutter import shutter_moments
from romo_gs.time_shutter import exposure_moments, temporal_moments, temporal_slope


# (world x, z, standard deviation) in metres, followed by total camera
# translation (x, z) in metres and yaw in radians. All y coordinates are zero.
PAIR = [(0., 2., .08), (0., 3., .08)]
SCENES = {
    "static": (PAIR, (0., 0., 0.)),
    "axial": ([(0., 2., .12)], (0., 2., 0.)),
    "axial_edge": ([(.36, 2., .06), (.54, 3., .06)], (0., 1., 0.)),
    "covarying": (PAIR, (.5, 0., 0.)),
    "order_flip": ([(-.11, 2., .18), (.11, 2.004, .18)], (0., 0., .2)),
}


def project(scene, t):
    """Pinhole Jacobian for a sphere on y=0 gives diagonal EWA covariance."""
    points, (dx, dz, yaw) = SCENES[scene]
    x, z, sigma = t.new_tensor(points).T.unsqueeze(-1)
    c, s = (yaw*t).cos(), (yaw*t).sin()
    x, z = x - dx*t, z - dz*t
    x, z = c*x - s*z, s*x + c*z
    u = x/z
    var = (100*sigma/z).square()  # focal length 100 pixels
    zero = torch.zeros_like(z)
    cov = torch.stack((var*(1 + u.square()) + .3, zero, var + .3), -1)
    return torch.stack((100*u, zero), -1), z > .02, z, cov


def alpha(row, x, precision, gain):
    delta = row - x[..., None]
    return .85 * gain[..., None] * torch.exp(-.5 * precision[..., None] * delta.square())


def dual_alpha(row, pixels, valid, xy, conic, a):
    """Approximate the two half-exposures while preserving the online mean alpha."""
    slope = temporal_slope(pixels, valid, conic)
    offsets = torch.stack((row, torch.zeros_like(row)), -1) - xy[:, None]
    q = (offsets * slope[:, None]).sum(-1).clamp(-1, 1)
    d = torch.minimum(a, .999-a) * q
    return torch.stack((a-d, a+d), 1)


def compose(a, z):
    """Sort the two layers by camera depth independently at each time."""
    red = a[0]
    cyan = torch.zeros_like(red)
    if len(a) == 2:
        first = (z[0] <= z[1])[..., None]
        red = a[0] * torch.where(first, 1., 1. - a[1])
        cyan = a[1] * torch.where(first, 1. - a[0], 1.)
    return torch.stack((red, cyan, cyan), -1).mean(0)


def diagnose(scene, samples=4096):
    t = (torch.arange(samples, dtype=torch.float64) + .5) / samples - .5
    row = torch.arange(-32, 33, dtype=t.dtype)
    pixels, _, z, cov = project(scene, t)
    nodes = project(scene, torch.linspace(-.5, .5, 5, dtype=t.dtype))
    mid_z, mid_cov = nodes[2][:, 2:3], nodes[3][:, 2:3]
    exact = alpha(row, pixels[..., 0], 1/cov[..., 0], opacity_compensation(cov))
    frozen = alpha(row, pixels[..., 0], 1/mid_cov[..., 0], opacity_compensation(mid_cov))
    reference = compose(exact, z)
    images = {
        "midpoint": compose(frozen.mean(1, keepdim=True), mid_z),
        "fixed_order_only": compose(exact, mid_z),
        "mean_alpha_fixed_order": compose(exact.mean(1, keepdim=True), mid_z),
    }
    for name, moments in (("single_transmission", exposure_moments(*nodes)),
                          ("temporal", temporal_moments(*nodes)),
                          ("four_intervals", shutter_moments(*nodes, True))):
        xy, depth, _, conic, gain = moments
        a = alpha(row, xy[..., 0], conic[..., 0], gain)
        images[name] = compose(a.reshape(len(a), -1, len(row)), depth.reshape(len(a), -1))
        if name == "four_intervals":
            images["shared_four"] = compose(a, depth.mean(1, keepdim=True))
        if name == "single_transmission":
            halves = dual_alpha(row, nodes[0], nodes[1], xy, conic, a)
            images["dual_transmission"] = compose(halves, depth[:, None])

    errors = {k: (v - reference).abs().mean().item() for k, v in images.items()}
    result = {"rgb_mae": errors}
    if len(z) == 2:
        flipped = (z[0] <= z[1]) != (mid_z[0] <= mid_z[1])
        result["reversed_fraction"] = flipped.double().mean().item()
        a, b = exact
        result["alpha_cov_at_center"] = ((a*b).mean(0) - a.mean(0)*b.mean(0))[len(row)//2].item()
    else:
        result["variance_px2_start_end"] = nodes[3][0, [0, -1], 0].tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("use at least two reference samples")
    torch.set_num_threads(1)
    print(json.dumps(dict(samples=args.samples, scenes={s: diagnose(s, args.samples) for s in SCENES}), indent=2))
