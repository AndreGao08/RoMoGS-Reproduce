"""Motion along the optical axis and changing occlusion require time-varying depth."""

import pytest
import torch

from romo_gs.geometry import Camera, so3_exp
from romo_gs.ode import ODEConfig
from romo_gs.shutter import render_ode, shutter_moments


def test_axial_moment_is_exact_for_inverse_square_footprints():
    z = torch.tensor([[1., 2., 3., 4., 5.]], dtype=torch.float64, requires_grad=True)

    def moments(depth):
        # A static screen center still has a time-varying projected covariance.
        cov = depth.new_tensor([25., 2., 9.]) / depth.square()[..., None] + depth.new_tensor([.3, 0., .3])
        return shutter_moments(depth.new_zeros(1, 5, 2), depth > .02, depth, cov, True)

    result = moments(z)
    expected = z.new_tensor([25., 2., 9.]) / (z[:, :-1]*z[:, 1:])[..., None] + z.new_tensor([.3, 0., .3])
    torch.testing.assert_close(result[2], expected)
    for forward, reverse in zip(result, moments(z.flip(1))):
        torch.testing.assert_close(forward, reverse.flip(1))
    assert torch.autograd.gradcheck(moments, z)


def render_probe(axial, midpoint, displacement=.7):
    xyz = torch.tensor([[0., 0., 1.]] if axial else [[.15, 0., 2.], [-.15, 0., 2.]], device="cuda")
    color = xyz.new_tensor([[1, 0, 0], [0, 0, 1]])[:len(xyz)]
    times = torch.linspace(-.5, .5, 5, device="cuda")
    angles, centers = xyz.new_zeros(5, 3), xyz.new_zeros(5, 3)
    if axial:
        centers[:, 2] = displacement*times
    else:
        angles[:, 1] = .4*times
    centers.requires_grad_()
    rotations = so3_exp(angles)
    view = Camera(xyz.new_tensor([70., 70., 13., 8.]), rotations[2], centers[2], centers[2], angles[2],
                  .02, 17, 27, True)
    image, pixels = render_ode(xyz, xyz.new_tensor([1, 0, 0, 0]).expand(len(xyz), -1),
                               torch.full_like(xyz, .03 if axial else .3), xyz.new_full((len(xyz),), .8),
                               color, (rotations, centers), view, ODEConfig(ode_midpoint=midpoint),
                               "encoded", expected_depth=True)
    col = 16 if axial else 13
    return image.rgb[8, col], image.expected_depth[8, col], pixels, centers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ODE shutter")
def test_pure_axial_translation_changes_alpha_without_pixel_motion():
    z = 1. - .7*torch.linspace(-.5, .5, 10001)
    variance = (70*.03/z).square()
    alpha = .8 * variance / (variance + .3) * (-4.5 / (variance + .3)).exp()
    ref_depth = (alpha @ z) / alpha.sum()
    old, old_depth, _, _ = render_probe(True, True)
    rgb, depth, pixels, centers = render_probe(True, False)
    assert pixels.diff(dim=1).abs().max() == 0
    assert abs(float(rgb[0]) - alpha.mean()) < .002 < abs(float(old[0]) - alpha.mean())
    assert abs(float(depth) - ref_depth) < .005 < abs(float(old_depth) - ref_depth)
    grad, = torch.autograd.grad(rgb[0], centers)
    assert torch.isfinite(grad).all() and (grad[[0, 4], 2].abs() > 1e-5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ODE shutter")
def test_symmetric_yaw_swaps_front_and_back_at_half_exposure():
    # Mirror symmetry requires equal red and blue at the principal point.
    old, _, _, _ = render_probe(False, True)
    rgb, _, _, _ = render_probe(False, False)
    assert abs(old[0] - old[2]) > .3
    assert rgb[0] > .4
    torch.testing.assert_close(rgb[0], rgb[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ODE shutter")
def test_stationary_exposure_preserves_a_sharp_gaussian():
    # Identical shutter poses should neither quadruple the opacity nor broaden the footprint.
    rgb, depth, _, _ = render_probe(True, False, displacement=0.)
    variance = (70*.03)**2
    expected = .8 * variance / (variance + .3) * torch.exp(rgb.new_tensor(-4.5 / (variance + .3)))
    torch.testing.assert_close(rgb, torch.stack((expected, expected*0, expected*0)))
    torch.testing.assert_close(depth, depth.new_tensor(1.))
