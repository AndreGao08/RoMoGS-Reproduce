"""Five independent camera projections share one Gaussian basis and its adjoint."""
import pytest
import torch

from romo_gs.cuda_renderer import project_shutter_nodes
from romo_gs.geometry import Camera, basis_from_quaternion, project_parameters, so3_exp


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")


def test_axial_motion_changes_footprint_with_stationary_pixel():
    means = torch.tensor([[0., 0., 2.]], device="cuda")
    quats = means.new_tensor([[1., 0., 0., 0.]])
    scales = means.new_tensor([[.01, .03, .02]])
    rotations = torch.eye(3, device="cuda").expand(5, -1, -1)
    centers = means.new_zeros(5, 3)
    centers[:, 2] = means.new_tensor([-1., -.5, 0., .5, 1.])
    k = means.new_tensor([500., 400., 300., 200.])
    pixels, valid, z, cov = project_shutter_nodes(
        means, quats, scales, rotations, centers, k, 400, 600)
    assert valid.all()
    torch.testing.assert_close(pixels, k[2:].expand(1, 5, 2))
    torch.testing.assert_close(z, 2 - centers[None, :, 2])
    torch.testing.assert_close(cov[..., 0], .3 + (5 / z).square())
    torch.testing.assert_close(cov[..., 1], torch.zeros_like(z))
    torch.testing.assert_close(cov[..., 2], .3 + (12 / z).square())


def test_shutter_projection_and_vjp_against_five_independent_views():
    rng = torch.Generator(device="cuda").manual_seed(143)

    def randn(*size):
        return torch.randn(*size, device="cuda", generator=rng)

    n = 263  # Include a partial CUDA block and points beyond both EWA clamp boundaries.
    means = .8 * randn(n, 3)
    means[:, 2] = 1 + means[:, 2].abs()
    means[:3] = means.new_tensor([[0., 0., -.5], [.01, .02, .09], [-.04, .04, .21]])
    quats = randn(n, 4)
    scales = .003 + .01 * randn(n, 3).sigmoid()
    scales[:3] *= .1
    rotations = so3_exp(.05 * randn(5, 3))
    centers = randn(5, 3) * .006
    centers[:, 2] = means.new_tensor([-.17, 0., .05, .13, .2])
    k = means.new_tensor([470., 489., 300.1, 198.2])
    inputs = tuple(x.requires_grad_() for x in (means, quats, scales, rotations, centers))
    pixels, valid, depth, cov = project_shutter_nodes(
        means, quats, scales, rotations, centers, k, 400, 600)

    means, quats, scales, rotations, centers = (x.double() for x in inputs)
    basis = basis_from_quaternion(quats, scales)
    zero = means.new_zeros(3)
    reference = []
    for rotation, center in zip(rotations, centers):
        camera = Camera(k, rotation, center, zero, zero, .02, 400, 600)
        xy, _, _, z, _, _, footprint = project_parameters(means, basis, None, None, camera)
        keep = z > .02
        reference.append((xy * keep[:, None], torch.where(keep, z, z.detach()), footprint * keep[:, None]))
    ref = tuple(torch.stack(items, 1) for items in zip(*reference))
    assert torch.equal(valid, ref[1] > .02)
    assert not valid[0].any() and valid[1].sum() == 3 and valid[2].sum() == 4
    out = (pixels, depth, cov)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b.float(), atol=1e-4, rtol=3e-6)
    # Mixed adjoints, then each channel alone, including absent camera-space depth gradients.
    weights = [randn(*x.shape) * scale for x, scale in zip(ref, (.001, 1., .01))]
    for subset in ((0, 1, 2), (0,), (1,), (2,)):
        def vjp(values):
            loss = sum((values[j] * weights[j]).sum() for j in subset)
            return torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)

        for actual, expected in zip(vjp(out), vjp(ref)):
            if expected is None:
                assert not actual.count_nonzero()
            else:
                torch.testing.assert_close(actual, expected, atol=3e-4, rtol=2e-4)


def test_empty_shutter_projection():
    shapes = [(0, 3), (0, 4), (0, 3), (5, 3, 3), (5, 3)]
    inputs = [torch.zeros(shape, device="cuda", requires_grad=True) for shape in shapes]
    means, quats, scales, rotations, centers = inputs
    pixels, valid, z, cov = project_shutter_nodes(
        means, quats, scales, rotations, centers, means.new_ones(4), 8, 8)
    assert pixels.shape == (0, 5, 2) and valid.shape == z.shape == (0, 5) and cov.shape == (0, 5, 3)
    assert all(not v.count_nonzero() for v in torch.autograd.grad(cov.sum(), inputs))
