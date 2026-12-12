from dataclasses import replace

import pytest
import torch

from romo_gs.geometry import Camera
from romo_gs.stream_mapping import projection_graph
from romo_gs.time_shutter import TimeShutter, exposure_moments, temporal_slope


def test_temporal_slope_uses_both_axes_and_falls_back_for_clipping():
    centers = torch.tensor([[[1., 0.], [2., 1.], [3., 2.], [6., 3.], [9., 4.]]]).expand(2, 5, 2)
    conic = torch.tensor([[2., -.5, 1.]]).expand(2, 3)
    valid = torch.ones((2, 5), dtype=torch.bool)
    valid[1, -1] = False
    # Half-centroids differ by (4, 2). Multiply half of that by the inverse covariance.
    torch.testing.assert_close(temporal_slope(centers, valid, conic), torch.tensor([[3.5, 0.], [0., 0.]]))


def test_axial_motion_has_the_correct_time_average_even_at_zero_screen_displacement():
    z = torch.linspace(1., 3., 5, dtype=torch.float64)[None]
    xy = z.new_full((1, 5, 2), 5.)
    base = z.new_tensor([4., .5, 2.])
    cov = base / z[..., None].square() + z.new_tensor([.3, 0., .3])
    valid = torch.ones_like(z, dtype=torch.bool)
    center, depth, spread, _, _ = exposure_moments(xy, valid, z, cov)
    # Integral of (1+2t)^-2 over t in [0,1] is 1/3, not the midpoint value 1/4.
    torch.testing.assert_close(center, xy[:, 2])
    torch.testing.assert_close(depth, z[:, 2])
    torch.testing.assert_close(spread[0], base/3 + z.new_tensor([.3, 0., .3]))
    valid[:, :2] = False
    _, depth, spread, _, _ = exposure_moments(xy, valid, z, cov)
    torch.testing.assert_close(depth, z[:, 3])
    torch.testing.assert_close(spread[0], base/6 + z.new_tensor([.3, 0., .3]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_graph_restores_exposure_and_field_gradients_after_a_sharp_frame():
    zero = torch.zeros(3, device="cuda")
    shutter = TimeShutter().cuda()
    view = Camera(zero.new_tensor([70., 70., 13., 8.]), torch.eye(3, device="cuda"), zero,
                  zero, zero, .02, 17, 27, True)
    splats = dict(rays=zero.new_zeros((1, 3)), quats=zero.new_tensor([[1., 0., 0., 0.]]),
                  scales=zero.new_full((1, 3), .02).log(), opacities=zero.new_zeros(1),
                  rgb=zero.new_ones((1, 3)))
    for param in splats.values():
        param.requires_grad_()
    render = projection_graph(splats, 17, 27, shutter, zero.new_ones(()),
                              torch.eye(4, device="cuda")[None, :3], zero.new_zeros(1, dtype=torch.long))
    code = zero.new_zeros(16)
    code[0] = .1
    camera = zero.new_zeros(6, requires_grad=True), code.requires_grad_()
    with torch.no_grad():
        first = render(view, camera).clone()
        sharp = render(replace(view, exposure=0.), camera).clone()
    second = render(view, camera)
    assert first[8, 13, 0] < sharp[8, 13, 0]
    torch.testing.assert_close(second, first)
    second[8, 13, 0].backward()
    for grad in (code.grad, shutter.field[-1].weight.grad):
        assert torch.isfinite(grad).all() and grad.norm() > 0
