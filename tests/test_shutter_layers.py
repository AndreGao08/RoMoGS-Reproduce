"""Check depth-sorted shutter samples against dense, untiled compositing."""
from types import SimpleNamespace

import pytest
import torch

from romo_gs.cuda_renderer import extension
from romo_gs.ode import ODEConfig
from romo_gs.shutter import _Layers, render_layers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA shutter compositor")


def dense_layers(packed, height, width):
    """Keep per-pixel peak adjoints for an independent opacity score."""
    layers, n, _ = packed.shape
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    dx = x - packed[..., 0, None, None]
    dy = y - packed[..., 1, None, None]
    xx, xy, yy = packed[..., 2:5, None, None].unbind(2)
    power = -.5 * (dx.square() * xx + 2 * dx * dy * xy + dy.square() * yy)
    peaks = packed[..., 7, None, None].expand(layers, n, height, width)
    raw = peaks * power.exp()
    z = packed[..., 5]
    alpha = torch.where((raw >= 1/255) & (z[..., None, None] > .02), raw.clamp_max(.999), 0.)
    order = z.argsort(dim=1, stable=True)
    index = order[..., None, None].expand_as(alpha)
    alpha = alpha.gather(1, index)
    t = (1 - alpha).cumprod(1)
    before = torch.cat([torch.ones_like(t[:, :1]), t[:, :-1]], 1)
    active = torch.where(before >= 1e-5, alpha, 0.)
    weights = torch.zeros_like(alpha).scatter(1, index, before * active)
    rgb = torch.einsum("lnhw,lnc->lhwc", weights, packed[..., 8:11])
    transmission = (1 - active).prod(1)
    numerator = torch.einsum("lnhw,ln->lhw", weights, z)
    state = torch.cat([rgb, transmission[..., None], numerator[..., None]], -1)
    return state, peaks, weights


@pytest.mark.parametrize("layers", [2, 4])
def test_layers_forward_backward_and_opacity_score(layers):
    height, width, n = 11, 19, 10
    rng = torch.Generator().manual_seed(166)
    p = torch.rand(layers, n, 11, generator=rng)
    p[..., :2] *= torch.tensor([width, height])
    p[..., 2:5] += .5
    p[..., 3] = .4 * (p[..., 3] - 1)
    p[..., 5] += 1
    p[..., 6] = 0
    # Two saturated splats exchange order. A third has support only at
    # the pixel where the first two already extinguish the ray.
    p[:, :3, :5] = torch.tensor([3., 4., 16., 0., 16.])
    p[:, :3, 5] = torch.tensor([.3, .4, .5])
    p[1::2, :2, 5] = torch.tensor([.4, .3])
    p[:, :3, 7] = 1.
    p[:, -2, 7] = .001  # Below the cutoff even at its center.
    p[:, -1, :5] = torch.tensor([14., height, 16., 0., 16.])  # Only padded lanes see it.
    p[:, -1, 7] = .8
    if layers == 4:
        p[2, :, 5] = 0  # Entire empty layer between nonempty layers.
    gain = .3 + .7 * torch.rand(layers, n, generator=rng)
    packed = p.flatten(0, 1).cuda().requires_grad_()
    with torch.no_grad():
        centers = packed[:, :2].contiguous()
        xx, xy, yy = packed[:, 2:5].unbind(-1)
        cov = torch.stack((yy, -xy, xx), -1) / (xx*yy - xy*xy)[:, None]
        depth = packed[:, 5].reshape(layers, n).contiguous()
        keys, ids = extension().swept_tiles(centers, centers, depth, cov, 0., height, width, 8, 5.)
        tiles = ((height+7)//8) * ((width+7)//8)
        edges = torch.arange(layers*tiles + 1, device="cuda") << 32
        offsets = torch.searchsorted(keys, edges, out_int32=True)
        assert torch.equal((keys >> 32) // tiles, ids // n)
        assert torch.all(keys.diff() >= 0)
        assert ids[:2].tolist() == [0, 1]
        assert ids[offsets[tiles]:offsets[tiles]+2].tolist() == [n+1, n]
    score = packed.new_full((n,), .125)
    observed = ids.new_zeros(n)
    observed[-2] = 1
    result = _Layers.apply(packed, ids, offsets, height, width, gain.cuda(), score, observed, True)
    ref = p.double().requires_grad_()
    target, peaks, weights = dense_layers(ref, height, width)
    torch.testing.assert_close(result.cpu(), target.float(), atol=1e-6, rtol=2e-6)
    probe = torch.randn(target.shape, generator=rng)
    grad, = torch.autograd.grad(result, packed, probe.cuda())
    # RGB-only mapping should skip depth storage and its reduction without
    # changing color, transmission or any of their gradients.
    compact = _Layers.apply(packed, ids, offsets, height, width, gain.cuda(), None, None, False)
    torch.testing.assert_close(compact, result[..., :4])
    projected, = torch.autograd.grad(compact, packed, probe[..., :4].cuda())
    reference, = torch.autograd.grad(target[..., :4], ref, probe[..., :4].double(), retain_graph=True)
    torch.testing.assert_close(projected.cpu(), reference.flatten(0, 1).float(), atol=6e-6, rtol=2e-5)
    expected, per_pixel = torch.autograd.grad(target, (ref, peaks), probe.double())
    torch.testing.assert_close(grad.cpu(), expected.flatten(0, 1).float(), atol=6e-6, rtol=2e-5)
    # Sum squared pixel sensitivities in each layer, then reduce through
    # the layer-specific opacity compensation, preserving earlier scores.
    expected_score = .125 + (per_pixel.square().sum((2, 3)) * gain.double().square()).sum(0)
    torch.testing.assert_close(score.cpu(), expected_score.float(), atol=3e-5, rtol=2e-5)
    seen = (weights > 0).any((0, 2, 3)).int()
    assert not seen[[2, -2, -1]].any()
    seen[-2] = 1
    assert torch.equal(observed.cpu(), seen)


def test_expected_depth_uses_joint_coverage_and_backpropagates():
    # One ray, two centered Gaussians. The red splat is clipped during
    # the first interval, in front in the second and behind in the last two.
    z = torch.tensor([[-.1, 1., 2., 3., 4.], [2., 2., 2., 2., 2.]], device="cuda", requires_grad=True)
    opacity = z.new_tensor([.75, .4], requires_grad=True)
    colors = z.new_tensor([[1., 0., 0.], [0., 0., 1.]])
    nodes = (z.new_zeros(2, 5, 2), z > .02, z, z.new_tensor([1., 0., 1.]).expand(2, 5, 3))
    camera = SimpleNamespace(height=1, width=1, antialias=False)
    result = render_layers(nodes, opacity, colors, camera, ODEConfig(),
                           "encoded", expected_depth=True)
    a, b = opacity.unbind()
    red = torch.stack((a*0, a, (1-b)*a, (1-b)*a))
    blue = torch.stack((b, (1-a)*b, b, b))
    red_z, blue_z = ((z[:, :-1] + z[:, 1:]) / 2).unbind()
    coverage = (red + blue).mean()
    depth = (red_z @ red + blue_z @ blue) / (red + blue).sum()
    torch.testing.assert_close(result.coverage.squeeze(), coverage)
    torch.testing.assert_close(result.rgb.squeeze(), torch.stack([red.mean(), a*0, blue.mean()]))
    torch.testing.assert_close(result.expected_depth.squeeze(), depth)
    actual = torch.autograd.grad(result.expected_depth.sum(), (z, opacity))
    expected = torch.autograd.grad(depth, (z, opacity))
    for g, ref in zip(actual, expected):
        assert ref.abs().sum() > 0
        torch.testing.assert_close(g, ref, atol=1e-6, rtol=1e-5)
    assert actual[0][0, 0] == 0


def test_empty_layers_have_unit_transmission_and_zero_gradients():
    height, width, layers = 9, 7, 4
    packed = torch.rand(8, 11, device="cuda", requires_grad=True)
    ids = torch.empty(0, dtype=torch.int32, device="cuda")
    offsets = ids.new_zeros(layers * 2 + 1)
    score, observed = packed.new_zeros(2), ids.new_zeros(2)
    result = _Layers.apply(packed, ids, offsets, height, width, packed.new_ones(layers, 2), score, observed, True)
    empty = packed.new_tensor([0., 0., 0., 1., 0.])
    torch.testing.assert_close(result, empty.expand(layers, height, width, 5))
    result.sum().backward()
    assert not packed.grad.any() and not score.any() and not observed.any()
