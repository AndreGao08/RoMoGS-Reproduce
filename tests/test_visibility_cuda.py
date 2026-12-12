"""Early and late transmission or four intervals in one sorted CUDA traversal."""
import pytest
import torch

from romo_gs.cuda_renderer import _Visibility, extension


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA visibility")


def reference(rows, height, width):
    """Independent front-to-back alpha compositing of two virtual views."""
    y, x = torch.meshgrid(torch.arange(height, device=rows.device),
                          torch.arange(width, device=rows.device), indexing="ij")
    t = rows.new_ones(height, width, 2)
    rgb = rows.new_zeros(height, width, 2, 3)
    for s in rows:
        dx, dy = x - s[0], y - s[1]
        raw = s[7] * torch.exp(-.5 * (s[2]*dx**2 + 2*s[3]*dx*dy + s[4]*dy**2))
        a = torch.where((raw >= 1/255) & (t.amax(-1) >= 1e-5), raw.clamp_max(.999), 0.)
        d = torch.minimum(a, .999 - a) * (s[5]*dx + s[6]*dy).clamp(-1, 1)
        alpha = torch.stack((a + d, a - d), -1)
        rgb = rgb + (t * alpha)[..., None] * s[8:]
        t = t * (1 - alpha)
    return torch.cat((rgb.mean(-2), t), -1)


def tiles(rows, h, w):
    count = ((w + 7)//8) * ((h + 7)//8)
    ids = torch.arange(len(rows), device=rows.device, dtype=torch.int32)
    return ids.repeat(count), torch.arange(count + 1, device=rows.device, dtype=torch.int32) * len(rows)


@pytest.mark.parametrize("stationary", (False, True))
def test_visibility_and_adjoint(stationary):
    h, w = 11, 13
    generator = torch.Generator(device="cuda").manual_seed(18)
    rows = torch.rand(12, 11, generator=generator, device="cuda")
    rows[:, :2] *= rows.new_tensor([w, h])
    rows[:, 2:5] = rows.new_tensor([.12, -.024, .15])
    rows[:, 5:7] = 0 if stationary else rows[:, 5:7] - .5
    rows[0, 7] = 1.25
    rows.requires_grad_()
    ids, offsets = tiles(rows, h, w)
    actual = _Visibility.apply(rows, ids, offsets, h, w)
    expected = reference(rows.double(), h, w)
    torch.testing.assert_close(actual, expected.float(), atol=1e-6, rtol=5e-6)
    for start, stop in ((0, 3), (3, 5)):
        g = torch.randn(actual.shape, device="cuda", generator=generator)[..., start:stop]

        def vjp(out):
            return torch.autograd.grad((out[..., start:stop] * g).sum(), rows, retain_graph=True)[0]

        torch.testing.assert_close(vjp(actual), vjp(expected), atol=7e-5, rtol=5e-5)
    if stationary:
        sharp, _ = extension().forward(rows, ids, offsets, h, w, 8, 0., False)
        torch.testing.assert_close(actual[..., :4], sharp)
        torch.testing.assert_close(actual[..., 4], sharp[..., 3])


def test_different_termination_times():
    # The plus branch becomes opaque while the minus branch remains transparent.
    rows = torch.tensor([[-1., 0., .01, 0., .01, 2., 0., .49, .8, .3, .1]] * 36
                        + [[0., 0., .2, 0., .2, 0., 0., .95, .1, .5, .9]] * 8,
                        device="cuda", requires_grad=True)
    ids, offsets = tiles(rows, 1, 1)
    actual = _Visibility.apply(rows, ids, offsets, 1, 1)
    expected = reference(rows.double(), 1, 1)
    torch.testing.assert_close(actual, expected.float(), atol=1e-6, rtol=5e-6)
    grad, ref = (torch.autograd.grad(x.sum(), rows)[0] for x in (actual, expected))
    torch.testing.assert_close(grad, ref, atol=1e-5, rtol=5e-5)


def test_empty_tile():
    rows = torch.empty((0, 11), device="cuda", requires_grad=True)
    actual = _Visibility.apply(rows, *tiles(rows, 7, 4), 7, 4)
    torch.testing.assert_close(actual, rows.new_tensor([0., 0., 0., 1., 1.]).expand_as(actual))
    assert torch.autograd.grad(actual.sum(), rows)[0].shape == rows.shape


@pytest.mark.parametrize("count", [0, 1, 23])
def test_intervals_match_four_composites_with_shared_order(count):
    """Include partial tiles, an opaque interval and an empty interval."""
    from romo_gs.cuda_renderer import _Composite

    h, w = 11, 13
    gen = torch.Generator(device="cuda").manual_seed(29)
    segments = torch.rand((count, 4, 6), device="cuda", generator=gen)
    segments[..., :2] *= segments.new_tensor([w, h])
    segments[..., 2:5] = segments.new_tensor([.18, -.03, .24])
    segments[:, 0, :] = segments.new_tensor([6., 5., .002, 0., .002, 1.1])
    segments[:, 1, 5] = 0
    colors = torch.rand((count, 3), generator=gen, device="cuda")
    rows = torch.cat([segments.flatten(1), colors], 1).requires_grad_()
    ids, offsets = tiles(rows, h, w)
    actual = _Visibility.apply(rows, ids, offsets, h, w)
    separate = []
    for s in rows[:, :24].reshape(count, 4, 6).unbind(1):
        data = torch.cat((s[:, :5], torch.zeros_like(s[:, :2]), s[:, 5:], rows[:, 24:]), 1)
        separate.append(_Composite.apply(data, ids, offsets, data.new_empty(0), (h, w, 8), 0., False, None, None))
    parts = torch.stack(separate, 2)
    expected = torch.cat((parts[..., :3].mean(2), parts[..., 3]), 2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    upstream = torch.randn(actual.shape, generator=gen, device="cuda")
    gradients = [torch.autograd.grad(image, rows, upstream)[0] for image in (actual, expected)]
    torch.testing.assert_close(*gradients, atol=1e-5, rtol=1e-5)


def test_intervals_cover_long_motion_across_tiles():
    """Compare the real tile list to brute force, including a near-plane crossing."""
    from romo_gs.cuda_renderer import render_ellipses
    from romo_gs.stream_mapping import pack_intervals

    h, w = 29, 67
    xy = torch.tensor([[[-10., 20.], [10., 6.], [30., 22.], [50., 15.], [70., 5.]]], device="cuda")
    xy = xy.expand(3, -1, -1)
    z = xy.new_tensor([[1.]*5, [-.3, .6, 1., 1.5, 2.], [-.5]*5])
    cov = xy.new_tensor([1., -.1, .5]).expand(3, 5, 3)
    packed, center, depth, bounds = pack_intervals((xy, z > .02, z, cov), z.new_ones(3), torch.eye(3, device="cuda"))
    edges = torch.arange(((h+7)//8)*((w+7)//8)+1, device=xy.device) << 32
    result = render_ellipses(packed, center, depth, bounds, edges, h, w, details=True)
    assert torch.isfinite(bounds).all() and torch.isfinite(center).all()
    assert result.visible.tolist() == [True, True, False]
    assert depth[0] < depth[1] and depth[2] == 0
    brute = _Visibility.apply(packed, *tiles(packed, h, w), h, w)
    torch.testing.assert_close(result.rgb, brute[..., :3])
    torch.testing.assert_close(result.coverage, 1 - brute[..., 3:].mean(-1))
