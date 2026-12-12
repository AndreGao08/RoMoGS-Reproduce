"""Independent quadrature and dense compositing for the shared four-time ellipse."""
import pytest
import torch


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA temporal rasterization")


def reference(pixels, valid, depth, cov, logits, rgb):
    """Two Gauss points per segment integrate the linear path's second moments exactly."""
    keep = valid[:, :-1] & valid[:, 1:]
    count = keep.sum(1)
    weight = keep.to(depth.dtype) / count[:, None].clamp_min(1)
    z = depth.clamp_min(.02)
    zsum = z[:, :-1] + z[:, 1:]
    zcov = cov * z[..., None]
    base = ((zcov[:, :-1] + zcov[:, 1:]) * (weight / zsum)[..., None]).sum(1)
    u = pixels.new_tensor([.5 - 1/12**.5, .5 + 1/12**.5])
    t = (torch.arange(4)[:, None] + u) / 4 - .5
    path = torch.lerp(pixels[:, :-1, None], pixels[:, 1:, None], u[:, None])
    w = weight[..., None, None] / 2
    center = (w * path).sum((1, 2))
    delta = path - center[:, None, None]
    velocity = 12 * (w * delta * t[..., None]).sum((1, 2))
    velocity = torch.where(valid.all(1, keepdim=True), velocity, 0.)

    def outer(v):
        x, y = v.unbind(-1)
        return torch.stack((x*x, x*y, y*y), -1)

    def determinant(s):
        return s[:, 0]*s[:, 2] - s[:, 1].square()

    # Four equally spaced centers explain the linear part up to one interval's variance.
    residual = delta - velocity[:, None, None] * t[..., None]
    spread = base + (w * outer(residual)).sum((1, 2)) + outer(velocity) / (12*4**2)
    det = determinant(spread).clamp_min(1e-8)
    conic = spread[:, [2, 1, 0]] * pixels.new_tensor([1, -1, 1]) / det[:, None]
    b = determinant(base).clamp_min(1e-8)
    aa = (determinant(base - pixels.new_tensor([.3, 0., .3])) / b).clamp_min(2.5e-5).sqrt()
    peak = logits.sigmoid() * aa * (b/det).sqrt() * (count / 4)
    rows = torch.cat((center, conic, velocity, peak[:, None], rgb.clamp_min(0)), 1)
    key = torch.where(peak >= 1/255, (weight*zsum).sum(1)/2, 0.)
    radius2 = (2*(255*peak).clamp_min(1).log()).clamp(.01, 3.5**2)
    return rows, key, spread * (radius2[:, None] / 3.5**2)


def composite(rows, depth, height, width):
    """Four independently composited images with one fixed order and no tile culling."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    tau = rows.new_tensor([-.375, -.125, .125, .375])
    t = rows.new_ones(height, width, 4)
    color = rows.new_zeros(height, width, 4, 3)
    for s in rows[depth.argsort(stable=True)]:
        dx = s[0] + tau*s[5] - x[..., None]
        dy = s[1] + tau*s[6] - y[..., None]
        raw = s[7] * torch.exp(-.5 * (s[2]*dx**2 + 2*s[3]*dx*dy + s[4]*dy**2))
        a = torch.where((raw >= 1/255) & (t >= 1e-5), raw.clamp_max(.999), 0.)
        color = color + (t*a)[..., None] * s[8:]
        t = t * (1-a)
    return color.mean(-2), 1 - t.mean(-1)


def test_reference_linear_motion_and_axial_scale():
    ticks = torch.linspace(-.5, .5, 5, dtype=torch.float64)
    speed = ticks.new_tensor([[24., -8.], [0., 0.]])
    pixels = 7 + ticks[:, None] * speed[:, None]
    z = (2 - 2*ticks).expand(2, 5)
    cov = ticks.new_tensor([6., 1., 3.]) / z[..., None].square() + ticks.new_tensor([.3, 0., .3])
    rows, key, _ = reference(pixels, z > .02, z, cov, z.new_zeros(2), z.new_ones(2, 3))
    torch.testing.assert_close(rows[:, :2], z.new_full((2, 2), 7.))
    torch.testing.assert_close(rows[:, 5:7], speed)
    torch.testing.assert_close(key, z.new_full((2,), 2.))
    # Integral of 1/z^2 for z moving linearly from 3 to 1 equals 1/3.
    base = ticks.new_tensor([[6., 1.], [1., 3.]])/3 + .3 * torch.eye(2, dtype=ticks.dtype)
    inv = torch.linalg.inv(base + speed[:, :, None]*speed[:, None, :] / 192)
    torch.testing.assert_close(rows[:, 2:5], inv[:, [0, 0, 1], [0, 1, 1]])


def render(values, h, w, *, details=True):
    from romo_gs.cuda_renderer import pack_temporal, render_temporal

    packed = pack_temporal(values[:4], *values[4:])
    edges = torch.arange(((h+7)//8)*((w+7)//8)+1, device="cuda") << 32
    return packed, render_temporal(*packed, edges, h, w, details=details)


@cuda
def test_temporal_projection_composite_and_gradients():
    n, h, w = 18, 13, 19
    rng = torch.Generator().manual_seed(284)

    def randn(*shape):
        return torch.randn(*shape, generator=rng)

    p = torch.rand(n, 1, 2, generator=rng) * torch.tensor([w, h])
    p = p + randn(n, 1, 2)*9*torch.linspace(-.5, .5, 5)[:, None] + .13*randn(n, 5, 2)
    p[3] = p[3, 2].clone()
    z = torch.rand(n, 5, generator=rng) + 1
    z[0, :2], z[1, -1], z[2] = -.01, .01, .01
    cov = torch.rand(n, 5, 3, generator=rng)*torch.tensor([2., .25, 1.5]) + torch.tensor([.6, -.2, .7])
    values = p, z > .02, z, cov, randn(n), randn(n, 3)
    cpu = [a.double().requires_grad_() if a.is_floating_point() else a for a in values]
    gpu = [a.cuda().requires_grad_(a.is_floating_point()) for a in values]
    rows, key, bounds = reference(*cpu)
    expected = composite(rows, key, h, w)
    (packed, xy, speed, depth, bound), image = render(gpu, h, w)
    for actual, ref in zip((packed, xy, speed, depth, bound), (rows, rows[:, :2], rows[:, 5:7], key, bounds)):
        torch.testing.assert_close(actual.cpu(), ref.float(), atol=1e-5, rtol=8e-5)
    assert not image.visible[2] and not speed[:4].count_nonzero()
    outputs = image.rgb, image.coverage
    for actual, ref in zip(outputs, expected):
        torch.testing.assert_close(actual.cpu(), ref.float(), atol=2e-5, rtol=1e-4)
    probe = [randn(*x.shape) for x in expected]

    def vjp(out, inputs):
        loss = sum((x * g.to(x)).sum() for x, g in zip(out, probe))
        return torch.autograd.grad(loss, [x for x in inputs if x.requires_grad])

    grads = vjp(outputs, gpu)
    for actual, ref in zip(grads, vjp(expected, cpu)):
        torch.testing.assert_close(actual.cpu(), ref.float(), atol=5e-5, rtol=3e-4)
    for grad in grads[:3]:
        assert not grad[~gpu[1]].count_nonzero()


@cuda
def test_temporal_reversal_long_track_and_static_splat():
    h, w = 17, 49
    t = torch.linspace(-.5, .5, 5)
    p = torch.tensor([24., 8.]) + t[:, None] * torch.tensor([[64., 16.], [0., 0.]])[:, None]
    z = torch.tensor([1., 2.])[:, None].expand(-1, 5).contiguous()
    cov = torch.tensor([1.3, .1, 1.1]).expand(2, 5, 3).contiguous()
    values = p, z > .02, z, cov, torch.ones(2), torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    rows, depth, _ = reference(*(v.double() if v.is_floating_point() else v for v in values))
    expected, _ = composite(rows, depth, h, w)
    gpu = [v.cuda() for v in values]
    _, image = render(gpu, h, w)
    reversed_nodes = [v.flip(1) for v in gpu[:4]]
    _, reverse = render([*reversed_nodes, *gpu[4:]], h, w, details=False)
    assert image.visible.all()
    # First and last samples lie exactly on opposite image borders.
    assert image.rgb[[2, 6, 10, 14], [0, 16, 32, 48], 0].min() > .01
    assert image.rgb[8, 24, 1] > .1
    torch.testing.assert_close(image.rgb.cpu(), expected.float(), atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(reverse, image.rgb, atol=2e-5, rtol=1e-4)


@cuda
def test_diagonal_track_retains_transverse_variance():
    from romo_gs.cuda_renderer import pack_temporal

    # A long diagonal path has a very small spread orthogonal to its velocity.
    # Accumulating residual variance avoids cancellation in the conic.
    t = torch.linspace(-.5, .5, 5, device="cuda")
    speed = t.new_tensor([[5101., 4973.], [5619., -4427.]])
    p = (speed[:, None] * t[:, None]).contiguous()
    z = t.new_ones(2, 5)
    cov = t.new_tensor([.31, 0, .31]).repeat(2, 5, 1)
    packed, *_ = pack_temporal((p, z > 0, z, cov), t.new_zeros(2), t.new_ones(2, 3))
    xx, xy, yy = packed[:, 2:5].double().T
    assert (xx*yy > xy.square()).all() and torch.isfinite(packed).all()
    assert (packed[:, 7] > 0).all()
