"""Compare the fused online footprint and all its adjoints with the tensor formula."""
import pytest
import torch

from romo_gs.cuda_renderer import exposure_moments_cuda
from romo_gs.time_shutter import exposure_moments


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA shutter moments")


def test_cuda_moments_and_vjp():
    n = 263  # Partial block, every validity mask, then full shutter support.
    generator = torch.Generator(device="cuda").manual_seed(427)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    valid = torch.ones(n, 5, device="cuda", dtype=torch.bool)
    valid[:32] = (torch.arange(32, device="cuda")[:, None] >> torch.arange(5, device="cuda")) & 1
    p = 200 * randn(n, 1, 2) + 3 * randn(n, 5, 2)
    z = .2 + randn(n, 5).abs()
    z[32, :3] = z.new_tensor([-.3, .02, .01])  # Explicit depth clamp, including equality.
    m = randn(n, 5, 2, 3)
    s = m @ m.transpose(-2, -1) + .3 * torch.eye(2, device="cuda")
    cov = torch.stack((s[..., 0, 0], s[..., 0, 1], s[..., 1, 1]), dim=-1)
    cov[33] = cov.new_tensor([.3, 0., .3])  # Clamped AA.
    p[34] = p[34, 0].clone()  # Axial motion only.
    inputs = [x.requires_grad_() for x in (p, z, cov)]
    actual = exposure_moments_cuda(p, valid, z, cov)
    expected = exposure_moments(p, valid, z, cov)
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=2e-5)
    weights = [randn(*x.shape) for x in actual]
    for subset in ((0, 1, 2, 3, 4), (0, 3, 4), (0,), (1,), (2,), (3,), (4,)):
        def vjp(outputs):
            loss = sum((outputs[i] * weights[i]).sum() for i in subset)
            return torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)

        for a, b in zip(vjp(actual), vjp(expected)):
            if b is None:
                assert not a.count_nonzero()
            else:
                torch.testing.assert_close(a, b, atol=1e-5, rtol=3e-5)
            assert not a[~valid].count_nonzero()


def test_empty_cuda_moments():
    p = torch.empty(0, 5, 2, device="cuda", requires_grad=True)
    z = p.new_empty(0, 5, requires_grad=True)
    cov = p.new_empty(0, 5, 3, requires_grad=True)
    outputs = exposure_moments_cuda(p, z > 0, z, cov)
    assert [x.shape for x in outputs] == [(0, 2), (0,), (0, 3), (0, 3), (0,)]
    grads = torch.autograd.grad(outputs[-1].sum(), (p, z, cov))
    assert all(g.numel() == 0 for g in grads)
