"""Phases A–C of the nonlinear shutter plan. Use pytest -s to print measurements."""

import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from romo_gs.cuda_renderer import ODE_TILE_SIZE, _ODEComposite, extension, ode_tile_list, project_ode, rasterize_ode
from romo_gs.geometry import Camera, basis_from_quaternion, project_parameters, so3_exp
from romo_gs.ode import (
    ODECameraCompensator,
    ODEConfig,
    ResidualMotion,
    batch_pose_nodes,
    build_segments,
    curve,
    integrate_rates,
    legendre,
    make_time_field,
    pose_nodes,
    projected_nodes,
    residual_penalty,
    segment_integral,
)
from romo_gs.render import quadratic

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rasterizer")
F64 = torch.float64


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def pixels(h, w, like):
    yy, xx = torch.meshgrid(
        torch.arange(h, device=like.device), torch.arange(w, device=like.device), indexing="ij"
    )
    return torch.stack((xx, yy), -1).to(like)


def full_integral(nodes, conic, xy):
    # A 256-point full-shutter reference, with 128 GL points on each smooth half.
    # Evaluate the original interpolation nodes before the production subdivision.
    time, weight = (nodes.new_tensor(v) for v in legendre(128))
    u = (1 + time[:, None]) * 0.5
    value = 0
    for start in (0, 2):
        a, m, b = nodes[start : start + 3]
        pos = a * (1 - u) * (1 - 2 * u) + m * 4 * u * (1 - u) + b * u * (2 * u - 1)
        diff = pos - xy[..., None, :]
        value = value + ((-0.5 * quadratic(diff, conic, diff)).exp() * weight).sum(-1) * 0.25
    return value


@pytest.mark.parametrize("kind", ["stationary", "uniform", "accelerated", "turn", "reversal", "jitter"])
def test_phase_a(kind):
    t = torch.linspace(-1, 1, 5, dtype=F64)
    zero = torch.zeros_like(t)
    paths = {
        "stationary": (zero, zero),
        "uniform": (6 * t, 1.2 * t),
        "accelerated": (3 * t + 2.7 * t.square(), 1.4 * t.square()),
        "turn": (4 * t, 4 * t.square() - 1),
        "reversal": (8 * t.square() - 3, zero),
        "jitter": (1.8 * torch.cos(2 * torch.pi * t), t + torch.tensor([0.0, 1.0, -1.0, 1.0, 0.0])),
    }
    nodes = torch.stack(paths[kind], -1)
    params = torch.cat((nodes.flatten(), t.new_tensor([0.82, -0.16, 1.1, 0.73]))).requires_grad_()
    xy = pixels(9, 17, params) - params.new_tensor([8.13, 4.21])
    probe = torch.sin(xy[..., 0] * 0.31 + xy[..., 1] * 0.53) / 12

    def alpha(p, reference=False):
        path, a, opacity = p[:10].view(5, 2), p[10:13], p[13]
        if reference:
            return opacity * full_integral(path, a, xy)
        segments = build_segments(path[None], a[None], ODEConfig())[0]
        return opacity * segment_integral(segments, a, xy[..., None, :]).sum(-1)

    estimate, target = alpha(params), alpha(params, True)
    grad = torch.autograd.grad((estimate * probe).sum(), params)[0]
    true_grad = torch.autograd.grad((target * probe).sum(), params)[0]
    # Recompute the lock boundaries under perturbation, so FD also sees their derivative.
    step = 1e-5
    with torch.no_grad():
        finite = torch.stack(
            [
                ((alpha(params + d) - alpha(params - d)) * probe).sum() / (2 * step)
                for d in torch.eye(len(params), dtype=F64) * step
            ]
        )
    errors = [
        (estimate - target).abs().max().item(),
        (grad - true_grad).abs().max().item(),
        (grad - finite).abs().max().item(),
    ]
    print(f"Phase A {kind} max abs alpha/gradient(GL256)/gradient(FD):", *[f"{x:.9g}" for x in errors])
    assert errors[0] < 3e-4 and errors[1] < 3e-4 and errors[2] < 3e-4


def test_phase_b_subdivision():
    nodes = torch.tensor([[[-3, 2], [7, 6], [2, 2], [4, 1], [6, -1]]], dtype=F64)
    a = torch.tensor([[0.6, 0.22, 1.0]], dtype=F64)
    error = 0
    for limit in (2, 3, 7, 8, 16):
        segments = build_segments(nodes, a, ODEConfig(ode_max_segments=limit, ode_b_thresh=0.05))[0]
        u = torch.linspace(0, 1, 61, dtype=F64)[:, None]
        time = 0.0
        for s in segments[segments[:, 6] > 0]:
            root = 2 * int(time >= 0.5)
            pos = s[:2] + u * s[2:4] + 4 * u * (1 - u) * s[4:6]
            target = curve(*nodes[0, root : root + 3], 2 * (time + s[6] * u) - root / 2)
            error = max(error, (pos - target).abs().max().item())
            assert torch.allclose(s[7].square(), quadratic(s[4:6], a[0], s[4:6]))
            time += s[6].item()
        assert time == 1.0
        if limit == 16:
            assert segments[:, 7].max() <= 0.05 or (segments[:, 6] > 0).all()
    print(f"Phase B subdivision max abs px: {error:.9g}")
    assert error < 1e-12


def camera_scene(device, dtype):
    def tensor(data):
        return torch.tensor(data, device=device, dtype=dtype)

    angle = tensor([0.01, -0.04, 0.015]).requires_grad_()
    shift = tensor([0.03, -0.015, 0.01]).requires_grad_()
    velocity = tensor([4.0, -0.8, 0.2]).requires_grad_()
    angular = tensor([0.15, 0.9, 0.1]).requires_grad_()
    cam = Camera(
        tensor([65.0, 60.0, 15.3, 12.1]), so3_exp(angle), shift, velocity, angular, 0.02, 25, 33, True
    )
    means = tensor([[0.08, 0.1, 1.2], [-0.1, 0.05, 1.6], [-0.04, -0.1, 2.0]]).requires_grad_()
    basis = torch.diag_embed(
        tensor([[0.03, 0.04, 0.02], [0.05, 0.07, 0.06], [0.09, 0.03, 0.04]])
    ).requires_grad_()
    opacity = tensor([0.71, 0.4, 0.58]).requires_grad_()
    color = tensor([[0.6, 0.3, 0.1], [0.2, 0.9, 0.5], [0.1, 0.3, 0.8]]).requires_grad_()
    return cam, (means, basis, opacity, color), (angle, shift, velocity, angular)


def dense_render(g, segments, xy, config, ed=False, pixel_opacity=None):
    # No tiles. Sort by midpoint depth and composite each full-image footprint.
    ids = g[:, 7].argsort(stable=True)
    total = segment_integral(
        segments[:, None, None],
        g[:, None, None, None, :3],
        xy[..., None, :],
        config.ode_quad_points,
        config.ode_radius,
    ).sum(-1)
    opacity = g[:, 3, None, None] if pixel_opacity is None else pixel_opacity
    raw = total * opacity
    alpha = torch.where(raw >= 1 / 255, raw.clamp_max(0.99), 0.0)[ids]
    stay = (1 - alpha).cumprod(0)
    trans = torch.cat((torch.ones_like(stay[:1]), stay[:-1]))
    weights = (alpha * trans * (trans >= 1e-5))[..., None]
    channels = weights * g[ids, None, None, 4:7]
    coverage = weights.sum(0)
    image = [channels.sum(0), coverage]
    if ed:
        image.append((weights * g[ids, None, None, 7:8]).sum(0) / coverage.clamp_min(1e-8))
    return torch.cat(image, -1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_phase_b_motion_and_gradient(device):
    torch.manual_seed(19)
    dtype = F64 if device == "cpu" else torch.float32
    cfg = ODEConfig()
    net = ResidualMotion(2, cfg).to(device=device, dtype=dtype)
    cam, model, pose_params = camera_scene(device, dtype)
    residual = net(1)
    assert torch.equal(residual, torch.zeros_like(residual))
    rot, center = pose_nodes(cam, residual)
    # Independent homogeneous matrix exponential of the prior body twist.
    v, w = cam.velocity.detach(), cam.angular.detach()
    hat = w.new_zeros(4, 4)
    hat[:3, 3] = v
    hat[0, 1], hat[1, 0] = -w[2], w[2]
    hat[0, 2], hat[2, 0] = w[1], -w[1]
    hat[1, 2], hat[2, 1] = -w[0], w[0]
    mid = torch.eye(4, device=device, dtype=dtype)
    mid[:3, :3], mid[:3, 3] = cam.rotation.detach(), cam.center.detach()
    dt = w.new_tensor([-0.5, -0.25, 0, 0.25, 0.5]) * cam.exposure
    base = mid @ torch.matrix_exp(dt[:, None, None] * hat)
    base_error = (torch.cat((rot, center[..., None]), -1) - base[:, :3]).abs().max().item()
    assert base_error < (1e-12 if device == "cpu" else 1e-6)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.ode_lr)
    grad_norms = {}
    for step in range(2):
        # Rebuild the rotation graph, as the mapping pose optimizer does on each render.
        cam = replace(cam, rotation=so3_exp(pose_params[0]))
        state = net(1)
        poses = pose_nodes(cam, state)
        torch.testing.assert_close(poses[0][2], cam.rotation, rtol=0, atol=0)
        torch.testing.assert_close(poses[1][2], cam.center, rtol=0, atol=0)
        if step:
            assert state.abs().max() > 0 and residual_penalty(state) > 0
        proj = project_parameters(*model, cam)
        nodes, valid = projected_nodes(model[0], cam, poses)
        segments = build_segments(nodes, proj[1], cfg)
        proj[1].retain_grad()
        if device == "cuda":
            out = rasterize_ode(proj, segments, valid, cam, cfg, None, "encoded").rgb
        else:
            g = torch.cat((proj[1], proj[4][:, None], proj[5], proj[3][:, None]), -1)
            out = dense_render(g, segments, pixels(cam.height, cam.width, g), cfg)[..., :3]
        # Use photometry alone for gradient checks.
        probe = pixels(cam.height, cam.width, out)[..., 0:1] * out.new_tensor([0.02, -0.01, 0.04])
        (probe * out).sum().backward()
        if step == 0:
            assert torch.count_nonzero(net.codes[1].grad) == 0
        else:
            variables = dict(
                zip(
                    ("means", "basis", "opacity", "color", "rotation", "center", "velocity", "angular"),
                    (*model, *pose_params),
                )
            )
            variables.update(conic=proj[1], code=net.codes[1])
            for i, layer in enumerate(net.field[::2]):
                variables[f"layer{i}"] = layer.weight
            grad_norms = {k: p.grad.norm().item() for k, p in variables.items()}
            assert all(np.isfinite(v) and v > 0 for v in grad_norms.values())
            assert net.codes[0].grad is None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for p in (*model, *pose_params):
            p.grad = None
    print(f"Phase B {device} base max {base_error:.9g}, midpoint max 0, gradient norms", grad_norms)


def raster_scene():
    cfg = ODEConfig(ode_max_segments=12, ode_radius=5.0)

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device="cuda")

    nodes = tensor(
        [
            [[8, 8], [8, 31], [32, 43], [57, 32], [57, 8]],
            [[16, 18], [22, 21], [38, 28], [28, 19], [16, 18]],
            [[17, 21]] * 5,
            [[-40, -40]] * 5,
            [[9, 8]] * 5,
        ]
    )
    conic = tensor([[1.4, -0.2, 0.75], [0.4, 0.15, 0.3], [0.35, -0.13, 0.8], [1, 0, 1], [1.1, 0.3, 0.8]])
    xx, xy, yy = conic.unbind(-1)
    cov = torch.stack((yy, -xy, xx), -1) / (xx * yy - xy.square())[:, None]
    opacity = tensor([0.8, 0.85, 0.999, 0.5, 0.65])
    color = tensor([[0.8, 0.2, 0.1], [0.1, 0.6, 0.7], [0.6, 0.3, 0.2], [0.9, 0.9, 0.9], [0.3, 0.4, 0.5]])
    z = tensor([2.2, 1.2, 1.3, 2.0, 2.2])
    proj = (nodes[:, 2], conic, None, z, opacity, color, cov)
    return cfg, nodes, proj


@CUDA
@pytest.mark.parametrize("size", [8, 16])
@pytest.mark.parametrize("order,ed", [(5, False), (5, True), (7, False), (7, True)])
def test_phase_c_parity(order, ed, size):
    cfg, nodes, proj = raster_scene()
    cfg = replace(cfg, ode_quad_points=order)
    _, a, _, depth, opacity, rgb, cov = proj
    height, width = 51, 67
    segments = build_segments(nodes, a, cfg).requires_grad_()
    g = torch.cat((a, opacity[:, None], rgb, depth[:, None]), -1).requires_grad_()
    records = ode_tile_list(segments, depth, cov, height, width, cfg.ode_radius, size)
    ids, masks, offsets = records
    xy = pixels(height, width, g)
    # Test uniqueness, depth order and every in-support pixel, independently of GL.
    tile_masks = torch.zeros((len(offsets) - 1, len(g)), dtype=torch.int32, device=g.device)
    for i, (lo, hi) in enumerate(zip(offsets.tolist(), offsets.tolist()[1:])):
        tile_ids = ids[lo:hi].long()
        assert tile_ids.unique().numel() == len(tile_ids)
        assert (depth[tile_ids].diff() >= 0).all()
        tile_masks[i, tile_ids] = masks[lo:hi]
    assert tile_masks[16 // size, 0] == 0  # empty tile inside the U
    tile = (xy[..., 1].long() // size) * ((width + size - 1) // size) + xy[..., 0].long() // size
    with torch.no_grad():
        for j, row in enumerate(segments):
            for k, s in enumerate(row[row[:, 6] > 0]):
                u = torch.linspace(0, 1, 65, device=g.device)[:, None]
                pos = s[:2] + u * s[2:4] + 4 * u * (1 - u) * s[4:6]
                diff = pos - xy[..., None, :]
                support = quadratic(diff, a[j], diff).amin(-1) <= cfg.ode_radius**2
                assert ((tile_masks[tile, j][support] & (1 << k)) != 0).all()

    settings = (height, width, cfg.ode_radius, order, ed, size)
    score, observed = torch.zeros_like(depth), torch.zeros_like(depth, dtype=torch.int32)
    out = _ODEComposite.apply(g, segments, *records, score, observed, settings)
    if ed:
        out = torch.cat((out[..., :4], out[..., 4:] / out[..., 3:4].clamp_min(1e-8)), -1)
    pixel_opacity = g[:, 3, None, None].expand(-1, height, width)
    target = dense_render(g, segments, xy, cfg, ed, pixel_opacity)
    generator = torch.Generator(device="cuda").manual_seed(23)
    probe = torch.randn(out.shape, device=g.device, generator=generator) * 0.1
    cuda_grads = torch.autograd.grad((out * probe).sum(), (g, segments))
    torch_grads = torch.autograd.grad((target * probe).sum(), (g, segments, pixel_opacity))
    errors = [
        (out - target).abs().max().item(),
        (cuda_grads[0] - torch_grads[0]).abs().max().item(),
        (cuda_grads[1][..., :6] - torch_grads[1][..., :6]).abs().max().item(),
        (score - torch_grads[2].square().sum((1, 2))).abs().max().item(),
    ]
    print(
        f"Phase C GL{order} {'RGB+ED' if ed else 'RGB'} image/splat/segment/score max abs:",
        *[f"{x:.9g}" for x in errors],
        "records",
        ids.numel(),
    )
    assert max(errors) < 3e-5
    assert observed.tolist() == [1, 1, 1, 0, 1]


@CUDA
def test_behind_camera():
    cam, model, _ = camera_scene("cuda", torch.float32)
    cam = replace(cam, velocity=cam.center.new_tensor([0.0, 0.0, 30.0]))
    means = cam.center.new_tensor([[0.0, 0.0, 0.1], [0.0, 0.0, -1.0], [0.1, 0.1, 1.5]]).requires_grad_()
    nodes, valid = projected_nodes(means, cam, pose_nodes(cam, means.new_zeros(5, 6)))
    assert valid.tolist() == [False, False, True]
    proj = project_parameters(means, *model[1:], cam)
    cfg = ODEConfig()
    image = rasterize_ode(proj, build_segments(nodes, proj[1], cfg), valid, cam, cfg, None, "encoded")
    image.rgb.sum().backward()
    assert image.visible.tolist() == valid.tolist()
    assert torch.isfinite(image.rgb).all() and torch.isfinite(means.grad).all()
    assert torch.count_nonzero(means.grad[:2]) == 0


@CUDA
def test_phase_c_timing():
    torch.manual_seed(29)
    cfg = ODEConfig()
    n, height, width = 4096, 120, 160
    cam, _, _ = camera_scene("cuda", torch.float32)
    fx = 145.0
    cam = replace(cam, intrinsics=cam.center.new_tensor([fx, fx, 80.0, 60.0]), height=height, width=width)
    xy = torch.rand(n, 2, device="cuda") * cam.center.new_tensor([width, height])
    z = 1 + 2 * torch.rand(n, 1, device="cuda")
    means = torch.cat(((xy - cam.intrinsics[2:]) * z / fx, z), -1)
    basis = torch.diag_embed(0.008 + 0.016 * torch.rand_like(means))
    opacity, color = 0.2 + 0.6 * torch.rand_like(z[:, 0]), torch.rand_like(means)
    net = ResidualMotion(1, cfg).cuda()
    grad = torch.randn(height, width, 5, device="cuda")
    durations = []
    # CUDA events include stream idle time while Python submits the frame query.
    with torch.no_grad():
        net.field[-1].weight.normal_(std=0.02)
        for iteration in range(15):
            events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            events[0].record()
            poses = pose_nodes(cam, net(0))
            events[1].record()
            proj = project_parameters(means, basis, opacity, color, cam)
            nodes, valid = projected_nodes(means, cam, poses)
            segments = build_segments(nodes, proj[1], cfg)
            g = torch.cat((proj[1], proj[4][:, None], color, proj[3][:, None]), -1)
            events[2].record()
            records = ode_tile_list(
                segments, torch.where(valid, proj[3], 0.0), proj[6], height, width, cfg.ode_radius
            )
            events[3].record()
            args = (height, width, cfg.ode_radius, 5, True, ODE_TILE_SIZE)
            _, transmission, last = extension().ode_forward(g, segments, *records, *args)
            events[4].record()
            extension().ode_backward(
                g,
                segments,
                *records,
                transmission,
                last,
                grad,
                g.new_empty(0),
                records[0].new_empty(0),
                *args,
            )
            events[5].record()
            events[-1].synchronize()
            if iteration >= 5:
                durations.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
    print(
        f"Phase C {torch.cuda.get_device_name()} {width}x{height} N={n} entries={len(records[0])}, "
        "median ms (10 measured after 5 warmups) RK4+pose / project+split / tiles+sort / forward / backward:",
        *[f"{v:.6f}" for v in np.median(durations, axis=0)],
    )


@pytest.mark.parametrize("stateful", [False, True])
def test_bidirectional_rk4(stateful):
    class CubicTime(torch.nn.Module):
        def forward(self, inputs):
            u = inputs[:, 6:7] if stateful else inputs[:, :1]
            return u.pow(3).expand(-1, 6)

    net = ResidualMotion(1, ODEConfig(ode_stateful=stateful)).double()
    net.field = CubicTime()
    times = torch.linspace(0.0, 1.0, 5, dtype=F64)
    exact = ((times.pow(4) - 0.5**4) / 4)[:, None].expand(-1, 6)
    torch.testing.assert_close(net(0), exact, atol=1e-15, rtol=0.0)


def test_integrate_rates_gradients():
    torch.manual_seed(87)
    field = make_time_field(ODEConfig(ode_cond_dim=3, ode_hidden_dim=4)).double()
    times = torch.linspace(0, 1, 9, dtype=F64)[:, None]
    code = torch.randn(3, 2, 3, dtype=F64).transpose(0, 1).requires_grad_()
    assert not integrate_rates(field, code, times).any()
    with torch.no_grad():
        field[-1].weight.normal_(std=0.1)
    names, params = zip(*field.named_parameters())

    def motion(c, *weights):
        def evaluate(inputs):
            return torch.func.functional_call(field, dict(zip(names, weights)), inputs)

        return integrate_rates(evaluate, c, times)

    out = motion(code, *params)
    assert out.shape == (2, 3, 5, 6) and not out[..., 2, :].any()
    torch.testing.assert_close(out[1, 2], integrate_rates(field, code[1, 2], times))
    probe = torch.randn_like(out)
    assert torch.autograd.gradcheck(lambda *args: (motion(*args) * probe).sum(), (code, *params))


def test_time_field_matches_rk4_without_state():
    torch.manual_seed(11)
    cfg = ODEConfig()
    net = ResidualMotion(3, cfg).double()
    old = ResidualMotion(3, replace(cfg, ode_stateful=True)).double()
    assert sum(p.numel() for p in net.field.parameters()) == 1830
    assert sum(p.numel() for p in old.field.parameters()) == 2022
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(std=0.12)
        # Embed the new field in the old one by disabling the six state inputs.
        old.field[0].weight[:, :6].zero_()
        old.field[0].weight[:, 6:].copy_(net.field[0].weight)
        old.field[0].bias.copy_(net.field[0].bias)
        old.field[1:].load_state_dict(net.field[1:].state_dict())
        old.codes.load_state_dict(net.codes.state_dict())
    calls = []
    for solver in (net, old):
        solver.field.register_forward_hook(lambda module, inputs, output: calls.append(inputs[0].shape))
    initial = torch.randn(2, 6, dtype=F64, requires_grad=True)
    nodes = net([2, 0], initial)
    reference = old([2, 0], initial)
    assert calls == [(2, 9, 17)] + [(4, 23)] * 8
    assert torch.equal(nodes[:, 2], initial)
    torch.testing.assert_close(nodes, reference, atol=1e-14, rtol=1e-14)
    probe = torch.randn_like(nodes)

    def gradients(output, solver):
        params = (*solver.field.parameters(), solver.codes[2], solver.codes[0], initial)
        return torch.autograd.grad(output, params, probe)

    expected = gradients(reference, old)
    for actual, target in zip(gradients(nodes, net), (expected[0][:, 6:], *expected[1:])):
        torch.testing.assert_close(actual, target, atol=1e-14, rtol=1e-14)


def test_stateful_argument():
    from romo_gs.mapping import add_training_arguments

    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    assert not parser.parse_args([]).ode_stateful
    assert parser.parse_args(["--ode-stateful"]).ode_stateful


@CUDA
def test_mapping_sharp_view_and_diagnostics(tmp_path, monkeypatch):
    from romo_gs.cuda_renderer import project_shutter_nodes
    from romo_gs.exposure_mapping import attach_exposure_integrated_renderer
    from romo_gs.mapping import save_motion

    cam, model, _ = camera_scene("cuda", torch.float32)
    means, basis, opacity, color = model
    K = torch.eye(3, device="cuda")
    K[0, 0], K[1, 1] = cam.intrinsics[:2]
    K[0, 2], K[1, 2] = cam.intrinsics[2:] + 0.5
    pose = torch.eye(4, device="cuda")
    pose[:3, :3] = cam.rotation.detach().T
    pose[:3, 3] = -(pose[:3, :3] @ cam.center.detach())
    cfg = ODEConfig()
    net = ODECameraCompensator(3, cfg, dict(device="cuda", lr=1.5e-4, rot_lr=7.5e-5, anchor_first=True))
    frames = [mock_cam(i, pose) for i in range(3)]
    for frame in frames[:2]:
        net.add_cam(frame)
    with torch.no_grad():
        net.midpoints[1][0].fill_(0.035)
        net.midpoints[1][1].fill_(0.02)

    # Check the actual nodes passed to the rasterizer after installing MODP's pose hook.
    projected_frames = []

    def check_nodes(means, quats, scales, rotations, centers, intrinsics, height, width):
        frame = frames[len(projected_frames) % 2]
        projected_frames.append(frame.cam_idx)
        w2c = frame.get_pose()
        eps = torch.finfo(rotations.dtype).eps
        torch.testing.assert_close(rotations[2], w2c[:3, :3].T, atol=eps, rtol=eps)
        torch.testing.assert_close(centers[2], -(w2c[:3, :3].T @ w2c[:3, 3]), atol=eps, rtol=eps)
        return project_shutter_nodes(means, quats, scales, rotations, centers, intrinsics, height, width)

    monkeypatch.setattr("romo_gs.shutter.project_shutter_nodes", check_nodes)
    visited = []
    net.motion.register_forward_pre_hook(lambda _, args: visited.append(args[0]))

    class Sequence:
        records = [dict(split="train", velocity=[99] * 3), dict(split="train"), dict(split="test")]
        velocity = [cam.velocity.detach().tolist()] * 3
        angular = [cam.angular.detach().tolist()] * 3

        def __len__(self):
            return len(self.records)

    def attach(ode):
        # Mirror MODP's keyword ABI so the test also covers viewmat, intrinsic,
        # quaternion, SH, antialias and per-frame routing conventions.
        vendor = SimpleNamespace()

        class Model:
            def render_batch_3dgs(self, cameras):
                return vendor.rasterization(
                    means=means,
                    quats=means.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(len(means), -1),
                    scales=basis.diagonal(dim1=1, dim2=2),
                    opacities=opacity,
                    colors=color[:, None],
                    viewmats=torch.stack([f.get_pose() for f in cameras]),
                    Ks=K.expand(len(cameras), -1, -1),
                    width=cam.width,
                    height=cam.height,
                    rasterize_mode="antialiased",
                    render_mode="RGB+ED",
                    sh_degree=0,
                )

            def render_3dgs(self, camera):
                return self.render_batch_3dgs([camera])

        vendor.GaussianModel = Model
        opt, _, motion = attach_exposure_integrated_renderer(
            vendor, Sequence(), 0.02, "encoded", ode=ode, ode_config=cfg
        )
        return Model(), opt, motion

    linear, _, _ = attach(None)
    nonlinear, optimizer, motion = attach(net)
    sharp = linear.render_3dgs(frames[2])[:2]
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in net.motion.parameters()}
    v, w, _ = motion(0, pose)
    assert not v.requires_grad and not w.requires_grad
    torch.testing.assert_close(v, cam.velocity)
    torch.testing.assert_close(w, cam.angular)
    for step in range(2):
        image, alpha, _ = nonlinear.render_batch_3dgs(frames)
        for actual, expected in zip((image[2:], alpha[2:]), sharp):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        (image[:2, ..., :3].sum() + cfg.ode_reg_weight * nonlinear.ode_residual_penalty).backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in net.midpoints[1])
        if step:
            for p in (*net.motion.field.parameters(), *net.motion.codes[:2]):
                assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        net.step()
    assert projected_frames == [0, 1, 0, 1]
    assert visited == [[0, 1], [0, 1]]
    assert nonlinear.ode_residual_penalty > 0
    save_motion(tmp_path, motion, [0, 1], net)
    row, second = json.loads((tmp_path / "camera_motion.json").read_text())
    assert second["residual_body_twists"][2] == net.initial(1, False).tolist()
    assert row["dataset_index"] == 0 and len(row["condition_code"]) == cfg.ode_cond_dim
    assert row["residual_body_twists"][2] == [0.0] * 6 and row["residual_penalty"] > 0


@CUDA
def test_fused_subdivision_and_transpose():
    rng = torch.Generator().manual_seed(31)
    raw = torch.randn(12, 5, 2, generator=rng) * 8
    conic = torch.tensor([[0.9, -0.2, 0.8]]).expand(len(raw), -1)
    for cap in (2, 7, 16):
        cfg = ODEConfig(ode_max_segments=cap)
        cpu, gpu = raw.requires_grad_(), raw.detach().cuda().requires_grad_()
        ref = build_segments(cpu, conic, cfg)
        out = build_segments(gpu, conic.cuda(), cfg)
        torch.testing.assert_close(out.cpu(), ref, rtol=2e-5, atol=1e-5)
        probe = torch.randn(ref.shape, generator=rng)
        (grad,) = torch.autograd.grad(out, gpu, probe.cuda())
        (truth,) = torch.autograd.grad(ref, cpu, probe)
        torch.testing.assert_close(grad.cpu(), truth, rtol=2e-5, atol=5e-6)


def test_window_pose_solver():
    torch.manual_seed(47)
    net = ResidualMotion(3, ODEConfig()).double()
    with torch.no_grad():
        net.field[-1].weight.normal_(std=0.02)
        net.codes[2].normal_()
    cam, _, _ = camera_scene("cpu", F64)
    cameras = [cam, replace(cam, exposure=0.01, center=cam.center + 1)]
    idx = [2, 0]
    rotations, centers = batch_pose_nodes(cameras, net(idx))
    single = [pose_nodes(c, net(i)) for c, i in zip(cameras, idx)]
    expected_rot, expected_center = map(torch.stack, zip(*single))
    torch.testing.assert_close(rotations, expected_rot)
    torch.testing.assert_close(centers, expected_center)
    params = (*net.field.parameters(), net.codes[0], net.codes[2], cam.velocity, cam.center)
    grads = torch.autograd.grad(rotations.sum() + centers.square().sum(), params)
    truth = torch.autograd.grad(expected_rot.sum() + expected_center.square().sum(), params)
    for grad, target in zip(grads, truth):
        torch.testing.assert_close(grad, target)


@CUDA
def test_compositing_cutoff_and_early_stop():
    cfg = ODEConfig()
    a = torch.tensor([[1.0, 0.0, 1.0]], device="cuda").expand(7, -1)
    nodes = a.new_zeros(7, 5, 2)
    paths = build_segments(nodes, a, cfg)
    z = torch.arange(1, 8, device="cuda", dtype=a.dtype)
    opacity = a.new_tensor([0.001, 0.004, 1.0, 1.0, 1.0, 1.0, 0.8])
    g = torch.cat((a, opacity[:, None], a, z[:, None]), -1).requires_grad_()
    records = ode_tile_list(paths, z, a.contiguous(), 1, 1, cfg.ode_radius)
    observed = torch.zeros_like(z, dtype=torch.int32)
    settings = (1, 1, cfg.ode_radius, 5, False, ODE_TILE_SIZE)
    image = _ODEComposite.apply(g, paths, *records, z.new_empty(0), observed, settings)
    ref = dense_render(g, paths, nodes[:1, :1, 0], cfg)
    torch.testing.assert_close(image, ref)
    torch.testing.assert_close(torch.autograd.grad(image.sum(), g)[0], torch.autograd.grad(ref.sum(), g)[0])
    assert observed.tolist() == [0, 1, 1, 1, 1, 0, 0]

def mock_cam(index, raw):
    cam = SimpleNamespace(cam_idx=index, opt_pose=True, get_raw_pose=lambda: raw, get_pose=lambda: raw)
    cam.set_embeds_trainable = lambda opt, idx: setattr(cam, "camera_opt", opt)
    return cam


def test_compensator_midpoint_and_update_ownership():
    torch.manual_seed(47)
    cfg = ODEConfig()
    ode = ODECameraCompensator(4, cfg, dict(device="cpu", lr=1.5e-4, rot_lr=7.5e-5, anchor_first=True))
    raw = torch.eye(4)
    raw[:3, :3] = so3_exp(torch.tensor([0.2, -0.5, 0.3]))
    raw[:3, 3] = torch.tensor([1.2, -0.3, 1.5])
    raw.requires_grad_()
    cams = [mock_cam(i, raw) for i in (1, 3)]
    for c in cams:
        ode.add_cam(c)
        torch.testing.assert_close(c.get_pose(), raw, atol=0, rtol=0)
    assert ode.anchor_index == 1 and set(ode.optimizers) == set(ode.midpoints) == {3}
    assert not cams[0].get_pose().requires_grad
    assert torch.equal(ode.initial(1, True), torch.zeros(6))
    base, _, _ = camera_scene("cpu", torch.float32)
    views = [base, base]
    nodes, _ = ode.trajectory(cams, views)
    assert torch.equal(nodes, torch.zeros_like(nodes))

    # Simulate pose-only alignment: the pose step discards dynamics gradients and
    # leaves both the field and its Adam counters untouched.
    initial_weights = [p.detach().clone() for p in ode.motion.parameters()]
    (nodes[:, -1].sum() + 0.25 * cams[1].get_pose().sum()).backward()
    assert all(p.grad.abs().sum() > 0 for p in ode.midpoints[3])
    assert ode.motion.field[-1].bias.grad.abs().sum() > 0
    ode.step()
    assert raw.grad is None and not ode.dynamics_optimizer.state
    assert all(torch.equal(p, old) and p.grad is None for p, old in zip(ode.motion.parameters(), initial_weights))

    with torch.no_grad():
        ode.motion.field[-1].weight.normal_(std=0.02)
        ode.midpoints[3][0].add_(0.03)
        ode.midpoints[3][1].sub_(0.09)
    cams[1].opt_pose = False
    frozen = ode.initial(3, False).clone()
    pose = cams[1].get_pose()
    assert not pose.requires_grad
    pose.zero_()  # The detached cache is private.
    nodes, (r, t) = ode.trajectory(cams, views)
    expected = torch.linalg.inv(cams[1].get_pose())
    torch.testing.assert_close(r[1, 2], expected[:3, :3], atol=2e-7, rtol=2e-7)
    torch.testing.assert_close(t[1, 2], expected[:3, 3], atol=2e-7, rtol=2e-7)
    assert torch.equal(nodes[1, 2], frozen)
    assert not nodes[0, 2].any() and nodes[0, 0].abs().sum() > 0
    nodes[:, -1].sum().backward()
    assert all(p.grad is None for p in ode.midpoints[3]) and raw.grad is None
    for p in [*ode.motion.field.parameters(), ode.motion.codes[1], ode.motion.codes[3]]:
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    ode.dynamics_optimizer.step()
    ode.step()
    assert torch.equal(ode.initial(3, False), frozen)
    assert ode.motion.codes[0].grad is None
    assert all(ode.optimizers[3].state[p]["step"] == 1 for p in ode.midpoints[3])


def test_curvature_only_penalty():
    nodes = torch.randn(3, 5, 6, dtype=F64)
    offset = torch.randn(3, 1, 6, dtype=F64, requires_grad=True)
    slope = torch.randn_like(offset, requires_grad=True)
    u = torch.linspace(-0.5, 0.5, 5, dtype=F64)[:, None]
    affine = offset + slope * u
    shifted = residual_penalty(nodes + affine)
    torch.testing.assert_close(shifted, residual_penalty(nodes), rtol=1e-14, atol=0)
    for grad in torch.autograd.grad(shifted, (offset, slope)):
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-13, rtol=0)
    assert residual_penalty(affine) < 1e-26
    torch.testing.assert_close(residual_penalty(u.square() + affine), nodes.new_tensor(4.0))


def test_dynamics_learning_rates():
    cfg = ODEConfig(ode_lr=2e-3, ode_code_lr=3e-3)
    ode = ODECameraCompensator(4, cfg, dict(device="cpu", lr=1.5e-4, rot_lr=7.5e-5, anchor_first=True))
    field, codes = ode.dynamics_optimizer.param_groups
    assert (field["lr"], codes["lr"]) == (cfg.ode_lr, cfg.ode_code_lr)
    assert list(map(id, field["params"])) == list(map(id, ode.motion.field.parameters()))
    assert list(map(id, codes["params"])) == list(map(id, ode.motion.codes.parameters()))
    assert ODEConfig().ode_code_lr == 5e-3 and ODEConfig(ode_code_lr=0).ode_code_lr == 0
    for invalid in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            ODEConfig(ode_code_lr=invalid)


def test_training_frames_share_one_compensator_before_keyframe_selection():
    from romo_gs.mapping import TrainingFrames

    ode = ODECameraCompensator(4, ODEConfig(), dict(device="cpu", lr=1e-4, rot_lr=1e-5, anchor_first=True))
    dataset = TrainingFrames(SimpleNamespace(train_ids=[1, 3]), ode)
    raw = torch.eye(4)
    dataset.camera = lambda i: mock_cam(i, raw)
    anchor, ordinary = list(dataset)
    assert ode.anchor_index == 1 and not anchor.get_pose().requires_grad
    assert ordinary.get_pose().requires_grad
    optimizer = ode.optimizers[3]
    ode.add_cam(ordinary)
    assert ode.optimizers[3] is optimizer


@CUDA
@pytest.mark.parametrize("antialias", [False, True])
def test_fused_projection_parity(antialias):
    # Several full warps and a partial last block exercise the camera reduction.
    rng = torch.Generator(device="cuda").manual_seed(17)
    n = 263

    def randn(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    means = randn(n, 3) * .6
    means[:, 2] = means[:, 2].abs() + 1
    # Behind the midpoint, visible at midpoint only, and all four EWA boundaries.
    means[:4] = means.new_tensor([[.01, .02, -.3], [0, 0, .021], [-4, 3, 1], [3, -4, 1]])
    rotations = so3_exp(randn(5, 3)*.03)
    centers = randn(5, 3)*.005
    centers[2] = 0
    rotations[2] = so3_exp(means.new_tensor([.08, -.05, .11]))
    centers[0, 2] = .01
    scales = .004 + .01*randn(n, 3).sigmoid()
    scales[:2] *= .02
    scales[4] = 1e-6  # hits the antialias gain floor
    q = randn(n, 4)
    q[5] = 0
    inputs = tuple(x.requires_grad_() for x in (means, q, scales, randn(n).sigmoid(), rotations, centers))
    K = means.new_tensor([470., 490., 300.1, 198.2])
    zero = means.new_zeros(3)
    cam = Camera(K, rotations[2], centers[2], zero, zero, .02, 400, 600, antialias)
    _, conic, _, depth, opacity, _, cov = project_parameters(
        means, basis_from_quaternion(q, scales), inputs[3], None, cam)
    pixels, valid = projected_nodes(means, cam, (rotations, centers))
    assert not valid[:2].any() and depth[1] > .02 and valid[2:4].all()
    actual = project_ode(*inputs, K, 400, 600, antialias)
    assert torch.equal(actual[1], valid)
    ref = (pixels, conic, depth, opacity, cov)
    out = (actual[0], *actual[2:])

    def max_errors(xs, ys):
        return [float((x-y).abs().max()) for x, y in zip(xs, ys)]

    forward_errors = max_errors(out, ref)
    for x, y in zip(out, ref):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-6)
    # Independent adjoints include coverage/covariance and expected-depth losses.
    weights = [randn(*y.shape) * k for y, k in zip(ref, (.001, .5, 1., 1., .001))]
    g = torch.autograd.grad(out, inputs, weights, retain_graph=True)
    g_ref = torch.autograd.grad(ref, inputs, weights)
    relative = [float((x-y).norm() / y.norm().clamp_min(1e-12)) for x, y in zip(g, g_ref)]
    print(f"ODE projection aa={antialias}: max absolute errors forward={forward_errors}, "
          f"backward={max_errors(g, g_ref)}, relative gradient L2={relative}")
    for x, y in zip(g, g_ref):
        torch.testing.assert_close(x, y, atol=2e-4, rtol=1e-4)
    # Missing depth/covariance adjoints (RGB), and invalid pixels produce zero gradient.
    invalid_grad = torch.autograd.grad(out[0][:2].sum(), inputs)
    assert all(x.count_nonzero() == 0 for x in invalid_grad)


@CUDA
def test_fused_projection_empty():
    lengths = [(0, 3), (0, 4), (0, 3), (0,), (5, 3, 3), (5, 3)]
    inputs = [torch.zeros(shape, device="cuda", requires_grad=True) for shape in lengths]
    pixels, valid, _, _, _, _ = project_ode(*inputs, inputs[0].new_ones(4), 8, 8, False)
    assert pixels.shape == (0, 5, 2) and valid.numel() == 0
    assert all(x.count_nonzero() == 0 for x in torch.autograd.grad(pixels.sum(), inputs))
