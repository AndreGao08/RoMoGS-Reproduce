"""Numerical checks for Eqs. (2)–(4), camera motion, and tile coverage."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .geometry import Camera, project, project_parameters, so3_exp
from .lm import pcg
from .render import composite, integrated_kernel, quadratic, render, tile_lists


def exposure_check(device, figure):
    steps = torch.arange(-40, 41, dtype=torch.float64, device=device)
    yy, xx = torch.meshgrid(steps, steps, indexing="ij")
    delta = torch.stack((xx, yy), -1)
    cov = delta.new_tensor([[11.0, -13.0], [-13.0, 25.0]])
    inverse = cov.inverse()
    conic = inverse[(0, 0, 1), (0, 1, 1)]
    speed = delta.new_tensor([37.0, 0.0])

    def numerical(nodes, weights):
        shifted = delta[..., None, :] + speed * nodes[:, None]
        static = (-quadratic(shifted, conic, shifted) / 2).exp()
        return static @ weights

    def sampled(n):
        time = torch.linspace(-0.5, 0.5, n, dtype=delta.dtype, device=device)
        return numerical(time, torch.full_like(time, 1 / n))

    x, w = np.polynomial.legendre.leggauss(128)
    target = numerical(delta.new_tensor(x / 2), delta.new_tensor(w / 2))
    analytic = integrated_kernel(delta, conic, speed, 1.0)
    static = integrated_kernel(delta, conic, speed, 0.0)
    quiet = integrated_kernel(
        delta, conic, torch.zeros_like(speed, requires_grad=True), 1.0
    )
    sample5, sample100 = sampled(5), sampled(100)
    torch.testing.assert_close(analytic, target, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(quiet, static, atol=0, rtol=0)
    short_speed = delta.new_tensor([0.02, 0.01], requires_grad=True)
    short = integrated_kernel(delta, conic, short_speed, 0.02)
    shift = delta[..., None, :] + short_speed * delta.new_tensor(x / 2)[:, None] * 0.02
    short_reference = (-quadratic(shift, conic, shift) / 2).exp() @ delta.new_tensor(
        w / 2
    )
    torch.testing.assert_close(short, short_reference, atol=1e-12, rtol=1e-10)
    (short_gradient,) = torch.autograd.grad(short.square().sum(), short_speed)
    (short_reference_gradient,) = torch.autograd.grad(
        short_reference.square().sum(), short_speed
    )
    assert short_gradient.abs().max() > 1e-8
    torch.testing.assert_close(
        short_gradient, short_reference_gradient, atol=1e-10, rtol=1e-6
    )
    for dtype in (torch.float32, torch.float64):
        pixel = delta[37:44, 27:54].to(dtype).requires_grad_()
        velocity = speed.to(dtype).requires_grad_()
        derivatives = torch.autograd.grad(
            integrated_kernel(pixel, conic.to(dtype), velocity, 1.0).sum(),
            (pixel, velocity),
        )
        assert all(torch.isfinite(value).all() for value in derivatives)
    torch.autograd.gradcheck(
        lambda d, v: integrated_kernel(d, conic, v, 1.0),
        (delta[38:42, 33:48].requires_grad_(), speed.requires_grad_()),
    )
    if figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 4, figsize=(9.8, 2.5), layout="constrained")
        labels = ("Static", "5 time samples", "100 time samples", "Analytic exposure")
        for ax, data, label in zip(axs, (static, sample5, sample100, analytic), labels):
            ax.imshow(
                data.detach().cpu(),
                cmap="Purples",
                vmin=0,
                vmax=0.48,
                interpolation="nearest",
                extent=(-40, 40, 40, -40),
            )
            ax.set_title(label, fontsize=11)
            ax.set_axis_off()
        axs[0].annotate(
            "",
            xy=(19, 0),
            xytext=(1, 0),
            arrowprops={"color": "#222222", "width": 0.6, "headwidth": 5},
        )
        fig.savefig(figure, dpi=180, facecolor="white")
        plt.close(fig)
    return {
        "analytic_max_error": float((analytic - target).abs().max()),
        "sampled5_max_error": float((sample5 - target).abs().max()),
        "sampled100_max_error": float((sample100 - target).abs().max()),
    }


def raster_check(device):
    generator = torch.Generator(device=device).manual_seed(42)
    camera = Camera(
        torch.tensor([30, 31, 17, 12], dtype=torch.float64, device=device),
        torch.eye(3, dtype=torch.float64, device=device),
        torch.zeros(3, dtype=torch.float64, device=device),
        torch.tensor([0.8, -1.4, 0.05], dtype=torch.float64, device=device),
        torch.tensor([0.8, 0.3, -0.6], dtype=torch.float64, device=device),
        0.073,
        25,
        33,
    )
    theta = torch.randn(
        (31, 13), dtype=torch.float64, device=device, generator=generator
    )
    theta[:, 0:2] *= 0.65
    theta[:, 2] = theta[:, 2].abs() + 1.1
    theta[:, 3:6] = theta[:, 3:6] / 4 - 2.5
    projection = project(theta, camera)
    eps = 1e-6

    def at(time):
        return Camera(
            camera.intrinsics,
            camera.rotation @ so3_exp(time * camera.angular),
            camera.center + time * (camera.rotation @ camera.velocity),
            camera.velocity,
            camera.angular,
            camera.exposure,
            camera.height,
            camera.width,
        )

    numeric = (project(theta, at(eps))[0] - project(theta, at(-eps))[0]) / (2 * eps)
    torch.testing.assert_close(projection[2], numeric, atol=1e-8, rtol=1e-8)

    # A far off-screen center with large uncertainty along its viewing ray.
    # Its EWA covariance uses the image-margin limit, while the center and
    # motion still use the unmodified perspective projection.
    outside = theta.new_tensor([[20.0, 0.0, 2.0]])
    basis = theta.new_tensor([0.01, 0.03, 0.4]).diag_embed()[None]

    def linear(view):
        return project_parameters(
            outside, basis, theta.new_ones(1), theta.new_zeros((1, 3)), view
        )

    projected = linear(camera)
    limit = 1.15 * camera.width - 17.5
    variance_x = (30 / 2 * 0.01) ** 2 + (limit / 2 * 0.4) ** 2 + 0.3
    torch.testing.assert_close(projected[6][0, 0], theta.new_tensor(variance_x))
    torch.testing.assert_close(projected[0][0, 0], theta.new_tensor(317.0))
    numeric_outside = (linear(at(eps))[0] - linear(at(-eps))[0]) / (2 * eps)
    torch.testing.assert_close(projected[2], numeric_outside, atol=1e-6, rtol=1e-8)

    y = torch.arange(camera.height, device=device)
    x = torch.arange(camera.width, device=device)
    xy = torch.cartesian_prod(y, x)[:, [1, 0]].to(theta)[None]
    order = projection[3].argsort()[None]
    for mode in ("sharp", "analytic", "sampled"):
        tiled = render(theta, camera, mode, samples=5).rgb
        dense, _ = composite(projection, order, xy, camera.exposure, mode, samples=5)
        torch.testing.assert_close(
            tiled, dense.reshape_as(tiled), atol=1e-10, rtol=1e-10
        )

    # Verify the opacity hook against explicit independent scalar pixel Jacobians.
    theta = theta[:3].detach().requires_grad_()
    data = project(theta, camera)
    order = data[3].argsort()[None]
    score = theta.new_zeros(len(theta))
    px = data[0][None].detach() + 0.173
    color, _ = composite(data, order, px, camera.exposure, "analytic", score=score)
    loss = color.square().sum()
    loss.backward()

    def pixel_loss(opacity):
        c, _ = composite(
            (*data[:4], opacity, *data[5:]), order, px, camera.exposure, "analytic"
        )
        return c.square().sum(-1).flatten()

    expected = (
        torch.autograd.functional.jacobian(pixel_loss, data[4].detach()).square().sum(0)
    )
    torch.testing.assert_close(expected, score, atol=1e-12, rtol=1e-9)
    a = theta.new_tensor([[4.0, 1.0], [1.0, 3.0]])
    rhs = theta.new_tensor([1.0, 2.0])
    torch.testing.assert_close(
        pcg(lambda v: a @ v, rhs, a.diag()), torch.linalg.solve(a, rhs)
    )


def cuda_parity():
    generator = torch.Generator(device="cuda").manual_seed(168)
    dev = "cuda"
    theta = torch.randn((47, 13), device=dev, generator=generator)
    theta[:, 2] = theta[:, 2].abs() + 1.2
    theta[:, 3:6] = theta[:, 3:6] / 2 - 2.6
    base = Camera(
        torch.tensor([45, 41, 23.0, 15.0], device=dev),
        torch.eye(3, device=dev),
        torch.zeros(3, device=dev),
        torch.tensor([0.6, -1.4, 0.05], device=dev),
        torch.tensor([0.9, 0.35, -0.6], device=dev),
        0.071,
        31,
        47,
    )
    probes = (
        torch.randn((base.height, base.width, 4), device=dev, generator=generator) / 100
    )
    errors = {}
    for mode, strength in (
        ("sharp", 1),
        ("analytic", 1),
        ("analytic", 0.05),
        ("analytic", 0.00015),
        ("sampled", 1),
    ):
        records = []
        for backend in ("torch", "cuda"):
            camera_motion = (
                torch.cat([base.velocity, base.angular]).mul(strength).requires_grad_()
            )
            scene = theta.detach().clone().requires_grad_()
            score = scene.new_zeros(len(scene)) if mode != "sampled" else None
            cam = replace(base, velocity=camera_motion[:3], angular=camera_motion[3:])
            im = render(
                scene,
                cam,
                mode,
                samples=5,
                score=score,
                color_transfer="srgb",
                backend=backend,
            )
            val = torch.cat([im.rgb, im.coverage[..., None]], dim=-1)
            gp, gc = torch.autograd.grad(
                (val * probes).sum(), (scene, camera_motion), allow_unused=True
            )
            records.append(
                (
                    val.detach(),
                    gp,
                    gc if gc is not None else torch.zeros_like(camera_motion),
                    score,
                )
            )
        name = f"{mode}_{strength}"
        errors[name] = []
        for i, (reference, out) in enumerate(zip(*records)):
            if reference is None:
                continue
            torch.testing.assert_close(
                out, reference, atol=5e-5 if i < 3 else 2e-7, rtol=0.01
            )
            errors[name].append(float((out - reference).abs().max()))
    return errors


def cuda_depth_and_visibility():
    from .cuda_renderer import compact_tile_indices, rasterize

    scene = torch.zeros((2, 13), device="cuda")
    scene[:, 2] = 2
    scene[:, 3:6] = -2.6
    scene[1, 9] = -15
    scene.requires_grad_()
    camera = Camera(
        scene.new_tensor([45, 41, 23, 15]),
        torch.eye(3, device=scene.device),
        scene.new_zeros(3),
        scene.new_tensor([0.6, -1.4, 0.05]),
        scene.new_tensor([0.9, 0.35, -0.6]),
        0.071,
        31,
        47,
    )
    errors = {}
    for exposure in (0.0, camera.exposure):
        cam = replace(camera, exposure=exposure)
        proj = project(scene, cam)
        tile_args = (
            proj[0],
            proj[2],
            proj[3],
            proj[6],
            exposure,
            cam.height,
            cam.width,
            8,
        )
        tiles = tile_lists(*tile_args, compact=True)
        padded = tile_lists(*tile_args)
        for sparse_index, padded_index in zip(
            compact_tile_indices(tiles), compact_tile_indices(padded)
        ):
            torch.testing.assert_close(sparse_index, padded_index, rtol=0, atol=0)
        shape = (tiles, cam.height, cam.width, exposure, "analytic", 5)
        observed = scene.new_zeros(len(scene), dtype=torch.int32)
        fused = rasterize(
            proj, *shape, None, "encoded", expected_depth=True, observed=observed
        )
        with torch.no_grad():
            depth_rgb = proj[3][:, None].expand(-1, 3)
            separate = rasterize(
                (*proj[:5], depth_rgb, proj[6]), *shape, None, "encoded"
            )
            expected = separate.rgb[..., 0] / fused.coverage.clamp_min(1e-8)
        assert not fused.expected_depth.requires_grad
        torch.testing.assert_close(fused.expected_depth, expected, rtol=0, atol=1e-6)
        assert fused.visible.tolist() == [True, True]
        torch.autograd.grad(fused.rgb.sum(), scene)
        assert observed.tolist() == [1, 0]
        errors[str(exposure)] = float((fused.expected_depth - expected).abs().max())
    for size in (8, 16):
        empty = tile_lists(
            scene[:0, :2],
            scene[:0, :2],
            scene[:0, 2],
            scene[:0, 3:6],
            camera.exposure,
            camera.height,
            camera.width,
            size,
            compact=True,
        )
        ids, offsets = compact_tile_indices(empty)
        assert ids.numel() == 0 and offsets.numel() == empty.rows * empty.columns + 1
        assert torch.count_nonzero(offsets) == 0
    mixed = scene.detach().clone().requires_grad_()
    with torch.no_grad():
        mixed[1, :3] = mixed.new_tensor([0.10, -0.10, 2.5])
        mixed[1, 9] = 0.75
    proj = project(mixed, camera)
    exposure = camera.exposure
    tiles = tile_lists(
        proj[0],
        proj[2],
        proj[3],
        proj[6],
        exposure,
        camera.height,
        camera.width,
        8,
        compact=True,
    )
    for n in (5, 10):
        sampled = rasterize(
            proj,
            tiles,
            camera.height,
            camera.width,
            exposure,
            "sampled",
            n,
            None,
            "encoded",
            expected_depth=True,
        )
        numerator = sampled.coverage.new_zeros(sampled.coverage.shape)
        coverage = torch.zeros_like(numerator)
        for i in range(n):
            moved = proj[0] + proj[2] * exposure * (i / (n - 1) - 0.5)
            frame = rasterize(
                (moved, *proj[1:]),
                tiles,
                camera.height,
                camera.width,
                0,
                "sharp",
                5,
                None,
                "encoded",
                expected_depth=True,
            )
            numerator += frame.coverage * frame.expected_depth
            coverage += frame.coverage
        expected = numerator / coverage.clamp_min(1e-8)
        assert not sampled.expected_depth.requires_grad
        torch.testing.assert_close(sampled.coverage, coverage / n, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            sampled.expected_depth, expected, rtol=1e-5, atol=1e-6
        )
        errors[f"sampled_{n}"] = float((sampled.expected_depth - expected).abs().max())
    return errors


def spatial_ssim_check():
    from .full_lm import SpatialSSIM, photometric_terms, spatial_residual_linearization

    g = torch.Generator().manual_seed(376)
    prediction, target, image_direction, residual_direction = torch.rand(
        (4, 5, 8, 3), generator=g, dtype=torch.float64
    )
    spatial = SpatialSSIM(prediction, target)

    def residual(image):
        return photometric_terms(image, target, huber_rgb=True)[1]

    _, expected_jvp = torch.func.jvp(residual, (prediction,), (image_direction,))
    _, adjoint = torch.func.vjp(residual, prediction)
    (expected_vjp,) = adjoint(residual_direction)
    actual_jvp = spatial.jvp(image_direction)
    actual_vjp = spatial.vjp(residual_direction)
    torch.testing.assert_close(expected_jvp, actual_jvp, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(expected_vjp, actual_vjp, atol=1e-12, rtol=1e-10)
    gradient, _, _, _ = spatial_residual_linearization(prediction, target)
    expected_gradient = torch.func.grad(
        lambda image: sum(
            r.square().sum() / 2
            for r in photometric_terms(image, target, huber_rgb=True)
        )
    )(prediction)
    torch.testing.assert_close(expected_gradient, gradient, atol=1e-12, rtol=1e-10)
    return dict(
        jvp_max=float((expected_jvp - actual_jvp).abs().max()),
        vjp_max=float((expected_vjp - actual_vjp).abs().max()),
        loss_gradient_max=float((expected_gradient - gradient).abs().max()),
    )


def full_lm_check():
    from .full_lm import (
        Linearization,
        full_lm_step,
        photometric_terms,
        residual_cost,
        residual_linearization,
    )

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(18)
    camera = Camera(
        torch.tensor([12.0, 13.0, 5.0, 4.0], device=dev),
        torch.eye(3, device=dev),
        torch.zeros(3, device=dev),
        torch.tensor([0.8, -0.25, 0.0], device=dev),
        torch.tensor([0.45, -0.2, 0.1], device=dev),
        0.055,
        9,
        11,
    )
    t = torch.randn((6, 13), device=dev, generator=g)
    t[:, :2] *= 0.16
    t[:, 2] = t[:, 2].abs() + 1.0
    t[:, 3:6] = t[:, 3:6] * 0.15 - 2.6
    xy = torch.cartesian_prod(
        torch.arange(camera.height, device=dev), torch.arange(camera.width, device=dev)
    )[:, [1, 0]].float()[None]
    ids = project(t, camera)[3].argsort()[None]

    def p(x):
        return composite(
            project(x, camera),
            ids,
            xy,
            camera.exposure,
            "analytic",
            color_transfer="gamma22",
        )[0].reshape(9, 11, 3)

    output = p(t)
    vectors = torch.randn(t.shape, device=dev, generator=g)
    residual = torch.rand(output.shape, device=dev, generator=g) - 0.5
    weight = torch.rand(output.shape, device=dev, generator=g) + 0.1
    j = torch.func.jacfwd(lambda x: p(x).flatten())(t)
    s = Linearization(t, camera, "analytic", "gamma22")
    expected = [
        (j * vectors).sum((-1, -2)),
        (j * residual.reshape(-1, 1, 1)).sum(0),
        (j.square() * weight.reshape(-1, 1, 1)).sum(0),
    ]
    observed = [s.jvp(vectors).flatten(), s.vjp(residual), s.diagonal(weight)]
    errors = {}
    for name, reference, actual in zip(("jvp", "vjp", "diagonal"), expected, observed):
        errors[name] = float((reference - actual).abs().max())
        torch.testing.assert_close(reference, actual, atol=2e-5, rtol=2e-3)
    teacher = t.clone()
    teacher[:, 10:] += 0.25
    target = p(teacher)
    result, accepted = full_lm_step(t, camera, target, "analytic", "gamma22", 8)
    before = float((p(t) - target).abs().mean())
    after = float((p(result) - target).abs().mean())
    assert accepted and after < before
    photometric_cases = {}
    for name, residual_kind, average_pixels in (
        ("photometric", "photometric", False),
        ("huber_ssim", "huber_ssim", False),
        ("huber_ssim_pixel_mean", "huber_ssim", True),
        ("huber_ssim_spatial", "huber_ssim_spatial", False),
    ):
        result, accepted_step = full_lm_step(
            t,
            camera,
            target,
            "analytic",
            "gamma22",
            8,
            residual_kind=residual_kind,
            average_pixels=average_pixels,
        )
        if residual_kind == "huber_ssim_spatial":
            cost_before, cost_after = (
                float(
                    residual_cost(
                        photometric_terms(picture, target, huber_rgb=True),
                        residual_kind,
                    )
                )
                for picture in (output, p(result))
            )
        else:
            cost_before = float(
                residual_linearization(output, target, residual_kind)[2]
            )
            cost_after = float(
                residual_linearization(p(result), target, residual_kind)[2]
            )
        assert accepted_step and cost_after < cost_before
        photometric_cases[name] = {"before": cost_before, "after": cost_after}

    # Degree-zero SH permits radiance above white before compositing. Check
    # the linearization against a differentiable render with an image-space clip.
    native = t.clone()
    native[:, 10:] += 10
    native[0, 10] = -3

    def native_picture(x):
        projection = project(x, camera, native_sh0=True)
        pixels, _ = composite(
            projection, ids, xy, camera.exposure, "analytic", color_transfer="gamma22"
        )
        return pixels.reshape(9, 11, 3)

    assert float(native_picture(native).max()) > 1
    native_j = torch.func.jacfwd(lambda x: native_picture(x).clamp(0, 1).flatten())(
        native
    )
    linear = Linearization(native, camera, "analytic", "gamma22", native_sh0=True)
    native_expected = [
        (native_j * vectors).sum((-1, -2)),
        (native_j * residual.reshape(-1, 1, 1)).sum(0),
        (native_j.square() * weight.reshape(-1, 1, 1)).sum(0),
    ]
    native_observed = [
        linear.jvp(vectors).flatten(),
        linear.vjp(residual),
        linear.diagonal(weight),
    ]
    native_errors = {}
    for name, reference, actual in zip(
        ("jvp", "vjp", "diagonal"), native_expected, native_observed
    ):
        native_errors[name] = float((reference - actual).abs().max())
        torch.testing.assert_close(reference, actual, atol=1e-4, rtol=2e-3)
    sampled_errors = {}
    for samples, tile_size in ((5, 8), (10, 8), (10, 16)):

        def sampled_picture(theta):
            image, _ = composite(
                project(theta, camera),
                ids,
                xy,
                camera.exposure,
                "sampled",
                samples=samples,
                color_transfer="gamma22",
            )
            return image.reshape(camera.height, camera.width, 3)

        jac = torch.func.jacfwd(lambda x: sampled_picture(x).flatten())(t)
        system = Linearization(
            t, camera, "sampled", "gamma22", tile_size, samples=samples
        )
        reference = {
            "jvp": (jac * vectors).sum((-1, -2)),
            "vjp": (jac * residual.reshape(-1, 1, 1)).sum(0),
            "diagonal": (jac.square() * weight.reshape(-1, 1, 1)).sum(0),
        }
        observed = {
            "jvp": system.jvp(vectors).flatten(),
            "vjp": system.vjp(residual),
            "diagonal": system.diagonal(weight),
        }
        torch.testing.assert_close(
            system.color, sampled_picture(t), atol=1e-6, rtol=1e-5
        )
        for name in reference:
            torch.testing.assert_close(
                reference[name], observed[name], atol=1e-4, rtol=2e-3
            )
        sampled_errors[f"{samples}_tile{tile_size}"] = {
            name: float((reference[name] - observed[name]).abs().max())
            for name in reference
        }
        if tile_size == 8:
            target = sampled_picture(teacher)
            refined, ok = full_lm_step(
                t,
                camera,
                target,
                "sampled",
                "gamma22",
                8,
                residual_kind="huber_ssim",
                samples=samples,
            )
            start = residual_linearization(sampled_picture(t), target, "huber_ssim")[2]
            finish = residual_linearization(
                sampled_picture(refined), target, "huber_ssim"
            )[2]
            assert ok and finish < start
    return {
        "max_errors": errors,
        "native_sh0_max_errors": native_errors,
        "accepted": accepted,
        "l1_before": before,
        "l1_after": after,
        "photometric_cases": photometric_cases,
        "sampled_max_errors": sampled_errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
    values = exposure_check(args.device, args.figure)
    raster_check(args.device)
    values["spatial_ssim_max_errors"] = spatial_ssim_check()
    if torch.device(args.device).type == "cuda":
        values["cuda_parity_max_errors"] = cuda_parity()
        values["cuda_depth_max_errors"] = cuda_depth_and_visibility()
        values["full_lm"] = full_lm_check()
    print(
        json.dumps(
            {
                "device": args.device,
                **values,
                "gradient_check": "passed",
                "motion_projection": "passed",
                "tile_coverage": "passed",
                "opacity_score": "passed",
                "pcg": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
