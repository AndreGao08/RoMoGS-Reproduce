"""CPU checks for the synthetic visibility controls."""
import math

import numpy as np
import pytest
import torch

from scripts.validate_visibility import SCENES, diagnose, project
from scripts.visibility_ablation import compare, composite, sparse_alpha
from romo_gs.geometry import Camera, project_parameters, so3_exp
from romo_gs.shutter import shutter_moments


@pytest.mark.parametrize("scene", SCENES)
def test_pinhole_scanline_matches_general_projection(scene):
    t = torch.tensor([.37], dtype=torch.float64)
    points, (dx, dz, yaw) = SCENES[scene]
    means = t.new_tensor([[x, 0., z] for x, z, _ in points])
    basis = t.new_tensor([s for _, _, s in points])[:, None, None] * torch.eye(3)
    rotation = so3_exp(t * t.new_tensor([0., yaw, 0.]))
    zero = t.new_zeros(3)
    cam = Camera(t.new_tensor([100., 100., 32., 32.]), rotation, t*t.new_tensor([dx, 0., dz]),
                 zero, zero, 0., 65, 65)
    xy, _, _, depth, _, _, covariance = project_parameters(means, basis, None, None, cam)
    p, valid, z, cov = project(scene, t)
    assert valid.all()
    torch.testing.assert_close((p[:, 0] + 32, z[:, 0], cov[:, 0]), (xy, depth, covariance))


def test_static_and_axial_scanlines():
    assert max(diagnose("static", 128)["rgb_mae"].values()) < 1e-12
    axial = diagnose("axial", 512)
    assert axial["variance_px2_start_end"] == pytest.approx([16.3, 144.3])
    error = axial["rgb_mae"]
    # Matching the mean covariance cannot represent the whole mixture of scales.
    assert 0 < error["offline"] < error["midpoint"] < error["online"]


def test_covariation_without_order_change():
    case = diagnose("covarying", 512)
    assert case["reversed_fraction"] == 0
    assert case["alpha_cov_at_center"] > .08
    error = case["rgb_mae"]
    assert error["fixed_order_only"] == 0
    assert error["mean_alpha_fixed_order"] > .01
    assert 0 < error["offline"] < error["online"]


def test_axial_edge_changes_visibility_without_a_depth_swap():
    example = diagnose("axial_edge", 512)
    assert example["reversed_fraction"] == 0
    assert example["rgb_mae"]["fixed_order_only"] == 0
    assert example["rgb_mae"]["mean_alpha_fixed_order"] > .001


@pytest.mark.parametrize("scene", ["covarying", "order_flip", "axial_edge"])
def test_grid_compositor_agrees_with_dense_ellipses(scene):
    nodes = project(scene, torch.linspace(-.5, .5, 5, dtype=torch.float64))
    nodes[0].add_(32)
    moments = shutter_moments(*nodes, True)
    opacity = np.array([.85, .7])
    colors = np.array([[1., 0., 0.], [0., 1., 1.]])
    px, ids, a = sparse_alpha(moments, opacity, np.array([13, 13]), 5)
    center, depth, _, conic, gain = [p.numpy() for p in moments]
    actual = composite(px, ids, a, depth[ids], colors, 13*13)
    y, x = np.mgrid[2:65:5, 2:65:5]
    u = x.ravel() - center[..., 0, None]
    v = y.ravel() - center[..., 1, None]
    q = conic[..., 0, None]*u**2 + conic[..., 2, None]*v**2
    alpha = gain[..., None] * opacity[:, None, None] * np.exp(-q/2)
    red, cyan = np.where(alpha >= 1/255, alpha, 0.)
    first = (depth[0] <= depth[1])[:, None]
    r = red * np.where(first, 1., 1. - cyan)
    c = cyan * np.where(first, 1. - red, 1.)
    np.testing.assert_allclose(actual, np.stack((r, c, c), -1).mean(0), atol=1e-12)
    if scene == "covarying":
        result = compare(nodes, opacity, colors, 65, 65, 5)
        assert result["order"] == 0
        assert result["temporal_alpha"] > result["two_halves"] > 0


def test_depth_crossing_under_yaw():
    case = diagnose("order_flip", 512)
    # z1-z2 = -.22 sin(yaw) - .004 cos(yaw) during a uniform -.1 to +.1 rad yaw.
    fraction = .5 - math.atan(.004/.22)/.2
    assert case["reversed_fraction"] == pytest.approx(fraction, abs=1/512)
    error = case["rgb_mae"]
    assert error["fixed_order_only"] > .04
    assert 0 < error["offline"] < error["fixed_order_only"]
