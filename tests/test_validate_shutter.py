"""Replay the exported time field on CPU, including its independent motion checks."""
from dataclasses import replace
import json

import pytest
import torch

from romo_gs.geometry import Camera, so3_exp
from romo_gs.time_shutter import TimeShutter
from scripts.validate_shutter import time_poses, time_renderer


def test_time_pose_replay_uses_the_midpoint_and_applies_each_rate_once(tmp_path):
    field = TimeShutter()
    # Constant learned rate plus the linear prior in a rotated camera.
    with torch.no_grad():
        field.field[-1].bias[0] = .08
    code = torch.zeros(16)
    code[0] = .12
    field.save_motion(tmp_path, {3: code}, {3: .02})
    shutter = TimeShutter.load(tmp_path, "cpu")
    row, = json.loads((tmp_path / "camera_motion.json").read_text())
    rotation = so3_exp(torch.tensor([.1, .3, .7]))
    center = torch.tensor([.8, -.1, .5])
    camera = Camera(torch.ones(4), rotation, center, code[:3]/.02, code[3:6], .02, 8, 8)
    rotations, centers = time_poses(shutter, row, camera)
    offsets = torch.linspace(-.1, .1, 5)[:, None]
    torch.testing.assert_close(rotations, rotation.expand(5, 3, 3))
    torch.testing.assert_close(centers, center + offsets * rotation[:, 0])
    with pytest.raises(ValueError, match="timing"):
        time_poses(shutter, row, replace(camera, exposure=.03))
    with pytest.raises(ValueError, match="velocity"):
        time_poses(shutter, dict(row, velocity=[0.]*3), camera)
    row["residual_body_twists"][0][2] += .01
    with pytest.raises(ValueError, match="residual twists"):
        time_poses(shutter, row, camera)


def test_replay_distinguishes_shared_shape_from_shared_depth_order():
    stream = dict(trainer="stream", shutter_intervals=1)
    assert time_renderer(stream) == "ellipse"
    assert time_renderer(dict(stream, transmissions=2)) == "dual"
    assert time_renderer(dict(trainer="refine", shutter_intervals=4)) == "layered"
    shared = dict(shutter_intervals=4, transmissions=4, shared_depth_order=True)
    assert time_renderer(dict(shared, trainer="refine")) == "shared"
    assert time_renderer(dict(shared, trainer="stream")) == "shared"
    temporal = dict(shared, trainer="stream", online_approximation="regressed_motion_shared_ellipse")
    assert time_renderer(temporal) == "temporal"
    with pytest.raises(ValueError, match="interval count"):
        time_renderer(dict(temporal, shutter_intervals=1))
    with pytest.raises(ValueError, match="four transmissions"):
        time_renderer(dict(temporal, transmissions=2))
    with pytest.raises(ValueError, match="shared depth order"):
        time_renderer(dict(temporal, shared_depth_order=False))


@pytest.mark.parametrize("model", ["ellipse", "layered", "dual", "shared", "temporal"])
def test_linear_only_keeps_the_trained_renderer_and_sweep(tmp_path, monkeypatch, model):
    from types import SimpleNamespace

    from scripts import validate_shutter as replay

    zero = torch.zeros(3)
    view = Camera(torch.tensor([6., 6., 4., 4.]), torch.eye(3), zero, zero, zero, .02, 8, 8, True)
    splats = dict(means=torch.tensor([[0., 0., 2.]]), quats=torch.tensor([[1., 0., 0., 0.]]),
                  opacities=torch.zeros(1), scales=torch.zeros(1, 3))
    ticks = torch.linspace(-.5, .5, 5)[:, None]
    shutter = TimeShutter()
    with torch.no_grad():
        shutter.field[-1].bias[0] = .08
    code = torch.zeros(16)
    code[0] = .4
    shutter.save_motion(tmp_path, {0: code}, {0: view.exposure})
    row, = json.loads((tmp_path / "camera_motion.json").read_text())
    calls = []

    def chord(*args, moments):
        return (torch.zeros(1, 2), None, args[6][:2][None], torch.ones(1), None, None,
                torch.tensor([[1., 0., 1.]])), None

    def project(means, quats, scales, rotations, centers, *args):
        calls.append(("ellipse", centers))
        return (centers[None, :, :2], torch.ones(1, 5, dtype=torch.bool), torch.ones(1, 5),
                torch.tensor([1., 0., 1.]).expand(1, 5, 3))

    def layered(means, quats, scales, opacity, rgb, poses, view, config, transfer):
        calls.append(("layered", poses[1]))
        assert not config.ode_midpoint and view.antialias
        return SimpleNamespace(rgb="layered"), None

    def visibility(splats, colors, poses, view, *, intervals, temporal):
        assert not (intervals and temporal)
        name = "temporal" if temporal else "shared" if intervals else "dual"
        calls.append((name, poses[1]))
        return SimpleNamespace(rgb=name), None

    monkeypatch.setattr(replay, "project_shutter", chord)
    monkeypatch.setattr(replay, "project_shutter_nodes", project)
    monkeypatch.setattr(replay, "render_ode", layered)
    monkeypatch.setattr(replay, "render_visibility", visibility)
    monkeypatch.setattr(replay, "rasterize", lambda proj, tiles, h, w, exposure, *args: SimpleNamespace(rgb=exposure))
    args = (splats, torch.ones(1, 3), view, ticks, row)
    assert dict(replay.predictions(*args, None, None)) == {"sharp": 0., "ellipse": 0., "integral": 1.}
    images = dict(replay.predictions(*args, shutter, model))
    assert images["linear_only"] == images[model]
    expected = ["ellipse", model, "layered"] if model in ("dual", "shared", "temporal") else ["ellipse", "layered"]
    assert [name for name, _ in calls] == [*expected, model]
    for (_, centers), rate in zip(calls, [*[.48]*len(expected), .4], strict=True):
        torch.testing.assert_close(centers, ticks * torch.tensor([rate, 0., 0.]))
