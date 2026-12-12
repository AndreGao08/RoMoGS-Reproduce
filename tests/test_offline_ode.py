import json
import math
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
from plyfile import PlyData
import pytest
from scipy.special import lpmv
import torch
import torch.nn.functional as F

from romo_gs.frozen_map import load_model, render_model, save_model
from romo_gs.geometry import Camera, eval_sh, sh0_rgb, so3_exp
from romo_gs.mapping import ONLINE_DIR, map_sequence
from romo_gs.offline_ode import density_control, initialize, ndc_position_gradient, reset_opacities, scene_optimizer
from romo_gs.protocol import TRAIN_IDS
from romo_gs.report import evaluate_scene
from test_mapping import synthetic_manifest


def observations(device):
    xyz = torch.tensor([[-.2, .1, 2.], [.1, -.1, 2.2], [.2, .2, 2.6], [0., 0., -1.]], device=device)
    zero = xyz.new_zeros(3)
    view = Camera(xyz.new_tensor([24, 24, 15.5, 15.5]), torch.eye(3, device=device), zero,
                  zero, zero, .02, 32, 32, True)
    return [SimpleNamespace(camera=replace(view, center=zero + shift), landmarks=xyz,
                            rgb=xyz.new_full((32, 32, 3), color))
            for shift, color in [(0, .3), (.01, .5)]]


def test_sh_against_spherical_harmonics():
    rng = np.random.default_rng(11)
    dirs = F.normalize(torch.from_numpy(rng.standard_normal((7, 3))), dim=-1)
    azimuth = torch.atan2(dirs[:, 1], dirs[:, 0]).numpy()
    cos_polar = dirs[:, 2].numpy()
    coeffs = torch.from_numpy(rng.normal(0, .25, (7, 16, 3)))
    basis = []
    for degree in range(4):
        for m in range(-degree, degree+1):
            order = abs(m)
            norm = math.sqrt((2*degree+1) * math.factorial(degree-order) / (4*math.pi*math.factorial(degree+order)))
            y = norm * lpmv(order, degree, cos_polar) * np.exp(1j * order * azimuth)
            basis.append(y.real if m == 0 else math.sqrt(2) * (y.imag if m < 0 else y.real))
        real = torch.from_numpy(np.stack(basis, axis=1))
        expected = ((real[..., None] * coeffs[:, :len(basis)]).sum(1) + .5).clamp_min(0)
        torch.testing.assert_close(eval_sh(degree, coeffs, dirs), expected, atol=2e-14, rtol=2e-14)
    assert torch.equal(eval_sh(0, coeffs, dirs), sh0_rgb(coeffs[:, 0]))


def test_adc_gradient_matches_shared_ndc_displacement():
    width, height = 600, 400
    offset = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    # Autograd differentiates the viewport transform for each independent splat.
    ndc = torch.linspace(-.8, .9, 30, dtype=offset.dtype).reshape(3, 5, 2) + offset[:, None]
    pixels = (ndc + 1) * ndc.new_tensor([width, height]) / 2 - .5
    loss = pixels.sin().sum()
    dp, dndc = torch.autograd.grad(loss, (pixels, offset))
    torch.testing.assert_close(ndc_position_gradient(dp, width, height), dndc.norm(dim=-1))


def test_landmark_seed_and_density_state():
    splats, _ = initialize(observations("cpu"), 3, 10)
    assert len(splats["means"]) == 4
    front = splats["means"][:, 2] > 0
    rgb = sh0_rgb(splats["sh0"].squeeze(1))
    torch.testing.assert_close(rgb[front], torch.full((3, 3), .4))
    torch.testing.assert_close(rgb[~front], torch.full((1, 3), .5))
    opt = scene_optimizer(splats, 1.)
    sum(p.sum() for p in splats.values()).backward()
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        splats["scales"].fill_(math.log(.005))
        splats["scales"][1] = math.log(.02)
        splats["opacities"][2] = -10
        splats["scales"][3] = math.log(.2)
    old = {k: {n: v.clone() for n, v in opt.state[p].items()} for k, p in splats.items()}
    event = density_control(splats, opt, torch.ones(4), 1., .0002, 4, True)
    assert (event["cloned"], event["split"], event["pruned"]) == (1, 1, 2)
    for group in opt.param_groups:
        key = group["name"]
        new, = group["params"]
        assert new is splats[key]
        for name in ("exp_avg", "exp_avg_sq"):
            moment = opt.state[new][name]
            assert moment.shape == new.shape
            torch.testing.assert_close(moment[:1], old[key][name][:1])
            assert moment[1:].count_nonzero() == 0
        assert opt.state[new]["step"] == old[key]["step"]
    torch.testing.assert_close(splats["scales"][-2:].exp(), torch.full((2, 3), .02 / 1.6))
    reset_opacities(splats, opt)
    assert splats["opacities"].sigmoid().max() <= .050001
    assert splats["opacities"].sigmoid().max() >= .049999
    assert opt.state[splats["opacities"]]["exp_avg"].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA raster required")
def test_sh_ply_layout_and_pose_gradient(tmp_path):
    obs = observations("cuda")
    splats, _ = initialize(obs, 3, 10)
    with torch.no_grad():
        splats["scales"].fill_(math.log(.1))
        splats["opacities"].fill_(0.)
        splats["sh_rest"].copy_(torch.arange(45, device="cuda").reshape(15, 3) / 50)
    save_model(tmp_path, splats)
    vertex = PlyData.read(tmp_path / "point_cloud.ply")["vertex"]
    np.testing.assert_allclose(vertex["f_rest_15"], 1/50)
    model = load_model(tmp_path, "cuda")
    torch.testing.assert_close(model[-1][:, 1:], splats["sh_rest"])
    view = obs[0].camera
    center = view.center.clone().requires_grad_()
    rot = torch.zeros_like(center, requires_grad=True)
    cam = replace(view, exposure=0, center=center, rotation=so3_exp(rot))
    render_model(tuple(t.detach() for t in model), cam, "encoded").square().mean().backward()
    for p in (center, rot):
        assert p.grad.isfinite().all() and p.grad.norm() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA raster required")
def test_offline_twenty_steps_then_score(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    folder.mkdir()
    doc = synthetic_manifest()
    doc["intrinsics"] = [24., 24., 15.5, 15.5]
    doc["tracker"].update(forward_capture=True, native_keyframe_fallback_ids=[], missing_train_ids=[], missing_test_ids=[])
    truth = []
    for i, row in enumerate(doc["frames"]):
        pose = np.eye(4)
        pose[0, 3] = i * .003
        truth.append(pose)
        row["c2w"] = pose.tolist()
        if i in TRAIN_IDS:
            pts = np.array([[-.3, .15, 2.], [.15, -.1, 1.9], [.3, .2, 2.5]])
            np.save(folder / row["landmarks"], np.pad(pts, ((0, 0), (0, 4))))
            cv2.imwrite(str(folder / row["rgb"]), np.full((32, 32, 3), 100, np.uint8))
        else:
            doc["orb_test_poses"]["c2w"][str(i)] = row["c2w"]
    manifest = folder / "sequence.json"
    manifest.write_text(json.dumps(doc))
    run = tmp_path / "map"
    summary = map_sequence(manifest=manifest, output=run, trainer="offline", exposure_model="ode", iterations=20)
    assert sum(summary["visits"].values()) == 20 and max(summary["visits"].values()) == 1
    for path, step in [(run / ONLINE_DIR, 10), (run, 20)]:
        ctrl = json.loads((path / "control.json").read_text())
        assert ctrl["base_velocity_source"] == "zero" and ctrl["completed_iterations"] == step
        rows = json.loads((path / "camera_motion.json").read_text())
        assert {r["dataset_index"] for r in rows} == set(TRAIN_IDS)
        assert all(r["velocity"] == [0., 0., 0.] for r in rows)
    # Held-out RGBs only become accessible after mapping.
    for row in doc["frames"]:
        if row["split"] == "test":
            cv2.imwrite(str(folder / row["rgb"]), np.full((32, 32, 3), 100, np.uint8))
    from romo_gs import test_pose_eval
    fit_pose = test_pose_eval.optimize_pose
    monkeypatch.setattr(test_pose_eval, "optimize_pose", lambda *args: fit_pose(*args, schedule=[(1, 2, .001, .001)]))
    metrics = SimpleNamespace(measure=lambda rgb, target: dict(psnr=float(-10*(rgb-target).square().mean().log10()),
                                                               lpips=0., ssim=0.))
    scored = evaluate_scene(tmp_path, np.stack(truth), metrics, torch.device("cuda"))
    for stage in scored["stages"].values():
        assert stage["gaussians"] == 3 and np.isfinite(stage["test_pose_opt"]["mean"]["psnr"])
