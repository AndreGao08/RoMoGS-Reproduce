"""A causal input, a single splat per footprint and an immutable BA seed."""
from hashlib import sha256
import json

import cv2
import numpy as np
import pytest
import torch

from romo_gs.frozen_map import load_splats
from romo_gs.mapping_io import ONLINE_DIR, load_native_sequence
from romo_gs.refine import image_reduction, refine
from romo_gs.orb_stream import DirectSequence, UPDATES, replay
from romo_gs.protocol import FRAME_COUNT
from romo_gs.report import BAD_GAUSSIANS, PAPER, PAPER_URL, aggregate, markdown
from romo_gs.stream_mapping import (DEPTH_RATIO, INITIAL_SWEEP_PX, OnlineMap, initial_sweep, midpoint,
                                    shutter_ellipse, warmup, world_centers)


def test_live_feature_budget_only_changes_feature_count():
    from romo_gs.orb_frontend import orb_config
    from romo_gs.orb_stream import SCALE_FACTOR

    k, size = [400., 400., 150., 100.], (200, 300)
    default = orb_config(k, size)
    extra = orb_config(k, size, features=4400)
    assert "ORBextractor.nFeatures: 4000" in default
    live = orb_config(k, size, scale_factor=SCALE_FACTOR)
    assert live == default.replace("scaleFactor: 1.2", "scaleFactor: 1.23")
    assert extra == default.replace("nFeatures: 4000", "nFeatures: 4400")


def test_mass_covariance_and_time_reversal():
    cov = torch.tensor([[2., -.3, 1.], [4., .25, .6]], dtype=torch.float64)
    opacity = torch.tensor([.5, .7], dtype=cov.dtype)
    sweep = torch.tensor([[0., 0.], [5., -4.]], dtype=cov.dtype)
    expanded, conic, gain = shutter_ellipse(cov, opacity, sweep)
    torch.testing.assert_close(shutter_ellipse(cov, opacity, -sweep), (expanded, conic, gain))
    # Direct numerical moments of many translates of the same Gaussian.
    times = (torch.arange(4096, dtype=cov.dtype) + .5) / 4096 - .5
    samples = sweep[:, None] * times[None, :, None]
    delta = samples.transpose(-1, -2) @ samples / len(times)

    def matrix(values):
        return values[:, [0, 1, 1, 2]].view(-1, 2, 2)

    torch.testing.assert_close(matrix(expanded), matrix(cov) + delta, atol=2e-7, rtol=1e-7)
    torch.testing.assert_close(matrix(conic), torch.linalg.inv(matrix(expanded)))
    torch.testing.assert_close(gain * matrix(expanded).det().sqrt(), opacity * matrix(cov).det().sqrt())
    assert torch.autograd.gradcheck(shutter_ellipse, tuple(x.requires_grad_() for x in (cov, opacity, sweep)))


def test_zero_correction_retains_native_gauge():
    r = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    c = torch.tensor([10., -5., 3.])
    torch.testing.assert_close(midpoint(r, c, torch.zeros(6), 1.5), (r, c), atol=0, rtol=0)


@pytest.mark.parametrize("normal", [(1., 0.), (0., 1.), (1., 1.), (1., -1.)])
def test_initial_sweep_follows_weak_image_gradient(normal):
    # Parallel stripes supply a known null direction. Different focal lengths
    # check that the shutter is initialized in pixels, not normalized coordinates.
    k = torch.tensor([500., 320., 16., 12.])
    y, x = torch.meshgrid(torch.arange(25), torch.arange(33), indexing="ij")
    stripes = ((x * normal[0] + y * normal[1]) * .7).sin()
    detail = stripes[..., None].expand(-1, -1, 3)
    motion = initial_sweep(detail, k)
    assert motion.shape == (6,) and not motion[[0, 1, 2, 5]].count_nonzero()
    displacement = torch.stack((motion[4], -motion[3])) * k[:2]
    assert displacement.norm().item() == pytest.approx(INITIAL_SWEEP_PX)
    assert displacement.dot(torch.tensor(normal)).abs() < 1.e-5
    torch.testing.assert_close(initial_sweep(-detail, k), motion)


def test_flat_image_has_finite_nonzero_shutter_seed():
    motion = initial_sweep(torch.zeros(12, 18, 3), torch.tensor([400., 400., 8.5, 5.5]))
    assert torch.isfinite(motion).all() and motion.norm() > 0


def test_offline_scales_end_at_native_resolution():
    scales = [image_reduction(i / 9999) for i in range(10000)]
    assert scales == [8] * 1000 + [4] * 1000 + [2] * 1000 + [1] * 7000
    assert image_reduction(0) == 8 and image_reduction(1) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA image loss required")
@pytest.mark.parametrize("reduction, weight", [(1, .45), (1, .2), (2, .2), (4, .2), (8, .2)])
def test_shared_training_loss_matches_pooled_rgb_and_gradient(reduction, weight):
    from romo_gs.losses import fused_photometric

    fused_ssim = pytest.importorskip("fused_ssim").fused_ssim
    image = torch.rand(1, 3, 97, 131, device="cuda", requires_grad=True)
    target = torch.rand_like(image)
    options = {} if weight == .2 else {"ssim_weight": weight}
    actual = fused_photometric(image, target, reduction, **options)
    pooled = [torch.nn.functional.avg_pool2d(x, reduction, ceil_mode=True) for x in (image, target)]
    expected = (1-weight) * (pooled[0] - pooled[1]).abs().mean() + weight * (1 - fused_ssim(*pooled))
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, image)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, image)[0])
    assert torch.isfinite(grad).all() and grad[..., -1, -1].abs().sum() > 0


def test_native_keyframe_correction_preserves_local_rays_and_depth():
    rays = torch.tensor([[.2, -.3, np.log(2.) / DEPTH_RATIO], [0., .1, 0.]], requires_grad=True)
    owners = torch.tensor([1, 0])
    bases = torch.eye(4, dtype=rays.dtype)[:3].repeat(2, 1, 1)
    before = world_centers(rays, bases, owners)
    bases[1] = rays.new_tensor([[0., -1., 0., 3.], [1., 0., 0., -2.], [0., 0., 1., .5]])
    after = world_centers(rays, bases, owners)
    torch.testing.assert_close(after[0], rays.new_tensor([3.6, -1.6, 2.5]))
    torch.testing.assert_close(after[1], before[1])
    assert torch.autograd.gradcheck(lambda values: world_centers(values, bases, owners), (rays,))


def sample_capture(root, tracked=(1, 2, 3, 8)):
    raw = root / "capture"
    raw.mkdir()
    images = [root / f"{i:03d}.png" for i in range(FRAME_COUNT)]
    poses, points = [], []
    for i, path in enumerate(images):
        poses.append(f"{i} {i/30} ")
        if i not in tracked:
            poses[-1] += "1 -1\n" if i == 0 else "3 -1\n"
            continue
        x = .4 + .01*i
        poses[-1] += f"2 3 {x} .2 0 0 0 0 1\n"
        points.append(f"{i} 3 {x} .2 1 16 16\n")
        if i != 8:  # A held-out PNG must never be opened by mapping or BA.
            cv2.imwrite(str(path), np.full((32, 32, 3), 105+i, np.uint8))
    (raw / "frames.tsv").write_text("".join(f"{i}\t{i/30}\t{p}\n" for i, p in enumerate(images)))
    (raw / "orb_poses.tsv").write_text("".join(poses))
    (raw / "orb_landmarks.tsv").write_text("".join(points))
    (raw / "orb_final.euroc").write_text("This future trajectory must never be read.")
    return DirectSequence(images, np.array([25., 25., 15.5, 15.5]), (32, 32), raw, root/"input")


def test_native_snapshots_omit_tracking_failures_and_ignore_future(tmp_path):
    stream = sample_capture(tmp_path)
    iterator = replay(stream.raw, stream.images)
    assert stream.append(*next(iterator), "cpu") is None
    first = stream.append(*next(iterator), "cpu")
    np.testing.assert_allclose(first.camera.center.numpy(), [.41, .2, 0])
    np.testing.assert_allclose(first.landmarks[0, :3], [.41, .2, 1])
    assert not first.camera.velocity.count_nonzero()
    for index, packet in enumerate(iterator, start=2):
        stream.append(*packet, "cpu")
        if index == 8:
            np.testing.assert_allclose(stream.test_camera.center, [.48, .2, 0])
            assert stream.test_camera.exposure == 0.
        else:
            assert stream.test_camera is None
    path = stream.finish()
    seq = load_native_sequence(path)
    assert seq.train_ids == (0, 1, 2) and seq.test_ids == (3,)
    np.testing.assert_allclose(seq.centers[:, 0], [.41, .42, .43, .48])
    assert "landmarks" not in seq.records[3]
    assert json.loads(path.read_text())["tracker"]["native_keyframe_fallback_ids"] == []


def test_native_revisions_are_causal_and_do_not_overwrite_raw_inputs(tmp_path):
    stream = sample_capture(tmp_path)
    (stream.raw / UPDATES).write_text("3 3 1 .5 .2 0 0 0 0 1\n")
    seen = [obs for packet in replay(stream.raw, stream.images) if (obs := stream.append(*packet, "cpu"))]
    assert [list(obs.keyframes) for obs in seen] == [[], [], [0]]
    np.testing.assert_allclose(seen[2].keyframes[0][:, 3], [.5, .2, 0.])
    np.testing.assert_allclose(load_native_sequence(stream.finish()).centers[0], [.41, .2, 0.])


def test_nonkeyframe_follows_latest_training_keyframe_until_promotion(tmp_path):
    from dataclasses import replace
    from romo_gs.stream_mapping import update_bases

    stream = sample_capture(tmp_path)
    obs = [o for packet in replay(stream.raw, stream.images) if (o := stream.append(*packet, "cpu"))]
    bases, relatives = torch.zeros(7, 3, 4), {}
    update_bases(bases, relatives, obs[0])
    update_bases(bases, relatives, obs[1])
    first, second = bases[:2].clone()
    follower = update_bases(bases, relatives, replace(obs[2], keyframes={1: second, 0: first}))
    torch.testing.assert_close(follower.center, obs[2].camera.center, atol=0, rtol=0)
    assert relatives[2][0] == 1

    rotated = torch.tensor([[0., -1., 0., 3.], [1., 0., 0., -2.], [0., 0., 1., .5]])
    for index in (3, 4):
        update_bases(bases, relatives, replace(obs[2], index=index, keyframes={1: rotated}))
        torch.testing.assert_close(follower.center, torch.tensor([3., -1.99, .5]))
        torch.testing.assert_close(follower.rotation, rotated[:, :3])
    update_bases(bases, relatives, replace(obs[2], index=5, keyframes={1: rotated, 2: first}))
    update_bases(bases, relatives, replace(obs[2], index=6, keyframes={1: second}))
    assert 2 not in relatives
    torch.testing.assert_close(bases[2], first)
    torch.testing.assert_close(obs[2].camera.center, torch.tensor([.43, .2, 0.]))


@pytest.mark.parametrize("row", ["2 3 2", "2 3 3", "2 9 1", "2 3 -1", "2 3 .5"])
def test_native_revisions_reject_invalid_frame_or_map(tmp_path, row):
    stream = sample_capture(tmp_path)
    (stream.raw / UPDATES).write_text(row + " .5 .2 0 0 0 0 1\n")
    with pytest.raises(ValueError, match="earlier keyframes"):
        for packet in replay(stream.raw, stream.images):
            stream.append(*packet, "cpu")


def test_native_rejects_map_change(tmp_path):
    stream = sample_capture(tmp_path)
    stream.append("0 0 2 1 0 0 0 0 0 0 1", "", "", "cpu")
    with pytest.raises(ValueError, match="different ORB maps"):
        stream.append(f"1 {1/30} 2 2 0 0 0 0 0 0 1", "", "", "cpu")


@pytest.mark.parametrize("state", [0, 1, 4])
def test_reinitialization_with_same_map_id_is_rejected(tmp_path, state):
    stream = sample_capture(tmp_path)
    stream.append("0 0 2 1 0 0 0 0 0 0 1", "", "", "cpu")
    with pytest.raises(ValueError, match="independent gauges"):
        stream.append(f"1 {1/30} {state} -1", "", "", "cpu")


def test_report_does_not_fabricate_second_stage():
    stats = dict(center_span_percent=0., rotation_rmse_deg=0.)
    scores = dict(mean=dict(psnr=21., ssim=.7, lpips=.3), evaluation_seconds=1.)
    online = dict(gaussians=100, mapping_seconds=.25, training_pose_rmse=stats,
                  native_orb=scores, test_pose_opt=scores)
    timing = dict(online_seconds=.25, frame_ms=[100., 150.], train_frames=2, source="replay", input_fps=8., mapped_fps=8., p95_ms=147.5)
    scene = dict(train_ids=[1, 2], test_ids=[8], tracker=dict(missing_test_ids=[0]), stages=dict(online=online),
                 initial_training_pose_rmse=stats, online_timing=timing)
    scenes = {"a": scene}
    report = markdown(dict(scenes=scenes, equal_weight_scene_means=aggregate(scenes),
                           paper_table_1=PAPER, bad_gaussians_table_1=BAD_GAUSSIANS, paper_source=PAPER_URL, seed=7))
    assert "| online | **Mean** |" in report and "refined" not in report
    assert "| Online | RoMo-GS | 25.148 |" in report and "BAD-Gaussians" not in report
    assert "| a | replay | 2 | 2 | 8.00 | 8.00 | 147.5 |" in report
    assert "Predictions at frame arrival" not in report
    timing["at_arrival"] = dict(per_view={8: scores["mean"]}, mean=scores["mean"])
    report = markdown(dict(scenes=scenes, equal_weight_scene_means=aggregate(scenes),
                           paper_table_1=PAPER, paper_source=PAPER_URL, seed=7))
    assert "| **Mean** | 1 | 21.000 | 0.700 | 0.300 |" in report
    scene["stages"]["refined"] = dict(online)
    scene["online_controls"] = dict(sweep_init="image_structure_tensor")
    scene["training_controls"] = dict(trainer="refine", exposure_model="analytic_chord",
                                      iterations=10000, loss_reductions=[8, 4, 2, 1])
    report = markdown(dict(scenes=scenes, equal_weight_scene_means=aggregate(scenes), paper_table_1=PAPER,
                           bad_gaussians_table_1=BAD_GAUSSIANS, paper_source=PAPER_URL, seed=7))
    assert "| Offline | BAD-Gaussians | 28.367 |" in report
    assert "initial shutter direction" in report and "pooled images" in report


def test_sharp_prediction_can_transfer_only_the_last_training_correction(tmp_path):
    from dataclasses import replace

    seq = sample_capture(tmp_path)
    packets = replay(seq.raw, seq.images)
    observations = [seq.append(*next(packets), "cpu") for _ in range(9)]
    current, last = seq.test_camera, observations[3].camera
    # Exercise camera geometry independently of CUDA. Return the projected center.
    model = OnlineMap.__new__(OnlineMap)
    model.frames = {}
    with pytest.raises(ValueError, match="initialized"):
        model.sharp(current)
    r = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    base = replace(last, rotation=r, center=torch.tensor([.1, .5, .2]))
    model.pivot = 1.
    model.frames[2] = (base, None, (torch.tensor([.1, 0., 0., 0., 0., 0.]), None), None)
    model.original = {2: last}
    model.render = lambda view, params: view.center
    torch.testing.assert_close(model.sharp(current, transfer=True), torch.tensor([.1, .65, .2]))
    torch.testing.assert_close(model.sharp(current), torch.tensor([.48, .2, 0.]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mapper required")
def test_held_out_prediction_precedes_later_updates_and_scoring(tmp_path, monkeypatch):
    from romo_gs import stream

    pytest.importorskip("fused_ssim")
    seq = sample_capture(tmp_path, tracked=(1, 2, 3, 8, 9))
    monkeypatch.setattr(stream, "read_inputs", lambda *_: (seq.images, seq.k, *seq.size))
    events = []
    update = OnlineMap.update

    def train(model, obs):
        events.append(obs.index)
        update(model, obs)
        if obs.index == 2:
            def render(view, params, original=model.render):
                if view.exposure == 0.:
                    assert all(not p.count_nonzero() for p in params)
                    torch.testing.assert_close(view.center, view.center.new_tensor([.48, .2, 0.]))
                    events.append("predict")
                return original(view, params)
            model.render = render

    def read_test(path):
        assert path == seq.images[8]
        events.append("score")
        return np.full((32, 32, 3), 108, np.uint8)

    class Scorer:
        def measure(self, pred, ref):
            assert pred.shape == ref.shape == (32, 32, 3) and torch.isfinite(pred).all()
            return {"loss": float((pred - ref).abs().mean())}

    monkeypatch.setattr(OnlineMap, "update", train)
    monkeypatch.setattr(stream, "rgb_image", read_test)
    work = tmp_path / "experiment"
    stream.online(tmp_path, work, seq.raw, 7, 2, Scorer())
    assert events == [0, 1, 2, "predict", 4, "score"]
    scores = json.loads((work / "map" / ONLINE_DIR / "summary.json").read_text())["at_arrival"]
    assert scores["per_view"] == {"8": scores["mean"]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mapper required")
def test_live_map_to_frozen_seed_and_offline_ba(tmp_path, monkeypatch):
    pytest.importorskip("fused_ssim")
    from romo_gs.cuda_renderer import extension

    warmup()
    calls = []
    # Count the actual tile builds and rasterizer launches, including seed prediction.
    for name in ("swept_tiles", "taps_forward", "visibility_forward", "intervals_forward",
                 "shutter_forward", "forward"):
        def count(*args, op=getattr(extension(), name), label=name):
            calls.append(label)
            return op(*args)
        monkeypatch.setattr(extension(), name, count)
    single_pass = ["swept_tiles", "taps_forward"]
    stream = sample_capture(tmp_path)
    (stream.raw / UPDATES).write_text("3 3 1 .5 .2 0 0 0 0 1\n")
    model = OnlineMap(7, 3, stream.size)
    for packet in replay(stream.raw, stream.images):
        obs = stream.append(*packet, "cuda")
        if obs is not None:
            model.update(obs)
    manifest = stream.finish()
    seq = load_native_sequence(manifest)
    assert calls == single_pass * (len(seq.train_ids) * model.steps + len(seq.train_ids) - 1)
    calls.clear()
    run = tmp_path / "map"
    model.save(run, manifest, dict(online_seconds=.25))
    source = run / ONLINE_DIR

    def hashes():
        return {p.name: sha256(p.read_bytes()).digest() for p in source.iterdir()}

    initial = hashes()
    control = json.loads((source / "control.json").read_text())
    assert control["sweep_init"] == "image_structure_tensor"
    assert control["shutter_intervals"] == control["transmissions"] == 4
    assert control["shared_depth_order"] and control["online_approximation"] == "regressed_motion_shared_ellipse"
    assert control["initial_sweep_px"] == INITIAL_SWEEP_PX
    raw = load_splats(source, "cpu")
    assert len(raw["means"]) == 3*32*32
    assert all(torch.isfinite(p).all() for p in raw.values())
    native = json.loads((source / "tracked_info.json").read_text())["cameras"]
    assert native[0]["pose"] == native[0]["base_pose"]
    assert native[0]["base_pose"][0][3] == pytest.approx(-.5)
    assert native[0]["raw_pose"][0][3] == pytest.approx(-.41)
    expected = world_centers(model.splats["rays"][:model.count], model.bases, model.owners[:model.count])
    torch.testing.assert_close(raw["means"], expected.detach().cpu())
    motion = json.loads((source / "camera_motion.json").read_text())
    from romo_gs import refine as ba
    render = ba.render_training
    seen = []

    def check_init(splats, frame, ticks, degree):
        i = frame.index
        if not seen:
            for key, value in raw.items():
                if key != "sh_rest":
                    torch.testing.assert_close(splats[key].cpu(), value)
            assert not splats["sh_rest"].count_nonzero()
        if i not in seen:
            from romo_gs.stream_mapping import w2c
            np.testing.assert_allclose(w2c(*frame.pose()).detach().cpu(), native[i]["pose"], atol=1e-6)
            linear, angular, _ = frame.motion()
            np.testing.assert_allclose(linear.detach().cpu(), motion[i]["velocity"], atol=1e-6)
            np.testing.assert_allclose(angular.detach().cpu(), motion[i]["angular"], atol=1e-6)
        seen.append(i)
        return render(splats, frame, ticks, degree)

    monkeypatch.setattr(ba, "render_training", check_init)
    summary = refine(seq, manifest, run, 4)
    assert calls == ["swept_tiles", "intervals_forward"] * 4
    offline = json.loads((run / "control.json").read_text())
    assert offline["loss_reductions"] == [8, 4, 2, 1]
    assert offline["shutter_intervals"] == offline["transmissions"] == 4
    assert offline["shared_depth_order"]
    assert summary["online_seconds"] == .25 and summary["mapping_seconds"] > .25
    assert summary["initial_gaussians"] == len(raw["means"]) and set(seen) == set(seq.train_ids)
    assert hashes() == initial
    assert json.loads((run / "camera_motion.json").read_text()) != motion
    refined = json.loads((run / "tracked_info.json").read_text())["cameras"]
    np.testing.assert_allclose(refined[0]["pose"], native[0]["pose"], atol=1e-6)
    assert all(row["raw_pose"] == native[i]["raw_pose"] for i, row in enumerate(refined))
    with pytest.raises(FileExistsError):
        refine(seq, manifest, run, 2)
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="does not match"):
        refine(seq, manifest, run, 2)


def test_pose_transfer_interpolates_world_corrections_without_images(tmp_path):
    from romo_gs.test_pose_eval import transfer_pose
    from romo_gs.sequence import Sequence
    from scipy.spatial.transform import Rotation
    records = []
    for i in range(3):
        pose = np.eye(4)
        pose[0, 3] = i + 1.
        records.append(dict(c2w=pose.tolist(), split="test" if i == 1 else "train",
                            timestamp=[0., .25, 1.][i]))
    seq = Sequence(tmp_path, records, [1, 1, 1, 1], .02, 1., "native")
    correction = np.eye(4)
    correction[:3, :3] = Rotation.from_euler("z", 60, degrees=True).as_matrix()
    correction[2, 3] = 4.
    cams = {0: np.linalg.inv(records[0]["c2w"]), 2: np.linalg.inv(correction @ records[2]["c2w"])}
    p = transfer_pose(seq, cams, 1)
    np.testing.assert_allclose(p[:3, :3], Rotation.from_euler("z", 15, degrees=True).as_matrix(), atol=1e-10)
    np.testing.assert_allclose(p[:3, 3], [1.75, np.sqrt(3)/4, 1.], atol=1e-10)
    with pytest.raises(ValueError, match="bracketing"):
        transfer_pose(seq, cams, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mapper required")
@pytest.mark.parametrize("empty", [False, True])
def test_compact_ellipses_match_reference_sort_and_gradients(empty):
    from romo_gs.cuda_renderer import extension, rasterize, render_ellipses
    from romo_gs.render import tile_lists

    # A non-square, partial last tile. Tied depths must retain insertion order.
    generator = torch.Generator(device="cuda").manual_seed(109)
    h, w, n = 19, 35, 120
    xy = torch.rand(n, 2, device="cuda", generator=generator) * 18 + 1
    z = torch.randint(1, 5, (n,), device="cuda", generator=generator).float()
    if empty:
        z.zero_()
    cov = xy.new_tensor([1., 0., 1.]).repeat(n, 1)
    speed = torch.zeros_like(xy)
    tiles = tile_lists(xy, speed, z, cov, 0., h, w, 8, compact=True, use_cuda=False)
    edges = torch.arange(tiles.rows * tiles.columns + 1, device="cuda") << 32
    keys, ids = extension().swept_tiles(xy, speed, z, cov, 0., h, w, 8, 3.5)
    assert torch.equal(ids, tiles.ids)
    assert torch.equal(torch.searchsorted(keys, edges).diff(), tiles.counts)
    assert (keys.diff() >= 0).all()
    a = torch.full_like(z, .6)
    rgb = torch.rand(n, 3, device="cuda", generator=generator)
    params = [v.requires_grad_() for v in (xy, cov.clone(), a, rgb)]
    conic = params[1]
    expected = rasterize((xy, conic, speed, z, a, rgb, cov), tiles, h, w, 0., "sharp", 5, None, "encoded")
    packed = torch.cat((xy, conic, speed, a[:, None], rgb), dim=1)
    actual = render_ellipses(packed, xy.detach(), z, cov, edges, h, w)
    torch.testing.assert_close(actual, expected.rgb, rtol=0, atol=0)
    left = torch.autograd.grad(expected.rgb.square().sum(), params)
    right = torch.autograd.grad(actual.square().sum(), params)
    torch.testing.assert_close(left, right)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backward required")
@pytest.mark.parametrize("analytic,tile", [(False, 8), (True, 16)])
def test_warp_gradients_against_dense_compositing(analytic, tile):
    """Exercise all channels, including a nonzero gradient on transmittance."""
    from romo_gs.cuda_renderer import _Composite

    h, w, n = 13, 17, 21
    rng = torch.Generator(device="cuda").manual_seed(173)
    values = torch.rand(n, 11, device="cuda", generator=rng)
    values[:, :2] *= values.new_tensor([w, h])
    values[:, 2:5] = values.new_tensor([.32, -.06, .55])
    values[:, 5:7] = (values[:, 5:7] - .5) * (5. if analytic else 0.)
    values[:, 7] *= .7
    values.requires_grad_()
    tiles = ((h + tile - 1) // tile) * ((w + tile - 1) // tile)
    ids = torch.arange(n, dtype=torch.int32, device="cuda").repeat(tiles)
    offsets = torch.arange(tiles + 1, dtype=torch.int32, device="cuda") * n
    actual = _Composite.apply(values, ids, offsets, values.new_empty(0),
                              (h, w, tile), 0., analytic, None, None)

    # Independently integrate each footprint, then composite front to back.
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
    nodes, weights = np.polynomial.legendre.leggauss(24)
    u = values.new_tensor(nodes / 2)
    px, py, xx, xy, yy, vx, vy, a = values[:, :8, None, None, None].unbind(1)
    dx = px - x[..., None] + u * vx
    dy = py - y[..., None] + u * vy
    kernel = (-.5 * (xx*dx*dx + 2*xy*dx*dy + yy*dy*dy)).exp()
    alpha = a[..., 0] * (kernel @ values.new_tensor(weights / 2))
    alpha = torch.where(alpha >= 1/255, alpha, 0.)
    remaining = (1 - alpha).cumprod(0)
    incoming = torch.cat((torch.ones_like(remaining[:1]), remaining[:-1]))
    rgb = torch.einsum("nhw,nc->hwc", alpha * incoming, values[:, 8:])
    expected = torch.cat((rgb, remaining[-1, ..., None]), dim=2)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    gradient = torch.randn(actual.shape, device="cuda", generator=rng)
    reference, = torch.autograd.grad(expected, values, gradient)
    computed, = torch.autograd.grad(actual, values, gradient)
    torch.testing.assert_close(computed, reference, atol=1e-5, rtol=1e-4)


def test_source_ray_values_and_gradients():
    rng = torch.Generator().manual_seed(573)
    rays = (torch.randn(41, 3, dtype=torch.float64, generator=rng) * .1).requires_grad_()
    bases = torch.randn(5, 3, 4, dtype=rays.dtype, generator=rng)
    indices = torch.randint(5, (41,), generator=rng)
    local = torch.nn.functional.pad(rays[:, :2], (0, 1), value=1.) * torch.exp(DEPTH_RATIO * rays[:, 2:])
    expected = torch.bmm(bases[indices, :, :3], local.unsqueeze(2)).squeeze(2) + bases[indices, :, 3]
    actual = world_centers(rays, bases, indices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), rays),
                               torch.autograd.grad(expected.square().sum(), rays))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA optimizer required")
@pytest.mark.parametrize("betas,eps,rates", [
    ((.65, .99), 1e-15, [.00016, .01, .025, .12, .018]),
    ((.9, .999), 1e-8, [0., .0015]),
    ((.9, .999), 1e-8, [.001, .0015]),
])
def test_online_adam_matches_torch(betas, eps, rates):
    from romo_gs.stream_mapping import OnlineAdam

    rng = torch.Generator(device="cuda").manual_seed(413)
    sizes = [(259, 3), (259, 4), (259, 3), (259,), (259, 3)] if len(rates) == 5 else [(6,), (6,)]
    xs = [torch.randn(size, generator=rng, device="cuda", requires_grad=True) for size in sizes]
    refs = [x.detach().clone().requires_grad_() for x in xs]
    online = OnlineAdam(xs, rates, betas=betas, eps=eps)
    reference = torch.optim.Adam([dict(params=[x], lr=lr) for x, lr in zip(refs, rates)],
                                 betas=betas, eps=eps, foreach=False)
    for step in range(64):
        for x, ref in zip(xs, refs):
            g = torch.randn(x.shape, generator=rng, device="cuda") * (1e-6 if step < 20 else .1)
            # Newly inserted rows have zero gradients for all earlier steps.
            if step < 32:
                g[::2].zero_()
            x.grad = ref.grad = g
        factor = min(1., .1 + 2.5 * (63 - step) / 64)
        for group, rate in zip(reference.param_groups, rates, strict=True):
            group["lr"] = rate * factor
        online.step(factor)
        reference.step()
    assert online.steps == 64
    for i, (x, ref) in enumerate(zip(xs, refs)):
        assert x.grad is None
        torch.testing.assert_close(x, ref, atol=3e-6, rtol=2e-6)
        torch.testing.assert_close(online.first[i], reference.state[ref]["exp_avg"], atol=1e-7, rtol=2e-6)
        torch.testing.assert_close(online.second[i], reference.state[ref]["exp_avg_sq"], atol=1e-8, rtol=2e-6)


def test_seed_depth_uses_inverse_depth_and_revised_training_points(tmp_path):
    from dataclasses import replace
    from romo_gs.stream_mapping import sparse_depth, with_previous_landmarks

    stream = sample_capture(tmp_path)
    packets = replay(stream.raw, stream.images)
    stream.append(*next(packets), "cpu")
    previous = stream.append(*next(packets), "cpu")
    current = stream.append(*next(packets), "cpu")
    # Coincident rays at depths 1 and 3, same color. A third point behind
    # the current camera must not enter the neighborhood.
    points = previous.landmarks.repeat(2, 1)
    points[:, 2] = torch.tensor([3., -1.])
    points[:, 3:] = current.landmarks[:, 3:]
    previous = replace(previous, landmarks=points)
    base = torch.cat((torch.eye(3), current.camera.center[:, None]), 1)
    merged = with_previous_landmarks(current, previous, base)
    assert len(merged.landmarks) == 2 and len(current.landmarks) == 1
    depth = sparse_depth(merged, torch.tensor([[16., 16.]]), current.landmarks[:, 3:6])
    torch.testing.assert_close(depth, torch.tensor([1.5]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_projection_growth_preserves_map_and_optimizer(tmp_path, monkeypatch):
    from romo_gs import stream_mapping as mapping
    pytest.importorskip("fused_ssim")
    monkeypatch.setattr(mapping, "INITIAL_POINTS", 1024)
    monkeypatch.setattr(mapping, "POINTS_PER_FRAME", 256)
    stream = sample_capture(tmp_path, tracked=(*range(1, 8), 9))
    mapper = OnlineMap(7, 2, stream.size)
    for packet in replay(stream.raw, stream.images):
        obs = stream.append(*packet, "cuda")
        if obs is None:
            continue
        if obs.index == 7:
            first = mapper.optimizer.first[0]
            initial = mapper.optimizer.params[0]
            assert first.count_nonzero()
        mapper.update(obs)
    assert mapper.optimizer.steps == 16
    assert mapper.count == 1024 + 7*256
    assert len(mapper.optimizer.params[0]) > len(initial)
    assert initial.data_ptr() == mapper.optimizer.params[0].data_ptr() == mapper.splats["rays"].data_ptr()
    assert first.data_ptr() == mapper.optimizer.first[0].data_ptr()
    assert mapper.optimizer.first[0][:mapper.count].isfinite().all()
    assert not mapper.optimizer.first[0][mapper.count:].count_nonzero()
