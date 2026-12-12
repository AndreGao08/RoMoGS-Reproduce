"""A causal input, a single splat per footprint and an immutable BA seed."""
from hashlib import sha256
import json

import cv2
import numpy as np
import pytest
import torch

from romo_gs.frozen_map import load_splats
from romo_gs.mapping_io import ONLINE_DIR, load_native_sequence
from romo_gs.offline_ode import refine
from romo_gs.orb_stream import DirectSequence, replay
from romo_gs.protocol import FRAME_COUNT
from romo_gs.report import aggregate, markdown, PAPER, PAPER_URL
from romo_gs.stream_mapping import OnlineMap, midpoint, shutter_ellipse, warmup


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


def sample_capture(root):
    raw = root / "capture"
    raw.mkdir()
    images = [root / f"{i:03d}.png" for i in range(FRAME_COUNT)]
    poses, points = [], []
    for i, path in enumerate(images):
        poses.append(f"{i} {i/30} ")
        if i not in (1, 2, 3, 8):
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
    for packet in iterator:
        stream.append(*packet, "cpu")
    path = stream.finish()
    seq = load_native_sequence(path)
    assert seq.train_ids == (0, 1, 2) and seq.test_ids == (3,)
    np.testing.assert_allclose(seq.centers[:, 0], [.41, .42, .43, .48])
    assert "landmarks" not in seq.records[3]
    assert json.loads(path.read_text())["tracker"]["native_keyframe_fallback_ids"] == []


def test_native_rejects_map_change(tmp_path):
    stream = sample_capture(tmp_path)
    stream.append("0 0 2 1 0 0 0 0 0 0 1", "", "cpu")
    with pytest.raises(ValueError, match="different ORB maps"):
        stream.append(f"1 {1/30} 2 2 0 0 0 0 0 0 1", "", "cpu")


@pytest.mark.parametrize("state", [0, 1, 4])
def test_reinitialization_with_same_map_id_is_rejected(tmp_path, state):
    stream = sample_capture(tmp_path)
    stream.append("0 0 2 1 0 0 0 0 0 0 1", "", "cpu")
    with pytest.raises(ValueError, match="independent gauges"):
        stream.append(f"1 {1/30} {state} -1", "", "cpu")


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
                           paper_table_1=PAPER, paper_source=PAPER_URL, seed=7))
    assert "| online | **Mean** |" in report and "refined" not in report
    assert "| a | replay | 2 | 2 | 8.00 | 8.00 | 147.5 |" in report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mapper required")
def test_live_map_to_frozen_seed_and_offline_ba(tmp_path, monkeypatch):
    pytest.importorskip("fused_ssim")
    warmup()
    stream = sample_capture(tmp_path)
    model = OnlineMap(7, 3)
    for packet in replay(stream.raw, stream.images):
        obs = stream.append(*packet, "cuda")
        if obs is not None:
            model.update(obs)
    manifest = stream.finish()
    seq = load_native_sequence(manifest)
    run = tmp_path / "map"
    model.save(run, manifest, dict(online_seconds=.25))
    source = run / ONLINE_DIR

    def hashes():
        return {p.name: sha256(p.read_bytes()).digest() for p in source.iterdir()}

    initial = hashes()
    raw = load_splats(source, "cpu")
    assert len(raw["means"]) == 3*32*32
    assert all(torch.isfinite(p).all() for p in raw.values())
    native = json.loads((source / "tracked_info.json").read_text())["cameras"]
    assert native[0]["pose"] == native[0]["raw_pose"]
    motion = json.loads((source / "camera_motion.json").read_text())
    from romo_gs import offline_ode
    render = offline_ode.render_training
    seen = []

    def check_init(splats, frame, view, ode, cfg, degree):
        i = frame.cam_idx
        if not seen:
            for key, value in raw.items():
                if key != "sh_rest":
                    torch.testing.assert_close(splats[key].cpu(), value)
            assert not splats["sh_rest"].count_nonzero()
            np.testing.assert_allclose(frame.get_pose().detach().cpu(), native[i]["pose"], atol=1e-6)
        np.testing.assert_allclose(view.velocity.cpu(), motion[i]["velocity"])
        np.testing.assert_allclose(view.angular.cpu(), motion[i]["angular"])
        seen.append(i)
        return render(splats, frame, view, ode, cfg, degree)

    monkeypatch.setattr(offline_ode, "render_training", check_init)
    summary = refine(seq, manifest, run, 4)
    assert summary["online_seconds"] == .25 and summary["mapping_seconds"] > .25
    assert summary["initial_gaussians"] == len(raw["means"]) and set(seen) == set(seq.train_ids)
    assert hashes() == initial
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
