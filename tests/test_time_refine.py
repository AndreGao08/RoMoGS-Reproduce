"""Exercise the offline shutter handoff and optimizer on CPU."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from romo_gs import refine as ba
from romo_gs.frozen_map import load_splats, save_model
from romo_gs.geometry import Camera, se3_exp, so3_exp
from romo_gs.mapping_io import ONLINE_DIR, write_json
from romo_gs.stream_mapping import w2c
from romo_gs.time_shutter import TimeShutter


def observation(i):
    zero = torch.zeros(3)
    view = Camera(torch.tensor([8., 8., 4., 4.]), torch.eye(3), zero, zero, zero, .02, 8, 8)
    return SimpleNamespace(index=i, camera=view, rgb=torch.zeros(8, 8, 3))


def test_legacy_motion_and_malformed_time_code():
    record = {"pose": torch.eye(4).tolist()}
    motion = dict(velocity=[.4, .2, 0.], angular=[0., .1, .2])
    frame = ba.CameraBA(observation(1), record, motion, 2., True)
    assert frame.condition is None and not frame.delta.requires_grad
    torch.testing.assert_close(frame.sweep, .02*torch.tensor(motion["velocity"] + motion["angular"]))
    for code in ([0.]*6, [float("nan")]*16):
        with pytest.raises(ValueError, match="code"):
            ba.CameraBA(observation(1), record, dict(motion, condition_code=code), 2., True, time_shutter=True)


def test_refine_reuses_time_field_and_updates_both_parts_of_each_code(tmp_path, monkeypatch):
    run = tmp_path / "map"
    source = run / ONLINE_DIR
    source.mkdir(parents=True)
    manifest = tmp_path / "sequence.json"
    manifest.write_text("{}")
    ids = (1, 3)
    seq = SimpleNamespace(train_ids=ids, centers=np.zeros((4, 3)), source="test",
                          load=lambda i, *args: observation(i))
    write_json(source / "control.json", dict(trainer="stream", exposure_model="time_shutter", seed=7,
               training_dataset_indices=list(ids), manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
    write_json(source / "summary.json", {"online_seconds": 1.})
    rotation = so3_exp(torch.tensor([.1, -.2, .4]))
    centers = {i: torch.tensor([i*.1, 0., 0.]) for i in ids}
    poses = [dict(uid=i, pose=w2c(rotation, centers[i]).tolist(), raw_pose=torch.eye(4).tolist()) for i in ids]
    write_json(source / "tracked_info.json", {"cameras": poses})
    save_model(source, dict(means=torch.tensor([[.3, .2, 2.]]), sh0=torch.zeros(1, 1, 3),
                            sh_rest=torch.empty(1, 0, 3), opacities=torch.zeros(1),
                            scales=torch.zeros(1, 3), quats=torch.tensor([[1., 0., 0., 0.]])))
    torch.manual_seed(4)
    field = TimeShutter()
    torch.nn.init.normal_(field.field[-1].weight, std=.02)
    codes = {i: torch.linspace(-.01, .02, 16)*i for i in ids}
    field.save_motion(source, codes, dict.fromkeys(ids, .02))
    original = {p.name: p.read_bytes() for p in source.iterdir()}

    # Substitute only the CUDA parts. Exercise the actual pose composition,
    # pixel gradient accumulation, optimizers, snapshot export and reload.
    def render(means, quats, scales, opacity, colors, poses, view, config, transfer):
        rotations, positions = poses
        assert view.antialias and not config.ode_midpoint and len(rotations) == 5
        if not seen:
            i = min(ids, key=lambda j: (positions[2] - centers[j]).norm().item())
            local_r, local_t = se3_exp(field(codes[i]))
            torch.testing.assert_close(rotations, rotation @ local_r)
            torch.testing.assert_close(positions, centers[i] + local_t @ rotation.T)
        seen.append(True)
        pixels = ((means - positions)[:, None, :] @ rotations).transpose(0, 1)[..., :2]
        rgb = (colors + pixels[:, 0].mean()).expand(8, 8, 3)
        return SimpleNamespace(rgb=rgb, visible=torch.ones(1, dtype=torch.bool)), pixels

    seen = []
    monkeypatch.setattr(ba, "render_ode", render)
    monkeypatch.setattr(ba, "load_splats", lambda path, device: load_splats(path, "cpu"))
    monkeypatch.setattr(ba, "fused_photometric", lambda a, b, factor: (a-b).square().mean())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    stats = ba.refine(seq, manifest, run, 4)
    assert stats["visits"] == {1: 2, 3: 2} and len(seen) == 4
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    control = json.loads((run / "control.json").read_text())
    assert control["exposure_model"] == "time_shutter" and control["shutter_intervals"] == 4
    cameras = json.loads((run / "tracked_info.json").read_text())["cameras"]
    np.testing.assert_allclose(cameras[0]["pose"], poses[0]["pose"], atol=1e-6)
    assert not np.allclose(cameras[1]["pose"], poses[1]["pose"], atol=1e-6)
    updated = TimeShutter.load(run, "cpu")
    assert not torch.equal(updated.field[-1].weight, field.field[-1].weight)
    motion = json.loads((run / "camera_motion.json").read_text())
    for i, row in zip(ids, motion, strict=True):
        assert row["dataset_index"] == i
        code = torch.tensor(row["condition_code"])
        assert not torch.equal(codes[i][:6], code[:6]) and not torch.equal(codes[i][6:], code[6:])
        sweep = torch.tensor(row["velocity"] + row["angular"]) * row["exposure_seconds"]
        torch.testing.assert_close(code[:6], sweep)
        times = torch.tensor(row["node_times"])[:, None] - .5
        torch.testing.assert_close(updated(code), times * sweep + torch.tensor(row["residual_body_twists"]))
