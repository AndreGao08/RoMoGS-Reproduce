"""CPU checks for the training-only Gen3 front ends."""
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import pytest
import yaml

from scripts import validate_gen3 as gen3


def calibration(folder, size=(64, 48), center=(30, 20)):
    folder.mkdir(exist_ok=True)
    camera = dict(camera_model="pinhole", resolution=list(size), intrinsics=[100, 100, *center])
    (folder / "K.yaml").write_text(yaml.safe_dump(dict(cam0=camera)))


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "speed1"
    calibration(root)
    images = root / "images_1"
    images.mkdir()
    np.savez(images / "timestamps.npz", timestamps_start=[1000000, 1200000, 1500000, -1],
             timestamps_end=[1050000, 1230000, 1510000, -1])
    for i in range(3):
        Image.new("RGB", (64, 48), (i + 1, 0, 0)).save(images / f"{i:02d}.png")
    return root


def test_gen3_crop_requires_matching_siblings(scene):
    calibration(scene, (207, 167), (117, 69))
    for sibling in ("speed2", "speed3"):
        calibration(scene.parent / sibling)
    images, intervals, k, size, held_out = gen3.inputs(scene)
    assert size == (64, 48) and held_out == [3] and len(images) == 3
    np.testing.assert_array_equal(k, [100, 100, 30, 20])
    np.testing.assert_allclose(intervals.mean(1), [1.025, 1.215, 1.505])
    calibration(scene.parent / "speed3", center=(31, 20))
    with pytest.raises(ValueError, match="crop"):
        gen3.inputs(scene)


@pytest.mark.parametrize("starts, reason", [([100, -1, 200, 300], "prefix"), ([100, 300, 200, -1], "midpoints")])
def test_gen3_rejects_mixed_or_unordered_shutters(scene, starts, reason):
    starts = np.array(starts)
    np.savez(scene / "images_1/timestamps.npz", timestamps_start=starts,
             timestamps_end=np.where(starts >= 0, starts + 20, -1))
    with pytest.raises(ValueError, match=reason):
        gen3.inputs(scene)


def test_gen3_uslam_triangulates_only_the_blurred_prefix(scene):
    # No ground truth or sharp images. The held-out UltimateSLAM row is deliberately invalid.
    rows = np.full((4, 17), np.nan)
    observations = []
    for i in range(3):
        rows[i] = [0, 1, 0, .2*i, 48, 1, 0, 0, 0, 64, 0, 0, -1, 0, 100, 1.5, 100]
        # Only the first survives depth, parallax, near-plane and reprojection checks.
        points = [(30-10*i, 20), (20+5*i, 12), (40-.5*i, 10), (50-15*i, 30), (44-6*i, 5+18*(i%2))]
        observations.append(([cv2.KeyPoint(x, y, 1) for x, y in points], np.eye(len(points), dtype=np.float32)))
    np.save(scene / "uslam_poses_bounds.npy", rows)
    with patch.object(gen3.cv2, "SIFT_create") as sift:
        sift.return_value.detectAndCompute.side_effect = observations
        seq, _, held_out, _ = gen3.prepare(scene, scene / "input")
    assert held_out == [3] and seq.train_ids == (0, 1, 2) and not seq.test_ids
    np.testing.assert_allclose(seq.centers[:, 0], [0, .2, .4])
    np.testing.assert_allclose([r["exposure"] for r in seq.records], [.05, .03, .01])
    for i, count in enumerate((1, 2, 1)):
        points = seq.load(i, 0, "cpu").landmarks.numpy()
        expected = np.tile([0, 0, 2, (i+1)/255, 0, 0, .05], (count, 1))
        np.testing.assert_allclose(points, expected, atol=1e-6)


def test_gen3_orb_rejects_reinitialization_even_with_reused_map_id(scene):
    raw = scene / "capture"
    with patch.object(gen3.subprocess, "run") as run:
        images, intervals, k, size, _ = gen3.inputs(scene)
        gen3.track(raw, images, intervals.mean(1), k, size)
        assert run.call_args.kwargs["input"] == b"111"
    assert [r.split("\t")[2] for r in (raw / "frames.tsv").read_text().splitlines()] == list(map(str, images))
    (raw / "orb_poses.tsv").write_text("0 1.025 2 0 0 0 0 0 0 0 1\n1 1.215 1 -1\n2 1.505 2 0 0 0 0 0 0 0 1\n")
    (raw / "orb_landmarks.tsv").write_text("0 0 0 0 2 30 20\n2 0 0 0 2 30 20\n")
    with pytest.raises(ValueError, match="map reset at 1"):
        gen3.prepare(scene, scene / "input", raw)


def test_failed_alignment_cannot_produce_a_held_out_score(scene):
    from types import SimpleNamespace
    import json

    # The recovered trajectory runs backwards in a fixed camera orientation.
    rows = np.array([[0, 1, 0, i, 48, 1, 0, 0, 0, 64, 0, 0, -1, 0, 100, .2, 10] for i in range(4)], float)
    np.save(scene / "poses_bounds.npy", rows)
    seq = SimpleNamespace(records=[{"physical_dataset_index": i} for i in range(3)], train_ids=(0, 1, 2))
    cameras = []
    for i in seq.train_ids:
        w2c = np.eye(4)
        w2c[0, 3] = i
        cameras.append(dict(uid=i, pose=w2c.tolist()))
    (scene / "tracked_info.json").write_text(json.dumps(dict(cameras=cameras)))
    result = gen3.evaluate(scene, scene, seq, [3], (64, 48), None)
    assert "Nonpositive" in result["alignment_error"]
    assert result["mean"] is None and not result["views"]
