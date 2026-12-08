import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from romo_gs.mapping import load_native_sequence
from romo_gs.orb_frontend import FPS, capture, prepare, read_inputs
from romo_gs.protocol import TEST_IDS


def test_capture_delivers_each_image_once_at_30_hz(tmp_path):
    folder = tmp_path / "images_1"
    folder.mkdir()
    for i in range(34):
        Image.new("RGB", (40, 32)).save(folder / f"{i:03d}.png")
    calibration = tmp_path / "intrinsics.json"
    calibration.write_text(json.dumps(dict(width=40, height=32, intrinsics=[30, 30, 20, 17])))
    images, k, h, w = read_inputs(tmp_path, calibration)
    raw = tmp_path / "capture"
    settings = SimpleNamespace(tracker=tmp_path / "romo_orb", vocabulary=tmp_path / "vocabulary",
                               pace_ms=500, calibrated_bootstrap=True)
    with patch("romo_gs.orb_frontend.subprocess.run") as run:
        capture(raw, images, k, (h, w), settings)
    run.assert_called_once()
    assert run.call_args.args[0][0] == settings.tracker
    rows = [row.split("\t") for row in (raw / "frames.tsv").read_text().splitlines()]
    assert [int(row[0]) for row in rows] == list(range(34))
    np.testing.assert_allclose([float(row[1]) for row in rows], np.arange(34) / FPS, rtol=0, atol=1e-9)
    assert [Path(row[2]) for row in rows] == images
    rows[10][1] = rows[9][1]
    (raw / "frames.tsv").write_text("".join("\t".join(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="30 Hz"):
        prepare(raw, tmp_path / "input", images, k, (h, w))

    (folder / "012.png").rename(folder / "012.jpg")
    with pytest.raises(ValueError, match="precisely"):
        read_inputs(tmp_path, calibration)


def test_forward_export_fallback_and_training_isolation(tmp_path):
    images = [tmp_path / f"{i:03d}.png" for i in range(34)]
    train = [3, 4, 5]
    for i in train:
        Image.new("RGB", (40, 32), (i, 0, 0)).save(images[i])
    # Frame 8 has only a keyframe export. Held-out images are deliberately
    # absent so any training-time access to their pixels fails.
    schedule = "".join(f"{i}\t{i/30:.9f}\t{p}\n" for i, p in enumerate(images))
    (tmp_path / "frames.tsv").write_text(schedule)
    for filename, ids, origin in (("orb_final.euroc", train, 0.), ("orb_final.keyframes.euroc", [3, 8], 5.)):
        data = [[round(i / 30 * 1e9), origin + (i - 3) * .02, 0, 0, 0, 0, 0, 1] for i in ids]
        np.savetxt(tmp_path / filename, data)
    tracks = [[i, 0, 24, -900, 800, 700, 20 - (i - 3) * .3, 17, 0] for i in train]
    tracks += [[i, 0, 24, -900, 800, 700, -500, 900, 0] for i in TEST_IDS]
    np.savetxt(tmp_path / "orb_final.tracks.tsv", tracks)
    folder = tmp_path / "input"
    prepare(tmp_path, folder, images, np.array([30, 30, 20, 17.]), (32, 40))
    path = folder / "sequence.json"
    doc = json.loads(path.read_text())
    seq = load_native_sequence(path)
    assert doc["physical_dataset_indices"] == [3, 4, 5, 8]
    assert doc["tracker"]["native_keyframe_fallback_ids"] == [8]
    assert seq.train_ids == (0, 1, 2) and seq.test_ids == (3,)
    np.testing.assert_allclose(seq.centers[:, 0], [0, .02, .04, .1], atol=1e-6)
    assert {f.name for f in folder.iterdir()} == {"sequence.json", *(r["landmarks"] for r in seq.records[:3])}
    for slot in seq.train_ids:
        points = np.load(folder / seq.records[slot]["landmarks"])
        np.testing.assert_allclose(points[0, :3], [0, 0, 2], atol=1e-6)
        np.testing.assert_allclose(points[0, 3:6], [train[slot] / 255, 0, 0])
    assert "landmarks" not in seq.records[3]

    doc["frames"][0]["physical_dataset_index"] = 0
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="physical frame IDs"):
        load_native_sequence(path)

    (tmp_path / "frames.tsv").write_text(schedule + f"34\t1.133333333\t{images[32]}\n")
    with pytest.raises(ValueError, match="one native forward visit"):
        prepare(tmp_path, folder, images, np.ones(4), (32, 40))
