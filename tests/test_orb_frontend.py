import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from romo_gs.orb_frontend import FPS, TEST_IDS, TRAIN_IDS, VISITS, materialize, read_inputs
from romo_gs.orb_frontend_graph import read_capture
from romo_gs.sequence import Sequence


class OrbFrontendTests(unittest.TestCase):
    def test_intrinsics_only_and_training_only_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images_1"
            image_dir.mkdir()
            for i in range(34):
                Image.new("RGB", (60, 40), color=(i, 0, 0)).save(image_dir / f"{i:03d}.png")
            calibration = root / "camera.json"
            calibration.write_text(json.dumps({"width": 60, "height": 40, "intrinsics": [70., 70., 29.5, 19.5]}))
            images, intrinsics, h, w = read_inputs(root, calibration)
            poses = {}
            rows = []
            for i in range(34):
                pose = np.eye(4)
                pose[0, 3] = i / 100.
                poses[i] = pose
                x = (0.1 - pose[0, 3]) / 2 * 70 + intrinsics[2]
                rows.append([i, 0, 12, 999, 999, 999, x if i in TRAIN_IDS else -999, intrinsics[3], 0])
            # A replay can name held-out files without opening their pixels.
            for i in TEST_IDS:
                images[i].unlink()
            out = root / "input"
            materialize(out, images, poses, np.array(rows), intrinsics, (h, w), {"track_all_frames": True})
            sequence = Sequence.manifest(out / "sequence.json")
            with np.load(out / "orb-reprojection-observations.npz", allow_pickle=False) as observations:
                self.assertEqual(set(observations.files),
                                 {f"{kind}_{i}" for kind in ("xyz", "xy") for i in TRAIN_IDS})
                for row in sequence.records:
                    i = row["dataset_index"]
                    if i in TEST_IDS:
                        self.assertEqual(row["split"], "test")
                        self.assertNotIn("landmarks", row)
                        continue
                    points = np.load(out / row["landmarks"])
                    np.testing.assert_array_equal(points[:, :3], observations[f"xyz_{i}"])
                    np.testing.assert_allclose(points[0, :3], [.09, 0, 2], atol=1e-8)
                    self.assertAlmostEqual(points[0, 3], i / 255.)

    def test_wrong_filename_and_nonmonotonic_orb_record_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images_1"
            image_dir.mkdir()
            images = [image_dir / f"{i:03d}.png" for i in range(34)]
            for path in images:
                path.touch()
            (image_dir / "012.png").rename(image_dir / "012.jpg")
            with self.assertRaisesRegex(ValueError, "precisely"):
                read_inputs(root, None)
            schedule = [f"{i}\t{i / FPS:.9f}\t{images[frame]}\n" for i, frame in enumerate(VISITS)]
            schedule[34] = f"34\t{33 / FPS:.9f}\t{images[32]}\n"
            (root / "frames.tsv").write_text("".join(schedule))
            with self.assertRaisesRegex(ValueError, "monotonic schedule"):
                read_capture(root, images, VISITS, np.ones(4), FPS)


if __name__ == "__main__":
    unittest.main()
