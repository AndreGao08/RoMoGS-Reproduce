"""Training-only sequence validation and snapshot metadata shared by both trainers."""
import json

import numpy as np
import torch

from .sequence import Sequence, verify_tracking_only_holdout

# Historical directory and timing keys are shared with archived report readers.
ONLINE_DIR = "online-before-global"
EXPOSURE_SECONDS = .020
COLOR_TRANSFER = "encoded"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_native_sequence(path):
    """Validate a frozen native-ORB split without opening its RGB or depth files."""
    doc = json.loads(path.read_text())
    train, test = verify_tracking_only_holdout(doc, path.parent)
    rows = doc["frames"]
    native = doc.get("orb_test_poses", {})
    poses = native.get("c2w", {})
    if native.get("source") != "orb" or set(poses) != {str(i) for i in test}:
        raise ValueError("Expected the original ORB test cameras for every covered test frame")
    if [r["dataset_index"] for r in rows] != list(range(len(train) + len(test))):
        raise ValueError("Expected consecutive sequence slots in capture order")
    for row in rows:
        frame = row["dataset_index"]
        if frame in test:
            if (row["split"] != "test" or row["exposure"] != 0 or not row.get("reference")
                    or not np.array_equal(row["c2w"], poses[str(frame)])):
                raise ValueError(f"Frame {frame} is not the frozen native-ORB test camera")
        elif (row["split"] != "train" or row["exposure"] != EXPOSURE_SECONDS
              or not row.get("landmarks") or "depth" in row or "reference" in row):
            raise ValueError(f"Frame {frame} is not a 20 ms RGB and ORB-landmark training observation")
    return Sequence(path.parent, rows, doc["intrinsics"], doc.get("exposure", 0.0),
                    doc.get("depth_scale", 1.0), doc["source"])


@torch.no_grad()
def save_motion(output, camera_motion, train_ids, ode=None):
    if ode is not None:
        from .ode import residual_penalty

    ref = torch.empty(0, device="cuda")
    rows = []
    for uid in train_ids:
        linear, angular, exposure = camera_motion(uid, ref)
        rows.append(dict(dataset_index=uid, velocity=linear.tolist(), angular=angular.tolist(),
                         exposure_seconds=exposure))
        if ode is not None:
            residual = ode.motion(uid, ode.initial(uid, False))
            rows[-1].update(node_times=[0., .25, .5, .75, 1.], residual_body_twists=residual.tolist(),
                            condition_code=ode.motion.codes[uid].tolist(), residual_penalty=residual_penalty(residual).item())
    write_json(output / "camera_motion.json", rows)
