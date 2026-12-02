"""Independent checks of PLY replay, observed pose changes and leave-one-view-out error."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_synthetic_public_backend import config, load, load_model, render_model
from romo_gs.deblurnerf import estimate_similarity, official_split
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from scripts.audit_pose_alignment import map_camera_poses
from verify_factory_reference_depth import depth_image, stable

PUBLIC = Path("runs/validation/synthetic-public-paper-backend")
ROOT = PUBLIC / "factory-depth-provenance"


def rotation_error(a, b):
    return float(np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def evaluate(run, scene, metrics):
    control = load(run / "control.json")
    manifest = Path(control["manifest"])
    sequence = Sequence.manifest(manifest)
    cameras = load(run / "tracked_info.json")["cameras"]
    assert [r["uid"] for r in cameras] == [i for i,r in enumerate(sequence.records) if r["split"] != "test"]
    poses = np.linalg.inv([r["raw_pose"] for r in cameras])
    final = np.linalg.inv([r.get("pose",r["raw_pose"]) for r in cameras])
    train = np.array([sequence.records[r["uid"]]["dataset_index"] for r in cameras])
    _, truth, K, h, w, tests = official_split(Path("data/deblurnerf") / scene)
    assert not set(train).intersection(tests)
    pose_rows = []
    for i, frame in enumerate(train):
        peers = np.arange(len(train)) != i
        sc, rot, trans, _ = estimate_similarity(poses[peers], truth[train[peers]], "robust_orientation")
        nominal = map_camera_poses(truth[[frame]],sc,rot,trans)[0]
        raw, corrected = poses[i], final[i]
        row = dict(frame=int(frame), angle_initial=rotation_error(raw, nominal), angle_final=rotation_error(corrected, nominal),
                   angle_change=rotation_error(raw, corrected))
        if scene == "blurfactory":
            depth = depth_image(frame)
            yy, xx = np.nonzero(stable(depth)[::8,::8]); x, y = xx*8, yy*8
            xy = np.column_stack((x, y))
            rays = np.column_stack(((xy-np.array(K[2:]))/K[:2], np.ones(len(x))))
            xyz = (rays * (depth[y,x]/sc)[:,None]) @ nominal[:3,:3].T + nominal[:3,3]
            predictions = []
            for c in (raw, corrected):
                local = (xyz-c[:3,3]) @ c[:3,:3]
                assert np.min(local[:,2])>0
                predictions.append(local[:,:2] / local[:,2:] * K[:2]+K[2:])
            for name, diff in zip(("pixel_initial","pixel_final","pixel_change"),(predictions[0]-xy,predictions[1]-xy,predictions[1]-predictions[0])):
                row[name] = float(np.median(np.linalg.norm(diff,axis=-1)))
        pose_rows.append(row)
    gaussian = load_model(run, "cuda")
    scores = []
    logged = load(run/"summary.json")
    assert len(gaussian[0]) == logged["gaussians"]
    recorded = {r["dataset_index"]:r for r in logged["per_view"]}
    assert set(recorded) == tests
    aa = config(run)["Model"]["use_anti_aliasing"]
    for i, record in enumerate(sequence.records):
        if record["split"] != "test": continue
        sample = sequence.load(i,0,"cuda")
        camera = replace(sample.camera, antialias=aa)
        assert camera.exposure == 0 and (camera.height, camera.width) == (h, w)
        image = render_model(gaussian, camera, control["color_transfer"])
        row = metrics.measure(image, sample.reference)
        error = max(abs(value-recorded[record["dataset_index"]][key]) for key,value in row.items())
        assert error < .002
        scores.append(dict(frame=record["dataset_index"],replay_error=error,**row))
    return dict(poses=pose_rows, pose_median={k:float(np.median([r[k] for r in pose_rows])) for k in pose_rows[0] if k!="frame"},
                views=scores, scores=average([{k:v for k,v in row.items() if k not in ("frame","replay_error")} for row in scores]))


if __name__ == "__main__":
    import sys
    torch.set_num_threads(3)
    metrics = Metrics(True, "cuda")
    path = ROOT / "independent-pose-and-map-review.json"
    all_rows = load(path) if path.exists() else {}
    with torch.inference_mode():
        for name in sys.argv[1:]:
            run = Path(name)
            scene = run.name if run.name.startswith("blur") else "blurfactory"
            row = evaluate(run,scene,metrics)
            print(run, row["pose_median"], row["scores"], flush=True)
            all_rows[str(run.relative_to(PUBLIC))] = row
    path.write_text(json.dumps(all_rows,indent=2,allow_nan=False)+"\n")
