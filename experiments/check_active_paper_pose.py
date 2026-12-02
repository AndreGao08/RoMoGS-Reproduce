"""Verify active-camera Adam against independent copies of the published pose update."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from check_paper_pose_cache import Camera
from romo_gs.modp_render_control import PaperPoseOptimizer


WORK = Path(__file__).parent
SOURCE = WORK / "paper_pose_active_candidate.py"
ARCHIVED = Path("runs/validation/synthetic-public-paper-backend/active-pose/paper_pose_shared.py")


def load_optimizer(path):
    spec = importlib.util.spec_from_file_location(f"romo_gs._{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PaperPoseOptimizer


def verify(device, deployed):
    reference = load_optimizer(ARCHIVED) if ARCHIVED.exists() else PaperPoseOptimizer
    implementation = PaperPoseOptimizer if deployed else load_optimizer(SOURCE)
    settings = dict(device=device, lr=1e-5, weight_decay=0.)
    source = Path("runs/validation/synthetic-public-paper-backend/every-frame/blurfactory/tracked_info.json")
    cameras = json.loads(source.read_text())["cameras"]
    raw = torch.tensor([cameras[i]["raw_pose"] for i in (2, 12, 25)], device=device)
    optimizer = implementation(3, settings)
    candidate = [Camera(matrix.clone(), i) for i, matrix in enumerate(raw)]
    independent = [(reference(1, settings), Camera(matrix.clone(), 0)) for matrix in raw]
    for camera, (old, reference_camera) in zip(candidate, independent, strict=True):
        optimizer.add_cam(camera)
        old.add_cam(reference_camera)
    gradient = torch.linspace(-.5, 2.1, 16, device=device).reshape(4, 4)
    maximum = 0.
    for step, seen in enumerate(((0, 1), (2,), (0, 2), (1,), (2,), (0, 1, 2), (1, 2))):
        before = [c.get_pose() for c in candidate]
        for i in seen:
            camera = candidate[i]
            camera.opt_pose = True
            (camera.get_pose() * gradient).sum().backward()
            camera.opt_pose = False
            old, reference_camera = independent[i]
            reference_camera.opt_pose = True
            (reference_camera.get_pose() * gradient).sum().backward()
            reference_camera.opt_pose = False
            old.step()
        optimizer.step()
        for i, cam in enumerate(candidate):
            updated = cam.get_pose()
            if i not in seen:
                assert torch.equal(updated, before[i]), (step, i)
            maximum = max(maximum, (updated - independent[i][1].get_pose()).abs().max().item())
            assert optimizer.offsets[i].grad is None
    assert maximum < 6e-7
    duplicate = Camera(raw[0].clone(), 0)
    optimizer.add_cam(duplicate)
    assert torch.equal(candidate[0].get_pose(), duplicate.get_pose())
    reference_optimizer, reference_camera = independent[0]
    with torch.no_grad():
        candidate[0].raw[0, 3] += .01
        reference_camera.raw[0, 3] += .01
        optimizer.offsets[0][1] += .001
        reference_optimizer.offsets[0, 1] += .001
    torch.testing.assert_close(candidate[0].get_pose(), reference_camera.get_pose(), rtol=0, atol=6e-7)
    with torch.inference_mode(), torch.autocast(device_type=device):
        torch.testing.assert_close(candidate[0].get_pose(), reference_camera.get_pose(), rtol=0, atol=6e-7)
    print(json.dumps(dict(device=device, max_reference_pose_error=maximum, replay_steps=7,
                          inactive_constraints="exactly equal", shared_camera_id_retains_state=True,
                          frozen_cache_rechecks_mutations=True)), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cli.add_argument("--deployed", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    verify(args.device, args.deployed)
