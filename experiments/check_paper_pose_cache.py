"""Check a candidate frozen-pose cache on real TUM camera matrices."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from romo_gs.modp_render_control import PaperPoseOptimizer


WORK = Path(__file__).parent
RUN = Path("runs/validation/tum-hessian40-cadence/fr1-desk")
UNCACHED = Path("runs/validation/tum-paper-pose-cache/paper_pose_uncached.py")


def load_class(path):
    spec = importlib.util.spec_from_file_location(f"romo_gs._{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PaperPoseOptimizer


def original_class():
    return load_class(UNCACHED) if UNCACHED.exists() else PaperPoseOptimizer


def candidate_class():
    return load_class(WORK / "paper_pose_cache_candidate.py")


class Camera:
    def __init__(self, raw, index):
        self.raw = raw
        self.cam_idx = index
        self.opt_pose = False

    def get_raw_pose(self):
        return self.raw

    def set_embeds_trainable(self, _, index):
        self.cam_opt_idx = index


def create_pair(device, deployed=False):
    rows = json.loads((RUN / "tracked_info.json").read_text())["cameras"]
    poses = [row["raw_pose"] for row in rows if row["is_key_frame"]][::21]
    matrices = torch.tensor(poses, dtype=torch.float32, device=device)
    variants = [original_class(), PaperPoseOptimizer if deployed else candidate_class()]
    pairs = []
    for variant in variants:
        settings = dict(device=device, lr=1e-5, weight_decay=0.)
        optimizer = variant(len(matrices), settings)
        cameras = [Camera(raw.clone(), index) for index, raw in enumerate(matrices)]
        for camera in cameras:
            optimizer.add_cam(camera)
        with torch.no_grad():
            offsets = torch.linspace(-.02, .02, optimizer.offsets.numel(), device=device)
            optimizer.offsets.copy_(offsets.reshape_as(optimizer.offsets))
        pairs.append((optimizer, cameras))
    return pairs


def verify(pairs):
    (old, old_cameras), (new, new_cameras) = pairs

    def check_frozen():
        for rectified, cached in zip(old_cameras, new_cameras, strict=True):
            assert torch.equal(rectified.get_pose(), cached.get_pose())
            assert not cached.get_pose().requires_grad

    check_frozen()
    new_cameras[0].get_pose().zero_()
    check_frozen()
    for _, cameras in pairs:
        cameras[0].raw[0, 3].add_(.1)
        cameras[1].raw = cameras[1].raw.clone()
        cameras[1].raw[1, 3].sub_(.05)
    check_frozen()

    for optimizer, cameras in pairs:
        active_camera = cameras[0]
        active_camera.opt_pose = True
        output = active_camera.get_pose()
        output[:3].square().sum().backward()
        active_camera.opt_pose = False
    assert torch.equal(old.offsets.grad, new.offsets.grad)
    for optimizer, _ in pairs:
        optimizer.step()
    assert torch.equal(old.offsets, new.offsets)
    check_frozen()
    with torch.no_grad():
        for optimizer, _ in pairs:
            optimizer.offsets[3, 1].add_(.02)
    check_frozen()
    with torch.autocast(device_type=old.offsets.device.type):
        check_frozen()
    check_frozen()
    with torch.inference_mode():
        check_frozen()
        for _, cameras in pairs:
            cameras[-1].raw = cameras[-1].raw.clone()
    check_frozen()
    for _, cameras in pairs:
        matrix = cameras[0].get_pose()
        scalar = matrix.new_ones((), requires_grad=True)
        (scalar * matrix).sum().backward()
        assert scalar.grad is not None


def timings(pairs):
    samples = [[], []]
    for cycle in range(10):
        for which in ((0, 1) if cycle % 2 == 0 else (1, 0)):
            optimizer, cameras = pairs[which]
            with torch.no_grad():
                optimizer.offsets.add_(0.)
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(25):
                for camera in cameras:
                    camera.get_pose()
            torch.cuda.synchronize()
            samples[which].append((perf_counter() - start) * 1000)
    return dict(frozen_reads_per_sample=len(pairs[0][1]) * 25,
                old_ms=median(samples[0]), cache_ms=median(samples[1]), samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--deployed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda" if args.cuda else "cpu"
    pairs = create_pair(device, deployed=args.deployed)
    if args.cuda and not args.deployed:
        print(json.dumps(timings(pairs), indent=2), flush=True)
    verify(pairs)
    print(f"{device}: identical frozen output and active gradients across optimizer steps and pose mutations")
