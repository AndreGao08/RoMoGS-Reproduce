"""Compare renderer latency at one camera and one frozen map."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .render import render
from .sequence import Sequence


def benchmark(manifest, checkpoint, width, index, repeats, device, *, backend="torch", exposure_ms=None):
    torch.set_num_threads(4)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    theta = state["theta"].detach().requires_grad_()
    native_sh0 = state.get("settings", {}).get("native_sh0", False)
    data = Sequence.manifest(manifest, exposure=None if exposure_ms is None else exposure_ms / 1000)
    observation = data.load(index, width, device)
    if not observation.camera.exposure:
        raise ValueError("Use a training frame with nonzero exposure")
    cases = (("static", "sharp", 5), ("analytic", "analytic", 5),
             ("samples_5", "sampled", 5), ("samples_10", "sampled", 10))
    times = {name: [] for name, _, _ in cases}

    def sync():
        if theta.is_cuda:
            torch.cuda.synchronize(theta.device)

    # Interleave modes to reduce sensitivity to changing GPU load.
    for repeat in range(repeats + 3):
        for shift in range(len(cases)):
            name, mode, samples = cases[(repeat + shift) % len(cases)]
            sync()
            start = perf_counter()
            output = render(theta, observation.camera, mode, samples, backend=backend, native_sh0=native_sh0)
            error = (output.rgb - observation.rgb).abs().mean()
            error.backward()
            sync()
            if repeat >= 3:
                times[name].append(1000 * (perf_counter() - start))
            theta.grad = None
    return {
        "manifest": str(manifest), "frame": index, "resolution": list(observation.rgb.shape[:2][::-1]),
        "gaussians": len(theta), "scene_exposure_ms": 1000 * observation.camera.exposure,
        "device": torch.cuda.get_device_name(theta.device) if theta.is_cuda else str(device), "backend": backend,
        "repeats": repeats, "median_forward_backward_ms": {key: median(value) for key, value in times.items()},
        "samples_ms": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=("torch", "cuda"), default="torch")
    parser.add_argument("--exposure-ms", type=float)
    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--frame", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Repeats must be positive")
    if args.backend == "cuda" and torch.device(args.device).type != "cuda":
        parser.error("The CUDA backend requires a CUDA device")
    if args.exposure_ms is not None and (not math.isfinite(args.exposure_ms) or args.exposure_ms <= 0):
        parser.error("Exposure must be finite and positive")
    print(json.dumps(benchmark(args.manifest, args.checkpoint, args.width, args.frame,
                               args.repeats, args.device, backend=args.backend,
                               exposure_ms=args.exposure_ms), indent=2))


if __name__ == "__main__":
    main()
