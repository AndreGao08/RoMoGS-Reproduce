"""Direct ORB-SLAM3 mapping, optionally followed by global photometric BA."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .mapping_io import load_native_sequence
from .metrics import Metrics, average
from .orb_frontend import FEATURES, read_inputs
from .orb_stream import MIN_WALL_INTERVAL_MS, SCALE_FACTOR, DirectSequence, live, replay
from .protocol import SCENES
from .sequence import rgb_image
from .stream_mapping import OnlineMap, warmup

ROOT = Path(__file__).resolve().parents[1]


def online(scene, work, capture, seed, steps, metrics=None, *, features=FEATURES):
    setup_start = perf_counter()
    vendor = Path(os.environ.get("ROMO_VENDOR_DIR", ROOT / "third_party"))
    images, k, h, w = read_inputs(scene.resolve(), ROOT / "configs/deblurnerf-intrinsics.json")
    raw = capture if capture else work / "capture"
    seq = DirectSequence(images, k, (h, w), raw, work / "input")
    mapper = OnlineMap(seed, steps, (h, w))
    source = (nullcontext(replay(raw, images)) if capture else
              live(raw, images, k, (h, w), ROOT / "build/orb/romo_orb",
                   vendor / "ORB_SLAM3/Vocabulary/ORBvoc.txt", SCENES[scene.name][1], features=features))
    predictions = {}
    with source as packets:
        torch.cuda.synchronize()
        start = last = perf_counter()
        durations = []
        for i, packet in enumerate(packets):
            obs = seq.append(*packet, "cuda")
            if obs is not None:
                mapper.update(obs)
            elif metrics is not None and seq.test_camera is not None and mapper.frames:
                # Freeze this prediction before accepting any later packet.
                predictions[i] = mapper.sharp(seq.test_camera)
            torch.cuda.synchronize()
            now = perf_counter()
            durations.append((now - last)*1000)
            last = now
        elapsed = last - start
    manifest = seq.finish()
    timing = dict(setup_seconds=start-setup_start, source="replay" if capture else "live", online_seconds=elapsed, frame_ms=durations,
                  p95_ms=float(np.percentile(durations, 95)), input_fps=len(durations)/elapsed,
                  mapped_fps=len(mapper.frames)/elapsed)
    if not capture:
        timing["min_wall_interval_ms"] = MIN_WALL_INTERVAL_MS
        timing["orb_features"] = features
        timing["orb_scale_factor"] = SCALE_FACTOR
    if predictions:
        # Read held-out pixels only after the last update, outside the timed loop.
        scores = {i: metrics.measure(pred, pred.new_tensor(rgb_image(images[i])) / 255)
                  for i, pred in predictions.items()}
        timing["at_arrival"] = dict(per_view=scores, mean=average(list(scores.values())))
    mapper.save(work / "map", manifest, timing)
    print(f"{scene.name} {timing['source']}: {timing['input_fps']:.2f} input FPS, "
          f"{timing['mapped_fps']:.2f} mapped FPS, p95 {timing['p95_ms']:.1f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", type=Path, default=ROOT / "data/deblurnerf")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=58, help="Single-view updates per mapped frame (default %(default)s)")
    parser.add_argument("--refine-steps", type=int, default=0, help="Offline BA iterations after online mapping")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--captures", type=Path, help="Replay saved per-visit ORB snapshots")
    sources.add_argument("--resume", action="store_true", help="Refine the online snapshots in --output")
    sources.add_argument("--orb-features", type=int, default=FEATURES,
                         help="Feature budget per live ORB image (default %(default)s)")
    parser.add_argument("--no-eval", action="store_true", help="Skip frozen scoring")
    args = parser.parse_args()
    if args.orb_features < 1:
        parser.error("Expected a positive ORB feature budget")
    if args.refine_steps < 0 or args.refine_steps == 1 or (args.resume and not args.refine_steps):
        parser.error("Offline BA needs at least two steps")
    if not args.resume and (args.steps < 1 or not 0 <= args.seed < 2**32):
        parser.error("Expected positive online steps and a uint32 seed")
    root = args.output.resolve()
    scenes = args.scene or [s for s in SCENES if not args.resume or (root / s).is_dir()]
    if not scenes:
        parser.error("No online runs found in --output")
    if len(set(scenes)) != len(scenes):
        parser.error("Duplicate scene")
    if not args.resume:
        cv2.setNumThreads(1)
        root.mkdir(parents=True, exist_ok=False)
        warmup()
        metrics = None if args.no_eval else Metrics("cuda")
        for name in scenes:
            capture = args.captures / name if args.captures else None
            if capture and (capture / "capture").is_dir():
                capture = capture / "capture"
            online(args.data / name, root / name, capture, args.seed, args.steps, metrics, features=args.orb_features)
    if args.refine_steps:
        from .refine import refine
        for name in scenes:
            work = root / name
            manifest = work / "input/sequence.json"
            refine(load_native_sequence(manifest), manifest, work / "map", args.refine_steps)
    if not args.no_eval:
        from .report import report
        report(root, args.data, scenes)


if __name__ == "__main__":
    main()
