"""Build and score Gaussian maps from the Deblur-NeRF synthetic image sequences."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys


# Capture pacing and monocular initialization used for the five reference runs.
# All scenes share the same features, bundle adjustment and mapping parameters.
SCENES = {
    "blurcozy2room": (500, False),
    "blurfactory": (1000, True),
    "blurpool": (500, True),
    "blurtanabata": (1000, True),
    "blurwine": (500, True),
}
ROOT = Path(__file__).resolve().parents[1]


def run(args):
    data = args.data.resolve()
    output = args.output.resolve()
    vendor = Path(os.environ.get("ROMO_VENDOR_DIR", ROOT / "third_party")).resolve()
    binaries = ROOT / "build/orb"
    scenes = args.scene or list(SCENES)
    if len(set(scenes)) != len(scenes):
        raise ValueError("Each scene can only be requested once")
    calib = ROOT / "configs/deblurnerf-intrinsics.json"
    vocab = vendor / "ORB_SLAM3/Vocabulary/ORBvoc.txt"
    required = [calib, vocab, binaries / "romo_orb", binaries / "romo_orb_ba",
                vendor / "MODP/DepthCov-Modified/models/scannet.ckpt"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for scene in scenes:
        if not (data / scene / "images_1").is_dir():
            raise FileNotFoundError(data / scene / "images_1")
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for scene in scenes:
        dest = output / scene
        pace, bootstrap = SCENES[scene]
        front = dest / "frontend"
        print(f"Tracking and refining {scene}", flush=True)
        command = [sys.executable, "-m", "romo_gs.orb_frontend", "replay" if args.captures else "run",
                   "--scene", data / scene, "--calibration", calib, "--output", front,
                   "--solver", binaries / "romo_orb_ba"]
        if args.captures:
            command.extend(["--capture", args.captures.resolve() / scene])
        else:
            command.extend(["--tracker", binaries / "romo_orb", "--vocabulary", vocab, "--pace-ms", str(pace)])
            if not bootstrap:
                command.append("--no-calibrated-bootstrap")
        subprocess.run(command, check=True)
        print(f"Mapping and evaluating {scene}", flush=True)
        model = dest / "map"
        subprocess.run([sys.executable, "-m", "romo_gs.mapping", "--modp", vendor / "MODP",
                        "--manifest", front / "input/sequence.json",
                        "--orb-observations", front / "input/orb-reprojection-observations.npz",
                        "--output", model, "--seed", str(args.seed)], check=True)
        result = json.loads((model / "summary.json").read_text())
        results[scene] = {stage: result[stage] for stage in ("online", "refined")}

    means = {}
    for stage in ("online", "refined"):
        rows = [r[stage] for r in results.values()]
        means[stage] = {metric: mean(row["held_out_sharp"][metric] for row in rows)
                        for metric in ("psnr", "ssim", "lpips")}
        means[stage]["gaussians"] = mean(row["gaussians"] for row in rows)
    summary = dict(seed=args.seed, scenes=results, scene_means=means)
    (output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Parent of the five synthetic scene directories")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--captures", type=Path, help="Replay an existing raw ORB capture directory per scene")
    parser.add_argument("--scene", choices=SCENES, action="append", help="Run a subset (default: all five scenes)")
    parser.add_argument("--seed", type=int, choices=(7, 17), default=7)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
