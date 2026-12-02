"""Run the five original synthetic splits through the pinned public MODP loop."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from run_synthetic_reference_camera_steps import BASE, SCENES
from run_tum_scored_batch import VENDOR
from scripts.run_modp_control import main as run_modp


ROOT = Path("runs/validation/synthetic-public-paper-backend")
HELD_OUT = [0, 8, 16, 24, 32]
VARIANTS = ("default", "every-frame", "short-startup")


def run(scene, variant, *, manifest=None, output=None, shutter_ms=20, update_motion=True, motion_adam="shared",
        dense_init_pose="raw", color_transfer="gamma22", full_lm=True, average_lm=False, samples=None, pose_lr=None, depthcov_coordinates="legacy", skip_held_out_evaluation=False, orb_pose_revisions=None):
    config = json.loads((BASE / scene / "config.json").read_text())
    manifest = Path(config["manifest"]) if manifest is None else manifest
    data = json.loads(manifest.read_text())
    held_out = [row["dataset_index"] for row in data["frames"] if row.get("split") == "test"]
    assert held_out == HELD_OUT
    assert all("velocity" in row and "angular" in row for row in data["frames"] if row.get("split") != "test")
    assert config["width"] == 0 and config["color_transfer"] == "gamma22"
    assert config["exposure_ms"] == 20 and config["prune_ratio"] == 0
    if output is None:
        output = (ROOT if variant == "default" else ROOT / variant) / scene
    original = sys.argv
    sys.argv = [
        "run_modp_control", "--modp", str(VENDOR), "--manifest", str(manifest), "--output", str(output),
        "--width", "0", "--evaluation-width", "0", "--steps", "25", "--pose-opt-steps", "8",
        "--exposure-ms", str(shutter_ms), "--color-transfer", color_transfer,
        "--pose-update", "paper", "--log-densification",
        "--extra-points", str(config["spawn_points"]), "--depthcov-preserve-aspect", "--full-resolution-optimization",
    ]
    sys.argv.extend(("--sampled", "--samples", str(samples)) if samples is not None else ("--analytic",))
    sys.argv.extend(("--depthcov-coordinates", depthcov_coordinates))
    if pose_lr is not None:
        sys.argv.extend(("--pose-lr", str(pose_lr)))
    if skip_held_out_evaluation:
        sys.argv.append("--skip-held-out-evaluation")
    if orb_pose_revisions is not None:
        sys.argv.extend(("--orb-pose-revisions", str(orb_pose_revisions)))
    if update_motion:
        sys.argv.extend(("--refine-motion", "--motion-adam", motion_adam))
    if full_lm:
        sys.argv.extend(("--full-lm", "--lm-residual", "huber_ssim"))
    if average_lm:
        sys.argv.append("--lm-average-residuals")
    if dense_init_pose != "raw":
        sys.argv.extend(("--dense-init-pose", dense_init_pose))
    if variant == "every-frame":
        sys.argv.extend(("--keyframe-interval", "0"))
    elif variant == "short-startup":
        sys.argv.extend(("--startup-keyframes", "1"))
    try:
        run_modp()
    finally:
        sys.argv = original
    (output / "backend-control.json").write_text(json.dumps(dict(
        independent_mapper_control=str(BASE / scene), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        held_out_ids=held_out, variant=variant,
        source="Original Deblur-NeRF split and archived ORB-SLAM3 input stream",
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--dense-keyframes", action="store_const", dest="variant", const="every-frame")
    variants.add_argument("--short-startup", action="store_const", dest="variant", const="short-startup")
    parser.set_defaults(variant="default")
    args = parser.parse_args()
    run(args.scene, args.variant)
