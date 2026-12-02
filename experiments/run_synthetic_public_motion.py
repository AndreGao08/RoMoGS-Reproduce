"""Isolate the two camera updates and the exposure model on the original split."""

import argparse
from hashlib import sha256
import json

from check_active_paper_pose import ARCHIVED, load_optimizer
from romo_gs import modp_render_control
from run_synthetic_public_backend import ROOT as PUBLIC_ROOT, SCENES, run


ROOT = PUBLIC_ROOT / "camera-motion"
VARIANTS = ("fixed-speed", "fixed-pose", "fixed-both", "zero-exposure")


def disable_pose_step(optimizer):
    optimizer.optimizer.zero_grad(set_to_none=True)


def run_variant(scene, variant):
    exposure = 0 if variant == "zero-exposure" else 20
    optimize_pose = variant not in ("fixed-pose", "fixed-both")
    optimize_motion = variant == "fixed-pose"
    output = ROOT / variant / scene
    production = modp_render_control.PaperPoseOptimizer
    pilot = load_optimizer(ARCHIVED) if ARCHIVED.exists() else production
    original = pilot.step
    modp_render_control.PaperPoseOptimizer = pilot
    if not optimize_pose:
        pilot.step = disable_pose_step
    try:
        run(scene, "every-frame", output=output, shutter_ms=exposure, update_motion=optimize_motion)
    finally:
        pilot.step = original
        modp_render_control.PaperPoseOptimizer = production
    checksum = sha256(output.joinpath("control.json").read_bytes()).hexdigest()
    (output / "motion-ablation.json").write_text(json.dumps(dict(
        scene=scene, variant=variant, exposure_ms=exposure, optimize_pose=optimize_pose,
        optimize_motion=optimize_motion, control_sha256=checksum), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    run_variant(args.scene, args.variant)
