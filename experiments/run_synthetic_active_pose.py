"""Replay the original split with independent state for active pose Adam."""

import argparse
from hashlib import sha256
import json

from check_active_paper_pose import SOURCE, WORK, load_optimizer
from romo_gs import modp_render_control
from run_synthetic_public_backend import ROOT as PUBLIC_ROOT, SCENES, run


ROOT = PUBLIC_ROOT / "active-pose"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=SCENES)
    scene = cli.parse_args().scene
    output = ROOT / scene
    original = modp_render_control.PaperPoseOptimizer
    modp_render_control.PaperPoseOptimizer = load_optimizer(SOURCE)
    try:
        run(scene, "every-frame", output=output)
    finally:
        modp_render_control.PaperPoseOptimizer = original
    patch = WORK / "paper-pose-active-candidate.patch"
    (output / "pose-adam-ablation.json").write_text(json.dumps(dict(
        scene=scene, candidate_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        patch_sha256=sha256(patch.read_bytes()).hexdigest(), motion_adam="shared",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
