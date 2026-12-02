"""Repeat the active-pose baseline with independently tracked shutter Adam state."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from romo_gs import modp_render_control
from run_synthetic_active_pose import ROOT as POSE_ROOT
from run_synthetic_public_backend import ROOT as PUBLIC_ROOT, SCENES, run


ROOT = PUBLIC_ROOT / "active-shutter"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=SCENES)
    scene = cli.parse_args().scene
    control = json.loads((POSE_ROOT / scene / "pose-adam-ablation.json").read_text())
    implementation = Path(modp_render_control.__file__)
    digest = sha256(implementation.read_bytes()).hexdigest()
    assert digest == control["candidate_sha256"]
    output = ROOT / scene
    run(scene, "every-frame", output=output, motion_adam="per-camera")
    (output / "active-shutter-control.json").write_text(json.dumps(dict(
        scene=scene, paired_run=str(POSE_ROOT / scene), pose_implementation_sha256=digest,
        motion_adam="per-camera",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
