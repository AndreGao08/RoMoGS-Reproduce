"""Track, map, and evaluate Deblur-NeRF scenes with the native ORB-SLAM3 RoMo-GS exposure models."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .mapping import add_training_arguments
from .protocol import SCENES

ROOT = Path(__file__).resolve().parents[1]


def run(data, output, captures, scene, **training):
    from .report import report

    scenes = scene or list(SCENES)
    if len(set(scenes)) != len(scenes):
        raise ValueError("Each scene can only be requested once")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    vendor = Path(os.environ.get("ROMO_VENDOR_DIR", ROOT / "third_party")).resolve()
    for name in scenes:
        dest = output / name
        frontend = [sys.executable, "-m", "romo_gs.orb_frontend"]
        if captures:
            raw = captures / name
            if (raw / "capture").is_dir():
                raw = raw / "capture"
            frontend.extend(["prepare", "--capture", raw])
        else:
            pace, bootstrap = SCENES[name]
            frontend.extend(["run", "--tracker", ROOT / "build/orb/romo_orb",
                             "--vocabulary", vendor / "ORB_SLAM3/Vocabulary/ORBvoc.txt",
                             "--pace-ms", str(pace)])
            if not bootstrap:
                frontend.append("--no-calibrated-bootstrap")
        subprocess.run([*frontend, "--scene", data / name, "--output", dest], check=True)
        command = [sys.executable, "-m", "romo_gs.mapping", "--manifest", dest / "input/sequence.json",
                   "--output", dest / "map"]
        if training.get("trainer", "online") == "online":
            command.extend(["--modp", vendor / "MODP"])
        for key, value in training.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            elif value is not None:
                command.extend([flag, str(value)])
        print(f"Mapping {name} (log: {dest / 'mapping.log'})", flush=True)
        with (dest / "mapping.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report(output, data, scenes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", type=Path, default=ROOT / "data/deblurnerf")
    parser.add_argument("--output", required=True, type=Path, help="New experiment directory")
    parser.add_argument("--captures", type=Path, help="Parent of scene captures or a previous fresh run")
    parser.add_argument("--scene", choices=SCENES, action="append", help="Repeat to select scenes (default: all five)")
    add_training_arguments(parser)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
