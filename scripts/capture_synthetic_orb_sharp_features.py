"""Capture two native ORB traces from matching sharp training images only."""

import argparse
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

from romo_gs.deblurnerf import official_split
from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_modp_sparse_depth_factorial import SCENES
from scripts.run_synthetic_rgb_orb_triplets import move_partial

OFFICIAL = {"blurfactory", "blurtanabata"}
CAPTURE_OUTPUTS = ("orb_poses.tsv", "orb_landmarks.tsv", "orb_final.euroc", "orb_final.events.tsv",
                   "orb_final.tracks.tsv")


def capture(args, scene, original_library, library_path, vocabulary):
    dataset = args.dataset_root / scene
    original = args.blurred_captures / scene / "after-fix/raw/take-0"
    official, archive = args.official_clear / scene, args.bad_archive
    images, _, _, height, width, holdout = official_split(dataset)
    tracker = load(original / "tracker_config.json")
    assert tracker["fps_assumed"] == 5 and tracker["timestamp_pacing"] and not tracker["clahe"]
    assert tracker["calibrated_bootstrap_requested"] and tracker["tracking_image_preprocessing"] == "raw"
    assert load(original / "capture-result.json") == dict(exit_code=0, library_sha256=original_library)
    target = args.output / scene
    rgb = target / "sharp-train-rgb"
    rgb.mkdir(parents=True, exist_ok=True)
    schedule = [line.split("\t", 2) for line in (original / "frames.tsv").read_text().splitlines()]
    assert [int(i) for i, _, _ in schedule] == sorted(set(range(len(images))) - holdout)
    info = []
    source_provenance = (load(official / "provenance.json") if scene in OFFICIAL else None)
    source_hashes = ({row["file"]: row["sha256"] for row in source_provenance["files"]}
                     if source_provenance is not None else {})
    with ZipFile(archive) as source:
        for frame, timestamp, blurred in schedule:
            index = int(frame)
            assert abs(float(timestamp) - index / 5) < 1e-9
            assert Path(blurred).resolve() == images[index].resolve()
            name = f"{index:03d}.png"
            if scene in OFFICIAL:
                sharp = (official / name).resolve()
                origin = str(sharp)
                assert hash_file(sharp) == source_hashes[name]
            else:
                member = f"bad-nerf-gtK-colmap-nvs/{scene}/images_test/{name}"
                sharp = (rgb / name).resolve()
                pixels = source.read(member)
                if sharp.exists():
                    assert sharp.read_bytes() == pixels
                else:
                    sharp.write_bytes(pixels)
                origin = f"{archive.resolve()}!{member}"
            blob = sharp.read_bytes()
            assert blob[:8] == b"\x89PNG\r\n\x1a\n"
            assert tuple(int.from_bytes(blob[j:j+4], "big") for j in (16, 20)) == (width, height)
            info.append(dict(dataset_index=index, timestamp=timestamp, sharp=str(sharp), origin=origin,
                             input_sha256=hash_file(sharp), original_blurred=blurred,
                             blurred_sha256=hash_file(Path(blurred))))
    provenance = dict(scene=scene, holdout_ids=sorted(holdout), input_frames=info,
                      original_camera_sha256=hash_file(original / "camera.yaml"),
                      original_schedule_sha256=hash_file(original / "frames.tsv"),
                      calibration_policy="archived ORB calibrated bootstrap; prepared against common original LLFF cameras",
                      sharp_reference_note=("Official clear export; response and poses can differ from original blur midpoint."
                                            if scene in OFFICIAL else "BAD-GS images_test members by original frame ID."))
    if source_provenance is not None:
        provenance["official_provenance_sha256"] = hash_file(official / "provenance.json")
        for filename in ("official_poses_bounds.npy", "official_transforms.json"):
            if (official / filename).is_file():
                provenance[filename] = dict(path=str(official / filename), sha256=hash_file(official / filename))
    save(target / "input-provenance.json", provenance)
    sent = "".join(f"{row['dataset_index']}\t{row['timestamp']}\t{row['sharp']}\n" for row in info)
    tracker["tracking_image_preprocessing"] = "sharp-training-correspondence"
    for take in (0, 1):
        output = target / "sharp" / f"take-{take}"
        proof = dict(bridge_sha256=hash_file(args.bridge), library_sha256=original_library,
                     resolved_library=str(library_path), vocabulary_sha256=vocabulary,
                     input_provenance_sha256=hash_file(target / "input-provenance.json"))
        report_path = output / "capture-result.json"
        if report_path.is_file() and load(report_path)["exit_code"] == 0:
            report = load(report_path)
            assert all(report[key] == value for key, value in proof.items())
            assert all(hash_file(output / name) == digest for name, digest in report["file_sha256"].items())
            continue
        move_partial(output)
        output.mkdir(parents=True)
        config, frames = output / "camera.yaml", output / "frames.tsv"
        config.write_bytes((original / "camera.yaml").read_bytes())
        frames.write_text(sent)
        save(output / "tracker_config.json", tracker)
        cmd = [args.bridge, args.vocabulary, config, frames, output / "orb_poses.tsv",
               output / "orb_landmarks.tsv", "--realtime", "--diagnostics", output / "orb_final"]
        with (output / "orb.log").open("w") as log:
            result = subprocess.run(cmd, env=environment(args), stdout=log, stderr=subprocess.STDOUT,
                                    timeout=90, check=False)
        proof.update(exit_code=result.returncode, argv=list(map(str, cmd)), file_sha256={
            name: hash_file(output / name)
            for name in ("frames.tsv", "camera.yaml", "tracker_config.json", *CAPTURE_OUTPUTS)
            if (output / name).is_file()})
        save(report_path, proof)
        print(scene, "sharp", take, result.returncode, output, flush=True)


def environment(args):
    inherit = os.environ.get("LD_LIBRARY_PATH")
    lib_dir = str(args.library.resolve().parent)
    return os.environ | dict(LD_LIBRARY_PATH=lib_dir + (f":{inherit}" if inherit else ""),
                             ROMO_ORB_CALIBRATED_BOOTSTRAP="1", OMP_NUM_THREADS="1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset-root", "blurred-captures", "official-clear", "bad-archive",
                   "bridge", "library", "vocabulary", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    dependencies = subprocess.check_output(["ldd", args.bridge], env=environment(args), text=True)
    linked = next(line.split("=>")[1].split()[0] for line in dependencies.splitlines() if "libORB_SLAM3.so =>" in line)
    assert Path(linked).resolve() == args.library.resolve()
    library, vocabulary = hash_file(args.library), hash_file(args.vocabulary)
    for scene in args.scene or SCENES:
        capture(args, scene, library, Path(linked).resolve(), vocabulary)


if __name__ == "__main__":
    main()
