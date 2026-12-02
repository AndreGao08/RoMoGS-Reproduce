"""Exercise surviving-map membership using ORB's original track files and export marker."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from romo_gs.deblurnerf import read_orb


def check(folder):
    frames = range(8)
    tracked_ok = {0, 1, 3, 4, 5, 6}
    tsv = []
    for frame in frames:
        if frame in tracked_ok:
            tsv.append(f"{frame}\t{frame / 10}\t2\t0\t{frame}\t0\t0\t0\t0\t0\t1")
        else:
            tsv.append(f"{frame}\t{frame / 10}\t4\t-1")
    (folder / "orb_poses.tsv").write_text("\n".join(tsv) + "\n")
    landmarks = np.array([[frame, 0, frame, 2, 3, 17, 24] for frame in sorted(tracked_ok)])
    np.savetxt(folder / "orb_landmarks.tsv", landmarks)
    (folder / "frames.tsv").write_text("".join(f"{f}\t{f / 10}\tframe-{f}.png\n" for f in frames))

    log = folder / "orb.log"
    native = folder / "orb_final.euroc"
    export = ("Saving trajectory to capture/orb_final.euroc ...\n"
              "There are 1 maps in the atlas\n  Map 0 has 4 KFs\n"
              "End of saving trajectory to capture/orb_final.euroc ...\n")
    reset = "SYSTEM-> Reseting active map in monocular case\n"
    log.write_text(reset + export)
    def export_native(stamp):
        native.write_text("".join(f"{value} 80 90 99 0 0 0 1\n" for value in stamp))
    def expect_rejection():
        try:
            read_orb(folder, frames)
        except ValueError as error:
            assert "--diagnostics" in str(error)
        else:
            raise AssertionError("Confirmed reset accepted without reliable membership")

    expect_rejection()
    export_native([300_000_000, 400_000_000, 500_000_000, 999_000_000])
    expect_rejection()
    export_native([300_000_000, 400_000_000, 500_000_000, 600_000_000, 700_000_000])
    poses, points, counts, _, metadata = read_orb(folder, frames, return_selection=True)
    assert list(poses) == [3, 4, 5, 6] and counts == {0: 4}
    assert [pose[0, 3] for pose in poses.values()] == [3, 4, 5, 6]
    np.testing.assert_array_equal(points, landmarks[2:])
    assert metadata["discarded_first_seen_frame_ids"] == [0, 1]

    # Without confirmed reset, neither a temporary LOST state nor a failed EOF
    # makes final membership a reason to discard valid first-arrival poses.
    log.write_text(export)
    poses, points, _, states = read_orb(folder, frames)
    assert list(poses) == [0, 1, 3, 4, 5, 6] and states[-1] == (7, 4, -1)
    np.testing.assert_array_equal(points, landmarks)
    # Generation-based membership is sufficient with no final trajectory.
    native.unlink()
    log.write_text(reset)
    reconsider = [line if int(line.split("\t")[0]) != 5 else "5\t0.5\t4\t-1" for line in tsv]
    (folder / "orb_poses.tsv").write_text("\n".join(reconsider) + "\n")
    sidecar = folder / "orb_poses.tsv.generations.tsv"
    with sidecar.open("w") as file:
        for row in reconsider:
            index, stamp, state, *_ = row.split("\t")
            generation = int(int(index) >= 3)
            file.write(f"{index}\t{stamp}\t{state}\t0\t{generation}\t{generation}\n")
    poses, points, _, _, selected = read_orb(folder, frames, return_selection=True)
    assert list(poses) == [3, 4, 6]
    np.testing.assert_array_equal(points[:, 0], [3, 4, 6])
    assert selected["selected_map_generation"] == 1
    assert len(selected["segments"]) == 2
    assert selected["generation_metadata_visibility"] == "per_arrival"
    assert selected["selection_visibility"] == "whole_capture"
    return dict(missing_export_rejected=True, mismatched_timestamp_rejected=True,
                membership_only_transport=True, temporary_loss_and_failed_eof_preserved=True,
                sidecar_sufficient_without_final_export=True, same_generation_relocalization_kept=True)


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        print(json.dumps(check(Path(temporary)), indent=2))
