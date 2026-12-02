"""Compare matched occupancy refresh arms with the archived causal and immediate controls."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from romo_gs.run import Metrics
from scripts.fit_modp_reprojection_gauge import load, save
from scripts.modp.run_settings import load_control
from scripts.score_modp_causal_revisions import score_scene


def check_pair(camera, joint, prefix):
    controls = [load_control(run) for run in (camera, joint)]
    for control, expected in zip(controls, ("refresh-camera", "refresh-joint"), strict=True):
        assert control.pop("orb_revision_map_state") == expected
        # Entry points from before exposure provenance recorded the same 20 ms.
        assert control.pop("exposure_source", "explicit") == "explicit"
    assert controls[0] == controls[1]
    timeline = [load(run / "causal-orb-replay.json") for run in (camera, joint)]
    left, right = timeline
    assert left["input_hashes"] == right["input_hashes"] == prefix["input_hashes"]
    for key in ("gaussian_adam_steps", "pose_adam_steps"):
        assert left[key] == right[key]
    for a, b in zip(left["frames"], right["frames"], strict=True):
        assert a["dataset_index"] == b["dataset_index"]
        assert a["history_changed"] == b["history_changed"]
        for x, y in zip(a["revisions"], b["revisions"], strict=True):
            assert (x["dataset_index"], x["available_at"]) == (y["dataset_index"], y["available_at"])
    states = [r["map_state"] for r in timeline]
    for before, after in zip(states[0]["frames"], states[1]["frames"], strict=True):
        assert before["dataset_index"] == after["dataset_index"]
        assert before["revised_frames"] == after["revised_frames"]
        assert before["moved_rows"] == 0
    assert states[0]["real_post_refresh_queries"] == states[1]["real_post_refresh_queries"]
    assert all(s["final_ply_row_alignment_exact"] and s["placeholders"] == 4 for s in states)
    return {arm: {key: val for key, val in state.items() if key != "frames"}
            for arm, state in zip(("camera", "joint"), states, strict=True)}


def compare(scene, args, prefix, metrics, device):
    baseline = args.archived_root / scene / "immediate/map"
    camera = args.output / "refresh-camera" / scene
    joint = args.output / "refresh-joint" / scene
    transport = args.transport_root / scene
    state = check_pair(camera, joint, prefix)
    prior = load(args.prior_causal_root / scene / "paired-scores.json")
    a, b = [score_scene(scene, baseline, arm, transport, metrics, device) for arm in (camera, joint)]
    modes = {}
    for gauge in ("nominal", "training_reprojection"):
        rows = []
        for old, left, right in zip(prior["scores"][gauge]["per_view"], a["scores"][gauge]["per_view"],
                                    b["scores"][gauge]["per_view"], strict=True):
            assert old["dataset_index"] == left["dataset_index"] == right["dataset_index"]
            arms = dict(immediate=left["baseline"], original_camera_only=old["causal"],
                           camera_refresh=left["causal"], joint_refresh=right["causal"],
                           joint_minus_camera_refresh={
                               key: value - left["causal"][key] for key, value in right["causal"].items()
                           })
            rows.append(dict(dataset_index=left["dataset_index"], **arms))
        means = {k: {metric: mean(row[k][metric] for row in rows) for metric in ("psnr", "ssim", "lpips")}
                 for k in rows[0] if k != "dataset_index"}
        modes[gauge] = dict(per_view=rows, means=means)
    combined = dict(scores=modes, state=state, prefix_batches=prefix["checked_batches"],
                    gaussian_adam_steps=a["gaussian_adam_steps"], pose_adam_steps=a["pose_adam_steps"])
    print(scene, {gauge: value["means"]["joint_minus_camera_refresh"] for gauge, value in modes.items()}, flush=True)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-root", type=Path, required=True)
    parser.add_argument("--transport-root", type=Path, required=True)
    parser.add_argument("--prior-causal-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    args = parser.parse_args()
    state = load(args.output / "state-audit.json")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    metrics = Metrics(True, device)
    with torch.inference_mode():
        scenes = {name: compare(name, args, state["prefix"][name], metrics, device) for name in args.scene}
    save(args.output / "joint-paired-scores.json", dict(scenes=scenes))


if __name__ == "__main__":
    main()
