import json
from pathlib import Path
from unittest.mock import patch

import pytest

from romo_gs import pipeline
from romo_gs.report import MODES, STAGES, aggregate, markdown


@pytest.mark.parametrize("replay", [False, True])
def test_single_scene_command_and_report(tmp_path, replay):
    output = tmp_path / "experiment"
    captures = tmp_path / "previous" if replay else None
    if replay:
        (captures / "blurwine/capture").mkdir(parents=True)
    data = tmp_path / "data"

    def fake_run(command, **kwargs):
        if "romo_gs.orb_frontend" in command:
            Path(command[command.index("--output") + 1]).mkdir()

    with patch("romo_gs.pipeline.subprocess.run", side_effect=fake_run) as run, patch("romo_gs.report.report") as report:
        pipeline.run(data, output, captures, ["blurwine"], seed=7, post_refine_pose=False,
                     full_lm=True, hessian_prune_ratio=.1, global_window_size=3,
                     active_window_size=None, coarse_active_window_size=0)
    frontend, mapper = [call.args[0] for call in run.call_args_list]
    assert frontend[3] == ("prepare" if replay else "run")
    if replay:
        assert frontend[frontend.index("--capture") + 1] == captures / "blurwine/capture"
    else:
        assert frontend[frontend.index("--tracker") + 1] == pipeline.ROOT / "build/orb/romo_orb"
    assert "--full-lm" in mapper and "--post-refine-pose" not in mapper
    assert "--active-window-size" not in mapper
    assert mapper[mapper.index("--global-window-size") + 1] == "3"
    assert mapper[mapper.index("--coarse-active-window-size") + 1] == "0"
    assert mapper[mapper.index("--hessian-prune-ratio") + 1] == "0.1"
    assert mapper[mapper.index("--manifest") + 1] == output / "blurwine/input/sequence.json"
    report.assert_called_once_with(output, data, ["blurwine"])


def test_stage_means_weight_each_scene_equally():
    scenes = {}
    for name, psnr, views in (("a", 20, 4), ("b", 30, 5)):
        stages = {}
        for i, stage in enumerate(STAGES):
            row = dict(gaussians=100, mapping_seconds=1 + i)
            for j, mode in enumerate(MODES):
                row[mode] = dict(mean={"psnr": psnr + i + j}, evaluation_seconds=views)
            stages[stage] = row
        scenes[name] = dict(stages=stages)
    totals = aggregate(scenes)
    assert totals["online"]["native_orb"]["mean"]["psnr"] == 25
    assert totals["refined"]["test_pose_opt"]["mean"]["psnr"] == 27


@pytest.mark.parametrize("steps", [(10, 20), (15000, 30000)])
def test_offline_report_labels_follow_checkpoint_iterations(steps):
    archive = pipeline.ROOT / "docs/validation/orb-ode-offline-results.json"
    data = json.loads(archive.read_text())
    for scene in data["scenes"].values():
        scene["training_controls"].update(snapshot_iteration=steps[0], iterations=steps[1])
    report = markdown(data)
    for step in steps:
        label = f"offline {step:,}"
        assert f"| {label} | **Mean** |" in report
        assert f"| {label.capitalize()} center % |" in report
    assert "| online |" not in report and "| refined |" not in report


def test_report_distinguishes_historical_and_depth_aware_ode():
    data = json.loads((pipeline.ROOT / "docs/validation/orb-ode-offline-results.json").read_text())
    assert "point quadrature" in markdown(data)
    for scene in data["scenes"].values():
        scene["training_controls"]["ode_midpoint"] = False
    report = markdown(data)
    assert "four independently depth-sorted intervals" in report
    assert "point quadrature" not in report
