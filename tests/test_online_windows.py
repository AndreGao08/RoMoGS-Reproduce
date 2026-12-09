import argparse
import json
from math import sqrt
from types import SimpleNamespace

import pytest
import yaml

from romo_gs.mapping import add_training_arguments
from romo_gs.online_mapping import mapping_config, save_control


@pytest.fixture
def modp(tmp_path):
    cfg = {"Mapper": {"KFGraph": {"global_window_size": 4}, "active_window_size": 1,
                      "coarse_active_window_size": 1, "CameraOptimizer": {}, "post_refinement": {}},
           "Model": {"scene_scale": .4, "DepthCovEstimator": {}, "init_gaussian_config": {}},
           "Loss": {}, "Results": {}}
    path = tmp_path / "configs/aria/orb_tracking/aria_base.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg))
    return tmp_path


@pytest.mark.parametrize("flags,expected", [
    ([], (8, 1, 1)),
    (["--global-window-size", "3", "--active-window-size", "2", "--coarse-active-window-size", "0"], (3, 2, 0)),
    (["--global-window-size", "0", "--coarse-active-window-size", "0"], (0, 1, 0)),
])
def test_online_window_controls(modp, tmp_path, flags, expected):
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    args = parser.parse_args(flags)
    keys = ("global_window_size", "active_window_size", "coarse_active_window_size")
    windows = {k: getattr(args, k) for k in keys}
    if not flags:
        assert tuple(windows.values()) == (8, None, None)
    cfg = mapping_config(modp, tmp_path, **windows)
    mapper = cfg["Mapper"]
    assert (mapper["KFGraph"][keys[0]], mapper[keys[1]], mapper[keys[2]]) == expected
    init = cfg["Model"]["init_gaussian_config"]
    assert init["means_lr_init"] == init["means_lr_final"] == 2.4e-4 / (.4 * sqrt(sum(expected)))
    assert init["opacities_lr"] == .05 / sqrt(sum(expected))

    opts = {k: SimpleNamespace(param_groups=[{"lr": .1}]) for k in ("means", "scales", "opacities")}
    model = SimpleNamespace(gaussian_groups=[SimpleNamespace(optimizers=opts)])
    manifest = tmp_path / "sequence.json"
    manifest.write_text("{}")
    save_control(tmp_path, manifest, SimpleNamespace(configs=cfg, gaussians=model), 7, False, 0.,
                 SimpleNamespace(train_ids=[0], test_ids=[1]), 150, False)
    control = json.loads((tmp_path / "control.json").read_text())
    assert tuple(control[k] for k in keys) == expected


@pytest.mark.parametrize("key,value", [("active_window_size", 0), ("global_window_size", -1),
                                       ("coarse_active_window_size", -1), ("global_window_size", 1.5)])
def test_invalid_online_window(modp, tmp_path, key, value):
    with pytest.raises(ValueError, match=key):
        mapping_config(modp, tmp_path, **{key: value})
