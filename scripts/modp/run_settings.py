"""Read mapping settings from current runs and pre-refactor experiment archives."""

import json
from math import sqrt

import yaml


def load_control(run):
    control = json.loads((run / "control.json").read_text())
    if "log_densification" in control:
        control["depth_based_init"] = control.pop("log_densification")
        if "log_densification_weight" in control:
            control["depth_based_init_weight"] = control.pop("log_densification_weight")
        legacy_updates = dict(paper="romo")
        if control.get("pose_update") in legacy_updates:
            control["pose_update"] = legacy_updates[control["pose_update"]]
    if control.get("depth_based_init"):
        control.setdefault("depth_based_init_weight", "dssim")

    # Early runs recorded these effective settings only in MODP's config.yaml.
    if "means_lr" not in control or "post_refinement_steps" not in control:
        config = yaml.safe_load((run / "config.yaml").read_text())
        model, mapper, loss = config["Model"], config["Mapper"], config["Loss"]
        init, camera = model["init_gaussian_config"], mapper["CameraOptimizer"]
        window = mapper["KFGraph"]["global_window_size"]
        batch_scale = sqrt(window + mapper["active_window_size"] + mapper["coarse_active_window_size"])
        defaults = dict(means_lr=init["means_lr_init"] * model["scene_scale"] * batch_scale,
                       scales_lr=init["scales_lr_init"] * batch_scale, opacities_lr=init["opacities_lr"] * batch_scale,
                       pose_lr=camera["lr"], pose_rot_lr=camera.get("rot_lr", camera["lr"]),
                       anchor_first_pose=camera.get("anchor_first", False),
                       pose_opt_steps=camera["pose_opt_steps"], global_window_size=window,
                       motion_lr=.04, motion_linear_scale=.008, motion_angular_scale=.004,
                       min_scale_ratio=loss["min_scale_ratio"], lambda_g=loss["lambda_g"],
                       post_refinement_steps=0, post_refine_pose=False, post_refine_motion=False)
        defaults["gaussian_shape_loss"] = "modp"
        for key, value in defaults.items():
            control.setdefault(key, value)
    return control
