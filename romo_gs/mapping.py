"""Select a RoMo-GS trainer and run it on a prepared ORB-SLAM3 sequence."""
import argparse
import json
from math import isfinite
from pathlib import Path

from .ode import ODEConfig

# Preserve the mapping module's original entry points for existing callers.
from .mapping_io import COLOR_TRANSFER, EXPOSURE_SECONDS, ONLINE_DIR, load_native_sequence, save_motion, write_json
from .online_mapping import (
    GLOBAL_STEPS, SNAPSHOT_FILES, TrainingFrames, configure_online, exported_cameras,
    mapping_config, refine_map_and_motion, restore_vendor_hooks, save_control, save_online_snapshot,
    train as train_online, verify_export,
)

__all__ = [
    "COLOR_TRANSFER", "EXPOSURE_SECONDS", "GLOBAL_STEPS", "ONLINE_DIR", "SNAPSHOT_FILES",
    "ODEConfig", "TrainingFrames", "add_training_arguments", "configure_online", "exported_cameras",
    "load_native_sequence", "main", "map_sequence", "mapping_config", "refine_map_and_motion",
    "restore_vendor_hooks", "save_control", "save_motion", "save_online_snapshot", "train_online",
    "verify_export", "write_json",
]


def map_sequence(*, modp=None, manifest, output, seed=7, full_lm=False,
                 hessian_prune_ratio=0., pose_lr=None, pose_rot_lr=None,
                 pose_opt_steps=25, optimization_iters=100, global_steps=GLOBAL_STEPS, post_refine_pose=False,
                 exposure_model="linear", trainer="online", iterations=30000, sh_degree=None, ode_base_velocity=None,
                 global_window_size=8, active_window_size=None, coarse_active_window_size=None,
                 max_gaussians=300000, densify_grad_threshold=.0002, opacity_reset_interval=0, **ode_options):
    """Train one prepared scene and export both snapshots for frozen-map evaluation."""
    ode_config = ODEConfig(**ode_options)
    if exposure_model not in ("linear", "ode"):
        raise ValueError("Expected a linear or ode exposure model")
    if full_lm and exposure_model == "ode":
        raise ValueError("--full-lm requires the linear rasterizer's analytic JVP and diagonal")
    if not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    if not isfinite(hessian_prune_ratio) or not 0 <= hessian_prune_ratio < 1:
        raise ValueError("Expected a Hessian pruning ratio in [0, 1)")
    manifest, output = (Path(p).resolve() for p in (manifest, output))
    offline = trainer == "offline"
    if trainer not in ("online", "offline"):
        raise ValueError(f"Unknown trainer: {trainer}")
    if offline and exposure_model != "ode":
        raise ValueError("Offline training requires --exposure-model ode")
    if ode_base_velocity is None:
        ode_base_velocity = "zero" if offline else "orb"
    if ode_base_velocity not in ("orb", "zero") or (exposure_model == "linear" and ode_base_velocity != "orb"):
        raise ValueError("Invalid ODE base velocity for selected exposure model")
    if sh_degree is None:
        sh_degree = 3 if offline else 0
    if not offline and sh_degree != 0:
        raise ValueError("Online mapping supports degree-zero SH")
    if pose_rot_lr is None:
        pose_rot_lr = 5e-4 if offline else 7.5e-5
    if not offline and pose_lr is None:
        pose_lr = 1.5e-4
    if not all(isfinite(lr) and lr >= 0 for lr in (pose_lr, pose_rot_lr) if lr is not None) or min(
            pose_opt_steps, global_steps) < 0 or optimization_iters <= 0:
        raise ValueError("Invalid mapping learning rate or step count")
    if output.exists():
        raise FileExistsError(output)
    sequence = load_native_sequence(manifest)
    if offline:
        from .offline_ode import train
        return train(sequence, manifest, output, ode_config, seed=seed, iterations=iterations,
                     sh_degree=sh_degree, base_velocity=ode_base_velocity, pose_lr=pose_lr,
                     pose_rot_lr=pose_rot_lr, max_gaussians=max_gaussians,
                     densify_grad_threshold=densify_grad_threshold,
                     opacity_reset_interval=opacity_reset_interval)
    return train_online(sequence, manifest, output, ode_config, modp=modp, seed=seed, pose_lr=pose_lr,
                        pose_rot_lr=pose_rot_lr, pose_opt_steps=pose_opt_steps, optimization_iters=optimization_iters,
                        global_steps=global_steps, post_refine_pose=post_refine_pose, exposure_model=exposure_model,
                        ode_base_velocity=ode_base_velocity, full_lm=full_lm, hessian_prune_ratio=hessian_prune_ratio,
                        global_window_size=global_window_size, active_window_size=active_window_size,
                        coarse_active_window_size=coarse_active_window_size)


def add_training_arguments(parser):
    parser.add_argument("--exposure-model", choices=("linear", "ode"), default="linear",
                        help="Analytic linear exposure (default) or Neural ODE with single-pass quadrature")
    parser.add_argument("--trainer", choices=("online", "offline"), default="online",
                        help="Online MODP mapping (default) or offline ORB-landmark bundle adjustment with ODE")
    parser.add_argument("--sh-degree", type=int, choices=range(4), default=argparse.SUPPRESS,
                        help="SH degree (online 0, offline 3)")
    parser.add_argument("--seed", type=int, default=7, help="Unsigned 32-bit mapping seed (default: 7)")
    parser.add_argument("--pose-lr", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--pose-rot-lr", type=float, default=argparse.SUPPRESS)
    offline = parser.add_argument_group("Offline bundle adjustment")
    offline.add_argument("--iterations", type=int, default=30000, help="Offline single-view updates")
    offline.add_argument("--max-gaussians", type=int, default=300000, help="Offline density control cap")
    offline.add_argument("--densify-grad-threshold", type=float, default=.0002, help="Offline density control threshold")
    offline.add_argument("--opacity-reset-interval", type=int, default=0,
                        help="Offline opacity reset interval (0 disables resets)")
    online = parser.add_argument_group("Online MODP mapping")
    online.add_argument("--global-window-size", type=int, default=8, help="Global keyframes per online update (default 8)")
    online.add_argument("--active-window-size", type=int, help="Recent frame window (defaults to the MODP config)")
    online.add_argument("--coarse-active-window-size", type=int, help="Coarse keyframe window (defaults to the MODP config)")
    online.add_argument("--pose-opt-steps", type=int, default=25)
    online.add_argument("--optimization-iters", type=int, default=100)
    online.add_argument("--global-steps", type=int, default=GLOBAL_STEPS)
    online.add_argument("--post-refine-pose", action="store_true")
    online.add_argument("--full-lm", action="store_true", help="Enable the linear exposure model's optional keyframe Gaussian LM update")
    online.add_argument("--hessian-prune-ratio", type=float, default=0.,
                        help="Optional fraction pruned by the Hessian criterion at scheduled pruning events")
    ode = parser.add_argument_group("Neural ODE exposure")
    ode.add_argument("--ode-base-velocity", choices=("orb", "zero"), default=argparse.SUPPRESS,
                        help="Frozen shutter velocity (online orb, offline zero)")
    defaults = ODEConfig()
    ode.add_argument("--ode-hidden-dim", type=int, default=defaults.ode_hidden_dim)
    ode.add_argument("--ode-cond-dim", type=int, default=defaults.ode_cond_dim)
    ode.add_argument("--ode-lr", type=float, default=defaults.ode_lr, help="Shared ODE vector field learning rate")
    ode.add_argument("--ode-code-lr", type=float, default=defaults.ode_code_lr,
                        help="Per-frame ODE condition code learning rate")
    ode.add_argument("--ode-reg-weight", type=float, default=defaults.ode_reg_weight)
    ode.add_argument("--ode-stateful", action="store_true",
                     help="Use the original state-dependent RK4 motion field")
    ode.add_argument("--ode-midpoint", action="store_true",
                     help="Reproduce the original fixed-depth ODE quadrature for comparison")
    ode.add_argument("--ode-radius", type=float, default=defaults.ode_radius)
    ode = parser.add_argument_group("Historical ODE quadrature (--ode-midpoint only)")
    ode.add_argument("--ode-quad-points", type=int, choices=(5, 7), default=defaults.ode_quad_points)
    ode.add_argument("--ode-b-thresh", type=float, default=defaults.ode_b_thresh,
                        help="Maximum midpoint deviation in midpoint ellipse standard deviations before splitting")
    ode.add_argument("--ode-max-segments", type=int, default=defaults.ode_max_segments)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--modp", required=False, type=Path, help="Pinned public MODP checkout")
    parser.add_argument("--manifest", required=True, type=Path, help="Prepared native ORB sequence manifest")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    print(json.dumps(map_sequence(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
