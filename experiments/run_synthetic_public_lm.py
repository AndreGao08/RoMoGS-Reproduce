"""Replay the archived public backend with normalized, summed, or disabled LM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from romo_gs import full_lm, modp_render_control
from run_synthetic_active_shutter import ROOT as BASELINE
from run_synthetic_public_backend import ROOT as PUBLIC_ROOT, SCENES, run
from scripts import run_modp_control


ROOT = PUBLIC_ROOT / "lm-normalization"
MODES = ("mean", "off")
TRACED_SUM = ("blurfactory", "blurpool")


def install_trace():
    from utils_new.scene_mapper import SceneMapper

    optimize = SceneMapper.optimize
    densification = SceneMapper.densification
    diag = full_lm.Linearization.diagonal
    refine = modp_render_control.refine_public_map
    step = modp_render_control.full_lm_step
    pcg = full_lm.pcg
    objective = full_lm.residual_cost
    saved = []
    current = None
    optimized_frame = None
    last_refinement = None
    last_densified = None

    def after_optimize(mapper, is_last_frame=False, is_key_frame=False, level=0, steps=-1):
        nonlocal optimized_frame
        out = optimize(mapper, is_last_frame, is_key_frame, level, steps)
        if is_key_frame and not is_last_frame:
            optimized_frame = int(mapper.cur_view.cam_idx)
        return out

    def before_densification(mapper, level=0):
        nonlocal last_densified
        last_densified = int(mapper.cur_view.cam_idx)
        assert last_refinement == optimized_frame == last_densified
        return densification(mapper, level)

    def after_adam(model, camera, reference, *args, **kwargs):
        nonlocal last_refinement
        assert optimized_frame is not None and optimized_frame != last_densified
        result = refine(model, camera, reference, *args, **kwargs)
        last_refinement = optimized_frame
        return result

    def measure_diag(system, weights):
        value = diag(system, weights)
        current["diag"] = value.max().detach()
        return value

    def measure_pcg(operator, rhs, preconditioner, iterations=16):
        diagonal_max = current["diag"].clamp_min(1e-10)
        current["lambdas"].append(preconditioner.max().detach() / diagonal_max - 1)
        return pcg(operator, rhs, preconditioner, iterations)

    def measure_objective(residuals, residual_kind):
        value = objective(residuals, residual_kind)
        current["costs"].append(value.detach())
        return value

    def measure_step(theta, camera, target, *args, **kwargs):
        nonlocal current
        assert optimized_frame is not None and optimized_frame != last_densified
        assert kwargs["residual_kind"] == "huber_ssim" and not kwargs["backtrack"]
        attributes = ("center", "rotation", "velocity", "angular")
        before = [getattr(camera, key).clone() for key in attributes]
        divisor = target.numel() if kwargs["average_pixels"] else 1
        current = dict(divisor=divisor, lambdas=[], costs=[])
        update, accepted = step(theta, camera, target, *args, **kwargs)
        camera_change = torch.stack([(getattr(camera, key) - old).abs().amax()
                                     for key, old in zip(attributes, before, strict=True)]).amax()
        last_cost = current["costs"][-1] if accepted else current["costs"][0]
        values = torch.stack((current["diag"] * current["divisor"], current["lambdas"][0],
                              current["costs"][0] / target.numel(), last_cost / target.numel(),
                              (update - theta).abs().mean(), camera_change))
        saved.append((optimized_frame, len(theta), bool(accepted), len(current["lambdas"]),
                      len(current["costs"]) - 1, values))
        current = None
        return update, accepted

    SceneMapper.optimize = after_optimize
    SceneMapper.densification = before_densification
    full_lm.Linearization.diagonal = measure_diag
    full_lm.pcg = measure_pcg
    full_lm.residual_cost = measure_objective
    modp_render_control.full_lm_step = measure_step
    modp_render_control.refine_public_map = after_adam
    return saved


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=SCENES)
    cli.add_argument("mode", choices=(*MODES, "sum-trace"))
    args = cli.parse_args()
    scene, mode = args.scene, args.mode
    assert mode != "sum-trace" or scene in TRACED_SUM
    full = mode != "off"
    base = BASELINE / scene
    control = json.loads((base / "control.json").read_text())
    manifest = Path(control["manifest"])
    digest = sha256(manifest.read_bytes()).hexdigest()
    assert digest == json.loads((base / "backend-control.json").read_text())["manifest_sha256"]
    output = ROOT / mode / scene
    traced = install_trace() if full else []
    run(scene, "every-frame", manifest=manifest, output=output, motion_adam="per-camera",
        full_lm=full, average_lm=mode == "mean")
    expected = dict(control)
    if mode == "mean":
        expected["lm_average_residuals"] = True
    if mode == "off":
        expected.update(full_lm=False, lm_residual="rgb")
    assert json.loads((output / "control.json").read_text()) == expected
    if full:
        names = ("sum_diagonal_max", "initial_lambda", "objective_before", "objective_after",
                 "mean_abs_update", "camera_change_max")
        rows = []
        for uid, gaussians, accepted, attempts, trials, values in traced:
            rows.append(dict(uid=uid, gaussians=gaussians, accepted=accepted, attempts=attempts,
                             rendered_trials=trials, **dict(zip(names, values.tolist(), strict=True))))
        (output / "lm-runtime.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    sources = [Path(module.__file__) for module in (full_lm, modp_render_control, run_modp_control)]
    (output / "lm-control.json").write_text(json.dumps(dict(
        baseline=str(base), mode=mode, digest=digest,
        code={source.name: sha256(source.read_bytes()).hexdigest() for source in sources},
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
