"""Compare public MODP pose and GSOM shutter step sizes on the original synthetic split."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

from romo_gs.geometry import so3_exp
from romo_gs.mapper import Keyframe
from romo_gs.run import main as map_main


ROOT = Path('runs/validation/synthetic-reference-camera-steps')
BASE = ROOT.parent / 'cuda-swept-tiles/cuda'
SCENES = ('blurfactory', 'blurtanabata', 'blurpool', 'blurwine', 'blurcozy2room')
POSE_GAIN = 1e-5
LINEAR_SWEEP_GAIN = 1e-3
ANGULAR_SWEEP_GAIN = 2e-4
VARIANTS = ('modp-pose', 'gsom-sweep', 'modp-pose-gsom-sweep')


def load(path):
    return json.loads(path.read_text())


def with_camera_steps(base_camera, update_sweep, update_pose=True):
    def camera(frame, *, pose_grad=True):
        view = base_camera(frame, pose_grad=pose_grad)
        if frame.optimizer is None:
            return view
        source = frame.obs.camera
        rate = frame.optimizer.param_groups[0]['lr']
        if update_pose and frame.refine_pose:
            delta = frame.pose_offset if pose_grad else frame.pose_offset.detach()
            position, rotation = (delta * (POSE_GAIN / rate)).split(3)
            view = replace(view, center=source.center + position,
                           rotation=so3_exp(rotation) @ source.rotation)
        if update_sweep and frame.refine_motion and source.exposure > 0:
            linear, angular = frame.motion_offset.split(3)
            scale = 1 / (rate * source.exposure)
            view = replace(view, velocity=source.velocity + linear * (LINEAR_SWEEP_GAIN * scale),
                           angular=source.angular + angular * (ANGULAR_SWEEP_GAIN * scale))
        return view
    return camera


def run(scene, variant):
    config = load(BASE / scene / 'config.json')
    assert config['camera_offset_penalty'] == 0 and not config['initialize_motion_from_map']
    assert config['camera_refinement'] == 'joint' and config['pose_opt_steps'] is None
    target = ROOT / scene / variant
    target.parent.mkdir(parents=True, exist_ok=True)
    config['output'] = str(target)
    args = ['romo_gs.run']
    for key, value in config.items():
        if value is None or value is False:
            continue
        args.append('--'+key.replace('_','-'))
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    pose = variant in ('modp-pose', 'modp-pose-gsom-sweep')
    sweep = variant in ('gsom-sweep', 'modp-pose-gsom-sweep')
    original, original_args = Keyframe.camera, sys.argv
    with (target.parent/f'{variant}.log').open('w') as log:
        Keyframe.camera = with_camera_steps(original, sweep, pose)
        sys.argv = args
        try:
            with redirect_stdout(log), redirect_stderr(log):
                map_main()
        finally:
            Keyframe.camera = original
            sys.argv = original_args
    (target/'camera-step-control.json').write_text(json.dumps(dict(
        variant=variant, pose_translation_step_map_units=POSE_GAIN if pose else None,
        pose_rotation_step_radians=POSE_GAIN if pose else None,
        exposure_translation_step_map_units=LINEAR_SWEEP_GAIN if sweep else None,
        exposure_rotation_step_radians=ANGULAR_SWEEP_GAIN if sweep else None,
        adam_epsilon='unchanged parameter-space epsilon',
        configuration_source='public ancestor step magnitudes; RoMo-GS rates unspecified'), indent=2)+'\n')
    print(scene, variant, load(target/'summary.json')['held_out_sharp'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', nargs='+', choices=SCENES)
    parser.add_argument('--variants', nargs='+', default=VARIANTS, choices=(*VARIANTS, 'local-repeat'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    for scene in args.scenes:
        for variant in args.variants:
            run(scene, variant)
