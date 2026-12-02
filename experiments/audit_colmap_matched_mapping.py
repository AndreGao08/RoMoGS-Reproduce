"""Audit split and input parity across the matched synthetic mapping controls."""
import json
from pathlib import Path
from statistics import mean

import torch

from audit_synthetic_camera_calibration_cv import Metrics, audit
from romo_gs.run import parser
from scripts.audit_deblurnerf_batch import METRICS, measure_run


ROOT = Path('runs/validation')
GROUPS = {
    'orb': 'huber-ssim-lm',
    'orb_map_prefit': 'synthetic-causal-map-pose-registration',
    'offline_sift': 'synthetic-offline-colmap-mapper',
    'causal_sift_prefix': 'synthetic-causal-colmap-mapper',
    'causal_sift_on_arrival': 'synthetic-causal-colmap-direct',
}
CFG_PARSER = parser()
BASELINE = json.loads((ROOT / 'deblurnerf-five-huber-ssim-lm.json').read_text())['per_scene']
BASELINE_SCORED = json.loads((ROOT / 'synthetic-normalized-pose-calibration-folds.json').read_text())['huber-ssim-lm']


def normalize_config(run):
    values = json.loads((run / 'config.json').read_text())
    defaults = vars(CFG_PARSER.parse_args(['--manifest', 'placeholder', '--output', 'placeholder']))
    defaults.update({key: value for key, value in values.items() if value is not None})
    return {key: value for key, value in defaults.items() if key not in {'manifest', 'output'}}


def frame_inputs(path):
    manifest = json.loads(path.read_text())
    rows = []
    for frame in manifest['frames']:
        row = {key: frame.get(key) for key in ('dataset_index', 'split', 'timestamp', 'exposure')}
        for key in ('rgb', 'reference'):
            raw = frame.get(key)
            if raw is not None:
                row[key] = str((path.parent / raw).resolve(strict=True))
        rows.append(row)
    stable_manifest = {
        key: manifest.get(key) for key in ('intrinsics', 'depth_model', 'depth_scale', 'depth_std', 'exposure')
    }
    return stable_manifest, rows


def aggregate(rows, keys):
    return {name: mean(row[name] for row in rows) for name in keys}


def main():
    torch.set_num_threads(4)
    staged = {}
    for treatment, folder in GROUPS.items():
        scenes = ['blurtanabata'] if treatment == 'causal_sift_on_arrival' else list(BASELINE)
        per_scene = {}
        for scene in scenes:
            run = ROOT / folder / scene
            baseline_run = Path(BASELINE[scene]['run'])
            baseline = measure_run(baseline_run)
            result = measure_run(run)
            assert result['train_indices'] == baseline['train_indices'], (treatment, scene, 'training')
            assert result['test_indices'] == baseline['test_indices'], (treatment, scene, 'holdout')
            config = normalize_config(run)
            config_orb = normalize_config(baseline_run)
            different = {key: (config.get(key), config_orb.get(key))
                         for key in config.keys() | config_orb.keys()
                         if config.get(key) != config_orb.get(key)}
            assert not different, (treatment, scene, different)
            ref_metadata, ref_inputs = frame_inputs(Path(baseline['manifest']))
            metadata, inputs = frame_inputs(Path(result['manifest']))
            assert metadata == ref_metadata, (treatment, scene, metadata, ref_metadata)
            assert inputs == ref_inputs, (treatment, scene,
                [(a, b) for a, b in zip(inputs, ref_inputs) if a != b][:2])
            per_scene[scene] = result
        staged[treatment] = {
            'per_scene': per_scene,
            'held_out_scene_mean': aggregate(per_scene.values(), (*METRICS, 'gaussians')),
        }
    print(json.dumps({key: group['held_out_scene_mean'] for key, group in staged.items()}, indent=2), flush=True)
    metrics = Metrics(True, 'cuda')
    for treatment, group in staged.items():
        calibrated = {}
        for scene, result in group['per_scene'].items():
            calibrated[scene] = (BASELINE_SCORED['per_scene'][scene] if treatment == 'orb'
                                 else audit(Path(result['run']), scene, metrics))
        group['training_only_calibration'] = {
            'per_scene': calibrated,
            'held_out_scene_mean': aggregate(
                [row['held_out_mean']['chosen_on_training_poses'] for row in calibrated.values()], METRICS),
        }
    report = {
        'checks': {
            'same_training_and_held_out_indices': True,
            'same_resolved_training_rgb_and_held_out_reference_paths': True,
            'same_intrinsics_depth_model_exposures_and_timestamps': True,
            'same_mapper_cli_config_with_default_values': True,
            'independent_on_arrival_mapping_verified_for': ['blurtanabata'],
        },
        'groups': staged,
        'paper_table_1': {'psnr': 25.148, 'ssim': .799, 'lpips': .179},
    }
    (ROOT / 'synthetic-colmap-matched-mapping.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: group['training_only_calibration']['held_out_scene_mean']
                      for key, group in staged.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
