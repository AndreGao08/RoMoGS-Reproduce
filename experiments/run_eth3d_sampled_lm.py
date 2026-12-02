"""Replay the archived ETH3D keyframe schedule in four matched mapping modes."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np


BASE = Path('runs/eth3d')
MANIFEST = BASE / 'camera-shake-1-bright-track-data' / 'sequence.json'
ARCHIVE = BASE / 'camera-shake-1-bright-analytic'
OUT = Path('runs/validation/eth3d-matched-sampled-lm')
MODES = {'analytic': ('analytic', 5), 'samples5': ('sampled', 5),
         'sharp': ('sharp', 5), 'samples10': ('sampled', 10)}


def read(path):
    return json.loads(path.read_text())


def archived_schedule():
    frames = read(MANIFEST)['frames']
    streams = [read(BASE / run / 'tracked_info.json')['cameras']
               for run in ('camera-shake-1-bright-analytic', 'camera-shake-1-bright-native')]
    assert len(frames) == len(streams[0]) == len(streams[1]) == 218
    schedule = []
    for i, (row, lhs, rhs) in enumerate(zip(frames, *streams)):
        assert lhs['uid'] == rhs['uid'] == i
        # These two archived streams logged wall time. Their frame name and
        # raw view matrix identify the original manifest row.
        assert lhs['name'] == rhs['name'] == f'frame_{i:03d}'
        assert lhs['is_key_frame'] == rhs['is_key_frame']
        assert np.allclose(np.linalg.inv(row['c2w']), lhs['raw_pose'], rtol=1e-5, atol=2e-6)
        assert np.allclose(lhs['raw_pose'], rhs['raw_pose'], rtol=1e-5, atol=2e-6)
        if lhs['is_key_frame']:
            schedule.append(i)
    assert len(schedule) == 83 and schedule[0] == 0
    return frames, schedule


def child(out, name):
    import romo_gs.mapper as mapper
    from romo_gs.cuda_renderer import extension
    from romo_gs.run import main

    _, schedule = archived_schedule()
    selection = set(schedule)
    mapper.landmark_overlap = lambda previous, new: 0.0 if new.index in selection else 1.0
    exposure_mode, samples = MODES[name]
    checkpoint = Path(read(ARCHIVE / 'control.json')['manifest'])
    assert checkpoint == MANIFEST
    dependency = Path(__file__).resolve().parent / 'romo-sources/MODP/DepthCov-Modified/models/scannet.ckpt'
    extension()
    sys.argv = ['romo_gs.run', '--manifest', str(MANIFEST), '--output', str(out),
                '--mode', exposure_mode, '--samples', str(samples), '--backend', 'cuda',
                '--native-sh0', '--color-transfer', 'encoded', '--antialias',
                '--exposure-ms', '20', '--width', '464', '--depthcov-model', str(dependency),
                '--initial-points', '4800', '--spawn-points', '1250', '--spawn-coverage-weight', '0',
                '--steps', '12', '--views-per-step', '2', '--replay-policy', 'err_idx_diff',
                '--bootstrap-frames', '1', '--bootstrap-steps', '120', '--window', '10',
                '--multiresolution', '--keyframe-policy', 'overlap_mixed',
                '--keyframe-overlap', '0.5', '--keyframe-interval', '218',
                '--prune-ratio', '0', '--prune-interval', '20',
                '--lm-solver', 'full', '--lm-residual', 'huber_ssim', '--lm-cg-iterations', '8',
                '--pose-step-scale', '0.065', '--motion-step-scale', '0.45', '--camera-offset-penalty', '0',
                '--refine-anchor-velocity', '--optimization-profile', 'modp', '--modp-density']
    main()


def run(name):
    out = OUT / name
    if (out / 'summary.json').is_file():
        return
    with out.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable, __file__, 'child', str(out), name],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out / 'summary.json')
    assert summary['train_frames'] == 218 and summary['keyframes'] == 83
    print(name, summary['mapping_seconds'], summary['gaussians'], summary['lm_accepted'], flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['child']:
        child(Path(sys.argv[2]), sys.argv[3])
    else:
        frames, schedule = archived_schedule()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'archived-keyframes.json').write_text(json.dumps([
            {'manifest_index': j, 'dataset_index': frames[j]['dataset_index'], 'timestamp': frames[j]['timestamp']}
            for j in schedule
        ], indent=2) + '\n')
        for name in (sys.argv[1:] or MODES):
            run(name)
