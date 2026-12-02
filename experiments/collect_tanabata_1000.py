"""Independently compare each traced Tanabata map with its measured insertion state."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from review_modp_iteration_budget import A, R, TEMPLATE, Metrics, Sequence, read, review, same_inputs
from swap_birth_geometry_1000 import ONE, ROOT, SCENE, fpath, digest
import torch

WORK = Path(__file__).resolve().parent
NAME = 'training_pixel_aligned'


def wait_for_file(path, pid_file):
    pid = int((WORK / pid_file).read_text())
    while not path.exists():
        stat = Path(f'/proc/{pid}/stat')
        if not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            raise RuntimeError(f'Queue stopped before {path}')
        time.sleep(12)


def run(script, *args):
    subprocess.run([sys.executable, str(WORK / script), *map(str, args)], check=True)


def heldout_rows(budget):
    arm = f'{budget}-pose8'
    if budget == 1000:
        return read(ONE / 'independent' / SCENE / arm / 'verified.json')['evaluation']['held_out'][NAME]['rows']
    folder = fpath(budget)
    same_inputs(SCENE, arm, folder)
    seq = Sequence.manifest(Path(read(folder / 'control.json')['manifest']))
    ids = [r['dataset_index'] for r in seq.records if r['split'] == 'train']
    rank = {SCENE: dict(folders=[A / SCENE / 'after-fix/raw/take-0'], common_ids=ids)}
    hold = ROOT / f'independent-heldout-{budget}.json'
    if not hold.exists() or read(hold)['ply_sha256'] != digest(folder / 'point_cloud.ply'):
        review(SCENE, 0, ROOT, Metrics(True, 'cuda'), rank, gauge_dir=TEMPLATE / SCENE / 'take-0',
               run_path=folder, write_path=hold, expected_steps=(budget, 8))
    return read(hold)['held_out'][NAME]['rows']


def check_rgb(swap_path, budgets):
    swaps = read(swap_path)
    checks = {}
    for n in budgets:
        assert swaps['map_sha256'][str(n)] == digest(fpath(n) / 'point_cloud.ply')
        ref = heldout_rows(n)
        rows = swaps['rows'][str(n)]
        assert [r['id'] for r in rows] == [r['dataset_index'] for r in ref]
        errors = [abs(m['full_sharp_psnr'] - q['psnr']) for m, q in zip(rows, ref)]
        assert max(errors) < .002, errors
        checks[n] = {'max_rgb_psnr_difference': max(errors)}
        if n < 1000:
            baseline = read(R / 'synthetic-modp-iteration-budget/independent' / SCENE /
                            f'{n}-pose8/results.json')['held_out'][NAME]
            checks[n]['main_heldout_psnr'] = baseline['mean']['psnr']
            checks[n]['traced_replay_heldout_psnr'] = sum(q['psnr'] for q in ref) / len(ref)
    target = swap_path.with_suffix('.verification.json')
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(checks, indent=2) + '\n')
    os.replace(temp, target)


def main():
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    for n in (1000, 25, 100):
        folder = fpath(n)
        if n == 1000:
            wait_for_file(ONE / 'independent' / SCENE / '1000-pose8/verified.json',
                          'queue_modp_1000.pid')
        else:
            wait_for_file(folder / 'gaussian-birth-events.json', 'queue_tanabata_birth_observations.pid')
            wait_for_file(folder / 'summary.json', 'queue_tanabata_birth_observations.pid')
        path = ROOT / f'birth-depth-{n}.json'
        if not path.exists() or read(path)['ply_sha256'] != digest(folder / 'point_cloud.ply'):
            run('birth_depth_1000.py', '--run', folder, '--out', path)
        if n == 25:
            continue
        budgets = [1000] if n == 1000 else [25, 100, 1000]
        swap_path = ROOT / ('depth-state-swap-' + '-'.join(map(str, budgets)) + '.json')
        hashes={str(b):digest(fpath(b)/'point_cloud.ply') for b in budgets}
        if not swap_path.exists() or read(swap_path)['map_sha256']!=hashes:
            run('swap_birth_geometry_1000.py', *(arg for budget in budgets for arg in ('--budget', budget)))
        check_rgb(swap_path, budgets)
        print('Checked RGB and depth interventions', budgets, flush=True)


if __name__ == '__main__':
    main()
