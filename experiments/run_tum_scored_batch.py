"""Run the full original-resolution TUM Desk sequence under two score-step renderers."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from scripts.run_modp_control import main as run_mapping


ROOT = Path('runs/validation/tum-mixed-score-batch')
VENDOR = Path(__file__).resolve().parent/'romo-sources/MODP'
OLD_SOURCE = Path(__file__).with_name('modp_render_control_before_score_batch.py')
MANIFEST = Path('runs/tum-pilot/fr1-desk-unpatched-data/sequence.json')


def load_old():
    spec = importlib.util.spec_from_file_location('romo_gs._archived_score_batch',OLD_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(OLD_SOURCE)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    return legacy


def run(variant,repeat=False):
    import romo_gs.modp_render_control as current

    original = current.use_analytic_renderer
    cli = sys.argv
    if variant == 'legacy':
        current.use_analytic_renderer = load_old().use_analytic_renderer
    output = ROOT/(f'{variant}-repeat' if repeat else variant)
    arguments = ['run_modp_control','--modp',str(VENDOR),'--manifest',str(MANIFEST),'--output',str(output),
                 '--width','0','--evaluation-width','0','--steps','25','--exposure-ms','0',
                 '--color-transfer','encoded','--analytic','--native-static','--full-lm','--lm-residual','rgb',
                 '--log-densification','--hessian-prune-ratio','.05','--hessian-prune-interval','50',
                 '--full-resolution-optimization','--training-evaluation-stride','1','--modp-evaluation']
    sys.argv = arguments
    try:
        run_mapping()
    finally:
        sys.argv = cli
        current.use_analytic_renderer = original
    (output/'batch-control.json').write_text(json.dumps(dict(variant=variant,
        only_scored_camera_uses_custom_rasterizer=variant=='mixed',repeat=repeat),indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant',choices=('legacy','mixed'))
    p.add_argument('--repeat',action='store_true')
    args=p.parse_args()
    run(args.variant,args.repeat)
