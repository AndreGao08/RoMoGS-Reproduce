import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('treatments', nargs='+', choices=('adjacent-metadata', 'adjacent-20ms', 'recorded-metadata'))
    args = parser.parse_args()
    root = Path('runs/validation')
    baseline = json.loads((root / 'huber-ssim-lm/blurfactory/config.json').read_text())
    folder = root / 'evblender-factory-shutter-matched'
    for treatment in args.treatments:
        motion, shutter = treatment.split('-')
        output = folder / treatment
        settings = baseline | {
            'manifest': str(folder / f'{motion}-data/sequence.json'),
            'output': str(output),
            'exposure_ms': 20 if shutter == '20ms' else None,
        }
        argv = [sys.executable, '-m', 'romo_gs.run']
        for key, value in settings.items():
            if value is None or value is False:
                continue
            argv.append('--' + key.replace('_', '-'))
            if value is not True:
                argv.extend(map(str, value if isinstance(value, list) else [value]))
        with output.with_suffix('.log').open('w') as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((output / 'summary.json').read_text())
        print(treatment, json.dumps(summary['held_out_sharp']), flush=True)


if __name__ == '__main__':
    main()
