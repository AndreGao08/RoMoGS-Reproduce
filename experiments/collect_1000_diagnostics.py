"""Add physical comparisons and update the readable report after each independent score."""
from pathlib import Path
import sys, subprocess,time
from os import getpgid
W=Path(__file__).resolve().parent
ROOT=Path('/home/gao/Documents/RoMo-GS/runs/validation')
targets=[('original','synthetic',['blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room']),('ev','evblender',['blurfactory','bluroutdoorpool','blurtanabata','blurwine'])]
parent=int((W/'queue_modp_1000.pid').read_text())
for mode,tag,scenes in targets:
    directory=ROOT/f'{tag}-modp-1000-iteration'
    for s in scenes:
        flag=directory/'independent'/s/'1000-pose8/verified.json'
        missing_after_done=0
        while not flag.exists():
            if (directory/s/'1000-pose8/scores.json').exists():missing_after_done+=1
            if missing_after_done>14:raise RuntimeError('Inspect independent verifier for '+s)
            if not Path(f'/proc/{parent}').exists() and not (directory/'paired-scores.json').exists():raise RuntimeError('Training queue exited before '+s)
            time.sleep(12)
        subprocess.run([sys.executable,str(W/'diagnose_1000_iteration.py'),'--dataset',mode,'--scene',s,'--final'],check=True)
        subprocess.run([sys.executable,str(W/'report_1000_iteration.py')],check=True)
    subprocess.run([sys.executable,str(W/'diagnose_1000_iteration.py'),'--dataset',mode,'--final'],check=True)
subprocess.run([sys.executable,str(W/'report_1000_iteration.py'),'--final'],check=True)
