"""Wait for each frozen map's scores and independently validate completed scenes immediately."""
from pathlib import Path
from os import getpgid
import json,subprocess,time,sys
work=Path(__file__).resolve().parent
project=Path('/home/gao/Documents/RoMo-GS')
root=project/'runs/validation'
parent=int((work/'queue_modp_1000.pid').read_text())
for dataset,folder,scenes in [
    ('original','synthetic-modp-1000-iteration',['blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room']),
    ('ev','evblender-modp-1000-iteration',['blurfactory','bluroutdoorpool','blurtanabata','blurwine'])]:
    for scene in scenes:
        sub=root/folder/scene/'1000-pose8'; v=sub/'scores.json'
        while not v.is_file():
            owner=Path(f'/proc/{parent}')
            if not owner.is_dir() or getpgid(parent)!=parent or 'queue_modp_1000.sh' not in (owner/'cmdline').read_bytes().decode() or (owner/'stat').read_text().split(')')[1].split()[0]=='Z':
                raise RuntimeError(f'Queue stopped before a frozen score for {dataset} {scene}')
            time.sleep(12)
        cmd=[sys.executable,str(work/'check_1000_iteration.py'),'--dataset',dataset,'--scene',scene,'--final']
        subprocess.run(cmd,cwd=project,check=True)
    subprocess.run([sys.executable,str(work/'check_1000_iteration.py'),'--dataset',dataset,'--final'],cwd=project,check=True)
