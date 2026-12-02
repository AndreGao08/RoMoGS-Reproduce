"""Score sharp references at the trained views for the scenes with pixel-matched releases."""
from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from audit_synthetic_public_backend import config, load_model
from audit_synthetic_public_lm import clear_training_views, ALIGNED, ARCHIVE, archive_image
from review_modp_iteration_budget import ROOT, CODES, model_path, read, digest, Sequence, Metrics, average

@torch.inference_mode()
def score(scene, arm, archive, metric, *, run_override=None):
    run=run_override or model_path(scene,arm); controls=read(run/'control.json'); seq=Sequence.manifest(Path(controls['manifest']))
    for idx,row in enumerate(seq.records):
        if row['split']!='test': continue
        frame=row['dataset_index']; obs=seq.load(idx,0,'cuda')
        ref=archive_image(archive,f'bad-nerf-gtK-colmap-nvs/{scene}/images/{frame:03d}.png')
        assert torch.equal(obs.reference,obs.rgb.new_tensor(ref)/255)
    cams=read(run/'tracked_info.json')['cameras']; aa=config(run)['Model']['use_anti_aliasing']
    rows=clear_training_views(scene,load_model(run,'cuda'),seq,cams,aa,controls,metric,archive,'cuda')
    assert [r['dataset_index'] for r in rows]==[f['dataset_index'] for f in seq.records if f['split']=='train']
    return dict(source=str(ARCHIVE),ply_sha256=digest(run/'point_cloud.ply'),rows=rows,
                mean=average([{k:v for k,v in r.items() if k!='dataset_index'} for r in rows]))
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--final',action='store_true');args=p.parse_args()
    torch.set_num_threads(2); m=Metrics(True,'cuda');report={}
    with ZipFile(ARCHIVE) as archive:
        for scene in ALIGNED:
            report[scene]={}
            for arm in CODES:
                d=ROOT/'independent'/scene/arm
                if not (d/'results.json').exists():
                    if args.final:raise FileNotFoundError(d)
                    continue
                f=d/'same-view-sharp.json'
                if f.exists():v=read(f);assert v['ply_sha256']==digest(model_path(scene,arm)/'point_cloud.ply')
                else:v=score(scene,arm,archive,m);f.write_text(json.dumps(v,indent=2)+'\n')
                report[scene][arm]=v;print(scene,arm,v['mean'],flush=True)
    if args.final:(ROOT/'three-scene-sharp-training.json').write_text(json.dumps(report,indent=2)+'\n')
