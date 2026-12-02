"""Independently compare LPIPS backbones on losslessly stored 8-bit renders and references."""
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import numpy as np
import torch, lpips
from PIL import Image

from review_iteration_edges import R,B,arms,read
from report_iteration_budgets import NAMES
T=R/'synthetic-modp-table7-density'
def img(p):
    a=np.asarray(Image.open(p).convert('RGB')).copy()
    return torch.from_numpy(a).to('cuda',torch.float32).permute(2,0,1).unsqueeze(0)/127.5-1
@torch.inference_mode()
def run(density):
    torch.set_num_threads(2)
    cache=Path(torch.hub.get_dir())/'checkpoints'
    assert all((cache/f).exists() for f in ('alexnet-owt-7be5be79.pth','vgg16-397923af.pth'))
    nets={name:lpips.LPIPS(net=name,verbose=False).eval().to('cuda') for name in ('alex','vgg')}
    picked= ('25-pose8','5195') if density else arms;res={}
    for s in ('blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room'):
        ref=read(B/s/'50-pose8/scores.json')['score']['physical_reference_paths'];res[s]={}
        for a in picked:
            baseline=a=='25-pose8'
            if baseline:folder=R/'synthetic-orb-measured-sparse-depth'/s/'renders/projected-correct'
            elif density:folder=T/s/'renders'
            else:folder=B/s/a/'renders'
            if density and not baseline:truth=read(T/s/'scores.json')['scores']['increased']['held_out']['training_pixel_aligned']['per_view']
            else:truth=read(B/'independent'/s/a/'results.json')['held_out']['training_pixel_aligned']['rows']
            rows=[]
            for v in truth:
                frame=v['dataset_index'];g=img(ref[str(frame)]);z=img(folder/'training_pixel_aligned'/f'{frame:03d}.png')
                assert g.shape==z.shape==(1,3,400,600)
                row={k:float(model(z,g)) for k,model in nets.items()}
                row['float_score_difference']=abs(row['alex']-v['lpips'])
                assert row['float_score_difference']<.004
                rows.append(dict(frame=frame,**row))
            res[s][a]={'mean':{k:mean(d[k] for d in rows) for k in ('alex','vgg')},'rows':rows}
    for a in picked:print(a,{k:round(mean(v[a]['mean'][k] for v in res.values()),4) for k in nets},flush=True)
    (T if density else B).joinpath('heldout-lpips-two-backbones.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--density',action='store_true');a=p.parse_args();run(a.density)
