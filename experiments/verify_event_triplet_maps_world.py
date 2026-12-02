"""Check event-assisted maps using the raw EvBlender world poses and original pixels."""
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from audit_public_coverage_bound import linear_model, sharp_linear
from audit_synthetic_public_backend import config, load_model
from romo_gs.color import encode_display
from romo_gs.run import Metrics
from romo_gs.sequence import Sequence
from verify_ev_dataset_gt import DATA,HOLD,cv_poses,read,save,sha

OUT=Path('runs/validation/evblender-tanabata-event-triplet-mapping')
ARMS=('repeat_adjacent','triplet_adjacent','triplet_shutter')
METRICS=('psnr','ssim','lpips')


@torch.inference_mode()
def check(repeat, name, metrics):
    scene=DATA/'blurtanabata'; folder=OUT/f'repeat-{repeat}'
    run=folder/name/'map'; ctrl=read(run/'control.json'); f=folder/name.split('_')[0]/'training-pixel-gauge.json'
    full=Sequence.manifest(f.parent/'reference-input/sequence.json')
    train_path=Path(ctrl['manifest']); train=read(train_path); rows=train['frames']
    cameras,bounds=cv_poses(scene/'poses_bounds.npy')
    with np.load(scene/'images_1/timestamps.npz') as t:
        durations=(t['timestamps_end']-t['timestamps_start'])*1.e-6
    ids=np.flatnonzero(durations>0).tolist()[1:]
    assert [r['dataset_index'] for r in rows]==ids and len(ids)==28
    assert 'held_out_pose_alignment' not in train
    for r in rows:
        j=r['dataset_index'];assert r['split']=='train' and 'reference' not in r and 'depth' not in r
        assert Path(r['rgb']).resolve()==(scene/'images_1'/f'{j:02d}.png').resolve()
        assert abs(r['exposure']-durations[j])<1e-12
    gauge=read(f); start=cameras[np.flatnonzero(durations>0)[0],:3,3]
    norm=float(np.median(bounds[durations>0,0]));g=gauge['fitted']; unit=norm*g['scale']
    as_double=lambda x:torch.tensor(x,dtype=torch.float64,device='cuda')
    Q=as_double(g['rotation']); t=as_double(start + norm*np.asarray(g['translation']))
    xyz,axes,a,c=linear_model(load_model(run,'cuda'),ctrl['color_transfer'])
    world=unit*xyz.double()@Q.T+t; basis=unit*Q@axes.double(); aa=config(run)['Model']['use_anti_aliasing']
    previews={}; views=[]
    for index,record in enumerate(full.records):
        if record['split']!='test':continue
        j=record['dataset_index']; obs=full.load(index,0,'cuda'); cam=replace(obs.camera,center=obs.rgb.new_zeros(3),
            rotation=torch.eye(3,device='cuda'),antialias=aa,exposure=0.)
        raw=as_double(cameras[j]); local=((world-raw[:3,3])@raw[:3,:3]/unit).float()
        axes_local=(raw[:3,:3].T@basis/unit).float()
        image=encode_display(sharp_linear((local,axes_local,a,c),cam).rgb,ctrl['color_transfer']).clamp(0,1)
        path=scene/'images_1'/f'{j:02d}.png'; target=np.array(Image.open(path).convert('RGB'))
        ref=obs.rgb.new_tensor(target)/255;assert torch.equal(ref,obs.reference)
        output=metrics.measure(image,ref); views.append(dict(frame=j,**output))
        if j==16:previews[name]=Image.fromarray(np.rint(image.cpu().numpy()*255).astype(np.uint8));previews['reference']=Image.fromarray(target)
    assert [v['frame'] for v in views]==HOLD
    return dict(ply_sha256=sha(run/'point_cloud.ply'),training_manifest_sha256=sha(train_path),gauge_sha256=sha(f),
        views=views,mean={k:mean(v[k] for v in views) for k in METRICS}),previews


def compare(all_images, scores):
    w,h=450,300
    sheet=Image.new('RGB',(4*w,2*(h+46)),(248,248,248));draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    labels=['Reference, frame 16','Repeat midpoint','Event triplet','Event triplet + shutter velocity']
    for rep in (1,2):
        for pos,key in enumerate(('reference',*ARMS)):
            data=all_images[rep][key];x=pos*w;y=(rep-1)*(h+46)
            draw.text((x+8,y+3),labels[pos],font=font,fill='#151515')
            value='Physical test image' if key=='reference' else f"Repeat {rep}   PSNR {scores[str(rep)][key]['views'][2]['psnr']:.2f} dB"
            draw.text((x+8,y+23),value,font=font,fill='#424242');sheet.paste(data.resize((w,h),Image.Resampling.LANCZOS),(x,y+46))
    sheet.save(OUT/'Tanabata-第16帧-事件建图对照.png')


if __name__=='__main__':
    torch.set_num_threads(1);m=Metrics(True,'cuda');s={};imgs={}
    for rep in (1,2):
        imgs[rep]={};s[str(rep)]={}
        for key in ARMS:
            v,i=check(rep,key,m);s[str(rep)][key]=v;imgs[rep].update(i)
            print(rep,key,v['mean'],flush=True)
    save(OUT/'independent-native-world.json',s);compare(imgs,s)
