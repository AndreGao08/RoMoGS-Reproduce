"""Verify four frozen pose cells in the physical LLFF world, including input matrices and per-view scores."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import mean
import numpy as np
from PIL import Image
import torch
from audit_public_coverage_bound import linear_model,sharp_linear
from audit_synthetic_public_backend import config,load_model
from romo_gs.color import encode_display
from romo_gs.run import Metrics
from romo_gs.sequence import Sequence
from verify_ev_dataset_gt import HOLD,cv_poses,read,save,sha
from verify_modp_pose_components import KEYS,SCENES,OLD,OUT,matrix_sets

FIELDS=('psnr','ssim','lpips')
NAMES=dict(zip(KEYS,('A_orb_blur','R_only','t_only','B_nominal_blur')))

def dirs(scene):
    return {k:(OUT if k in ('rotation','center') else OLD)/scene/n/'map' for k,n in NAMES.items()}

@torch.inference_mode()
def verify(scene,metric):
    ranges=dirs(scene);expected,K,ids=matrix_sets(scene)
    metadata=read(OLD/scene/'input-proof.json');gp=Path(metadata['frozen_gauge']);ga=read(gp)
    assert sha(gp)==metadata['gauge_sha256']
    source=Path(ga['official_pose_file']).parent;real,_=cv_poses(source/'poses_bounds.npy')
    g=ga['fitted'];dbl=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
    Q=dbl(g['rotation']);scale=g['scale'];trans=dbl(g['translation'])
    clouds={};uid_map={};hashes={}
    seq=Sequence.manifest(Path(metadata['source_manifest']))
    aa=config(ranges['ORB'])['Model']['use_anti_aliasing']
    for k,path in ranges.items():
        cfg=read(path/'control.json');p=Path(cfg['manifest']);assert cfg['exposure_ms']==20 and cfg['color_transfer']=='gamma22'
        assert config(path)['Model']['use_anti_aliasing']==aa
        doc=read(p);uids=[(uid,r) for uid,r in enumerate(doc['frames']) if r['split']=='train']; raw=read(path/'tracked_info.json')['cameras']
        assert [c['uid'] for c in raw]==[i for i,r in uids]
        for c,(uid,r) in zip(raw,uids,strict=True):
            j=r['dataset_index'];assert r['split']=='train' and 'reference' not in r
            np.testing.assert_array_equal(c['pose'],c['raw_pose'])
            np.testing.assert_array_equal(np.asarray(r['c2w']),expected[k][j])
            np.testing.assert_allclose(np.linalg.inv(c['pose']),expected[k][j],atol=3e-6,rtol=0)
            assert Path(r['rgb']).resolve()==(source/'images_1'/f'{j:03d}.png').resolve()
        assert [r['dataset_index'] for _,r in uids]==ids
        clouds[k]=linear_model(load_model(path,'cuda'),'gamma22')
        x,b,op,col=clouds[k];clouds[k]=(scale*x.double()@Q.T+trans,scale*Q@b.double(),op,col)
        hashes[k]=dict(model=sha(path/'point_cloud.ply'),manifest=sha(p))
    results=[];views=[]
    for uid,frame in enumerate(seq.records):
        j=frame['dataset_index']; obs=seq.load(uid,0,'cuda')
        cam=replace(obs.camera,exposure=0.,center=obs.rgb.new_zeros(3),rotation=torch.eye(3,device='cuda'),antialias=aa)
        c=dbl(real[j]);held=j in HOLD
        ref=source/'images_1'/f'{j:03d}.png' if held else OLD/scene/'clear-training'/f'{j:03d}.png'
        with Image.open(ref) as im:target=torch.from_numpy(np.array(im.convert('RGB'))).cuda().float()/255
        if held:assert torch.equal(obs.reference,target)
        scores={};cov={};ims={}
        for k,(x,b,op,col) in clouds.items():
            local=((x-c[:3,3])@c[:3,:3]/scale).float();basis=(c[:3,:3].T@b/scale).float()
            pred=sharp_linear((local,basis,op,col),cam);ims[k]=encode_display(pred.rgb,'gamma22').clamp(0,1);cov[k]=pred.coverage
            scores[k]=metric.measure(ims[k],target)
        r=dict(dataset_index=j,reference_sha256=sha(ref),scores=scores)
        if held:
            mask=torch.stack([a>=.9 for a in cov.values()]).all(0);assert int(mask.sum())>0
            r['common_opaque']=dict(pixels=int(mask.sum()),psnr={k:float(-10*torch.log10((im[mask]-target[mask]).square().mean())) for k,im in ims.items()});views.append(r)
        else:results.append(r)
    assert [r['dataset_index'] for r in views]==HOLD
    avg={k:{m:mean(r['scores'][k][m] for r in views) for m in FIELDS} for k in KEYS}
    save(OUT/'independent'/f'{scene}-physical.json',dict(gauge_sha256=sha(gp),maps=hashes,heldout=views,sharp_training=results,means=avg))
    print(scene,'heldout',[(k,round(d['psnr'],4)) for k,d in avg.items()],flush=True)

def final():
    reported=read(OUT/'results.json')
    print('primary result keys',list(reported),list(reported['scenes'][SCENES[0]]),flush=True)
    cells={};diff={m:[] for m in FIELDS}
    for s in SCENES:
        rows=read(OUT/'independent'/f'{s}-physical.json')
        sc=reported['scenes'][s]
        for k,n in NAMES.items():
            reference=sc['arms'][n]
            assert rows['maps'][k]['model']==reference['hashes'][str(dirs(s)[k]/'point_cloud.ply')]
            for x,y in zip(rows['heldout'],reference['scores']['heldout'],strict=True):
                assert x['dataset_index']==y['id']
                for m in FIELDS:diff[m].append(abs(x['scores'][k][m]-y[m]))
        cells[s]=rows['means']
    assert all(max(v)<.00015 for v in diff.values())
    avg={k:{m:mean(sc[k][m] for sc in cells.values()) for m in FIELDS} for k in KEYS}
    save(OUT/'independent-verification.json',dict(physical_view_scores=len(diff['psnr']),max_difference={m:max(d) for m,d in diff.items()},
         scene_equal=avg,primary_sha256=sha(OUT/'results.json')))
    print(avg,flush=True)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--ready',action='store_true');p.add_argument('--finish',action='store_true');args=p.parse_args()
    torch.set_num_threads(1)
    if args.finish:final()
    else:
        metric=Metrics(True,'cuda')
        for scene in SCENES:
            locations=dirs(scene)
            if args.ready and any(not (f/'summary.json').is_file() for f in locations.values()):continue
            cached=OUT/'independent'/f'{scene}-physical.json'
            if cached.exists() and all(sha(f/'point_cloud.ply')==read(cached)['maps'][k]['model'] for k,f in locations.items()):continue
            verify(scene,metric)
