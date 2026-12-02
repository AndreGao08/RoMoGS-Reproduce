"""Compare frozen Gaussian centers, ellipsoid shapes and opacities to their actual insertion states."""
from argparse import ArgumentParser
from itertools import product
from dataclasses import replace
from pathlib import Path
from statistics import mean
from math import factorial
import json
import numpy as np
import torch
from audit_synthetic_public_backend import load_model,config
from audit_public_coverage_bound import linear_model
from audit_factory_coverage_depth import check as validate_depth
from audit_sharp_frontend_geometry import nominal,stable,cv2
from review_original_triplet_maps import to_map,digest,Sequence
from review_modp_iteration_budget import R,TEMPLATE,read
from romo_gs.modp_render_control import basis_from_quaternion
from romo_gs.geometry import project_parameters
from romo_gs.render import tile_lists
from romo_gs.cuda_renderer import rasterize
from romo_gs.color import encode_display
ROOT=R/'synthetic-modp-tanabata-birth-audit'
ONE=R/'synthetic-modp-1000-iteration'
SCENE='blurtanabata'
FT=('center','shape','opacity')
def combo(bits):return ''.join(str(int(b)) for b in bits)
def toggled(k,i):return k[:i]+'1'+k[i+1:]
def attribution(values):
    effect={}
    for i,f in enumerate(FT):
        effect[f]=sum((values[toggled(k,i)]-x)*factorial(k.count('1'))*factorial(2-k.count('1'))/6
                      for k,x in values.items() if k[i]=='0')
    assert abs(sum(effect.values())-values['111']+values['000'])<1e-8
    return effect
def model_states(folder):
    doc=read(folder/'gaussian-birth-events.json')
    raw=np.load(folder/'gaussian-birth-rows.npz')
    measured=load_model(folder,'cuda')
    final=linear_model(measured,'gamma22');org=[v.clone() for v in final];ordered=raw['birth_id_to_ply_row']
    ids=raw['ply_row_to_birth_id'];keep=ordered>=0;assert all(keep) and len(ids)==len(final[0]) and sum(ids<0)==4
    np.testing.assert_array_equal(ids[ordered],np.arange(len(ordered)))
    assert doc['ply_order_validated_exact'] and doc['native_birth_attributes_verified']
    src={k:torch.as_tensor(raw[k][keep],device='cuda') for k in ('birth_xyz','birth_axis_scales','birth_quat_wxyz','birth_opacity_logit')}
    row=torch.from_numpy(ordered[keep]).to('cuda',torch.long)
    org[0][row]=src['birth_xyz'];org[1][row]=basis_from_quaternion(src['birth_quat_wxyz'],src['birth_axis_scales'])
    org[2][row]=src['birth_opacity_logit'].flatten().sigmoid()
    for v in org+list(final):assert torch.isfinite(v).all()
    torch.testing.assert_close(org[2][row],torch.full_like(org[2][row],.5),atol=1e-7,rtol=0)
    return org,final
def depth_render(model,cam):
    z=project_parameters(*model,cam)
    tl=tile_lists(z[0],z[2],z[3],z[6],0.,cam.height,cam.width,8,compact=True)
    o=rasterize(z,tl,cam.height,cam.width,0.,'sharp',5,None,'encoded',expected_depth=True)
    return o.coverage.cpu().numpy(),o.expected_depth.cpu().numpy(),encode_display(o.rgb,'gamma22').clamp(0.,1.)
def fpath(num):
    return (ONE if num==1000 else ROOT)/SCENE/f'{num}-pose8'/'map'
@torch.inference_mode()
def analyze(budgets):
    runs={n:fpath(n) for n in budgets};models={n:model_states(p) for n,p in runs.items()}
    sample=next(iter(runs.values()));seq=Sequence.manifest(Path(read(sample/'control.json')['manifest']))
    gauge=read(TEMPLATE/SCENE/'take-0/training-pixel-gauge.json')['fitted'];poses=nominal(SCENE)
    output={n:[] for n in budgets}
    for uid,r in enumerate(seq.records):
        if r['split']!='test':continue
        j=r['dataset_index'];tr=cv2.imread(str(R/'tanabata-blender-depth-heldout'/f'depth_{j:04d}.exr'),cv2.IMREAD_UNCHANGED)
        if tr.ndim==3:tr=tr[:,:,0]
        tr=np.where(np.isfinite(tr)&(tr>.05)&(tr<25),tr,0);valid=stable(tr)
        obs=seq.load(uid,0,'cuda');pose=to_map(poses[j],gauge);cam=replace(obs.camera,rotation=obs.rgb.new_tensor(pose[:3,:3]),center=obs.rgb.new_tensor(pose[:3,3]),
             antialias=config(sample)['Model']['use_anti_aliasing']);assert cam.exposure==0
        predictions={};common={t:valid.copy() for t in (.5,.9)}
        for n,(birth,done) in models.items():
            for b in product((0,1),repeat=3):
                model=tuple(done[i] if on else birth[i] for i,on in enumerate(b))+(done[3],)
                al,z,c=depth_render(model,cam)
                assert np.isfinite(al).all() and np.isfinite(z).all()
                psnr=float(-10*torch.log10((obs.reference-c).square().mean()))
                predictions[n,combo(b)]=(al,z*gauge['scale'],psnr)
                for th in common:common[th]&=al>=th
        for n in runs:
            levels={}
            for th,same in common.items():
                if same.sum()<128:
                    levels[str(th)]={'common_pixels':int(same.sum()),'statistics':None};continue
                vals={}
                for b in product((0,1),repeat=3):
                    k=combo(b);al,z,psnr=predictions[n,k];rel=np.abs(z[same]/tr[same]-1.)
                    vals[k]=dict(median_relative_depth_error=float(np.median(rel)),mean_relative_depth_error=float(rel.mean()),
                        stable_surface_coverage=float(np.mean(al[valid]>=th)),sharp_psnr_final_colors=psnr)
                effects={metric:attribution({k:v[metric] for k,v in vals.items()}) for metric in vals['000']}
                levels[str(th)]=dict(common_pixels=int(same.sum()),statistics=vals,contributions=effects)
            output[n].append(dict(id=j,stable_pixels=int(valid.sum()),thresholds=levels,
                                  full_sharp_psnr=predictions[n,'111'][2]))
    return {'scene':SCENE,'budgets':list(runs),'map_sha256':{n:digest(p/'point_cloud.ply') for n,p in runs.items()},'rows':output}

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--budget',type=int,choices=[25,100,1000],action='append',required=True);a=p.parse_args()
    torch.set_num_threads(2);assert validate_depth('cuda')<1e-5
    simple={combo(x):sum(v*y for v,y in zip(x,(2,5,9))) for x in product((0,1),repeat=3)}
    assert np.allclose(list(attribution(simple).values()),[2,5,9])
    d=analyze(a.budget);p=ROOT/('depth-state-swap-'+'-'.join(map(str,a.budget))+'.json');p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(d,indent=2)+'\n')
    for n,rows in d['rows'].items():
        valid=[r['thresholds']['0.5'] for r in rows if r['thresholds']['0.5']['statistics']]
        print(n,[v['common_pixels'] for v in valid],{k:mean(v['contributions']['median_relative_depth_error'][k] for v in valid) for k in FT} if valid else {})
