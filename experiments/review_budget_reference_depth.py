"""Evaluate depth and coverage on identical stable Blender pixels after rendering the archived maps."""
from dataclasses import replace
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import json
import torch, numpy as np
from audit_factory_coverage_depth import check,depth_moments,linear_model
from audit_sharp_frontend_geometry import nominal_z,nominal,stable,cv2
from audit_synthetic_public_backend import load_model,config
from review_modp_iteration_budget import ROOT,R,TEMPLATE,CODES,model_path,Sequence,read
from review_original_triplet_maps import to_map
TABLE=R/'synthetic-modp-table7-density'

@torch.inference_mode()
def measure(s,density,alternate=None,label=None,model_paths=None):
    gauge=read(TEMPLATE/s/'take-0/training-pixel-gauge.json')['fitted']
    arms=model_paths or ({'25-pose8':model_path(s,'25-pose8'),(label or 'density5195'):(alternate or TABLE)/s/'map'} if density
          else {arm:model_path(s,arm) for arm in CODES})
    seq=Sequence.manifest(Path(read(arms['25-pose8']/'control.json')['manifest']))
    projected={};masks={};native=nominal(s)
    for arm,folder in arms.items():
        ctrl=read(folder/'control.json');model=linear_model(load_model(folder,'cuda'),ctrl['color_transfer']);pred={}
        for idx,row in enumerate(seq.records):
            if row['split']!='test':continue
            j=row['dataset_index'];po=to_map(native[j],gauge);obs=seq.load(idx,0,'cuda')
            cam=replace(obs.camera,antialias=config(folder)['Model']['use_anti_aliasing'],center=obs.rgb.new_tensor(po[:3,3]),
                    rotation=obs.rgb.new_tensor(po[:3,:3]))
            assert cam.exposure==0
            if s=='blurfactory':depths=nominal_z(s,j)
            else:
                depths=cv2.imread(str(R/'tanabata-blender-depth-heldout'/f'depth_{j:04d}.exr'),cv2.IMREAD_UNCHANGED)
                if depths.ndim==3:depths=depths[:,:,0]
                depths=np.where(np.isfinite(depths)&(depths>.05)&(depths<25),depths,0.)
            valid=stable(depths)
            if j not in masks:masks[j]=(depths,valid)
            g,z2=depth_moments(model,cam)
            z=g.expected_depth.cpu().numpy()*gauge['scale'];alpha=g.coverage.cpu().numpy()
            sd=(z2-g.expected_depth.square()).clamp_min(0).sqrt().cpu().numpy()*gauge['scale']
            assert z.shape==alpha.shape==valid.shape and not np.isnan(z).any()
            pred[j]=(z,alpha,sd)
        projected[arm]=pred
    result={}
    for j,(truth,stable_pixels) in masks.items():
        common=stable_pixels.copy()
        for arm in arms:common &= projected[arm][j][1]>=.90
        assert common.sum()>1000
        per_arm={}
        for arm in arms:
            z,alpha,sd=projected[arm][j];error=np.abs(z[common]/truth[common]-1)
            per_arm[arm]=dict(stable_opaque_fraction=float(((alpha>=.9)&stable_pixels).sum()/stable_pixels.sum()),
                relative_median=float(np.median(error)),absrel=float(error.mean()),within10=float((error<=.1).mean()),
                depth_spread_relative_median=float(np.median(sd[common]/truth[common])))
        result[j]=dict(common_pixels=int(common.sum()),stable_pixels=int(stable_pixels.sum()),arms=per_arm)
    return {'unit_conversion':gauge['scale'],'rows':result,'means':{
        arm:{k:mean(v['arms'][arm][k] for v in result.values()) for k in next(iter(result.values()))['arms'][arm]}
        for arm in arms}}

if __name__=='__main__':
    p=ArgumentParser();mode=p.add_mutually_exclusive_group()
    for name in ('density','calibrated','current-first'):mode.add_argument('--'+name,action='store_true')
    a=p.parse_args();dest=TABLE if a.density else (R/'synthetic-modp-table7-count-calibrated' if a.calibrated else (R/'synthetic-modp-current-frame-insertion' if a.current_first else ROOT))
    arm=('density5640' if a.calibrated else ('current-first' if a.current_first else 'density5195'))
    torch.set_num_threads(2);err=check('cuda');out={s:measure(s,dest!=ROOT,dest,arm) for s in ('blurfactory','blurtanabata')}
    dest.joinpath('two-scene-reference-depth.json').write_text(json.dumps({'two_layer_sanity_error':err,'scenes':out},indent=2)+'\n')
    for s,v in out.items():print(s,v['means'],flush=True)
