"""Independently validate fractional frame shift and both sets of four-scene published PLY scores."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.linalg import fractional_matrix_power
import torch
from audit_evblender_phase_relative import CASES,D,raw_camera,edge_motion,errors
from review_evblender_public_metadata import score,ROOT,Metrics
from audit_synthetic_public_backend import load

PHASE=ROOT/'evblender-orb-shutter-phase'
B=ROOT/'evblender-public-four'
ORIGMAP={'blurfactory':ROOT/'evblender-factory-public-shutter/metadata-default','bluroutdoorpool':B/'bluroutdoorpool/equalized-8500/map',
         'blurtanabata':B/'blurtanabata/single-map/map','blurwine':B/'blurwine/map'}
GAUGES={'blurfactory':B/'blurfactory/training-pixel-gauge.json','bluroutdoorpool':B/'bluroutdoorpool/equalized-8500/training-pixel-gauge.json',
        'blurtanabata':B/'blurtanabata/single-map/training-pixel-gauge.json','blurwine':B/'blurwine/training-pixel-gauge.json'}

def audit(s,metrics):
    d=PHASE/'causal-midpoint-control'/s
    seq=load(CASES[s]/'sequence.json')['frames']
    zero=load(d/'identity-input/sequence.json')['frames'];altered=load(d/'input/sequence.json')['frames']
    prev=None; n=0; worst=0.;baseline=[];corrected=[];ids=[]
    for a,b,c in zip(seq,zero,altered,strict=True):
        assert a['dataset_index']==b['dataset_index']==c['dataset_index']
        for field in ('c2w','exposure','timestamp'):assert a[field]==b[field]
        if a['split']=='test':
            assert a['c2w']==c['c2w'];continue
        ids.append(a['dataset_index'])
        assert a['rgb']==b['rgb']==c['rgb']
        X=np.load(CASES[s]/a['landmarks']);y=np.load(d/'identity-input'/b['landmarks']);z=np.load(d/'input'/c['landmarks'])
        np.testing.assert_array_equal(y,X)
        A=np.array(a['c2w']);C=np.array(c['c2w'])
        if prev is None:
            assert a['c2w']==c['c2w']
        else:
            P=np.array(prev['c2w']); ratio=.05*a['exposure']/(a['timestamp']-prev['timestamp'])
            expected=A[:3,:3]@fractional_matrix_power(np.linalg.solve(P[:3,:3], A[:3,:3]),ratio)
            np.testing.assert_allclose(C[:3,:3],np.real_if_close(expected),rtol=0,atol=3e-12)
            np.testing.assert_allclose(C[:3,3],(1+ratio)*A[:3,3]-ratio*P[:3,3],rtol=0,atol=2e-12)
        la=(X[:,:3]-A[:3,3])@A[:3,:3];lc=(z[:,:3]-C[:3,3])@C[:3,:3]
        worst=max(worst,np.max(abs(la-lc)));assert np.max(abs(la-lc))<6e-6
        np.testing.assert_array_equal(X[:,3:],z[:,3:])
        for k in ('velocity','angular'):
            np.testing.assert_allclose(A[:3,:3]@a[k],C[:3,:3]@c[k],rtol=0,atol=2e-12)
        baseline.append(A);corrected.append(C);prev=a;n+=1
    assert len(seq)==len(zero)==len(altered)
    res={}
    for name,folder in [('original',ORIGMAP[s]),('shifted',d/'map')]:
        expected=load(PHASE/'causal-midpoint-control/paired-scores.json')[s]
        label='baseline' if name=='original' else 'phase_045'
        rows=[dict(dataset_index=r['dataset_index'],**r[label]) for r in expected['nominal']['per_view']]
        report=d/('independent-'+name+'.json')
        score(s,'map',metrics,run_path=folder,gauge_path=GAUGES[s],archived_rows=rows,write_path=report)
        res[name]=load(report)['scores']
        for mode,out in res[name].items():
            archived=expected[mode]['per_view']
            for rx,ry in zip(out['views'],archived,strict=True):
                assert rx['frame']==ry['dataset_index'] and all(abs(rx[m]-v)<.002 for m,v in ry[label].items())
    a=load(ORIGMAP[s]/'summary.json');b=load(d/'map/summary.json')
    assert a['keyframes']==b['keyframes'] and a['train_frames']==b['train_frames']==n
    return dict(n=n,landmark_local_max=worst,gaussians=[a['gaussians'],b['gaussians']],scores=res)
if __name__=='__main__':
    torch.set_num_threads(3);metrics=Metrics(True,'cuda')
    all_results={}
    for s in CASES:all_results[s]=audit(s,metrics)
    (PHASE/'independent-causal-mapping.json').write_text(json.dumps(all_results,indent=2)+'\n')
