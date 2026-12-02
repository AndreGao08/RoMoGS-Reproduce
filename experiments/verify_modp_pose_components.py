"""Check crossed absolute training cameras and project independently triangulated sharp landmarks."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from statistics import median, mean
import cv2
import numpy as np
from audit_evblender_heldout_sparse_depth import match
from verify_ev_dataset_gt import read,save,sha,HOLD
from check_native_orb_camera_geometry import evaluate

ROOT=Path('runs/validation')
OLD=ROOT/'synthetic-modp-fixed-sharp-input-ceiling'
OUT=ROOT/'synthetic-modp-fixed-pose-components'
SCENES=('blurpool','blurwine','blurcozy2room')
KEYS=('ORB','rotation','center','both')


def matrix_sets(scene):
    paths=[OLD/scene/f'{arm}.json' for arm in ('A_orb_blur','B_nominal_blur')]
    docs=[read(p) for p in paths];ids=[r['dataset_index'] for r in docs[0]['frames'] if r['split']=='train']
    assert len(ids)==len(set(ids)) and set(ids).isdisjoint(HOLD)
    a,b=[{r['dataset_index']:np.array(r['c2w']) for r in d['frames'] if r['split']=='train'} for d in docs]
    assert list(a)==list(b)==ids
    rot,cen={},{}
    for i in ids:
        rot[i]=a[i].copy();rot[i][:3,:3]=b[i][:3,:3]
        cen[i]=a[i].copy();cen[i][:3,3]=b[i][:3,3]
    fx,fy,cx,cy=docs[0]['intrinsics'];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    return dict(zip(KEYS,(a,rot,cen,b))),K,ids


def sharp(scene, alternate_gauge=False):
    poses,K,ids=matrix_sets(scene)
    if alternate_gauge:
        gauge=read(Path(read(OLD/scene/'input-proof.json')['frozen_gauge']))
        start,end=gauge['initial'],gauge['fitted']
        first,last=np.array(start['rotation']),np.array(end['rotation'])
        for i in ids:
            old=poses['ORB'][i]
            updated=old.copy()
            updated[:3,:3]=last.T@first@old[:3,:3]
            updated[:3,3]=last.T@(start['scale']*first@old[:3,3]+np.array(start['translation'])-np.array(end['translation']))/end['scale']
            poses['ORB'][i]=updated
            poses['center'][i][:3,:3]=updated[:3,:3]
            poses['rotation'][i][:3,3]=updated[:3,3]
    raw=evaluate(scene,poses)
    feature=cv2.SIFT_create(nfeatures=2400,contrastThreshold=.018);matcher=cv2.BFMatcher(cv2.NORM_L2)
    key={};desc={};cache={};paths={}
    for i in ids:
        path=OLD/scene/'clear-training'/f'{i:03d}.png'; paths[i]=sha(path)
        k,v=feature.detectAndCompute(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE),None)
        key[i]=np.array([p.pt for p in k]);desc[i]=v
    groups=[]
    for triple in zip(ids,ids[1:],ids[2:]):
        first,mid,last=triple
        for a,b in combinations(triple,2):
            if (a,b) not in cache:cache[a,b]=match(matcher,desc[a],desc[b])
        ab,ac,bc=cache[first,mid],cache[first,last],cache[mid,last]
        links=[(i,j,ac[i]) for i,j in ab.items() if i in ac and bc.get(j)==ac[i]]
        if len(links)<8:continue
        obs=[key[f][np.array(links)[:,j]] for j,f in enumerate(triple)]
        projection=[K@np.linalg.inv(poses['both'][i])[:3] for i in triple]
        h=cv2.triangulatePoints(projection[0],projection[2],obs[0].T.copy(),obs[2].T.copy()).T
        ok=np.abs(h[:,3])>1e-10; h=h/np.where(ok,h[:,3],1)[:,None]
        # Independent endpoint triangulation, with positive depth throughout and >= 1 degree parallax.
        v1=h[:,:3]-poses['both'][first][:3,3]; v2=h[:,:3]-poses['both'][last][:3,3]
        parallax=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v1,v2),axis=1),np.sum(v1*v2,axis=1)));ok&=parallax>=1
        for p,xy in zip(projection,obs):
            q=h@p.T;ok&=(q[:,2]>1e-8) & (np.linalg.norm(q[:,:2]/np.where(q[:,2]!=0,q[:,2],1)[:,None]-xy,axis=1)<=1)
        all_uv={}
        for name in KEYS:
            q=h@(K@np.linalg.inv(poses[name][mid])[:3]).T; ok&=q[:,2]>1e-8
            all_uv[name]=q[:,:2]/np.where(q[:,2]!=0,q[:,2],1)[:,None]
        if ok.sum()<8:continue
        err={name:float(np.median(np.linalg.norm(q[ok]-obs[1][ok],axis=1))) for name,q in all_uv.items()}
        a=(all_uv['rotation']-all_uv['both'])[ok];b=(all_uv['center']-all_uv['both'])[ok]
        use=(np.linalg.norm(a,axis=1)>.05)&(np.linalg.norm(b,axis=1)>.05)
        cosine=(a[use]*b[use]).sum(axis=1)/(np.linalg.norm(a[use],axis=1)*np.linalg.norm(b[use],axis=1)) if use.any() else []
        groups.append(dict(triple=triple,admitted=int(ok.sum()),median_error_px=err,n_orientation_and_center_over_005=int(use.sum()),
                           cosine_median=float(np.median(cosine)) if len(cosine) else None))
    cos=[r['cosine_median'] for r in groups if r['cosine_median'] is not None]
    result=dict(input_images=paths,blurry_relative_geometry=raw,sharp_absolute=dict(groups=groups,triples=len(groups),
                n=sum(v['admitted'] for v in groups),pixel_error={k:median(r['median_error_px'][k] for r in groups) for k in KEYS},
                median_displacement_cosine=median(cos),opposing_triples=sum(v<0 for v in cos),eligible_cosine_triples=len(cos)))
    suffix='initial-gauge-geometry' if alternate_gauge else 'geometry'
    save(OUT/'independent'/f'{scene}-{suffix}.json',result)
    print(scene,'sharp component errors',result['sharp_absolute']['pixel_error'],'cos',round(median(cos),3),'independent blurry three view',[round(raw['medians'][k]['independent_three_view_px'],3) for k in KEYS],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=ArgumentParser();p.add_argument('--alternate',action='store_true');opts=p.parse_args()
    for scene in SCENES:sharp(scene,opts.alternate)
