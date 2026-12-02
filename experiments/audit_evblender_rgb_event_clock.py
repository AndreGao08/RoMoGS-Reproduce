"""Estimate the RGB shutter timing from event integral ratios between training images at fixed pixels."""
from pathlib import Path
import json
import numpy as np
import h5py
from PIL import Image
SRC=Path('/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender')
ROOT=Path('/home/gao/Documents/RoMo-GS/runs/validation/evblender-orb-shutter-phase')
SCENES=['blurfactory','bluroutdoorpool','blurtanabata','blurwine']
DELAYS=np.arange(-.5,.50001,.05).round(3)
CONTRAST=np.array([.05,.1,.15,.2,.25,.3,.4])
N=2048
DT=.125 # wall time in ms of event integration bins
def audit(s):
    base=SRC/s
    times=np.load(base/'images_1/timestamps.npz')
    start=times['timestamps_start']*.001; end=times['timestamps_end']*.001
    ids=np.where((end>start)&(start-.5*(end-start)>=times['start']*.001)&(end+.5*(end-start)<=times['end']*.001))[0]
    pset=np.random.default_rng(93).choice(600*400,N,replace=False)
    idx=np.full(600*400,-1,np.int32);idx[pset]=np.arange(N)
    images=sorted((base/'images_1').glob('*.png'))
    values=np.stack([np.asarray(Image.open(images[i]).convert('RGB')).reshape(-1,3)[pset] / 255. for i in ids])
    response=[]
    for name,linear in [('encoded',values),('gamma22',values**2.2)]:
        lum=linear@np.array([.299,.587,.114])
        response.append(np.log(np.maximum(lum,1e-6)))
    responses=np.stack(response)
    T=int(np.ceil(times['end']*.001/DT))+2
    changes=np.zeros((T,N),dtype=np.int16)
    with h5py.File(base/'events.h5','r') as h:
        for i in range(0,len(h['p']),700000):
            sl=slice(i,i+700000); x=h['x'][sl];y=h['y'][sl]
            pix=idx[y.astype(np.int32)*600+x]
            valid=pix>=0
            stamp=h['t'][sl][valid]*1e-6
            ticks=(stamp/DT).astype(np.int32)
            pol=2*h['p'][sl][valid].astype(np.int16)-1
            assert np.all((ticks>=0)&(ticks<T))
            np.add.at(changes,(ticks,pix[valid]),pol)
    signal=np.cumsum(changes,axis=0,dtype=np.int32).astype(np.float32)
    signal-=signal.mean(axis=0)
    left=(start[ids][None,:]+DELAYS[:,None]*(end-start)[ids][None,:])/DT
    right=left+((end-start)[ids]/DT)[None,:]
    j,k=np.where(np.triu(((ids[None,:]-ids[:,None])<=3),k=1))
    train_pairs=np.column_stack((ids[j],ids[k]))
    obs=responses[:,k]-responses[:,j]
    eligible=((values.mean(-1)>.05)&(values.mean(-1)<.95))
    valid=eligible[k]&eligible[j]
    assert np.all(valid.sum(1)>N//2)
    curves=np.empty((2,len(CONTRAST),len(DELAYS),len(j)))
    def at(integral,q):
        lo=np.floor(q).astype(int);w=(q-lo)[...,None]
        return integral[lo]*(1-w)+integral[lo+1]*w
    # The unknown initial intensity of each sampled pixel cancels in the ratio.
    for ci,c in enumerate(CONTRAST):
        rate=np.exp(np.clip(c*signal,-35,35)).astype(float)
        integ=np.zeros((len(rate)+1,N));np.cumsum(rate,axis=0,out=integ[1:])
        avg=(at(integ,right)-at(integ,left))/(right-left)[...,None]
        ln=np.log(np.maximum(avg,1e-14));pred=ln[:,k]-ln[:,j]
        res=abs(obs[:,None,:,:]-pred[None,:,:,:])
        curves[:,ci]=(np.minimum(res,.5)*valid[None,None,:,:]).sum(axis=-1)/valid.sum(axis=-1)
    folds=[]
    for block in np.array_split(ids,3):
        held=np.isin(train_pairs,block).all(axis=1);fit=(~np.isin(train_pairs,block)).all(axis=1)
        tr=curves[:,:,:,fit].mean(axis=-1);te=curves[:,:,:,held].mean(axis=-1)
        pos=np.unravel_index(np.argmin(tr),tr.shape);null=np.unravel_index(np.argmin(tr[:,:,10]),tr.shape[:2])+(10,)
        folds.append(dict(selected_response=['encoded','gamma22'][pos[0]],contrast=CONTRAST[pos[1]],timing_offset_fraction=DELAYS[pos[2]],
                          validation_best=te[pos],validation_stated_timing=te[null],val_frames=block.tolist(),train_pairs=int(fit.sum()),val_pairs=int(held.sum())))
    all_scores=curves.mean(axis=-1);fit=np.unravel_index(np.argmin(all_scores),all_scores.shape);profile=all_scores.min(axis=(0,1))
    return dict(training_ids=ids.tolist(),pixel_sample_size=N,pairs=train_pairs.tolist(),times_unit_ms=DT,selected_response=['encoded','gamma22'][fit[0]],
                contrast=float(CONTRAST[fit[1]]),timing_offset_fraction=float(DELAYS[fit[2]]),profile=profile.tolist(),folds=folds,
                delay_grid=DELAYS.tolist(),contrast_grid=CONTRAST.tolist())
if __name__=='__main__':
    results={}
    for s in SCENES:
        v=audit(s);results[s]=v
        print(s,v['selected_response'],v['contrast'],v['timing_offset_fraction'],[(r['timing_offset_fraction'],round(r['validation_best'],4),round(r['validation_stated_timing'],4)) for r in v['folds']],flush=True)
        (ROOT/'independent-event-image-time.json').write_text(json.dumps(results,indent=2)+'\n')
