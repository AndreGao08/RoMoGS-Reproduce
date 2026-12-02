"""Independently integrate timestamped events at sampled pixels; sharp held-outs only used for final validation."""
from pathlib import Path
import hashlib,json
import h5py
import numpy as np
from PIL import Image
from audit_evblender_rgb_event_clock import ROOT,SRC,SCENES

def log_integral(events,changes,start,stop,target,contrast=.2):
    a=np.searchsorted(events,start,side='right');b=np.searchsorted(events,stop,side='right')
    ts=events[a:b]; ds=changes[a:b]
    during=np.r_[0,np.cumsum(ds,dtype=float)]
    time=np.r_[start,ts,stop]
    weights=np.diff(time)/(stop-start)
    where=np.searchsorted(events,target,side='right')
    relative=(changes[a:where].sum(dtype=float) if where>=a else -changes[where:a].sum(dtype=float))
    return np.exp(contrast*relative)/np.dot(weights,np.exp(contrast*during))

def extract_sample(scene,pixel_ids):
    folder=SRC/scene;capture=folder/'images_1'
    select=np.full(600*400,-1,np.int32);select[pixel_ids]=np.arange(len(pixel_ids))
    ids=[];ts=[];ps=[]
    with h5py.File(folder/'events.h5','r') as h:
        for i in range(0,len(h['p']),700000):
            sl=slice(i,i+700000);uid=select[h['y'][sl].astype(np.int32)*600+h['x'][sl]]
            mask=uid>=0
            ids.append(uid[mask]);ts.append(h['t'][sl][mask]);ps.append(h['p'][sl][mask].astype(np.int16)*2-1)
    ids,ts,ps=(np.concatenate(vals) for vals in (ids,ts,ps))
    order=np.lexsort((ts,ids));ts=ts[order];ps=ps[order]
    bounds=np.searchsorted(ids[order],np.arange(len(pixel_ids)+1))
    assert len(ts)==bounds[-1]
    return ts,ps,bounds

def integrals(ts,ps,bounds,start,stop,target):
    return np.array([log_integral(ts[i:j],ps[i:j],start,stop,target) for i,j in zip(bounds[:-1],bounds[1:])])

def images(scene,pixels):
    base=SRC/scene/'images_1'
    paths=sorted(base.glob('*.png'))
    meta=np.load(base/'timestamps.npz')
    a,b=meta['timestamps_start']*1000,meta['timestamps_end']*1000
    return paths,a,b

def pixels_for(scene):
    return np.random.default_rng(17329).choice(240000,1024,replace=False)

def run(s):
    pix=pixels_for(s);ts,pol,offset=extract_sample(s,pix);paths,a,b=images(s,pix)
    train=np.flatnonzero(b>a);held=np.flatnonzero(b==a);cc=.5*(a+b)
    reads={}
    def gray(i):
        if i not in reads:
            im=np.asarray(Image.open(paths[i]).convert('RGB')).reshape(-1,3)[pix]/255.
            reads[i]=im@np.array([.299,.587,.114])
        return reads[i]
    rows=[]
    for test in held:
        # No held image enters the predictor. The nearest training frame is selected in time.
        i=train[np.argmin(abs(cc[train]-cc[test]))]
        source=gray(i)
        factor=integrals(ts,pol,offset,a[i],b[i],cc[test]);latent=np.clip(source*factor,0,1)
        reference=gray(test)
        quality=lambda x: -10*np.log10(np.mean((reference-x)**2))
        rows.append(dict(ref=int(test),source=int(i),raw=quality(source),event=quality(latent)))
    # Keep training-only midpoint values for independent verification of Sol's full-image generator.
    checks=[]
    for i in [train[2],train[len(train)//2],train[-2]]:
        factor=integrals(ts,pol,offset,a[i],b[i],cc[i])
        checks.append(dict(frame=int(i),factor=factor.tolist(),gray=gray(i).tolist()))
    result=dict(sampled_gray_views=rows,midpoint_pixel_checks=checks,pixel_indices=pix.tolist())
    print(s,np.mean([r['raw'] for r in rows]),np.mean([r['event'] for r in rows]),flush=True)
    return result
if __name__=='__main__':
    ts=np.array([2.,4.]);pol=np.array([1,-1]);fac=log_integral(ts,pol,0.,10.,3.)
    assert abs(fac-np.exp(.2)/(.8+.2*np.exp(.2)))<1e-12
    d={}
    for s in SCENES:
        d[s]=run(s);(ROOT/'independent-event-integral-views.json').write_text(json.dumps(d)+'\n')
