"""Compare two gray exposure models in common display-log units with per-pixel exact event integrals."""
import json
import numpy as np
from numba import njit
from PIL import Image
from verify_event_midpoint_pixels import extract_sample, images, SCENES, ROOT

CONTRAST=np.array([.12,.15,.18,.20,.22,.25,.30])
DELAY=np.arange(-.25,.251,.025).round(3)
GAMMAS=[1.,2.2]

@njit
def integrate_rows(ts,pol,offsets,left,right,query,contrasts,g):
    nc,nf,nd,nx=len(contrasts),len(left),left.shape[1],len(offsets)-1
    av=np.empty((nc,nd,nf,nx));target=np.empty((nc,nd,nf,nx))
    for x in range(nx):
        u,v=offsets[x:x+2]
        t=ts[u:v]; p=pol[u:v]
        cumulative=np.zeros(len(p)+1,dtype=np.int64)
        for i in range(len(p)): cumulative[i+1]=cumulative[i]+p[i]
        for f in range(nf):
            qi=np.searchsorted(t,query[f],side='right')
            for d in range(nd):
                l,r=left[f,d],right[f,d]
                a,b=np.searchsorted(t,l,side='right'),np.searchsorted(t,r,side='right')
                for h in range(nc):
                    c=contrasts[h];avg=0.;last=l
                    for j in range(a,b):
                        avg+=(t[j]-last)*np.exp(g*c*(cumulative[j]-cumulative[a]))
                        last=t[j]
                    avg+=(r-last)*np.exp(g*c*(cumulative[b]-cumulative[a]))
                    local_logmean=np.log(avg/(r-l))/g
                    av[h,d,f,x]=c*cumulative[a]+local_logmean
                    target[h,d,f,x]=c*(cumulative[qi]-cumulative[a])-local_logmean
    return av,target

def sample_gray(paths,i,pix):
    raw=np.asarray(Image.open(paths[i]).convert('RGB')).reshape(-1,3)[pix].astype(float)/255
    return raw@np.array([.299,.587,.114]),np.ptp(raw,axis=-1)<.08

def run(s):
    pix=np.random.default_rng(28454).choice(240000,1024,replace=False)
    ts,p,ofs=extract_sample(s,pix)
    paths,a,b=images(s,pix);cc=(a+b)/2
    with np.load(paths[0].parent/'timestamps.npz') as meta:
        lo,hi=float(meta['start']*1000),float(meta['end']*1000)
    alltrain=np.flatnonzero(b>a);held=np.flatnonzero(b==a)
    delt=b-a;train=np.flatnonzero((b>a)&(a-.25*delt>=lo)&(b+.25*delt<=hi))
    left=a[train,None]+delt[train,None]*DELAY;right=left+delt[train,None]
    observations=[sample_gray(paths,i,pix) for i in train]
    y=np.stack([o[0] for o in observations]);nt=np.stack([o[1] for o in observations])
    j,k=np.where(np.triu(train[None,:]-train[:,None]<=3,k=1))
    pairs=np.stack([train[j],train[k]],axis=-1)
    obs=np.log(np.maximum(y[k],1.e-8))-np.log(np.maximum(y[j],1.e-8))
    valid=np.logical_and.reduce((y[j]>.05,y[k]>.05,y[j]<.95,y[k]<.95))
    neutral=valid&nt[j]&nt[k]
    folds=[]
    for block in np.array_split(train,3):
        mem=np.isin(pairs,block)
        folds.append((~mem.any(axis=1),mem.all(axis=1)))
    rows={}
    sources=np.array([alltrain[np.argmin(abs(cc[alltrain]-cc[i]))] for i in held])
    blur=np.stack([sample_gray(paths,i,pix)[0] for i in sources])
    for g in GAMMAS:
        av,_=integrate_rows(ts,p,ofs,left,right,cc[train],CONTRAST,g)
        pred=av[:,:,k,:]-av[:,:,j,:]
        loss=np.minimum(.5,np.abs(obs[None,None,:,:]-pred))
        curves=(loss*valid).sum(axis=-1)/valid.sum(axis=-1)
        neutral_curve=(loss*neutral).sum(axis=-1)/neutral.sum(axis=-1).clip(1)
        zero=np.flatnonzero(DELAY==0)[0];fixed=np.flatnonzero(CONTRAST==.2)[0]
        records=[]
        for fit,val in folds:
            surface=curves[:,:,fit].mean(axis=2)
            pos=np.unravel_index(surface.argmin(),surface.shape)
            records.append(dict(c=float(CONTRAST[pos[0]]),delay=float(DELAY[pos[1]]),
                validation=float(curves[pos][val].mean()),neutral_validation=float(neutral_curve[pos][val].mean()),
                fixed_validation=float(curves[fixed,zero,val].mean()),test_pairs=pairs[val].tolist()))
        _,fac=integrate_rows(ts,p,ofs,a[sources,None],b[sources,None],cc[held],np.array([.2]),g)
        pred=(blur*np.exp(fac[0,0])).clip(0,1)
        sharp=np.stack([sample_gray(paths,i,pix)[0] for i in held])
        def psnr(x):
            return (-10*np.log10(((x-sharp)**2).mean(1))).tolist()
        avg=curves.mean(axis=2);pos=np.unravel_index(avg.argmin(),avg.shape)
        rows[str(g)]=dict(folds=records,all_train_contrast=float(CONTRAST[pos[0]]),all_train_delay=float(DELAY[pos[1]]),
            posthoc_sharp_psnr=psnr(pred),baseline_sharp_psnr=psnr(blur),fixed_model_mean=np.mean(curves[fixed,zero]),
            validation_mean=np.mean([r['validation'] for r in records]),neutral_validation_mean=np.mean([r['neutral_validation'] for r in records]))
    print(s,[(g,round(v['validation_mean'],5),round(v['neutral_validation_mean'],5),round(np.mean(v['posthoc_sharp_psnr']),3),v['all_train_delay'],[r['c'] for r in v['folds']]) for g,v in rows.items()],flush=True)
    return dict(sensor_pixels=len(pix),train_frames=train.tolist(),pairs=pairs.tolist(),neutral_pair_pixels=neutral.sum(1).tolist(),held=held.tolist(),sources=sources.tolist(),models=rows)

if __name__=='__main__':
    t=np.array([2,4,7]);p=np.array([1,-1,1]);ofs=np.array([0,3])
    for g in GAMMAS:
        mean,target=integrate_rows(t,p,ofs,np.array([[1.]]),np.array([[6.]]),np.array([8.]),np.array([.2]),g)
        expected=np.log((3+2*np.exp(.2*g))/5)/g
        np.testing.assert_allclose([mean.item(),target.item()],[expected,.2-expected])
    results={}
    for s in SCENES:
        results[s]=run(s)
        (ROOT/'independent-common-scale-radiometry.json').write_text(json.dumps(results,indent=2)+'\n')
