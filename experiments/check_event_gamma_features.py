from audit_evblender_sensor_response import integrate_rows,images,extract_sample,ROOT,SCENES
from PIL import Image
import numpy as np,json

def check(s):
    pix=np.random.default_rng(7369).choice(240000,1024,replace=False)
    t,p,off=extract_sample(s,pix);paths,a,b=images(s,pix);train=np.flatnonzero(b>a);mid=(a+b)/2
    source=np.stack([np.asarray(Image.open(paths[i]).convert('RGB')).reshape(-1,3)[pix]@np.array([.299,.587,.114]) for i in train])
    values={}
    for g,folder in [(1.,'event-frontend'),(2.2,'event-frontend-gamma22')]:
        _,lab=integrate_rows(t,p,off,a[train,None],b[train,None],mid[train],np.array([.2]),g)
        before=np.clip(source*np.exp(lab[0,0]),0,255)
        dst=np.rint(before)
        saved=np.stack([np.asarray(Image.open(ROOT/folder/s/'features'/paths[i].name)).reshape(-1)[pix] for i in train])
        diff=np.abs(saved.astype(float)-dst);assert diff.max()<=1
        if np.any(diff>0):assert np.allclose(before[diff>0]%1,.5,rtol=0,atol=1.e-9)
        values[str(g)]=dict(frames=len(train),sampled=int(diff.size),exact=int((diff==0).sum()),max_error=int(diff.max()))
    return values

if __name__=='__main__':
 res={s:check(s) for s in SCENES};(ROOT/'independent-gamma-feature-samples.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
