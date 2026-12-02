"""Is there more contrast in fine structures at held-out viewpoints, and does it align?"""
from pathlib import Path
from argparse import ArgumentParser
import json
import cv2
import numpy as np
from statistics import mean

R=Path('/home/gao/Documents/RoMo-GS/runs/validation')
B=R/'synthetic-modp-iteration-budget'
arms=['25-pose8','50-pose8','100-pose8','100-pose32']
def read(p):return json.loads(p.read_text())
def image(p):
    img=cv2.imread(str(p),cv2.IMREAD_COLOR)
    assert img is not None and img.shape==(400,600,3),p
    return img.astype(np.float64)/255.
def grey(bgr):return bgr @ np.array([.114,.587,.299])
def gradients(z):
    y=grey(z)
    return np.stack([cv2.Sobel(y,cv2.CV_64F,dx,dy,ksize=3)/8 for dx,dy in [(1,0),(0,1)]],axis=-1)[2:-2,2:-2]
def stats(img,gt):
    a,b=gradients(img),gradients(gt)
    la=np.linalg.norm(a,axis=-1);lb=np.linalg.norm(b,axis=-1)
    assert lb.mean()>0
    roi=lb>=np.quantile(lb,.90)
    corr=lambda x,y:float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
    return dict(contrast_ratio=float(la.mean()/lb.mean()),edge_contrast_ratio=float(la[roi].mean()/lb[roi].mean()),
                edge_vector_cosine=corr(a[roi],b[roi]),gradient_vector_cosine=corr(a,b),
                psnr_png=float(-10*np.log10(np.square(img-gt).mean())))
if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('--final',action='store_true');args=ap.parse_args();report={}
    for scene in ('blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room'):
        first=B/scene/'50-pose8/scores.json';refs=read(first)['score']['physical_reference_paths'];report[scene]={}
        for arm in arms:
            audit=B/'independent'/scene/arm/'results.json'
            out=(R/'synthetic-orb-measured-sparse-depth'/scene/'renders/projected-correct' if arm=='25-pose8' else B/scene/arm/'renders')/'training_pixel_aligned'
            if not (audit.exists() and (out/'032.png').exists()):
                if args.final:raise FileNotFoundError(out)
                continue
            scores=read(audit)['held_out']['training_pixel_aligned']['rows'];rows=[]
            for v in scores:
                j=v['dataset_index']; src=image(out/f'{j:03d}.png');ref=image(refs[str(j)]);x=stats(src,ref)
                assert abs(x['psnr_png']-v['psnr'])<.03
                rows.append(dict(frame=j,**x))
            report[scene][arm]=dict(rows=rows,mean={k:mean(r[k] for r in rows) for k in rows[0] if k!='frame'})
    for arm in arms:
        vals=[v[arm]['mean'] for v in report.values() if arm in v]
        if vals:print(arm,len(vals),{k:round(mean(v[k] for v in vals),4) for k in vals[0]})
    if args.final:(B/'heldout-image-gradients.json').write_text(json.dumps(report,indent=2)+'\n')
