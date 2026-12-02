"""Cross-check per-view held-out metrics, frozen inputs and actual optimizer calls."""
import argparse
import json
from pathlib import Path
from statistics import mean
from hashlib import sha256

ROOT = Path('/home/gao/Documents/RoMo-GS')
VAL = ROOT / 'runs/validation'
GAUGES = {'nominal_pose_aligned':'nominal','training_pixel_aligned':'training_reprojection'}
ARMS = {'1000-pose8':(1000,8),'50-pose8':(50,8),'100-pose8':(100,8),'100-pose32':(100,32)}
FIELDS = ('psnr','ssim','lpips')

def read(path):
    return json.loads(path.read_text())

def verify(data,scene,arm):
    ev = data.startswith('evblender')
    run = VAL / data / scene / arm
    evidence = read(run / 'scores.json')
    new = read(VAL / data / 'independent' / scene / arm / 'results.json')
    assert sha256((run / 'map/point_cloud.ply').read_bytes()).hexdigest() == new['ply_sha256'] == evidence['ply_sha256']
    cfg = read(run / 'map/control.json')
    mf = ROOT / cfg['manifest']
    m = read(mf)
    assert sha256(mf.read_bytes()).hexdigest() == evidence['score']['manifest_sha256']
    frames = m['frames']
    native = read(run / 'map/tracked_info.json')['cameras']
    ids = [c['uid'] for c in native]
    physical = [frames[i]['dataset_index'] for i in ids]
    assert physical == [f['dataset_index'] for f in frames if f['split']=='train'] == evidence['score']['training_frame_ids']
    sharp = [f['dataset_index'] for f in frames if f['split']=='test']
    assert len(sharp)==5 and set(sharp).isdisjoint(physical)
    assert len(set(physical)) == len(ids)
    a = read(run / 'map/adam-budget-trace.json')
    assert a == evidence['actual_candidate_optimizer_trace']
    w = a['optimization_windows']
    assert [x['index'] for x in w] == ids
    assert a['frame_updates'] == [dict(is_last_frame=False,is_key_frame=True,index=i) for i in ids] + [dict(is_last_frame=True,is_key_frame=False,index=None)]
    g,c = ARMS[arm]
    for i,x in enumerate(w):
        n = 20 if i==8 else g
        assert x['initialization_counter_before']==8-i and x['initialization_counter_after']==7-i
        assert x['gaussian_update_calls']==n and x['camera_step_calls']==min(c,n)
        assert x['is_key_frame'] and not x['is_last_frame'] and x['explicit_steps']==-1
    errors = dict.fromkeys(FIELDS,0.)
    for gauge,alt in GAUGES.items():
        loc = new['held_out'][alt]['views'] if ev else new['held_out'][gauge]['rows']
        score = evidence['score']['held_out'][gauge]['per_view']
        assert [v['frame' if ev else 'dataset_index'] for v in loc] == [v['dataset_index'] for v in score] == sharp
        for a,b in zip(loc,score,strict=True):
            for k in FIELDS:
                errors[k]=max(errors[k],abs(a[k]-b[k]))
    assert max(errors.values())<.002
    return {'training_frames':len(ids),'sharp_ids':sharp,'windows':len(w),'gaussian_calls':sum(x['gaussian_update_calls'] for x in w),'camera_calls':sum(x['camera_step_calls'] for x in w),'max_score_difference':errors}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');opt=p.parse_args()
    for data in ('synthetic-modp-iteration-budget','evblender-modp-iteration-budget'):
        b=VAL/data; report={}
        for f in sorted(b.glob('*/*/scores.json')):
            s,arm=f.parent.parent.name,f.parent.name
            if not (b/'independent'/s/arm/'results.json').exists():continue
            report.setdefault(s,{})[arm]=verify(data,s,arm)
        n=sum(map(len,report.values()));print(data,n,flush=True)
        if opt.final:
            assert n==(4 if data.startswith('evblender') else 15)
            (b/'independent-optimizer-and-score-check.json').write_text(json.dumps(report,indent=2)+'\n')
