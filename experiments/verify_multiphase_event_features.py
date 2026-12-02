"""Reconstruct selected image pixels directly from individual pixel event times and raw blur."""
from pathlib import Path
import json
from hashlib import sha256

import numpy as np
from PIL import Image

from audit_evblender_rgb_event_clock import SRC as DATA
from verify_event_midpoint_pixels import extract_sample

HOLD = [0, 8, 16, 24, 32]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()

OUT = Path("runs/validation/evblender-event-shutter-triplet-frontend")
PHASE = np.array([.25, .5, .75])


def gains(start, end, times, signs):
    assert np.all((start <= times) & (times < end))
    bounds = np.r_[start,times,end]
    levels = np.r_[0, np.cumsum(signs,dtype=np.int64)]
    mean_light = np.dot(np.diff(bounds)/(end-start), np.exp(.44*levels))
    count_at_query = np.searchsorted(times, start+(end-start)*PHASE,side="right")
    return np.exp(.2*levels[count_at_query]) / mean_light**(1/2.2)


def evaluate(scene):
    pixels=np.random.default_rng(33861).choice(600*400,1024,replace=False)
    stamps, signs, bounds=extract_sample(scene,pixels)
    source=DATA/scene/"images_1"
    evidence=json.loads((OUT/scene/"feature-evidence.json").read_text())
    with np.load(source/"timestamps.npz") as times:
        start,end=(times[name].astype(np.float64)*1000 for name in ("timestamps_start","timestamps_end"))
    assert sorted(r["frame"] for r in evidence["frames"])==np.flatnonzero(end>start).tolist()
    assert np.flatnonzero(end==start).tolist()==HOLD
    counts=[]
    for r in evidence["frames"]:
        j=r["frame"]
        path=source/f"{j:02d}.png"
        assert sha(path)==r["input_sha256"]
        with Image.open(path) as f:
            gray=np.array(f.convert("RGB")).reshape(-1,3)[pixels]@np.array([.299,.587,.114])
        factors=[]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            series=stamps[lo:hi]
            a,b=np.searchsorted(series,[start[j],end[j]],side="left")
            factors.append(gains(start[j],end[j],series[a:b],signs[lo+a:lo+b]))
        floating=np.clip(gray[:,None]*np.stack(factors),0,255)
        disk=[]
        for key in ("0","1","2"):
            phase=r["phases"][key]
            assert phase["phase"]==PHASE[int(key)]
            p=Path(phase["path"])
            assert sha(p)==phase["png_sha256"]
            with Image.open(p) as f:
                disk.append(np.array(f).reshape(-1)[pixels].astype(int))
        differences=np.abs(np.stack(disk,axis=1)-np.rint(floating))
        outside_rounding=np.minimum(np.abs(floating%1-.5),.5)
        assert np.max(differences)<=1 and np.all(outside_rounding[differences>0]<1e-8)
        counts.append(dict(frame=j,exact=(differences==0).sum(0).tolist(),samples=len(pixels)))
    return dict(feature_evidence_sha256=sha(OUT/scene/"feature-evidence.json"),frames=counts,
                pixels_per_phase=29*len(pixels),exact_counts=np.sum([r["exact"] for r in counts],axis=0).tolist())


if __name__=="__main__":
    no_events=gains(1.,2.,np.array([]),np.array([],int))
    assert np.all(no_events==1.)
    out={s:evaluate(s) for s in ("blurfactory","blurtanabata")}
    (OUT/"independent-event-pixels.json").write_text(json.dumps(out, indent=2) + "\n")
    print({s:(v["pixels_per_phase"],v["exact_counts"]) for s,v in out.items()})
