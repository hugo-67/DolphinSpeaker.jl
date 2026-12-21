"""Matched intervention on a trill. Each pair has an identical bed and pitch path."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
from scipy.signal import stft
import torch

from common import (CACHE, DT, HERE, HOP, INV, OLD, OPEN, OUT, POOLS, ROLES, SM, SPEC, SR, arrays,
                    digest, load, parents, read, save, sha, source_id, tsv)
from projection import line
from segments import MODES, bounds, box, piece, support
import calls
import data
import describe
import ear
import envelope
import hear
import voice

CFG = SPEC["injections"]
N = CFG["pairs_per_group"]*len(ROLES)
BASE = CACHE/"injections"
DEST = OUT/"injections"
CORE = int(round(10*SR/HOP/16))*16
LENGTH = CORE*HOP
DUR = LENGTH/SR
BLOCK = 10
CONDITIONS = ("sham", "natural_one","natural_two","scrambled_one","scrambled_two","bed_one","bed_two")


def schedule():
    cfg = CFG
    rng = np.random.default_rng(cfg["seed"])
    order = []
    pool = parents("june_b2")
    for h in ROLES:
        files = sorted(k for k in INV if INV[k]["group"]==h and INV[k]["frames"] > LENGTH)
        hours = np.array([INV[k]["frames"]/SR for k in files])
        edges = sorted(set(files).intersection(OPEN))
        for i in range(cfg["pairs_per_group"]):
            condition = ("random","chirp","machine","independent","edge" if edges else "busy")[i%5]
            if condition=="edge":
                key = edges[0]
                start = rng.uniform(0,180-DUR)
            elif condition=="busy":
                candidates = [j for j,k in enumerate(pool["rec"]) if k in files and pool["near"][j,1]>=np.log(3)]
                j = rng.choice(candidates)
                key = str(pool["rec"][j])
                start = np.clip(pool["ev"][j]["start"]-DUR*.5+rng.uniform(-.5,.5),0,INV[key]["frames"]/SR-DUR)
            else:
                key = str(rng.choice(files,p=hours/hours.sum()))
                start = rng.uniform((180. if key in OPEN else 0.),INV[key]["frames"]/SR-DUR)
            order.append(dict(pair=len(order),group=h,recording=key,start_sample=round(start*SR),bed=condition,
                              seed=int(rng.integers(1,2**31))))
    return order


def profile(x, f0):
    """Robust local band noise amplitude, normalized to a white-noise equivalent."""
    a,b,c = stft(x,SR,nperseg=1024,noverlap=512,padded=False,boundary=None)
    power = np.abs(c[np.abs(a-f0)<650])**2
    return np.sqrt(max(1.e-14,np.median(power)* (1024./1.5)/np.log(2.)))


def tone(t, f, phase):
    return np.sin(phase+2*np.pi*np.cumsum(f)/SR)


def draw(row):
    rng = np.random.default_rng(row["seed"])
    x = data.read(row["recording"],row["start_sample"]/SR,DUR)
    assert len(x)==LENGTH
    n = int(rng.uniform(*CFG["trill_s"])*SR)
    start = (LENGTH-n)//2
    gap = int(rng.uniform(*CFG["pause_s"])*SR)
    mid = int(rng.uniform(.385,.615)*n)
    a,b = mid-gap//2,mid+(gap-gap//2)
    assert min(a,n-b)>.075*SR
    t = np.arange(n)/SR
    f0 = rng.uniform(2500,5800)
    fm = rng.uniform(5,16)
    extent = rng.uniform(85,420)
    # Keep both frequency extrema outside the silent interval so the occupied
    # excursion (not just the latent pitch path) is identical for both gestures.
    for _ in range(200):
        f = f0 + extent*np.sin(2*np.pi*fm*t+rng.uniform(0,6.28)) + rng.uniform(-460,460)*(t/t[-1]-.5)
        f += rng.uniform(15,110)*np.sin(2*np.pi*rng.uniform(.8,4)*t+rng.uniform(0,6.28))
        if all((i<a-.025*SR or i>b+.025*SR) for i in (f.argmin(),f.argmax())):
            break
    else:
        raise RuntimeError("could not draw a matched excursion")
    db = rng.uniform(*CFG["db_per_look"])
    phase = 2*np.pi*np.cumsum(f)/SR+rng.uniform(0,2*np.pi)
    h2 = rng.uniform(0,.32)
    env = np.minimum(1.,np.minimum(t,t[-1]-t)/.024)
    env *= .84+.16*np.sin(2*np.pi*t*rng.uniform(2,11)+rng.uniform(0,6.28))
    depth = rng.uniform(6,32)
    fade = 1-(1-10**(-depth/20))*np.exp(-.5*((np.arange(n)-mid)/(.38*gap))**2)
    two = np.clip(np.maximum(a-np.arange(n),np.arange(n)-b)/(.012*SR),0.,1.)
    reset = rng.uniform(.4,2*np.pi-.4)
    delay = int(rng.uniform(.0004,.004)*SR)
    echo = rng.uniform(.18,.65) if row["pair"]%2 else 0.
    stems = []
    for mode,am in enumerate((fade,two)):
        ph = phase + mode*reset*(np.arange(n)>=mid)
        y = (np.sin(ph)+h2*np.sin(2*ph+.3))*env*am
        y[delay:] += echo*y[:-delay].copy()
        if mode:
            y[a:b] = 0.
        stems.append(y/np.sqrt(np.mean(y**2)))
    wave = np.asarray(stems,np.float32)
    assert np.allclose(np.mean(wave**2,axis=1),1.,rtol=2.e-6)
    assert np.count_nonzero(wave[1,a:b])==0 and np.count_nonzero(wave[0,a:b])>0
    # Recorded exposure plus an optional physical distractor, identical in each view.
    kind = row["bed"]
    floor = profile(x,f0)
    if kind in ("chirp","machine","independent"):
        length = dict(chirp=.115,machine=2.5,independent=.76)[kind]
        v = np.arange(int(length*SR))/SR
        u = 2*v/length-1
        center = LENGTH//2
        if kind=="chirp":
            fc = f0 + rng.uniform(400,1250)-rng.uniform(500,1250)*u**2
            center = start+mid+int(rng.uniform(-.14,.14)*SR)
        elif kind=="machine":
            fc = np.full(len(v),f0+rng.choice([-1,1])*rng.uniform(300,900)) + 18*np.sin(2*np.pi*12*v)
        else:
            fc = f0+1500+300*np.sin(2*np.pi*4*v)+180*u
        y = tone(v,fc,rng.uniform(0,6.28))*np.hanning(len(v))**.35
        j = center-len(y)//2
        x[j:j+len(y)] += y*(floor*np.sqrt(4*10**(rng.uniform(7,17)/10)/(1024/1.5)))
    gain = floor*np.sqrt(2*10**(db/10)/(1024/1.5))
    meta = dict(row,begin=start,end=start+n,a=start+a,b=start+b,carrier=f0,pitch_min=f.min(),pitch_max=f.max(),
                gap=(b-a)/SR,fade_db=depth,energy_db_per_hann=db,noise_sd=floor,echo=echo,delay_samples=delay,
                phase_jump=reset,harmonic2=h2,gain=gain,bed_sha256=sha(x.tobytes()),target_sha256=sha(wave.tobytes()))
    p = BASE/"stimuli"/f"{row['pair']:03}.npz"
    arrays(p,x=x,signal=wave,f=f.astype(np.float32))
    return meta


def prepare():
    cases = schedule()
    def safe(row):
        try:
            return draw(row)
        except Exception as exc:
            from run import incident
            incident(f"injection {row['pair']}",exc)
            raise
    with ThreadPoolExecutor(3) as threads:
        meta = list(threads.map(safe,cases))
    assert len(meta)==N
    save(DEST/"stimuli.json",meta)
    print(Counter(m["bed"] for m in meta))


class Wave:
    """Read-only adapter for the original raw-audio demodulator."""
    def __init__(self,x):
        self.x, self.frames = x,len(x)

    def seek(self,start):
        self.start = start

    def read(self,n,dtype):
        return self.x[self.start:self.start+n].astype(dtype,copy=False)


def render(row,z):
    cfg = SPEC["surrogate"]
    x = z["x"]
    assert sha(x.tobytes())==row["bed_sha256"] and sha(z["signal"].tobytes())==row["target_sha256"]
    signs = voice.scramble(torch.ones(LENGTH,device="cuda"),SR,period=cfg["period_s"],seed=row["seed"])
    bed = x*signs.cpu().numpy()
    # Keep the original look-level dB after redistributing noise between bands.
    bed_gain = row["gain"]*profile(bed,row["carrier"])/row["noise_sd"]
    out = {"sham":(x,ear.whitened(x))}
    for gesture,stem in zip(("one","two"),z["signal"]):
        w = x.copy()
        u = bed.copy()
        w[row["begin"]:row["end"]] += stem*row["gain"]
        u[row["begin"]:row["end"]] += stem*bed_gain
        natural = ear.whitened(w)
        out["natural_"+gesture] = w,natural
        out["scrambled_"+gesture] = w*signs.cpu().numpy(),natural*signs
        out["bed_"+gesture] = u,ear.whitened(u)
    return out


def active(event,row,truth):
    """Whole or part of the injected contour. A coincident wrong band is not a detection."""
    frames,c = describe.contour(event)
    time = frames*HOP
    i = row["begin"]
    f = np.interp(time-i,np.arange(len(truth)),truth)
    good = np.abs(c-f)<=175.
    frac = []
    for a,b in ((i,row["a"]),(row["b"],row["end"])):
        hit = good & (time>=a) & (time<b)
        frac.append(min(1.,hit.sum()*HOP/(b-a)))
    return tuple(frac)


def outcome(parts,row):
    left = [v for v in parts if v[2]>=.30]
    right = [v for v in parts if v[3]>=.30]
    candidates = []
    midpoint = (row["a"]+row["b"])/2/SR
    for x in left:
        for y in right:
            if x is y or x[1] > y[0]+.032:
                continue
            cut = (x[1]+y[0])/2
            candidates.append((abs(cut-midpoint),abs(x[1]-row["a"]/SR),abs(y[0]-row["b"]/SR), x[4]==y[4]))
    best = min(candidates) if candidates else (None,None,None,False)
    bridge = any(x[2]>=.30 and x[3]>=.30 for x in parts)
    return dict(detected=bool(left or right), both=bool(left and right), split=bool(candidates),
                merged=bool(bridge and not candidates), bridge=bridge, inside_parent=best[-1], error=best[0],
                edge_error=(best[1]+best[2])/2 if candidates else None,
                located=bool(candidates and best[0]<=CFG["boundary_tolerance_s"]), children=len(parts))


def assess(raw,events,row,truth):
    parts = {m:[] for m in MODES}
    wave = Wave(raw)
    for j,e in enumerate(events):
        if e["end"]<=row["begin"]/SR or e["start"]>=row["end"]/SR:
            continue
        energy = envelope.track(wave,e)
        u = line(j,e,energy)
        for m in MODES:
            for a,b in bounds(u,e,m):
                start,end,*_ = box(u,a,b,m,DUR)
                if end<=row["begin"]/SR or start>=row["end"]/SR:
                    continue
                sub = piece(e,*support(e,a,b))
                parts[m].append((start,end,*active(sub,row,truth),j))
    return {m:outcome(q,row) for m,q in parts.items()}


def trials():
    state = read(OUT/"manifest.json")
    nets = {p:ear.load(OLD/"ears"/(state["pool_ear"][p]+".pt")) for p in POOLS}
    front = ear.Front()
    meta = read(DEST/"stimuli.json")
    assert N==len(meta) and N%BLOCK==0
    version = source_id(HERE/"injections.py",HERE/"segments.py",HERE/"projection.py",OUT/"manifest.json",DEST/"stimuli.json")
    now = time.monotonic()
    for first in range(0,N,BLOCK):
        folder = BASE/"trials"/f"{first:03}"
        receipt = folder/"out.json"
        if receipt.exists() and read(receipt)["version"]==version:
            continue
        rows = meta[first:first+BLOCK]
        inputs = [load(BASE/"stimuli"/f"{r['pair']:03}.npz") for r in rows]
        renders = [render(r,z) for r,z in zip(rows,inputs)]
        results = []
        fingerprints = {}
        for tag in CONDITIONS:
            w = torch.cat([v[tag][1] for v in renders])
            assert len(w)==BLOCK*LENGTH
            fingerprints[tag] = sha(w.cpu().numpy().tobytes())
            for pool,net in nets.items():
                events = hear.hear(net,front,w,floor=SPEC["surrogate"]["floor"],batch=4)
                path = folder/pool/(tag+".npz")
                hear.save(path,events,len(w)/SR)
                grouped = calls.group(hear.load(path))
                for j,(r,z,views) in enumerate(zip(rows,inputs,renders)):
                    center = (j+.5)*DUR
                    # A full detector core per stimulus. The target is >4 s
                    # away from either boundary and never touches a seam.
                    ev = []
                    for e in grouped:
                        if not center-1.0 < (e["start"]+e["end"])/2 < center+1.0:
                            continue
                        def adjust(q):
                            return dict(q,frame=q["frame"]-j*CORE,start=q["start"]-j*DUR,end=q["end"]-j*DUR)
                        local = adjust(e)
                        local["others"] = [adjust(q) for q in e["others"]]
                        ev.append(local)
                    metrics = assess(views[tag][0],ev,r,z["f"])
                    for m,b in metrics.items():
                        results.append(dict(pair=r["pair"],group=r["group"],bed=r["bed"],pool=pool,tag=tag,mode=m,**b))
        save(receipt,dict(version=version,mixtures=fingerprints,results=results),indent=None)
        print(f"{first+BLOCK}/{N} paired trials, {time.monotonic()-now:.1f}s",flush=True)


def summarize(rows):
    n = len(rows)
    num = {k:sum(int(v[k]) for v in rows) for k in ("detected","both","split","merged","bridge","inside_parent","located")}
    def conditional(key):
        q = [v[key] for v in rows if v["split"]]
        return float(1000*np.median(q)) if q else None
    return dict(n=n,**num,undetected=n-num["detected"],missing_one_or_both=n-num["both"],unsplit=n-num["split"],
                location_failures=n-num["located"],split_given_both=num["split"]/num["both"] if num["both"] else None,
                split_given_detection=num["split"]/num["detected"] if num["detected"] else None,
                median_error_ms=conditional("error"),median_edge_error_ms=conditional("edge_error"))


def collect():
    blocks = [read(BASE/"trials"/f"{i:03}"/"out.json") for i in range(0,N,BLOCK)]
    assert len({b["version"] for b in blocks})==1
    rows = [r for b in blocks for r in b["results"]]
    assert len(rows)==N*len(MODES)*len(CONDITIONS)*len(POOLS)
    save(DEST/"mixtures.json",dict(version=blocks[0]["version"],blocks=[v["mixtures"] for v in blocks]))
    fields = list(rows[0])
    tsv(DEST/"trials.tsv.gz",fields,((v[k] if v[k] is not None else "-" for k in fields) for v in rows))
    out = {}
    for p in POOLS:
        all_modes = out[p] = {}
        for tag in CONDITIONS:
            modes = all_modes[tag] = {}
            cohort = [v for v in rows if v["pool"]==p and v["tag"]==tag]
            for m in MODES:
                sample = [v for v in cohort if v["mode"]==m]
                assert len({v["pair"] for v in sample})==N
                stats = modes[m] = summarize(sample)
                for name in ("group","bed"):
                    stats[name] = {key:summarize([v for v in sample if v[name]==key])
                                   for key in sorted({v[name] for v in sample})}
            print(p,tag,"detected",modes["grown"]["detected"],"splits",
                  {m:modes[m]["split"] for m in MODES},flush=True)
    save(DEST/"summary.json",out)
    paired = {}
    for p in POOLS:
        paired[p] = {}
        for tag in ("natural","bed","scrambled"):
            paired[p][tag] = {}
            for m in MODES:
                one,two = [[v for v in rows if v["pool"]==p and v["tag"]==tag+"_"+arm and v["mode"]==m]
                           for arm in ("one","two")]
                assert [v["pair"] for v in one]==[v["pair"] for v in two]
                paired[p][tag][m] = dict(continuous_only=sum(a["split"] and not b["split"] for a,b in zip(one,two)),
                      gestures_only=sum(b["split"] and not a["split"] for a,b in zip(one,two)),
                      both=sum(a["split"] and b["split"] for a,b in zip(one,two)),
                      neither=sum(not (a["split"] or b["split"]) for a,b in zip(one,two)))
    save(DEST/"paired.json",paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part",choices=("prepare","trials","collect","all"),default="all")
    a = ap.parse_args()
    if a.part in ("prepare","all"):
        prepare()
    if a.part in ("trials","all"):
        trials()
    if a.part in ("collect","trials","all"):
        collect()


if __name__=="__main__":
    main()
