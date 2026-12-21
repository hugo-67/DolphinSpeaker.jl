"""Frozen April ear and naming model. One score cut, optional independent in-water intervals."""
import argparse
from pathlib import Path
import pickle
import subprocess

import numpy as np
import soundfile as sf
import torch

from common import (CACHE, OLD, SM, SR, arrays, crop, digest, read, save, sha, tsv)
import data
import calls
import describe
import ear
import find_calls
import hear
import name as N
import table as T

FROZEN = read(SM/"results/june_frozen.json")


def weights():
    net = OLD/"ears"/FROZEN["ear"]
    names = OLD/"names/june_exam.pkl"
    assert digest(net)==FROZEN["ear_sha256"] and digest(names)==FROZEN["names_sha256"]
    with names.open("rb") as f:
        model = pickle.load(f)
    return net,model


def decide(t, model, cut):
    score, kind = N.score(model,t)
    return score,kind,score>=cut


def parity():
    _, model = weights()
    t = N.settled(T.load(FROZEN["june"]))
    s,k,keep = decide(t,model,FROZEN["cuts"]["24/h"])
    expected = np.load(OLD/FROZEN["june"]/"exam.npz")
    assert sha(s.tobytes())==FROZEN["june_scores_sha256"] and np.array_equal(k,expected["trill"])
    assert np.array_equal(keep,expected["score"]>=FROZEN["cuts"]["24/h"]) and keep.sum()==923
    return dict(exact=True,sha256=sha(s.tobytes()),accepted=int(keep.sum()))


def sound(path):
    info = sf.info(path)
    if info.frames > 2**48:
        # The empty April FLAC has the unknown-duration sentinel. Never ask
        # libsndfile to allocate that many samples or assume unknown means empty.
        sample = subprocess.run(["ffmpeg","-v","error","-i",str(path),"-t","1","-ac","1","-f","f32le","-"],
                                capture_output=True,check=True,timeout=60)
        if sample.stdout:
            raise ValueError(f"Nonempty stream without a reliable sample count: {path}")
        return np.zeros(0,np.float32)
    return find_calls.read(path)


def masked(t, intervals, seconds):
    """Contain the entire trace. Do not allow excluded tracks into neighboring features."""
    if intervals is None:
        return t
    last = 0.
    allowed = np.zeros(len(t["ev"]),bool)
    for a,b in intervals:
        if not last<=a<b<=seconds:
            raise ValueError("Intervals must be disjoint, chronological and in file bounds")
        last = b
        allowed |= np.array([max(e["start"],0.)>=a and min(e["end"],seconds)<=b for e in t["ev"]],bool)
    out = crop(t,allowed)
    out["near"] = T.setting(out["ev"],out["x"])
    return out


def describe_file(net,front,x,batch):
    if batch==4:
        return find_calls.describe_file(net,front,x)
    w = ear.whitened(x)
    ev = calls.group(hear.hear(net,front,w,batch=batch))
    if not ev:
        return None
    x = np.stack([describe.features(e,v) for e,v in zip(ev,describe.ride(w,ev))])
    return dict(ev=ev,x=x,near=T.setting(ev,x))


def file(net, front, model, recording, out, cut, intervals, batch):
    x = sound(recording)
    seconds = len(x)/SR
    if len(x) and len(x)<SR:
        raise ValueError("The detector needs at least one second of audio.")
    t = describe_file(net,front,x,batch) if len(x) else None
    t = t or dict(ev=[],x=np.empty((0,32)),near=np.empty((0,10)))
    raw = len(t["ev"])
    t = masked(t,intervals,seconds)
    s,k,keep = decide(t,model,cut) if t["ev"] else (np.array([]),np.array([],bool),np.array([],bool))
    rows = []
    for i in np.flatnonzero(keep):
        e = t["ev"][i]
        flags = []
        if intervals is None and (e["start"]<180 or e["end"]>seconds-180):
            flags.append("edge")
        if e["lines"]>=3 and e["low"]<2000:
            flags.append("low_harmonic_stack")
        rows.append((len(rows)+1,"Spectrogram 1",1,max(0.,e["start"]),min(seconds,e["end"]),
                     max(0.,e["low"]-100),min(SR/2,e["high"]+100),recording.name,"trill" if k[i] else "chirp",
                     s[i],float(e["odds"].mean()),e["lines"],"|".join(flags) or "-"))
    dst = out/(recording.name+".Table.1.selections.txt")
    tsv(dst,find_calls.COLUMNS+["Review flag"],rows)
    arrays(out/(recording.name+".npz"),score=s,trill=k,accepted=keep,
           span=np.array([(e["start"],e["end"]) for e in t["ev"]]).reshape(-1,2))
    return dict(seconds=seconds,intervals=intervals,raw=raw,eligible=len(s),accepted=len(rows),
                digest=digest(dst),unlogged=intervals is None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recordings",nargs="+",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--score",type=float,default=FROZEN["cuts"]["24/h"])
    ap.add_argument("--batch",type=int,default=8,help="8 for the historical exam. 4 for the native file CLI sensitivity.")
    ap.add_argument("--masks",type=Path,help="JSON object with filename -> [[begin_seconds,end_seconds], ...]")
    a=ap.parse_args()
    assert np.isfinite(a.score)
    files = [p for source in a.recordings for p in (sorted(source.iterdir()) if source.is_dir() else [source])
             if p.suffix.lower() in (".flac",".wav")]
    if not files or len(set(p.name for p in files))!=len(files):
        ap.error("Supply audio files with unique names.")
    mask = read(a.masks) if a.masks else {}
    if set(mask) - {p.name for p in files}:
        ap.error("A mask key does not match any input file.")
    weight, model = weights()
    net,front = ear.load(weight),ear.Front()
    result = dict(score=a.score,files={},batch=a.batch,model=FROZEN["names_sha256"],ear=FROZEN["ear_sha256"])
    for p in files:
        info = file(net,front,model,p,a.out,a.score,mask.get(p.name),a.batch)
        result["files"][p.name]=info
        save(a.out/"scan.json",result)
        torch.cuda.empty_cache()
        print(p.name,info,flush=True)


if __name__=="__main__":
    main()
