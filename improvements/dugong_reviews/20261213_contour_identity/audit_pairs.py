"""Blind images, a locked set of answers, then a probability-weighted paired audit."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import multiprocessing
import os
import time

import numpy as np
from scipy.signal import stft

from common import (CACHE, HERE, INV, OUT, SPEC, SR, arrays, digest, hashes, load, read, save, sha, source_id, tsv)
from sampling import CFG, NAMES, ROOT, draw, freeze

os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mpl"))
import blind

GRID = 25
CODES = {"C":"clear","P":"possible","O":"other_tonal","H":"speech_handling","N":"no_call","U":"unresolved"}


def waveforms(folder=ROOT):
    """Same whitened input as SM blind.cut, exactly the same sign flips as both null scans."""
    meta = read(folder/"draw.json")
    path = folder/"private/panels.json"
    assert meta["panels"]==digest(path)
    items = read(path)
    byrec = defaultdict(list)
    for v in items:
        byrec[v["recording"]].append(v)
    target = CACHE/folder.name/"waves"
    now = time.monotonic()
    for j,(rec,group) in enumerate(sorted(byrec.items())):
        files = [target/f"{i['number']:04}.npz" for i in group]
        if all(p.exists() for p in files):
            if all(load(p)["draw"].item()==meta["panels"] for p in files):
                continue
        blind.cut(rec,group)
        for q,p in zip(group,files):
            arrays(p,draw=meta["panels"],wave=q.pop("wave"),half=q["half"],low=q["low"],high=q["high"],freq=q["freq"])
        print(f"{j+1}/{len(byrec)} files {time.monotonic()-now:.1f}s",flush=True)


def context_plot(ax,i):
    f,t,z = stft(i["wave"],SR,nperseg=768,noverlap=640,boundary=None,padded=False)
    keep = (f>=300)&(f<=13500)
    p = np.abs(z[keep])**2
    power = 10*np.log10(p/np.maximum(np.median(p,axis=1,keepdims=True),1.e-16)+1.e-9)
    ax.imshow(power,origin="lower",aspect="auto",cmap="magma",vmin=1,vmax=20,interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])


def render(args):
    folder,first,total = args
    try:
        from matplotlib import pyplot as plt
        import matplotlib.gridspec as gridspec
        canvas = plt.figure(figsize=(15.2,14.1),dpi=86)
        layout = gridspec.GridSpec(5,5,figure=canvas,left=.027,right=.993,top=.98,bottom=.01,hspace=.25,wspace=.17)
        for i in range(first,min(first+GRID,total)):
            j = i-first
            grid = layout[j//5,j%5].subgridspec(2,1,height_ratios=(4,1),hspace=.16)
            ax = canvas.add_subplot(grid[0])
            context = canvas.add_subplot(grid[1])
            info = load(CACHE/folder.name/"waves"/f"{i:04}.npz")
            blind.close_up(ax,info,i)
            context_plot(context,info)
        path = folder/"sheets"/f"{first:04}.jpg"
        path.parent.mkdir(exist_ok=True,parents=True)
        canvas.savefig(path,dpi=86,pil_kwargs={"quality":92,"subsampling":0})
        plt.close(canvas)
        return path
    except Exception as exc:
        from run import incident
        incident(f"audit image {first}",exc)
        raise


def sheets(folder=ROOT):
    total = read(folder/"draw.json")["unique_panels"]
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as pool:
        paths = list(pool.map(render,[(folder,j,total) for j in range(0,total,GRID)]))
    save(folder/"sheets.json",dict(images=hashes(paths,folder),draw=digest(folder/"draw.json")))


def lock(folder=ROOT):
    checks = read(folder/"sheets.json")
    assert checks["draw"]==digest(folder/"draw.json")
    assert checks["images"]==hashes((folder/"sheets").glob("*.jpg"),folder)
    n = read(folder/"draw.json")["unique_panels"]
    labels = {}
    for row in (folder/"reading.txt").read_text().splitlines():
        start,*parts = row.split()
        assert int(start)==len(labels)
        codes = "".join(parts)
        assert len(codes)==min(n-len(labels),GRID)
        for code in codes:
            assert code in CODES
            labels[str(len(labels))] = code
    assert len(labels)==n
    saved = dict(reader="single AI, blind images only, no independent expert validation",
                 raw=digest(folder/"reading.txt"),sheets=digest(folder/"sheets.json"),codes=CODES,answers=labels)
    path = folder/"judgments.json"
    if path.exists():
        assert saved==read(path), "Use a new version for changed judgments"
    else:
        save(path,saved)
    print("Locked",n,"judgments",digest(path))


def unlocked(folder=ROOT):
    j = read(folder/"judgments.json")
    assert j["raw"]==digest(folder/"reading.txt") and j["sheets"]==digest(folder/"sheets.json")
    key_path = folder/"private/key.json"
    assert digest(key_path)==read(folder/"draw.json")["key"]
    return [dict(r,judgment=j["answers"][str(r["number"])]) for r in read(key_path)]


def interval(x):
    return np.nanquantile(x,SPEC["bootstrap"]["quantiles"],axis=0).tolist()


def paired(sample,ref,rng):
    weights = np.array([1./r["pi"] for r in sample])
    records = np.array([r["recording"] for r in sample])
    side = np.array([r["side"] for r in sample])
    code = np.array([r["judgment"] for r in sample])
    nrep = SPEC["bootstrap"]["replicates"]
    keys = sorted(INV)
    mult = rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=nrep)
    mult = mult[:,np.searchsorted(keys,records)]
    out,params = {},{}
    for label,ok,expected in (("candidate",side!="lost",ref["added"]+ref["shared"]),
                             ("incumbent",side!="new",ref["removed"]+ref["shared"])):
        w = weights * ok
        assert np.isclose(w.sum(),expected)
        frac = {v:float(w[code==k].sum()/expected) for k,v in CODES.items()}
        assert np.isclose(sum(frac.values()),1.)
        boot = mult*w[None,:]
        mass = boot.sum(1)
        boot = np.divide(boot,mass[:,None],out=np.full(boot.shape,np.nan),where=mass[:,None]>0)
        params[label] = dict(w=w/expected,boot=boot)
        out[label] = dict(alerts=expected,read=int(ok.sum()),frac=frac,
                          clear_90=interval(boot @ (code=="C")),
                          clear_possible=frac["clear"]+frac["possible"],
                          effective_n=expected**2/np.sum(w*w),sample_recordings=len(set(records[ok])))
    d = params["candidate"]["w"]-params["incumbent"]["w"]
    b = params["candidate"]["boot"]-params["incumbent"]["boot"]
    out["paired"] = {}
    for label,keys in (("clear","C"),("clear_possible","CP")):
        y = np.isin(code,list(keys)).astype(float)
        delta = float(d@y)
        boot = b@y
        variance = 0.
        for cell in {r["stratum"] for r in sample}:
            ix = np.array([r["stratum"]==cell for r in sample])
            r = sample[np.flatnonzero(ix)[0]]
            n,N = r["n"],r["N"]
            assert n==ix.sum()
            if n==N:
                continue
            s2 = y[ix].var(ddof=1) if n>1 else .25*N/(N-1)
            variance += d[ix].sum()**2*(1.-n/N)*s2/n
        err = 1.64485362695147*np.sqrt(variance)
        out["paired"][label] = dict(change=delta,recording_90=interval(boot),
            valid=int(np.isfinite(boot).sum()),design_90=[delta-err,delta+err])
    out["lower_margin_pass"] = bool(out["paired"]["clear"]["recording_90"][0] > CFG["lower_paired_clear_margin"])
    out["by_membership"] = {}
    for k in ("shared","new","lost"):
        selected = side==k
        if not selected.any():
            continue
        w = weights*selected
        out["by_membership"][k] = dict(n=int(selected.sum()),N=round(w.sum()),raw=dict(Counter(code[selected])),
                        weighted={v:float(w[code==c].sum()/w.sum()) for c,v in CODES.items()})
    return out


def count():
    freeze()
    answers = unlocked()
    meta = read(ROOT/"draw.json")
    assert meta["frame"]==digest(ROOT/"private/frame.tsv.gz")
    with gzip.open(ROOT/"private/frame.tsv.gz","rt") as f:
        frame = list(csv.DictReader(f,delimiter="\t"))
    ref = read(ROOT/"freeze.json")["comparisons"]
    values = {}
    for i,name in enumerate(NAMES):
        group = [r for r in answers if r["name"]==name]
        sample = [r for r in group if r["source"]=="sample"]
        assert len(group)==260 and len(sample)==200 and len({r["number"] for r in group})==260
        assert {r["uid"] for r in sample}=={r["uid"] for r in frame if r["name"]==name and int(r["selected"])}
        counts=paired(sample,ref[name],np.random.default_rng(CFG["seed"]+500+i))
        counts["controls"] = {s:dict(Counter(r["judgment"] for r in group if r["source"]==s))
                              for s in ("marked","scrambled")}
        assert sum(counts["controls"]["marked"].values())==25
        assert sum(counts["controls"]["scrambled"].values())==35
        values[name] = counts
        print(name,counts["candidate"]["frac"]["clear"],counts["incumbent"]["frac"]["clear"],
              counts["paired"]["clear"],counts["controls"])
    save(ROOT/"estimates.json",dict(judgments=digest(ROOT/"judgments.json"),results=values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part",choices=("freeze","draw","waves","sheets","lock","count","prepare","extra",
                    "extra-draw","extra-waves","extra-sheets","extra-lock","extra-count"),
                    default="prepare")
    a = ap.parse_args()
    if a.part.startswith("extra"):
        from audit_extra import extra
        return extra(a.part)
    if a.part=="prepare":
        freeze()
        draw()
        waveforms()
        sheets()
    else:
        dict(freeze=freeze,draw=draw,waves=waveforms,sheets=sheets,lock=lock,count=count)[a.part]()


if __name__=="__main__":
    main()
