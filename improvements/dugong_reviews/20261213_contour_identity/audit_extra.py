"""Independent draws for a 6,166-event comparison, linked pauses and 24 optional examples."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import html
import os

import numpy as np
from scipy.signal import stft
import soundfile as sf

from common import (CACHE, DT, INV, KINDS, OUT, POOLS, SR, arrays, digest, hashes, load,
                    parents, read, save, tsv)
from audit_pairs import context_plot, lock, sheets, unlocked, waveforms, paired
from sampling import CFG, cells, panel, strata
from ranking import path, predictions
from surrogates import null_events
from segments import retrieve
import data
import decode

os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mpl"))
from matplotlib import pyplot as plt

ROOT = OUT/"audit_events"
P = POOLS[0]
F = OUT/"fallback"/P/"conservative"
BOUNDARY = OUT/"boundaries"
PACK = OUT/"review24"


def uncertainty(k, box, probability):
    a,b,lo,hi = box
    return "edge_stack" if (a<10 or b>INV[k]["frames"]/SR-10 or lo<1400) else (
           "uncertain" if .35<=probability<=.65 else "rest")


def draw_event(p,t,part):
    frozen = F/"predictions.npz"
    A = OUT/"events"/P/"conservative"
    paths = [frozen,F/"assignments.npz",A/"predictions.npz",A/"equal.npz",OUT/path(P)/"predictions.npz",
             OUT/"partition"/P/"conservative.npz",OUT/"partition"/P/"equal_conservative.npz"]
    prior = ROOT/"freeze.json"
    if prior.exists():
        assert read(prior)["sources"] == hashes(paths,OUT)
    else:
        save(prior,dict(sources=hashes(paths,OUT),n=6166,controls=[25,35],real=[50,50,100],
             comparison="conservative with and without archived backup"))
    z = load(frozen)
    n = len(z["primary"])
    base = predictions("events/"+P+"/conservative")
    assert np.array_equal(z["uid"][:n],part.g.uid[z["primary"]])
    here = np.zeros(len(z["uid"]),bool)
    here[z["slots"]]=True
    sides = np.where(np.arange(len(here))>=n,"new",np.where(here,"shared","lost"))
    choices,items=[],[]
    for j,(k,b) in enumerate(zip(z["rec"],z["boxes"])):
        near = any(r["start"]<b[1]+.25 and r["end"]>b[0]-.25 for r in data.annotations().get(k,[]))
        tp = base["type_p"][z["primary"][j]] if j<n else 1.
        choices.append((str(int(near)),uncertainty(k,b,tp),"top" if j<1233 else "tail"))
        e = dict(start=b[0],end=b[1],low=b[2],high=b[3],freq=b[2:].mean())
        if j<n:
            ev = part.g.ev[z["primary"][j]]
            e.update(freq=ev["freq"],low=ev["low"],high=ev["high"])
        items.append(panel(k,e,"real"))
    rng = np.random.default_rng(CFG["seed"]+600)
    frame=[]
    for side in ("new","lost","shared"):
        for j,key,count,m,use in cells(np.flatnonzero(sides==side),choices,CFG[side],rng):
            frame.append(dict(j=j,uid=z["uid"][j],parent=z["pid"][j],recording=z["rec"][j],side=side,
                  stratum=side+"/"+key,proximity=int(choices[j][0]),priority=choices[j][1],score_band=choices[j][2],
                  N=count,n=m,pi=m/count,selected=use))
    drawn = [v for v in frame if v["selected"]]
    assert len(drawn)==200
    group = [(dict(v,source="sample"),items[v["j"]]) for v in drawn]
    occupied = {a["parent"] for a in drawn}
    annotated = [j for j,w in enumerate(t["word"]) if w in KINDS and t["pid"][j] not in occupied]
    for j in rng.choice(annotated,25,replace=False):
        group.append((dict(source="marked",j=j),panel(t["rec"][j],t["ev"][j],"real")))
    null = sorted(null_events(P),key=lambda q:-decode.confidence(q[1]))
    noise = [panel(k,e,"scrambled") for k,e in null[:len(null)//2]]
    def coords(d):
        return np.log([max(.01,d["end"]-d["start"]),d["freq"]]) / [.6,.3]
    cand = np.stack([coords(d) for d in noise])
    for ix in rng.choice(200,35,replace=False):
        dist = np.sum((cand-coords(group[ix][1]))**2,1)
        j = int(dist.argmin())
        cand[j] = np.inf
        group.append((dict(source="scrambled",j=j,matched_to=ix),noise[j]))
    rng.shuffle(group)
    key=[dict(v,number=i) for i,(v,w) in enumerate(group)]
    panels=[dict(w,number=i) for i,(v,w) in enumerate(group)]
    assert len(panels)==260
    f=ROOT/"private"
    tsv(f/"frame.tsv.gz",list(frame[0]),(list(r.values()) for r in frame))
    save(f/"key.json",key,indent=None)
    save(f/"panels.json",panels,indent=None)
    save(ROOT/"draw.json",dict(unique_panels=len(panels),freeze=digest(prior),frame=digest(f/"frame.tsv.gz"),
            key=digest(f/"key.json"),panels=digest(f/"panels.json"),added=int((sides=="new").sum()),
            removed=int((sides=="lost").sum()),shared=int((sides=="shared").sum())))


def draw_boundaries(p,t,part):
    """60 targeted parents. Compare timing of cuts, with A/B presentation randomized."""
    rng = np.random.default_rng(CFG["seed"]+609)
    other = retrieve(P,t,"equal_conservative")
    assert np.array_equal(part.owner,other.owner)
    c = load(OUT/"events"/P/"conservative"/"equal.npz")["C_3452__matched"]
    whole = load(OUT/"events"/P/"grown"/"equal.npz")["C_3452__matched"]
    gains = set(part.owner[c[(c>=0)&(whole<0)]])
    several = np.flatnonzero(np.bincount(part.owner)>1)
    included = set(part.owner[predictions("events/"+P+"/conservative")["order_C"][:3452]])
    near, free = [],[]
    special = []
    for j in several:
        a = part.ab[part.owner==j][1:,0]
        b = other.ab[other.owner==j][1:,0]
        if j not in included or np.all(a==b):
            continue
        if j in gains:
            special.append(j)
        else:
            e = t["ev"][j]
            at = any(r["start"]<e["end"]+.25 and r["end"]>e["start"]-.25 for r in data.annotations().get(t["rec"][j],[]))
            (near if at else free).append(j)
    k = min(24,len(special))
    m = min((60-k)//2,len(near))
    picked = [(v,j) for v,ids,num in (("gain",special,k),("near",near,m),("free",free,60-k-m))
              for j in rng.choice(ids,num,replace=False)]
    rng.shuffle(picked)
    key,panels = [],[]
    for i,(tag,j) in enumerate(picked):
        chosen = rng.integers(2)
        e = t["ev"][j]
        cuts = [u.ab[u.owner==j][1:,0]*DT+e["start"] for u in (part,other)]
        key.append(dict(number=i,source=tag,j=j,uid=t["pid"][j],conservative="AB"[chosen],
                        a=cuts[chosen],b=cuts[1-chosen],selected_siblings=int(np.isin(np.flatnonzero(part.owner==j),
                             load(OUT/"events"/P/"conservative"/"equal.npz")["C_3452__selected"]).sum())))
        panels.append(dict(panel(t["rec"][j],e,"real"),number=i))
    save(BOUNDARY/"private/key.json",key)
    save(BOUNDARY/"private/panels.json",panels)
    save(BOUNDARY/"draw.json",dict(unique_panels=len(panels),key=digest(BOUNDARY/"private/key.json"),
                                  panels=digest(BOUNDARY/"private/panels.json")))


def optional(p,t):
    rng = np.random.default_rng(424111)
    rows = []
    def add(j,k,tag,a,b):
        rows.append(dict(number=len(rows)+1,parent=j,recording=k,reason=tag,begin=a,end=b))
    def take(which,n,name):
        ids = [i for i in np.flatnonzero(which) if i not in [r["parent"] for r in rows]]
        for j in rng.choice(ids,n,replace=False):
            e=t["ev"][j]
            add(j,t["rec"][j],name,e["start"],e["end"])
    x,y = p["keep_G_24"],p["keep_C_28"]
    take(x&~y,3,"G only")
    take(y&~x,3,"C only")
    take((x|y)&(np.abs(p["type_p"]-.5)<=.15),6,"uncertain subtype")
    key = "D1_120426/20260414_050000.flac"
    mid=p["boxes"][:,:2].mean(1)
    take((t["rec"]==key)&(mid>=375)&(mid<825)&(x|y),6,"unmarked bout")
    eligible=sorted(k for k in INV if INV[k]["frames"]>6*SR)
    w=np.array([INV[k]["frames"] for k in eligible],float)
    for k in rng.choice(eligible,6,p=w/w.sum()):
        j=rng.uniform(2.,INV[k]["frames"]/SR-2.)
        add(-1,k,"random time",j-.5,j+.5)
    assert len(rows)==CFG["optional"]
    def clip(r):
        half=max(.5,.7*(r["end"]-r["begin"]))
        mid=(r["begin"]+r["end"])*.5
        y=data.read(r["recording"],mid-half-1,2*(half+1))
        name=f"{r['number']:02}"
        sf.write(PACK/(name+".wav"),.8*y/max(np.max(np.abs(y)),1.e-7),SR,subtype="PCM_16")
        return y
    PACK.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as v:
        sounds=list(v.map(clip,rows))
    fig,axes=plt.subplots(6,4,figsize=(14,13))
    for ax,z,r in zip(axes.flat,sounds,rows):
        context_plot(ax,dict(wave=z))
        ax.set_title(f"{r['number']:02}  ·  {r['reason']}  ·  {len(z)/SR:.1f} s",fontsize=8)
    fig.tight_layout()
    fig.savefig(PACK/"examples.jpg",dpi=100,pil_kwargs={"quality":92})
    plt.close(fig)
    tsv(PACK/"examples.tsv",list(rows[0]),(list(v.values()) for v in rows))
    content = ["<!doctype html><meta charset=utf-8><title>April listening examples</title>",
        "<style>body{max-width:1100px;margin:3em auto;font:16px system-ui;color:#142934;background:#f6f6f2}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1em}article{padding:1em;background:white}audio,img{width:100%}</style>",
        "<h1>April listening examples</h1><p>24 diagnostic examples outside the probability audit. No response required. Each clip has 1 s of context on either side and independent peak normalization. Turn down the volume before playing.</p>",
        "<p>The full-width image shows each clip from 0.3 to 13.5 kHz, low to high. G and C denote union at 24/h and context at 28/h. The number links each spectrogram to its player.</p><img src='examples.jpg' alt='Spectrograms 1 to 24'><main>"]
    for r in rows:
        j=r["number"]
        content.append(f"""<article><strong>{j:02} · {html.escape(r['reason'])}</strong><p>{r['recording'].split('/')[1]}<br>{r['begin']:.3f} – {r['end']:.3f} s</p><audio controls preload="none" src="{j:02}.wav"></audio></article>""")
    (PACK/"index.html").write_text("\n".join(content+["</main>"])+"\n")


def boundary_image(i,key,panels):
    fig,axes=plt.subplots(5,3,figsize=(16,12.6))
    for j,ax in enumerate(axes.flat,i):
        p = panels[j]
        e = key[j]
        item = load(CACHE/BOUNDARY.name/"waves"/f"{j:04}.npz")
        from blind import close_up
        close_up(ax,item,j)
        for name,y,col in (("a",.84,"#36ebfb"),("b",.16,"#fff092")):
            for cut in e[name]:
                u=(cut-(p["start"]+p["end"])/2+float(item["half"]))*1000
                ax.axvline(u,ymin=y-.14,ymax=y+.14,color=col,lw=1.6)
            ax.text(.01,y,name.upper(),transform=ax.transAxes,color=col,weight="bold",fontsize=10,va="center")
        ax.set_title(str(j),fontsize=10)
    fig.tight_layout()
    path=BOUNDARY/"sheets"/f"{i:04}.jpg"
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path,dpi=90,pil_kwargs={"quality":94,"subsampling":0})
    plt.close(fig)
    return path


def boundary_count():
    inputs=read(BOUNDARY/"draw.json")
    assert digest(BOUNDARY/"private/key.json")==inputs["key"]
    answers="".join((BOUNDARY/"reading.txt").read_text().split())
    # First letter = preferred cut timing A/B, both plausible T, neither N or unknown U.
    # Second = evidence of two distinct voices D, continuous/duplicate risk C, unclear U.
    assert len(answers)==120 and set(answers[::2])<=set("ABTNU") and set(answers[1::2])<=set("DCU")
    published=BOUNDARY/"judgments.json"
    evidence=dict(answers=answers,sheets=digest(BOUNDARY/"sheets.json"))
    if published.exists():
        assert read(published)==evidence
    else:
        save(published,evidence)
    d=read(BOUNDARY/"private/key.json")
    report={}
    for group in ("all","gain","near","free","multiple"):
        cut,distinct=Counter(),Counter()
        for e,j,k in zip(d,answers[::2],answers[1::2],strict=True):
            if group!=e["source"] and group!="all" and not (group=="multiple" and e["selected_siblings"]>1):
                continue
            cut[("conservative" if j==e["conservative"] else "uniform") if j in "AB" else j]+=1
            distinct[k]+=1
        report[group]=dict(preferred=cut,distinct=distinct)
    save(BOUNDARY/"results.json",report)
    print(report)


def extra(which):
    if which in ("extra","extra-draw"):
        assert not (ROOT/"judgments.json").exists()
        p,t=predictions(path(P)),parents(P)
        part=retrieve(P,t,"conservative")
        draw_event(p,t,part)
        draw_boundaries(p,t,part)
        optional(p,t)
    if which in ("extra","extra-waves"):
        waveforms(ROOT)
        waveforms(BOUNDARY)
    if which in ("extra","extra-sheets"):
        sheets(ROOT)
        key=read(BOUNDARY/"private/key.json")
        panels=read(BOUNDARY/"private/panels.json")
        pictures=[boundary_image(i,key,panels) for i in range(0,len(key),15)]
        save(BOUNDARY/"sheets.json",hashes(pictures,BOUNDARY))
    if which=="extra-lock":
        lock(ROOT)
    if which=="extra-count":
        q=unlocked(ROOT)
        d=read(ROOT/"draw.json")
        assert digest(ROOT/"private/frame.tsv.gz")==d["frame"]
        stats=paired([v for v in q if v["source"]=="sample"],d,np.random.default_rng(3687))
        stats["controls"]={k:dict(Counter(v["judgment"] for v in q if v["source"]==k)) for k in ("marked","scrambled")}
        save(ROOT/"estimates.json",stats)
        print(stats)
        boundary_count()
