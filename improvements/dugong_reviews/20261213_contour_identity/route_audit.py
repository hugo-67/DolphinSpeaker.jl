"""Separate, blinded confirmation attempt on the two exploratory operating points."""
import argparse
from collections import Counter

import numpy as np

from common import HERE, KINDS, OUT, POOLS, arrays, digest, hashes, load, parents, read, save, tsv
from audit_pairs import lock, paired, sheets, unlocked, waveforms
from sampling import CFG, mask, panel, real_sample, strata
from ranking import path, predictions
from surrogates import null_events
import decode

ROOT=OUT/"audit_route"
PAIRS=dict(short=("R_1233","C_1233"),broad=("R_28","C_28"))
SEED=940741


def inputs(pool):
    t=parents(pool)
    z=predictions(path(pool))
    v=load(OUT/"routing"/pool/"predictions.npz")
    assert np.array_equal(z["uid"],v["uid"]) and np.array_equal(t["pid"],z["uid"])
    z["order_R"],z["keep_R_28"]=v["R_order"],v["R_28"]
    return t,z


def freeze():
    files=[HERE/"ROUTE_AUDIT.md",HERE/"AUDIT.md",HERE/"DIAGNOSTICS.md",OUT/"audit/judgments.json"]
    profile={}
    members={}
    for p in POOLS:
        files.extend([OUT/"routing"/p/"predictions.npz",OUT/path(p)/"predictions.npz",OUT/"null"/(p+".json")])
        t,z=inputs(p)
        for arm,(a,b) in PAIRS.items():
            name=p+"_"+arm
            x,y=mask(z,a),mask(z,b)
            profile[name]=dict(new=a,old=b,added=int((x&~y).sum()),removed=int((y&~x).sum()),shared=int((x&y).sum()))
            members[name+"_candidate"],members[name+"_incumbent"]=z["uid"][x],z["uid"][y]
    record=ROOT/"freeze.json"
    if record.exists():
        f=read(record)
        assert f["sources"]==hashes(files,HERE) and f["members"]==digest(ROOT/"members.npz")
        assert profile==f["comparisons"]
    else:
        arrays(ROOT/"members.npz",**members)
        save(record,dict(seed=SEED,comparisons=profile,sources=hashes(files,HERE),members=digest(ROOT/"members.npz")))


def draw():
    freeze()
    assert not (ROOT/"judgments.json").exists()
    key,items,frames=[],{},[]
    for n,p in enumerate(POOLS):
        t,z=inputs(p)
        attrs=strata(z,t)
        null=sorted(null_events(p),key=lambda v:-decode.confidence(v[1]))
        null=null[:len(null)//2]
        def coord(e):
            return np.log([max(.01,e["end"]-e["start"]),np.median(e["freq"])])/[.6,.3]
        points=np.stack([coord(e) for k,e in null])
        eligible=set(np.flatnonzero(np.isin(t["word"],KINDS)))
        parts={}
        for i,(k,pair) in enumerate(PAIRS.items()):
            name=p+"_"+k
            frame=real_sample(name,pair,z,attrs,np.random.default_rng(SEED+100*n+i))
            frames.extend(frame)
            parts[name]=[r for r in frame if r["selected"]]
            eligible.difference_update(v["j"] for v in parts[name])
        for i,(name,sel) in enumerate(parts.items()):
            rng=np.random.default_rng(SEED+200+100*n+i)
            for row in sel:
                j=row["j"]
                token=p+f"/r{j}"
                items[token]=panel(t["rec"][j],t["ev"][j],"real")
                key.append(dict(row,source="sample",token=token))
            for j in rng.choice(sorted(eligible),25,replace=False):
                token=p+f"/r{j}"
                items[token]=panel(t["rec"][j],t["ev"][j],"real")
                key.append(dict(name=name,j=j,source="marked",token=token))
            available=np.ones(len(points),bool)
            for irow in rng.choice(len(sel),35,replace=False):
                which=sel[irow]
                dist=np.sum((points-coord(t["ev"][which["j"]]))**2,1)
                j=int(np.argmin(np.where(available,dist,np.inf)))
                available[j]=False
                token=p+f"/n{j}"
                k,e=null[j]
                items[token]=panel(k,e,"scrambled")
                key.append(dict(name=name,j=j,source="scrambled",token=token,matched_to=which["uid"],distance=dist[j]))
    order=np.random.default_rng(SEED+1070).permutation(sorted(items)).tolist()
    ids={k:i for i,k in enumerate(order)}
    panels=[dict(items[k],number=i) for i,k in enumerate(order)]
    for v in key:
        v["number"]=ids[v["token"]]
    assert len(key)==1040
    private=ROOT/"private"
    tsv(private/"frame.tsv.gz",list(frames[0]),(list(v.values()) for v in frames))
    save(private/"key.json",key,indent=None)
    save(private/"panels.json",panels,indent=None)
    save(ROOT/"draw.json",dict(unique_panels=len(items),comparisons=4,panel_appearances=len(key),
         freeze=digest(ROOT/"freeze.json"),frame=digest(private/"frame.tsv.gz"),
         key=digest(private/"key.json"),panels=digest(private/"panels.json")))
    print(len(items),"panels frozen")


def count():
    freeze()
    ans=unlocked(ROOT)
    ref=read(ROOT/"freeze.json")["comparisons"]
    out={}
    for i,name in enumerate(sorted(ref)):
        group=[v for v in ans if v["name"]==name]
        assert len({v["number"] for v in group})==260
        sample=[v for v in group if v["source"]=="sample"]
        value=paired(sample,ref[name],np.random.default_rng(SEED+2000+i))
        value["controls"]={k:dict(Counter(v["judgment"] for v in group if v["source"]==k)) for k in ("marked","scrambled")}
        out[name]=value
        print(name,value["candidate"]["frac"]["clear"],value["incumbent"]["frac"]["clear"],
              value["paired"]["clear"],value["controls"])
    def lookup(rows):
        return {v["uid"]:v["judgment"] for v in rows if v["source"]=="sample"}
    first,second=lookup(unlocked()),lookup(ans)
    shared=sorted(set(first)&set(second))
    repeat=Counter(first[k]+second[k] for k in shared)
    save(ROOT/"estimates.json",dict(judgments=digest(ROOT/"judgments.json"),results=out,
         repeated=dict(n=len(shared),confusion=dict(repeat),same=sum(first[k]==second[k] for k in shared),
                       same_clear=sum((first[k]=="C")== (second[k]=="C") for k in shared))))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--part",choices=("draw","waves","sheets","lock","count","prepare"),default="prepare")
    which=ap.parse_args().part
    if which in ("draw","prepare"):
        draw()
    if which in ("waves","prepare"):
        waveforms(ROOT)
    if which in ("sheets","prepare"):
        sheets(ROOT)
    if which=="lock":
        lock(ROOT)
    if which=="count":
        count()


if __name__=="__main__":
    main()
