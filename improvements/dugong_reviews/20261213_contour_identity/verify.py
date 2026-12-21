"""Audit reproductions by reading predictions, ranks, controls, frozen hashes and exports."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import joblib
from frozen_sources import REV, checked_file
import numpy as np
from scipy.stats import rankdata

from common import (CACHE, HERE, INV, OLD, OPEN, OUT, POOLS, ROLES, ROOT, SM, SPEC, SR, VER,
                    arrays, digest, hashes, hours, load, read, save, sha)
from ranking import path, predictions
from check_command import verify as cli_verify
from inputs import parity

DEST=OUT/"verification"


def inputs():
    m=read(OUT/"manifest.json")
    changed=[]
    for name,want in m["input_sha256"].items():
        assert digest(checked_file(name, SM))==want,name
        if not (ROOT/name).exists() or digest(ROOT/name)!=want:
            changed.append(name)
    for pool,z in m["scans"].items():
        folder=OLD/"heard"/pool
        for rec,v in z["entries"].items():
            assert digest(folder/"real"/(rec+".npz"))==v["sha256"]
        if "table_sha256" in z:
            assert digest(folder/"table.pkl")==z["table_sha256"]
            assert digest(OUT/"tracks"/(pool+".npz"))==z["snapshot_sha256"]
            for s,w in z["scores"].items():
                assert digest(folder/s)==w
    for model,info in m["ears"].items():
        assert digest(OLD/"ears"/(model+".pt"))==info["sha256"]
        if "library_sha256" in info:
            assert digest(OLD/info["args"]["library"])==info["library_sha256"]
    assert parity()==m["frozen_parity"]
    return dict(manifest=digest(OUT/"manifest.json"),source_files=len(m["input_sha256"]),
                pinned_source_commit=REV,live_source_differs=changed,
                scans=sum(v["n_scans"] for v in m["scans"].values()),frozen=m["frozen_parity"]["replay_scores_sha256"])


def independent_rate(v,q,h):
    # Direct comparisons. No sorted-tail helper or production transfer functions.
    return np.concatenate([(v[:,None]>=part).sum(0)/h for part in np.array_split(q,8)])


def check_pool(tag,full=False,model_check=True):
    root=OUT/tag
    pred=predictions(tag)
    metadata=read(root/"fits.json")
    assert metadata["manifest"]==digest(OUT/"manifest.json")
    assert metadata["calibration_sha256"]==digest(root/"calibration.npz")
    cal=load(root/"calibration.npz")
    group=np.array([INV[k]["group"] for k in pred["rec"]])
    assert len(np.unique(pred["uid"]))==len(group)
    if not full:
        for r,box in zip(pred["rec"],pred["boxes"]):
            assert r not in OPEN or box[0]>=180.
    checks=0
    folder=CACHE/"fits"/tag
    if model_check:
        z=load(folder/"features.npz")
        assert np.array_equal(z["uid"],pred["uid"])
    arms=[k.split("score_")[1] for k in pred if k.startswith("score_")]
    total=0
    for h,(fit,c) in ROLES.items():
        held=group==h
        fitting=np.isin(group,list(fit))
        sec=sum(INV[r]["frames"]/SR-(180. if r in OPEN and not full else 0.) for r in INV if INV[r]["group"]==c)
        hr=sec/3600.
        i=cal[h+"_index"]
        assert np.array_equal(i,np.flatnonzero(group==c))
        for arm in arms:
            v=cal[h+"_"+arm]
            q=pred["score_"+arm][held]
            assert np.isfinite(q).all() and np.isfinite(v).all()
            assert np.array_equal(pred["rate_"+arm][held],independent_rate(v,q,hr))
            for n in SPEC["transfer_rates"]:
                cut=int(n*hr)
                possible=v[rankdata(-v,method="max")<=cut]
                expected=q >= (np.min(possible) if len(possible) else np.inf)
                assert np.array_equal(expected,pred[f"keep_{arm}_{n}"][held])
                checks+=1
        if "S" in arms and "C" in arms:
            s,b=cal[h+"_S"],cal[h+"_C"]
            us,ub=[pred["score_"+v][held] for v in ("S","C")]
            entry=np.minimum(rankdata(-s,method="min"),rankdata(-b,method="min"))
            for n in SPEC["transfer_rates"]:
                k=int(n*hr)
                depth=int(np.sort(entry)[k])-1 if k<len(entry) else len(entry)
                p=metadata["cuts"][h][str(n)]["cuts"]["G"]
                assert p["depth"]==depth and p["calibration"]==int((entry<=depth).sum())
                expected=np.zeros(len(us),bool)
                for v,t in ((s,us),(b,ub)):
                    if depth:
                        expected|=t>=np.sort(v)[-depth]
                assert np.array_equal(pred[f"keep_G_{n}"][held],expected)
                checks+=1
        if model_check:
            for arm,info in metadata["fits"][h].items():
                dest=folder/arm/h
                assert digest(dest/"pred.npz")==info["output"] and digest(dest/"model.joblib")==info["model"]
                q=load(dest/"pred.npz")
                assert set(group[q["train"]])==set(fit)
                assert set(group[q["test"]])=={c,h}
                assert np.array_equal(q["test"],np.flatnonzero(~fitting))
                assert not set(z["rec"][q["train"]]) & set(z["rec"][q["test"]])
                mods=joblib.load(dest/"model.joblib")
                x=z[arm.removesuffix("_noPU")][q["test"]]
                assert len(mods)==6 and all(m.n_iter_==250 for m in mods)
                probs=np.mean([m.predict_proba(x)[:,1] for m in mods],0).clip(1.e-7,1.-1.e-7)
                np.testing.assert_allclose(np.log(probs/(1-probs)),q["score"],rtol=0,atol=2.e-12)
                assert np.array_equal(q["score"][group[q["test"]]==h],pred["score_"+arm][held])
                if info["pu"]:
                    labels=z["word"][q["train"]]
                    positive=np.isin(labels,("chirp","trill"))
                    assert set(labels)<=set(("","chirp","trill"))
                    p=1/(1+np.exp(-q["first"]))
                    r=np.median(p[positive])
                    assert np.isclose(r,info["marking_rate"])
                    u=p[~positive]
                    np.testing.assert_allclose(np.clip((1-r)/r*u/(1-u+1.e-9),0,1),q["share"],rtol=1.e-11)
                total+=len(mods)
    for arm in [*arms,"G"]:
        rr=pred["rate_"+arm]
        if arm=="G":
            assert np.array_equal(rr,np.minimum(pred["rate_C"],pred["rate_S"]))
            cols=[rr,-pred["score_C"],-pred["score_S"],pred["uid"]]
        else:
            cols=[rr,-pred["score_"+arm],pred["uid"]]
        wanted=sorted(range(len(rr)),key=lambda j:tuple(col[j] for col in cols))
        assert np.array_equal(pred["order_"+arm],wanted)
    return dict(rows=len(group),thresholds=checks,arms=len(arms)+1,reloaded_models=total,
                sha256=metadata["prediction_sha256"])


def checks(model_check=True):
    result={}
    for p in POOLS:
        for tag in (path(p),path(p,True),*("events/"+p+"/"+m for m in SPEC["events"]["modes"] if m!="grown")):
            result[tag]=check_pool(tag,tag.startswith("full/"),model_check)
            print("Verified",tag,result[tag]["thresholds"],"cuts",flush=True)
        if (OUT/"pilot"/p/"summary.json").exists():
            result["pilot/"+p]=check_pool("pilot/"+p,False,model_check)
    return result


def verify_switch(pool):
    """Exhaustive calibration depths, recomputed independently of the producer."""
    p=predictions(path(pool))
    r=load(OUT/"routing"/pool/"predictions.npz")
    cuts=read(OUT/"routing"/pool/"cuts.json")
    c=load(OUT/path(pool)/"calibration.npz")
    group=np.array([INV[k]["group"] for k in p["rec"]])
    assert np.array_equal(r["uid"],p["uid"])
    count=0
    for h,(_,cal) in ROLES.items():
        a,b=c[h+"_S"],c[h+"_C"]
        ix=group==h
        for branch in ("R","reverse"):
            local=r[h+"_cal"] if branch=="R" else ~r[h+"_cal"]
            head=p["type_p"][ix]>.5
            if branch=="reverse":
                head=~head
            expected=np.where(head,p["rate_S"][ix],p["rate_C"][ix])
            assert np.array_equal(expected,r[branch][ix,0])
            va=np.sort(a[local])
            vb=np.sort(b[~local])
            s,t=np.sort(a)[::-1],np.sort(b)[::-1]
            sizes=len(a)-np.searchsorted(va,s)-np.searchsorted(vb,t)
            for rate in SPEC["transfer_rates"]:
                allowed=int(rate*hours(cal))
                depth=np.flatnonzero(sizes<=allowed)[-1]+1
                key=f"{branch}_{rate}"
                assert depth==cuts["cuts"][h][key]["depth"]
                keep=np.where(head,p["score_S"][ix]>=s[depth-1],p["score_C"][ix]>=t[depth-1])
                assert np.array_equal(keep,r[key][ix])
                count+=1
    return dict(checked=count, predictions=digest(OUT/"routing"/pool/"predictions.npz"))


def stimulus():
    d=read(OUT/"injections/stimuli.json")
    n=SPEC["injections"]["pairs_per_group"]
    assert len(d)==4*n
    energy=[]
    for h in ROLES:
        subset=[r for r in d if r["group"]==h]
        assert len(subset)==n
        for r in subset:
            assert INV[r["recording"]]["group"]==h
            z=load(CACHE/"injections/stimuli"/f"{r['pair']:03}.npz")
            x,y,f=z["x"],z["signal"],z["f"]
            assert sha(x.tobytes())==r["bed_sha256"] and sha(y.tobytes())==r["target_sha256"]
            a,b=r["a"]-r["begin"],r["b"]-r["begin"]
            active=np.r_[f[:a],f[b:]]
            assert active.min()==f.min() and active.max()==f.max()
            assert (y[1,a:b]==0).all() and np.linalg.norm(y[0,a:b])>0
            e=(y.astype(float)**2).sum(1)
            energy.append(abs(1.-e[1]/e[0]))
    assert max(energy)<1.e-6
    with gzip.open(OUT/"injections/trials.tsv.gz","rt") as stream:
        trials=list(csv.DictReader(stream,delimiter="\t"))
    agg=read(OUT/"injections/summary.json")
    for p in POOLS:
        for tag,variants in agg[p].items():
            for m,results in variants.items():
                rows=[r for r in trials if r["pool"]==p and r["tag"]==tag and r["mode"]==m]
                assert len(rows)==len({v["pair"] for v in rows})==4*n
                for key in ("detected","both","bridge","merged","split","located","inside_parent"):
                    assert sum(r[key] in ("1","True") for r in rows)==results[key]
    return dict(pairs=len(d),policy_rows=len(trials),max_relative_energy_error=max(energy),
                matched_pitch_range=True,stimuli=digest(OUT/"injections/stimuli.json"))


def verify_audit(folder):
    f=OUT/folder
    answer=read(f/"judgments.json")
    h=read(f/"draw.json")
    assert answer["raw"]==digest(f/"reading.txt")
    assert h["key"]==digest(f/"private/key.json")
    assert h["frame"]==digest(f/"private/frame.tsv.gz")
    assert h["freeze"]==digest(f/"freeze.json")
    assert h["panels"]==digest(f/"private/panels.json")
    assert h["unique_panels"]==len(answer["answers"])
    assert read(f/"sheets.json")["images"]==hashes((f/"sheets").glob("*.jpg"),f)
    key=read(f/"private/key.json")
    with gzip.open(f/"private/frame.tsv.gz","rt") as st:
        table=list(csv.DictReader(st,delimiter="\t"))
    sets={r.get("name","event") for r in key}
    values=read(f/"estimates.json")
    for name in sets:
        selected=[v for v in key if v.get("name","event")==name]
        frame=[v for v in table if v.get("name","event")==name]
        assert len({v["number"] for v in selected})==len(selected)==260
        sampled={v["uid"]:v["number"] for v in selected if v["source"]=="sample"}
        assert len(sampled)==200
        assert set(sampled)=={r["uid"] for r in frame if int(r["selected"])}
        for side,dropped in (("candidate","lost"),("incumbent","new")):
            members=[r for r in frame if r["side"]!=dropped]
            true=0.
            for s in {r["stratum"] for r in members}:
                group=[r for r in members if r["stratum"]==s]
                codes=[answer["answers"][str(sampled[r["uid"]])] for r in group if r["uid"] in sampled]
                assert len(codes)==int(group[0]["n"]) and len(group)==int(group[0]["N"])
                true+=len(group)*codes.count("C")/len(codes)
            est=values if name=="event" else values["results"][name]
            assert np.isclose(true/len(members),est[side]["frac"]["clear"])
    return dict(readings=len(answer["answers"]),comparisons=len(sets),hash=digest(f/"judgments.json"))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--part",choices=("initial","models","all"),default="all")
    a=ap.parse_args()
    rec=dict(source=inputs(),injections=stimulus(),audit=verify_audit("audit"),
             route={p:verify_switch(p) for p in POOLS})
    cli_verify()
    rec["cli"]=digest(OUT/"cli/parity.json")
    if a.part in ("models","all"):
        rec["fits"]=checks()
    if a.part=="all":
        rec["fallback_audit"]=verify_audit("audit_events")
        rec["switch_audit"]=verify_audit("audit_route")
        from recount import main as recount
        recount()
        rec["raven"]=digest(OUT/"raven/recount.json")
        for p in POOLS:
            n=read(OUT/"null"/(p+".json"))
            assert set(n["scans"])=={k for k in INV if INV[k]["frames"]}
            for k,v in n["scans"].items():
                assert v==digest(CACHE/"null"/p/(k+".npz"))
        cp=subprocess.run([sys.executable,"-B","-m","unittest","-v","test_contract"],capture_output=True,text=True)
        DEST.mkdir(exist_ok=True)
        (DEST/"tests.txt").write_text(cp.stdout+cp.stderr)
        cp.check_returncode()
        rec["tests"]=digest(DEST/"tests.txt")
    save(DEST/(a.part+".json"),rec)


if __name__=="__main__":
    main()
