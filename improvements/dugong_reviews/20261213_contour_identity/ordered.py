"""Cheap section 6 probes. Retain the primary physical model as a parity control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import warnings

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

from common import (CACHE, DT, HERE, HOP, KINDS, OLD, OUT, POOLS, ROLES, SPEC, SR, arrays,
                    digest, hours, load, parents, read, save, sha, source_id)
from features import neighbors, targets, words
from fit import forest, order, pu_model, rate, roles, run_fit, transfer
from metrics import BY, REF, Geometry, Ledger, counts, write_ledgers
from ranking import path, predictions
import describe
import name as N

os.environ.setdefault("MPLCONFIGDIR", str(CACHE/"mpl"))
import atlas

BASE=OUT/"pilot"


def bins(e,v,uid):
    frame,f=describe.contour(e)
    assert len(frame)==len(v)
    curve=np.log2(f)
    y=np.c_[curve-curve.mean(),np.gradient(curve)/DT if len(curve)>1 else np.zeros(1),
            np.log1p(v.astype(float)**2)]
    n=len(y)
    # Piecewise-constant integral, so even short traces give eight finite bins.
    grid=np.linspace(0,n,9)
    cumulative=np.r_[np.zeros((1,y.shape[1])),np.cumsum(y,0)]
    values=np.stack([np.interp(grid,np.arange(n+1),u) for u in cumulative.T],1)
    x=8*np.diff(values,axis=0)/n
    draw=np.random.default_rng(int(sha(uid.encode())[:16],16)).permutation(8)
    return x.ravel(),x[draw].ravel()


def atlas_fit(x):
    """Fit the old physical mixture on clear *fit-side* rows only, with 24 fixed components."""
    col=[describe.NAMES.index(k) for k in atlas.USE]
    length=np.rint(2**x[:,0]/(DT*1000))
    clear=((x[:,describe.NAMES.index("odds_mean")]*np.minimum(1,length/8)>=1) |
          ((x[:,describe.NAMES.index("log_score")]>np.log(40))&(length>=24)))
    assert clear.sum()>100
    normal=QuantileTransformer(output_distribution="normal",n_quantiles=min(300,int(clear.sum())),subsample=None)
    z=normal.fit_transform(x[clear][:,col]).clip(-3,3)*list(atlas.USE.values())
    model=GaussianMixture(24,covariance_type="diag",reg_covar=.1,n_init=2,random_state=0).fit(z)
    return col,normal,model


def atlas_apply(model,x):
    col,norm,mix=model
    z=norm.transform(x[:,col]).clip(-3,3)*list(atlas.USE.values())
    return mix.predict_proba(z),mix.score_samples(z)


def mix_feature(model,x,concat):
    posterior,_=atlas_apply(model,x)
    return np.c_[x,posterior] if concat else posterior


def atlas_job(task):
    pool,h=task
    try:
        return mix_fit(pool,h)
    except Exception as exc:
        from run import incident
        incident(f"nested atlas {pool} {h}",exc)
        raise


def mix_fit(pool,h):
    folder=CACHE/"fits/pilot"/pool
    z=load(folder/"features.npz")
    x,g,w,rec=(z[k] for k in ("S","group","word","rec"))
    fit,cal=ROLES[h]
    ix=np.flatnonzero(np.isin(g,list(fit)))
    ix=ix[targets(w[ix])>=0]
    y=targets(w[ix])
    test=np.flatnonzero((g==h)|(g==cal))
    report={}
    for arm,combo in (("atlas",False),("S_atlas",True)):
        out=folder/arm/h
        src=source_id(folder/"features.npz",HERE/"ordered.py",HERE/"fit.py",HERE/"PILOT.md")
        receipt=out/"receipt.json"
        if receipt.exists() and read(receipt)["input"]==src:
            report[arm]=read(receipt)
            continue
        def train(q,label,weight,bags):
            # Deduplicate the PU shares before fitting the unsupervised transform.
            # The first two calls operate on inner training rows only.
            a=atlas_fit(np.unique(q,axis=0))
            return a,forest(mix_feature(a,q,combo),label,weight,bags)
        def apply(models,q):
            return N.apply(models[1],mix_feature(models[0],q,combo))
        with threadpool_limits(limits=1):
            models,note,extra=pu_model(x[ix],y,rec[ix],g[ix],train=train,predict=apply)
            s=apply(models,x[test])
            post,ll=atlas_apply(models[0],x[test])
        arrays(out/"pred.npz",train=ix,test=test,score=s,**extra)
        joblib.dump(models,out/"model.joblib",compress=2)
        if not combo:
            arrays(BASE/pool/f"mix_{h}.npz",test=test,posterior=post.astype(np.float32),likelihood=ll)
        note.update(input=src,fit=fit,held=h,calibration=cal,model=digest(out/"model.joblib"),output=digest(out/"pred.npz"))
        save(receipt,note)
        report[arm]=note
        print(pool,h,arm,flush=True)
    return h,report


def atlas_scores(pool,workers):
    folder=CACHE/"fits/pilot"/pool
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("fork")) as executor:
        report=dict(executor.map(atlas_job,[(pool,h) for h in ROLES]))
    z=load(folder/"features.npz")
    g=z["group"]
    scores,rates,keep,cuts,archive={},{},{},{},{}
    for h,(_,cal) in ROLES.items():
        a,b={},{}
        for arm in ("atlas","S_atlas"):
            v=load(folder/arm/h/"pred.npz")
            a[arm]=v["score"][g[v["test"]]==cal]
            b[arm]=v["score"][g[v["test"]]==h]
            archive[f"{h}_{arm}"]=a[arm]
        ra,choose,cuts[h]=transfer(a,b,hours(cal),combine=False)
        for src,target in ((b,scores),(ra,rates),(choose,keep)):
            for arm,v in src.items():
                target.setdefault(arm,np.empty(len(g),dtype=v.dtype))[g==h]=v
    out=BASE/pool/"mixture"
    orders={a:order(a,scores,rates,z["uid"]) for a in scores}
    arrays(out/"predictions.npz",uid=z["uid"],**{"order_"+a:v for a,v in orders.items()},
           **{"rate_"+a:v for a,v in rates.items()},**{"score_"+a:v for a,v in scores.items()},
           **{"keep_"+a:v for a,v in keep.items()})
    arrays(out/"calibration.npz",**archive)
    save(out/"fits.json",dict(cuts=cuts,fits=report,prediction_sha256=digest(out/"predictions.npz")))
    return orders,keep


def regular(pool,workers):
    t=parents(pool)
    g=Geometry.from_table(t)
    w=words(g.rec,g.ev)
    own=t["x"]
    both=np.c_[own,neighbors(g,own)]
    arr=np.array([bins(e,v,k) for e,v,k in zip(t["ev"],t["env"],t["pid"])]).astype(np.float32)
    assert np.isfinite(arr).all()
    a,b=arr[:,0],arr[:,1]
    np.testing.assert_allclose(a.reshape(len(g),8,-1).sum(1),b.reshape(len(g),8,-1).sum(1),atol=.001)
    f=dict(S=own,C=both,ordered=np.c_[own[:,:2],a],permuted=np.c_[own[:,:2],b],
           S_bins=np.c_[own,a],S_perm=np.c_[own,b],C_bins=np.c_[both,a],C_perm=np.c_[both,b])
    arrays(BASE/pool/"bins.npz",ordered=a,permuted=b,uid=g.uid)
    orders,keep,kind=run_fit("pilot/"+pool,g,f,w,workers=workers)
    standard=predictions(path(pool))
    test=predictions("pilot/"+pool)
    for k in ("S","C"):
        assert np.array_equal(test["score_"+k],standard["score_"+k])
        assert np.array_equal(orders[k],standard["order_"+k])
    more,extra=atlas_scores(pool,workers)
    orders.update(more)
    keep.update(extra)
    ledger=Ledger(g)
    pts={}
    for arm,o in orders.items():
        for n in SPEC["pooled"]:
            pts[f"{arm}_{n}"]=ledger.evaluate(o[:n],kind)
    for k,m in keep.items():
        pts[k]=ledger.evaluate(np.flatnonzero(m),kind)
    write_ledgers(BASE/pool/"assignments.npz",pts)
    s={k:q.summary() for k,q in pts.items()}
    save(BASE/pool/"summary.json",s)
    for k in orders:
        print(pool,k,"1233",s[k+"_1233"]["matched"],"24",s[k+"_24"]["alerts"],s[k+"_24"]["found"],
              "28",s[k+"_28"]["alerts"],s[k+"_28"]["found"],flush=True)


def representatives(t,w):
    # At most one row per reference, matched to the track with greatest occupancy.
    best={}
    for i in np.flatnonzero(np.isin(w,KINDS)):
        f,c=describe.contour(t["ev"][i])
        tt=f*HOP/SR
        for j in BY[t["rec"][i]]:
            r=REF[j]
            if r["disposition"]!=w[i]:
                continue
            edge=.15*(r["high_hz"]-r["low_hz"])+100
            coverage=((tt>=r["start_sample"]/SR-.02)&(tt<=r["stop_sample"]/SR+.02)&
                      (c>=r["low_hz"]-edge)&(c<=r["high_hz"]+edge)).mean()
            if coverage>=.5 and (j not in best or coverage>best[j][0]):
                best[j]=(coverage,i)
    return np.unique([x[1] for x in best.values()])


def few(pool):
    t=parents(pool)
    g=Geometry.from_table(t)
    f=load(CACHE/"fits/pilot"/pool/"features.npz")
    w=f["word"]
    group=f["group"]
    primary=predictions(path(pool))
    assert np.array_equal(g.uid,primary["uid"])
    reps=representatives(t,w)
    draws={}
    matrices={k:f[k] for k in ("S","ordered","permuted","S_bins","S_perm")}
    matrices["simple"]=np.c_[f["S"][:,:2],f["C"][:,33]]
    names=[*matrices,"atlas","S_atlas"]
    allscores,allrates={},{}
    for h,(fit,cal) in ROLES.items():
        fit_ids=np.flatnonzero(np.isin(group,list(fit)))
        eligible=reps[np.isin(group[reps],list(fit))]
        uid={k:eligible[w[eligible]==k] for k in KINDS}
        atom=atlas_fit(f["S"][fit_ids])
        post,_=atlas_apply(atom,f["S"])
        x=dict(matrices,atlas=post,S_atlas=np.c_[f["S"],post])
        transform={k: QuantileTransformer(n_quantiles=300,output_distribution="normal",subsample=None).fit(
                    v[fit_ids]).transform(v).clip(-3,3) for k,v in x.items()}
        print(pool,h,"fit representatives",[len(q) for q in uid.values()],flush=True)
        for size in (3,10,30,"all"):
            for seed in range(1 if size=="all" else 8):
                rng=np.random.default_rng(2000+seed)
                selected={k:rng.permutation(v)[:None if size=="all" else size] for k,v in uid.items()}
                if size!="all":
                    assert all(len(v)==size for v in selected.values())
                unassigned=np.setdiff1d(fit_ids,np.concatenate(list(selected.values())))
                bg=rng.choice(unassigned,min(4000,len(unassigned)),replace=False)
                for k,q in {**selected,"background":bg}.items():
                    draws[f"{h}_{size}_{seed}_{k}"]=q
                for name,z in transform.items():
                    estimate=np.full(len(group),-np.inf)
                    for k,ix in selected.items():
                        m=LinearDiscriminantAnalysis(solver="lsqr",shrinkage=.3,priors=(.9,.1))
                        m.fit(np.r_[z[ix],z[bg]],np.r_[np.ones(len(ix)),np.zeros(len(bg))])
                        estimate=np.maximum(estimate,m.decision_function(z))
                    token=f"{name}_{size}_{seed}"
                    allscores.setdefault(token,np.zeros(len(g)))[group==h]=estimate[group==h]
                    allrates.setdefault(token,np.zeros(len(g)))[group==h]=rate(estimate[group==cal],estimate[group==h],hours(cal))
    dest=BASE/pool/"few"
    arrays(dest/"draws.npz",**draws)
    arrays(dest/"scores.npz",**allscores)
    arrays(dest/"rates.npz",**allrates)
    ledger=Ledger(g)
    rows,summary={},{}
    for key,a in allscores.items():
        ix=order(key,allscores,allrates,g.uid)
        rows[key]=ledger.evaluate(ix[:1233]).summary()
    for name in names:
        summary[name]={}
        for size in (3,10,30,"all"):
            q=[rows[f"{name}_{size}_{seed}"] for seed in range(1 if size=="all" else 8)]
            summary[name][str(size)]={m:dict(mean=np.mean([v[m] for v in q],axis=0),
                      total_range=[f([sum(v[m]) for v in q]) for f in (min,max)]) for m in ("found","matched","time50","joint")}
        print(pool,name,[sum(summary[name][s]["matched"]["mean"]) for s in ("3","10","30","all")],flush=True)
    save(dest/"results.json",rows)
    save(dest/"summary.json",summary)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--part",choices=("regular","few","both"),default="both")
    ap.add_argument("--workers",type=int,default=5)
    a=ap.parse_args()
    assert (OUT/"audit/estimates.json").exists()
    for p in POOLS:
        if a.part!="few":
            regular(p,a.workers)
        if a.part!="regular":
            few(p)


if __name__=="__main__":
    main()
