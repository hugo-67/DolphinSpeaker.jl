"""Exploratory hard subtype switch and reverse-control queues. No new model selection."""
import numpy as np
from scipy.stats import rankdata

from common import CACHE, OUT, POOLS, ROLES, SPEC, arrays, digest, hours, load, parents, save
from features import targets
from fit import roles, rate
from ranking import predictions, path, analyze, chosen
from metrics import Geometry, Ledger, contrasts, write_ledgers
import name as N


def test(pool):
    g=Geometry.from_table(parents(pool))
    p=predictions(path(pool))
    c=load(OUT/path(pool)/"calibration.npz")
    z=load(CACHE/"fits"/path(pool)/"features.npz")
    assert np.array_equal(p["uid"],z["uid"])
    group=roles(g.rec)
    ranks,keep,cuts={}, {}, {}
    routing={}
    for h,(fit,cal) in ROLES.items():
        fit_ix=np.flatnonzero(np.isin(group,list(fit)))
        fit_ix=fit_ix[targets(z["word"][fit_ix])==1]
        kind=N.logistic().fit(z["S"][fit_ix],z["word"][fit_ix]=="trill")
        ix=group==h
        cx=group==cal
        tr=kind.predict(z["S"][ix])
        cr=kind.predict(z["S"][cx])
        assert np.array_equal(tr,p["type_p"][ix]>.5)
        routing[h+"_cal"]=cr
        a,b=c[h+"_S"],c[h+"_C"]
        s,t=p["score_S"][ix],p["score_C"][ix]
        cuts[h]={}
        for m,head,select in [("R",tr,cr),("reverse",~tr,~cr)]:
            tail=np.where(head,rate(a,s,hours(cal)),rate(b,t,hours(cal)))
            score=np.where(head,s,t)
            ranks.setdefault(m,np.empty((len(g),2)))[ix]=np.c_[tail,score]
            entry=np.where(select,rankdata(-a,method="min"),rankdata(-b,method="min"))
            for n in SPEC["transfer_rates"]:
                k=int(n*hours(cal))
                depth=int(np.sort(entry)[k])-1 if k<len(a) else len(a)
                assert depth>0 and (entry<=depth).sum()<=k
                ca,cb=np.sort(a)[-depth],np.sort(b)[-depth]
                used=np.where(head,s>=ca,t>=cb)
                label=f"{m}_{n}"
                keep.setdefault(label,np.zeros(len(g),bool))[ix]=used
                cuts[h][label]=dict(depth=depth,local=ca,context=cb,slots=k,cal_count=int((entry<=depth).sum()),
                                    held=int(used.sum()))
    out=OUT/"routing"/pool
    ledger=Ledger(g)
    types=(p["type_p"]>.5).astype(int)
    points={k:ledger.evaluate(np.flatnonzero(v),types) for k,v in keep.items()}
    for m,q in ranks.items():
        o=np.lexsort((g.uid,-q[:,1],q[:,0]))
        routing[m+"_order"]=o
        for n in SPEC["pooled"]:
            points[f"{m}_{n}"]=ledger.evaluate(o[:n],types)
    for name in ("S","C","G"):
        for v in (1233,"24","28"):
            points[f"{name}_{v}"]=ledger.evaluate(chosen(p,name,v),types)
    arrays(out/"predictions.npz",uid=g.uid,**routing,**keep,**ranks)
    write_ledgers(out/"assignments.npz",points)
    save(out/"cuts.json",dict(parent=digest(OUT/path(pool)/"predictions.npz"),cuts=cuts))
    save(out/"gates.json",analyze(points,("R","reverse")))
    save(out/"paired.json",{k+"_"+v:contrasts(points[k],points[v]) for k,v in
        (("R_24","C_28"),("R_24","G_24"),("R_28","G_28"),("R_28","C_28"),("R_1233","C_1233"),
         ("R_24","reverse_24"),("R_28","reverse_28"),("R_1233","reverse_1233"))},indent=None)
    save(out/"by_date.json",{k:v.summary(detailed=True) for k,v in points.items()},indent=None)
    q={k:v.summary() for k,v in points.items()}
    save(out/"summary.json",q)
    for label in ("R_24","R_28","R_1233","reverse_24","reverse_28","reverse_1233"):
        r=q[label]
        print(pool,label,r["alerts"],r["matched"],r["found"],r["isolated10"])


if __name__=="__main__":
    for name in POOLS:
        test(name)
