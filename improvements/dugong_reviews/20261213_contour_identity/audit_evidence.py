"""What kind of ambiguity is left? Descriptive analysis only, never training on the reading."""
from collections import Counter,defaultdict
import csv
import gzip

import numpy as np
from scipy.stats import rankdata

from common import (OLD, OUT, POOLS, SPEC, arrays, digest, load, parents, read, save, tsv)
from audit_pairs import CODES, unlocked
from ranking import predictions, path
from sampling import ROOT, NAMES, COMPARE, mask


def sample():
    """Independent strata draws may select an item more than once. Its judgment is shared."""
    labels = unlocked()
    actual = {}
    controls = {}
    for r in labels:
        if r["source"]=="sample":
            j=r["j"]
            assert actual.get(j,r["judgment"])==r["judgment"]
            actual[j]=r["judgment"]
        else:
            controls[r["number"]]=(r["source"],r["judgment"])
    metadata=read(ROOT/"draw.json")
    f=ROOT/"private/frame.tsv.gz"
    assert metadata["frame"]==digest(f)
    pop=defaultdict(lambda:1.)
    panel={}
    with gzip.open(f,"rt") as stream:
        for r in csv.DictReader(stream,delimiter="\t"):
            j=int(r["j"])
            pop[j]*=1-float(r["pi"])
            panel[j]=r
    ix=np.array(sorted(actual))
    w=np.array([1/(1-pop[j]) for j in ix])
    said=np.array([actual[i] for i in ix])
    c={k:dict(Counter(v for s,v in controls.values() if s==k)) for k in ("marked","scrambled")}
    return ix, w, said, c, np.array(sorted(pop)),np.array([int(panel[j]["proximity"]) for j in ix])


def ci(a):
    return np.nanquantile(a,[.05,.95]).tolist()


def fraction(w,y):
    return {desc:float(w[y==k].sum()/w.sum()) for k,desc in CODES.items()}


def sep(value,y,w,draws,rec,other):
    """Weighted common-language effect size with paired recording resampling."""
    ip=(y=="C")
    im=(y==other)
    a,b=value[ip,None],value[im]
    pair=((a>b)+.5*(a==b))*w[ip,None]*w[im]
    idx=np.unique(rec,return_inverse=True)[1]
    num=np.zeros((idx.max()+1,)*2)
    np.add.at(num,(idx[ip,None],idx[im]),pair)
    nom=w[ip].sum()*w[im].sum()
    boot=(draws@num*draws).sum(1)
    denom=(draws[:,idx[ip]]@w[ip])*(draws[:,idx[im]]@w[im])
    return dict(auc=num.sum()/nom,recording_90=ci(np.divide(boot,denom,out=np.full_like(boot,np.nan),where=denom>0)))


def main():
    ix,w,y,controls,pop,near=sample()
    p=POOLS[0]
    t=parents(p)
    assert np.array_equal(t["pid"],predictions(path(p))["uid"])
    n=SPEC["bootstrap"]["replicates"]
    rec=t["rec"][ix]
    files,ri=np.unique(rec,return_inverse=True)
    rng=np.random.default_rng(409)
    draws=rng.multinomial(len(files),np.full(len(files),1/len(files)),size=n)
    legacy=load(OLD/"heard"/p/"kinds.npz")
    kind=np.zeros(len(t["rec"]),int)
    kind[legacy["index"]]=legacy["kind"]
    cluster=kind[ix]
    x=t["x"][ix]
    z=predictions(path(p))
    profiles={}
    names=sorted(set(k for ab in COMPARE for k in ab))
    for name in names:
        eligible=mask(z,name)
        take=eligible[ix]
        assert set(np.flatnonzero(eligible))<=set(pop)
        q=w*take
        wrap=draws[:,ri]*q[None,:]
        boot=wrap@(y=="C")/wrap.sum(1)
        k=t["word"][ix]
        frac=fraction(q,y)
        auto=(near>0)|(y=="C")
        profiles[name]=dict(size=int(eligible.sum()),unique=int(take.sum()),expanded_size=q.sum(),
              ratio=frac,HT_clear=q[y=="C"].sum()/eligible.sum(),clear_90=ci(boot),
              auto_proximity_counterfactual=float(q[auto].sum()/q.sum()),
              marked_fraction=float(q[np.isin(k,["chirp","trill"])].sum()/q.sum()),
              active_legacy_family2=float(q[cluster==2].sum()/q.sum()),
              clear_near=float(q[(near>0)&(y=="C")].sum()/q[near>0].sum()),
              clear_distant=float(q[(near==0)&(y=="C")].sum()/q[near==0].sum()))
    desc={}
    families={}
    for code,desc_name in CODES.items():
        choose=y==code
        vals=x[choose]
        desc[desc_name]=dict(n=int(choose.sum()),files=len(set(rec[choose])),median_duration_ms=np.median(2**vals[:,0]),
             median_pitch=np.median(2**vals[:,1]),median_pitch_span_oct=np.median(vals[:,3]-vals[:,2]),
             median_db=np.median(vals[:,12]),target_marked=int(np.isin(t["word"][ix[choose]],["chirp","trill"]).sum()))
    for f in range(25):
        hit=cluster==f
        families[f]=dict(n=int(hit.sum()),files=len(set(rec[hit])),judgments=dict(Counter(y[hit])),
             other_files=len(set(rec[hit & (y=="O")])),population=int((kind==f).sum()))
    measures={"pitch_span":x[:,3]-x[:,2],"bend_rate":x[:,10],"mean_db":x[:,12],"steady":x[:,22],
              "log_duration":-x[:,0],"absolute_pitch":-x[:,1]}
    for tag in (path(p),"pilot/"+p,"pilot/"+p+"/mixture"):
        if not (OUT/tag/"fits.json").exists():
            continue
        m=predictions(tag)
        assert np.array_equal(m["uid"],t["pid"])
        for key in m:
            if key.startswith("order_"):
                a=key[6:]
                measures[a]=-np.argsort(m[key])[ix]
    diagnostics={name:{c:sep(v,y,w,draws,rec,c) for c in ("O","P","N","H")} for name,v in measures.items()}
    tsv(ROOT/"diagnostic_rows.tsv",["row","parent","inclusion","code","near","old_atlas"],
        ((i,t["pid"][i],1/wi,yi,m,f) for i,wi,yi,m,f in zip(ix,w,y,near,cluster)))
    save(ROOT/"diagnostics.json",dict(frozen=digest(ROOT/"judgments.json"),union_population=len(pop),observed=len(ix),
            read=desc,controls=controls,pooled=profiles,old_full_data_families=families,
            atlas_sha256=digest(OLD/"heard"/p/"kinds.npz"),descriptive_auc=diagnostics))
    print("Union",len(pop),len(ix),"controls",controls)
    for label in names:
        a=profiles[label]
        print(label,a["size"],a["unique"],round(a["ratio"]["clear"],3),np.round(a["clear_90"],3),
              round(a["auto_proximity_counterfactual"],3))
    for m,v in diagnostics.items():
        print(m,*[round(a["auc"],3) for a in v.values()])


if __name__=="__main__":
    main()
