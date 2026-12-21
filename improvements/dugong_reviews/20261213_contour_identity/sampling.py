"""Probability design. Array indices are assigned before the sampling key and never used as scores."""
from collections import Counter,defaultdict
import numpy as np

from common import (CACHE, INV, OPEN, OUT, POOLS, SPEC, SR, arrays, digest, load, parents, read, save, tsv)
import data
from ranking import path, predictions
from surrogates import null_events
import decode

ROOT = OUT/"audit"
NAMES = ("broad_G","short_G","broad_S","short_S","exploratory_G28")
COMPARE = (("G_24","C_28"),("G_1233","C_1233"),("S_24","C_28"),("S_1233","C_1233"),("G_28","C_28"))
CFG = SPEC["audit"]
CATEGORIES = ("new","lost","shared")


def mask(p,key):
    arm, value = key.split("_")
    if value=="1233":
        keep = np.zeros(len(p["uid"]),bool)
        keep[p["order_"+arm][:1233]] = True
        return keep
    return p["keep_"+key]


def freeze():
    source = OUT/path(POOLS[0])
    predictions(path(POOLS[0]))
    target = ROOT/"freeze.json"
    p = predictions(path(POOLS[0]))
    heads = {}
    total = {}
    for name,(a,b) in zip(NAMES,COMPARE):
        x,y = mask(p,a),mask(p,b)
        heads[name] = dict(new=a,old=b,added=int((x&~y).sum()),removed=int((y&~x).sum()),shared=int((x&y).sum()))
        total[name+"_new"],total[name+"_incumbent"] = p["uid"][x],p["uid"][y]
    if target.exists():
        saved = read(target)
        assert saved["source"]==digest(source/"predictions.npz")
        assert saved["members"]==digest(ROOT/"members.npz") and saved["design"]==digest(ROOT.parents[1]/"AUDIT.md")
        return
    arrays(ROOT/"members.npz",**total)
    save(target,dict(source=digest(source/"predictions.npz"),protocol=digest(ROOT.parents[1]/"spec.json"),
                     design=digest(ROOT.parents[1]/"AUDIT.md"),members=digest(ROOT/"members.npz"),
                     primary=POOLS[0],comparisons=heads))


def allocate(pop,n):
    """Positive inclusion in every final stratum."""
    sizes = np.array(pop,int)
    assert len(sizes)<=n<=sizes.sum() and min(sizes)>=1
    remain = sizes-1
    slots = n-len(sizes)
    if not slots:
        return np.ones(len(sizes),int)
    share = slots*remain/remain.sum()
    x = np.floor(share).astype(int)
    spare = slots-int(x.sum())
    x[np.argsort(-(share-x),kind="stable")[:spare]]+=1
    assert x.sum()==slots and np.all(x<=remain)
    return x+1


def quota(parts):
    q = {k:min(CFG[k],len(parts[k])) for k in CATEGORIES}
    spare = sum(CFG[k]-q[k] for k in q)
    for k in ("shared","new","lost"):
        add = min(spare,len(parts[k])-q[k])
        q[k]+=add
        spare-=add
    assert spare==0
    return q


def strata(p,t):
    edge = set(OPEN)
    for d in {k.split("/")[0] for k in INV}:
        edge.add(max(k for k in INV if k.startswith(d+"/") and INV[k]["frames"]))
    attrs = []
    for i,(k,e) in enumerate(zip(t["rec"],t["ev"])):
        rows = data.annotations().get(k,[])
        near = any(r["start"]<e["end"]+.25 and r["end"]>e["start"]-.25 for r in rows)
        concern = ((k in edge and (e["start"]<600 or e["end"]>INV[k]["frames"]/SR-600))
                   or (e["lines"]>=3 and e["low"]<2000))
        # The frozen subtype head's ambiguity is a proxy, not a new cluster label.
        priority = "edge_stack" if concern else ("uncertain" if .35<=p["type_p"][i]<=.65 else "rest")
        attrs.append((str(int(near)),priority))
    return attrs


def cells(members,choices,n,rng):
    if not len(members):
        return []
    for depth in range(3,-1,-1):
        buckets = defaultdict(list)
        for j in members:
            buckets["/".join(choices[j][:depth]) or "all"].append(int(j))
        if len(buckets)<=n:
            break
    groups = sorted(buckets)
    ns = allocate([len(buckets[q]) for q in groups],n)
    frame = []
    for key,m in zip(groups, ns):
        rows = buckets[key]
        selected = set(rng.choice(rows,size=m,replace=False))
        for j in rows:
            frame.append((j,key,len(rows),int(m),int(j in selected)))
    return frame


def real_sample(name,compare,p,attrs,rng):
    a,b = compare
    x,y = mask(p,a),mask(p,b)
    parts = dict(new=np.flatnonzero(x&~y),lost=np.flatnonzero(y&~x),shared=np.flatnonzero(x&y))
    q = quota(parts)
    ra,rb = [np.argsort(p["order_"+s.split("_")[0]])+1 for s in (a,b)]
    r = np.minimum(ra,rb)
    choices = [(*att,"top" if k <= (500 if "short" in name else 1233) else "tail") for att,k in zip(attrs,r)]
    frame = []
    for side,ix in parts.items():
        for j,key,n,m,use in cells(ix,choices,q[side],rng):
            frame.append(dict(name=name,j=j,uid=str(p["uid"][j]),recording=str(p["rec"][j]),side=side,
                 stratum=side+"/"+key,proximity=int(attrs[j][0]),priority=attrs[j][1],score_band=choices[j][2],
                 N=n,n=m,pi=m/n,selected=use))
    assert sum(v["selected"] for v in frame)==200
    assert len(frame)==int((x|y).sum())
    assert all(0<r["pi"]<=1 for r in frame)
    for side,ids in parts.items():
        assert np.isclose(sum(1/v["pi"] for v in frame if v["side"]==side and v["selected"]),len(ids))
    return frame


def panel(k,e,tag):
    return dict(recording=str(k),tag=tag,start=e["start"],end=e["end"],low=e["low"],high=e["high"],
                freq=float(np.median(e["freq"])))


def draw():
    freeze()
    assert not (ROOT/"judgments.json").exists(), "Frozen reading exists. Use a fresh directory."
    pool = POOLS[0]
    t = parents(pool)
    p = predictions(path(pool))
    assert np.array_equal(p["uid"],t["pid"])
    attrs = strata(p,t)
    frames = {}
    samples = {}
    used = set()
    for i,(name,pair) in enumerate(zip(NAMES,COMPARE)):
        rng = np.random.default_rng(CFG["seed"]+i)
        frame = real_sample(name,pair,p,attrs,rng)
        frames[name] = frame
        samples[name] = [v for v in frame if v["selected"]]
        used.update(v["j"] for v in samples[name])
    marked = [i for i,w in enumerate(t["word"]) if w in data.KINDS and i not in used]
    null = sorted(null_events(pool),key=lambda v:-decode.confidence(v[1]))
    null = null[:len(null)//2]
    def z(e):
        return np.log([max(.01,e["end"]-e["start"]),np.median(e["freq"])]) / [.6,.3]
    null_z = np.stack([z(e) for k,e in null])
    catalog = {}
    key = []
    for i,name in enumerate(NAMES):
        rng = np.random.default_rng(CFG["seed"]+100+i)
        real = samples[name]
        for r in real:
            j = r["j"]
            catalog[f"r{j}"] = panel(t["rec"][j],t["ev"][j],"real")
            key.append(dict(r,source="sample",token=f"r{j}"))
        for j in rng.choice(marked,CFG["marked_controls"],replace=False):
            catalog[f"r{j}"] = panel(t["rec"][j],t["ev"][j],"real")
            key.append(dict(name=name,j=int(j),source="marked",token=f"r{j}"))
        available = np.ones(len(null),bool)
        for index in rng.choice(len(real),CFG["scrambled_controls"],replace=False):
            r = real[index]
            cost = np.sum((null_z-z(t["ev"][r["j"]]))**2,1)
            j = int(np.where(available,cost,np.inf).argmin())
            available[j] = False
            rec,e = null[j]
            catalog[f"n{j}"] = panel(rec,e,"scrambled")
            key.append(dict(name=name,j=j,source="scrambled",token=f"n{j}",matched_to=r["uid"],distance=cost[j]))
    assert len(key)==len(NAMES)*260
    order = np.random.default_rng(CFG["seed"]+317).permutation(sorted(catalog)).tolist()
    lookup = {s:i for i,s in enumerate(order)}
    items = [dict(catalog[s],number=i) for i,s in enumerate(order)]
    for v in key:
        v["number"] = lookup[v["token"]]
    fields = list(next(iter(frames.values()))[0])
    private = ROOT/"private"
    tsv(private/"frame.tsv.gz",fields,([v[k] for k in fields] for f in frames.values() for v in f))
    save(private/"key.json",key,indent=None)
    save(private/"panels.json",items,indent=None)
    save(ROOT/"draw.json",dict(unique_panels=len(items),comparisons=len(NAMES),panel_appearances=len(key),
         freeze=digest(ROOT/"freeze.json"),frame=digest(private/"frame.tsv.gz"),
         key=digest(private/"key.json"),panels=digest(private/"panels.json")))
    print("Probability draws frozen.",len(items),"unique images in",len(NAMES),"comparisons.")
