"""One listening parent, one disjoint partition per policy. Preserve true support for coverage."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import numpy as np
import torch

from common import (AC, CACHE, DT, HERE, HOP, INV, OPEN, OUT, POOLS, SM, SPEC, SR,
                    arrays, by_file, digest, load, parents, read, save, source_id)
from metrics import Geometry, KIND, Ledger, counts, write_ledgers
from projection import energy_rows, line
import data
import describe
import ear
import partition as P

MODES = tuple(SPEC["events"]["modes"])
EQUAL = {"equal":"valley", "equal_conservative":"conservative"}
assert P.DT == DT and P.EDGE == SPEC["events"]["pad_s"] and P.MINIMUM == SPEC["events"]["min_s"]


def bounds(u, e, mode, cuts=None):
    if mode == "core":
        i,j = e["core"]
        first = e["frame"][0]
        return [(int(e["frame"][i]-first),int(e["frame"][j-1]-first)+1)]
    if mode in ("grown","padded"):
        return [(0,u.length)]
    raw = EQUAL.get(mode, mode)
    if cuts is None:
        cuts = P.valleys(u, raw == "conservative")
    if mode in EQUAL:
        cuts = np.rint(np.linspace(0,u.length,len(cuts)+2)[1:-1]).astype(int)
    return list(zip([0,*cuts],[*cuts,u.length]))


def box(u, a, b, mode, seconds, floor=0.):
    lo, hi = u.f[a:b].min(), u.f[a:b].max()
    margin = max(150., .08*np.median(u.f[a:b]))
    start, end = u.t0+a*DT, u.t0+b*DT
    if mode not in ("core","grown"):
        pad = max(P.EDGE, .5*(P.MINIMUM-(end-start)))
        start -= pad if a == 0 else 0.
        end += pad if b == u.length else 0.
    return [max(floor,start), min(seconds,end), max(0.,lo-margin), min(SR/2,hi+margin)]


def support(e, a, b):
    """Indices into the *observed* samples. Never invent a point at a cut or pad."""
    left, right = e["frame"][0]+a, e["frame"][0]+b
    i,j = np.searchsorted(e["frame"], [left,right])
    assert i<j
    return int(i), int(j)


def piece(e, i, j, is_core=False):
    if i==0 and j==len(e["frame"]):
        return e
    r = {k:e[k][i:j] for k in ("frame","freq","odds","slope")}
    f = r["frame"]
    score, lines = 0., 0
    for m in [e,*e["others"]]:
        active = (m["frame"]>=f[0]) & (m["frame"]<=f[-1])
        if active.any():
            # Allocate the parent's line evidence by the share of positive
            # log odds inside each disjoint piece. End extensions add no votes.
            v = np.maximum(0.,m["odds"].astype(float))
            s = m.get("line_score",m["score"])
            score += s*v[active].sum()/max(v.sum(),1.e-8)
            lines += 1
    return dict(r, start=float((f[0]-.5)*DT), end=float((f[-1]+.5)*DT), low=float(r["freq"].min()),
                high=float(r["freq"].max()), lines=lines, score=max(score, 1.e-6),
                harmonic=e["harmonic"], core=(0,len(f)))


@dataclass
class Partition:
    g: Geometry
    owner: np.ndarray
    ab: np.ndarray
    ij: np.ndarray


def geometry(pool, t, spec):
    parent = spec["owner"]
    uid = np.array([f"{t['pid'][p]}:{a}-{b}" for p,(a,b) in zip(parent,spec["ab"])])
    ev = [piece(t["ev"][p],i,j) for p,(i,j) in zip(parent, spec["ij"])]
    g = Geometry(t["rec"][parent],t["pid"][parent],uid,spec["boxes"],ev)
    assert np.all(g.boxes[1:,0][np.diff(parent)==0] >= g.boxes[:-1,1][np.diff(parent)==0]-1.e-10)
    return Partition(g,parent,spec["ab"],spec["ij"])


def paths(pool, mode):
    return OUT/"partition"/pool/(mode+".npz")


def retrieve(pool, t, mode):
    z = load(paths(pool,mode))
    assert np.array_equal(t["pid"],z.pop("parent_ids"))
    return geometry(pool,t,z)


def split(pool):
    t = parents(pool)
    energy,_ = energy_rows(pool,t)
    stage = {m:dict(owner=[],ab=[],ij=[],boxes=[]) for m in MODES}
    for i, (r,e,v) in enumerate(zip(t["rec"],t["ev"],energy,strict=True)):
        u = line(i,e,v)
        cuts = {"valley":P.valleys(u,False),"conservative":P.valleys(u,True)}
        for m in MODES:
            pairs = bounds(u,e,m,cuts.get(EQUAL.get(m,m)))
            if m == "conservative":
                assert max(b-a for a,b in pairs) >= .4*u.length
            for a,b in pairs:
                z = stage[m]
                z["owner"].append(i)
                z["ab"].append([a,b])
                z["ij"].append(support(e,a,b))
                z["boxes"].append(box(u,a,b,m,INV[r]["frames"]/SR,
                                      SPEC["opening_seconds"] if r in OPEN else 0.))
    outputs, summary, receipts = {}, {}, {}
    for m, d in stage.items():
        p = paths(pool,m)
        arrays(p, parent_ids=t["pid"], **d)
        part = retrieve(pool,t,m)
        g = part.g
        if m == "grown":
            expected = Geometry.from_table(t).boxes[:,:2].copy()
            # A final frame can be centred at EOF. Review scores keep the
            # historical frame clock. No exported event extends past the PCM.
            expected[:,1] = np.minimum(expected[:,1], [INV[k]["frames"]/SR for k in g.rec])
            np.testing.assert_allclose(g.boxes[:,:2], expected, atol=1e-9, rtol=0)
        if m in EQUAL:
            assert stage[m]["owner"] == stage[EQUAL[m]]["owner"]
        ledger = Ledger(g)
        ix = np.arange(len(g))
        out = ledger.evaluate(ix)
        tally = np.bincount(part.owner)
        r = out.summary()
        r.update(trill_only_max=int(ledger.evaluate(ix,ref_filter=KIND==1).hit["matched"].sum()),
                 split_parents=int((tally>1).sum()), pieces=sorted(Counter(map(int,tally)).items()))
        arrays(p.with_name(m+"_edges.npz"), **ledger.edges())
        receipts[m] = digest(p)
        outputs[m] = out
        summary[m] = r
        print(pool,m,len(g),r["matched"],r["time50"],r["found"],"T-only",r["trill_only_max"],flush=True)
    folder = OUT/"partition"/pool
    write_ledgers(folder/"assignments.npz",outputs)
    save(folder/"ceiling.json",summary)
    save(folder/"lineage.json",dict(policy_hashes=receipts,projection=digest(OUT/"projection"/(pool+".npz")),
         code=source_id(HERE/"segments.py",AC/"partition.py"),core_offsets="observed indices",ab="interpolated grid"))


def targets():
    """Collect every distinct child support. Reuse parent features only on identical support."""
    result = {}
    tables = [parents(pool) for pool in POOLS]
    for p,pool in enumerate(POOLS):
        t = tables[p]
        cases = set()
        for m in MODES:
            z = load(paths(pool,m))
            for u,(i,j) in zip(z["owner"],z["ij"]):
                if i or j != len(t["ev"][u]["frame"]):
                    cases.add((int(u),int(i),int(j)))
        for u,i,j in sorted(cases):
            r = t["rec"][u]
            result.setdefault(str(r),[]).append(((p,u,i,j),piece(t["ev"][u],i,j)))
    return tables, result


def recompute():
    """Exact complex seven-ratio rides, including phase, on changed supports only."""
    tables, cases = targets()
    artifacts = [paths(p,m) for p in POOLS for m in MODES]
    key = source_id(*artifacts,HERE/"segments.py",SM/"describe.py",SM/"ear.py",SM/"voice.py")
    pending, starts = [], time.monotonic()
    def dest(r):
        return CACHE/"rides"/(r+".npz")
    for r in sorted(cases):
        path = dest(r)
        if path.exists():
            with np.load(path) as z:
                if z["source"].item() == key:
                    continue
        pending.append(r)
    with ThreadPoolExecutor(3) as readers:
        jobs = {r:readers.submit(data.read,r) for r in pending[:3]}
        for j,r in enumerate(pending):
            if j+3 < len(pending):
                nxt = pending[j+3]
                jobs[nxt] = readers.submit(data.read,nxt)
            x = jobs.pop(r).result()
            assert len(x) == INV[r]["frames"]
            w = ear.whitened(x)
            del x
            ids, events = zip(*cases[r])
            check = []
            for p,t in enumerate(tables):
                parent = np.flatnonzero(t["rec"]==r)
                if len(parent):
                    check.append((p,parent[0]))
            all_ev = list(events)+[tables[p]["ev"][u] for p,u in check]
            env = describe.ride(w,all_ev)
            del w
            torch.cuda.empty_cache()
            feats = np.stack([describe.features(e,v) for e,v in zip(all_ev,env)])
            assert np.isfinite(feats).all()
            diff = feats[len(events):] - np.stack([tables[p]["x"][u] for p,u in check])
            arrays(dest(r),source=key, ids=ids, x=feats[:len(events)], diff=diff,
                   z=np.concatenate(env[:len(events)]), offset=np.cumsum([0,*map(len,env[:len(events)])]))
            print(f"{j+1}/{len(pending)} {r} {len(events)} projections {time.monotonic()-starts:.1f}s "
                  f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    output, validation, inputs = [],[],{}
    for r in sorted(cases):
        z = load(dest(r))
        inputs[r] = digest(dest(r))
        validation.append(z["diff"])
        output.extend(zip(z["ids"],z["x"]))
    delta = np.abs(np.concatenate(validation))
    for p,pool in enumerate(POOLS):
        idx, x = zip(*[(row[1:],val) for row,val in output if row[0]==p])
        path = OUT/"partition"/pool/"rides.npz"
        arrays(path,ij=idx,x=x)
        save(path.with_suffix(".json"),dict(sources=inputs,source=key,output=digest(path),pool=pool,changed=len(idx),
             parent_parity_both_ears=dict(count=len(delta),max_abs=delta.max(),p99=np.quantile(delta,.99),
                                          max_by_feature=dict(zip(describe.NAMES,delta.max(0))))))


def descriptions(t, pool, part):
    p = OUT/"partition"/pool/"rides.npz"
    assert digest(p) == read(p.with_suffix(".json"))["output"]
    z = load(p)
    ix = {tuple(u):v for u,v in zip(z["ij"],z["x"])}
    out = t["x"][part.owner].copy()
    for row,(u,(i,j)) in enumerate(zip(part.owner,part.ij)):
        if i or j!=len(t["ev"][u]["frame"]):
            out[row] = ix[u,i,j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part",choices=("ceiling","rides","both"),default="both")
    a = ap.parse_args()
    if a.part != "rides":
        for pool in POOLS:
            split(pool)
    if a.part != "ceiling":
        recompute()


if __name__ == "__main__":
    main()
