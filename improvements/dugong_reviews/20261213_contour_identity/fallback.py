"""Refit the archived wide local overlay with PU weights. No reuse of evaluation labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import joblib
from numba import njit
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common import (AC, CACHE, HERE, INV, KINDS, OPEN, OUT, POOLS, ROLES, SPEC, SR, VER, arrays, day,
                    digest, hours, load, parents, read, save, source_id, tsv)
from fit import pu_model, rate
from metrics import BY, KIND, TRUTH, Geometry, Ledger, contrasts, counts, overlap, write_ledgers
from ranking import predictions, path
from segments import retrieve

ARCH = VER/"artifacts"
SRC = AC/"results/candidates.json"
META = read(SRC)
FOLDER = OUT/"fallback"
STASH = CACHE/"fallback"


def cache(h,k):
    return AC/"cache/events"/h/(k+".npz")


def ancestry(h):
    fit,cal = ROLES[h]
    records = META["roles"][h]
    model = ARCH/"generators"/fit
    desc = read(model/"model.json")
    assert digest(model/"base.pt") == desc["weight_sha256"]
    assert all(set(v) <= set(fit) for v in desc["lineage"].values())
    assert all(INV[k]["group"] in fit for k in desc["training_inventory"])
    verifiers = {}
    for floor in ("0.05","0.075"):
        d = ARCH/"verifiers/box-only"/("floor-"+floor)/h
        v = read(d/"fit.json")
        assert set(v["fitting"]) == set(fit) and v["calibration"] == cal and v["evaluation"] == h
        assert all(set(x) <= set(fit) for x in v["learned_groups"].values())
        assert all(INV[k]["group"] in fit for k in v["source_recordings"])
        assert all(x != y and {x,y} == set(fit) for x,y in v["cross_generators"].items())
        assert not v["review_overlay_sha256"]
        for arm in read(d/"models.json")["arms"].values():
            if arm["path"]:
                assert digest(d/arm["path"]) == arm["sha256"]
        verifiers[floor] = dict(fit=digest(d/"fit.json"),models=digest(d/"models.json"),
                                groups=v["learned_groups"],cross=v["cross_generators"])
    sources = {i["key"]:i for i in META["files"] if i["group"]==h}
    assert set(records) == set(sources)
    checked = {}
    for k,role in records.items():
        group = INV[k]["group"]
        assert group == (h if role=="held" else cal) and group not in fit
        manifest = sources[k]
        assert digest(cache(h,k)) == manifest["output"]
        src = manifest["sources"]
        proposal = model/"proposals"/group/(k+".npz")
        assert digest(proposal) == src["proposals"] and read(proposal.with_suffix(".input.json")) == INV[k]
        assembly = ARCH/"assembly_20261210/acoustics"/h/(k.replace("/","__").removesuffix(".flac")+".npz")
        assert digest(assembly) == src["assembly"]
        assert read(assembly.with_suffix(".json"))["proposal_sha256"] == src["proposals"]
        for floor in ("0.05","0.075"):
            f = ARCH/"verifiers/box-only"/("floor-"+floor)/h/"scores"/group/(k+".npz")
            receipt = read(f.with_suffix(".receipt.json"))
            assert receipt["proposal_sha256"] == src["proposals"] and receipt["recording"] == INV[k]
            assert digest(f) == src[floor] and receipt["model_manifest_sha256"] == verifiers[floor]["models"]
        checked[k] = role
    return dict(generator=desc["weight_sha256"],fit=fit,cal=cal,verifiers=verifiers,roles=checked,
                candidates_sha256=digest(SRC),generator_lineage=desc["lineage"])


def labels(k, b):
    """Independent compatibility with existing labels for the original box overlay."""
    # This function is invoked on the overlay files only.
    out = np.zeros(len(b),int)
    if k in BY:
        ix = BY[k]
        a = TRUTH[ix]
        ok = (overlap(a[:,:2],b[:,:2]) >= .30) & (overlap(a[:,2:],b[:,2:4]) >= .10)
        out[ok.any(0)] = 1
        out[ok[KIND[ix]==0].any(0) & ok[KIND[ix]==1].any(0)] = -1
    return out


def train(x,y,w,bags):
    # The earlier local overlay has one five-leaf tree ensemble. The PU shares
    # change its weights, with no selection of a winner among old recipes.
    return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=5, min_samples_leaf=24,
           learning_rate=.07, l2_regularization=10, early_stopping=False,random_state=12122026).fit(x,y,sample_weight=w)


def raw(model,x):
    return model.decision_function(x)


def cases(h,k):
    with np.load(cache(h,k)) as z:
        b,x = z["boxes"], z["local"]
    assert x.shape[1] == 13 and np.isfinite(x).all()
    idx = np.flatnonzero((b[:,0]>=180) if k in OPEN else np.ones(len(b),bool))
    return b[idx],x[idx],idx


def fit_overlay(h):
    info = ancestry(h)
    train_keys = [k for k,s in info["roles"].items() if s=="overlay"]
    # Interleave files within each date for two inner folds. All angles,
    # features and detector scores came from the separate two-group base fit.
    days = Counter()
    xx,yy,rr,fold,indices = [],[],[],[],[]
    for k in sorted(train_keys):
        b,x,idx = cases(h,k)
        y = labels(k,b)
        use = y>=0
        xx.append(x[use])
        yy.append(y[use])
        rr.append(np.full(use.sum(),k))
        fold.append(np.full(use.sum(), days[day(k)]%2))
        indices.append(idx[use])
        days[day(k)] += 1
    x,y,rec,fold = map(np.concatenate,(xx,yy,rr,fold))
    model, note, inner = pu_model(x,y,rec,fold,train=train,predict=raw)
    note.update(bags=1,inner_bags=1,base="legacy five-leaf overlay",posterior_residual=.30)
    arrays(STASH/h/"pu.npz",y=y,rec=rec,fold=fold,ix=np.concatenate(indices),**inner)
    joblib.dump(model,STASH/h/"model.joblib")
    info.update(training=note,model=digest(STASH/h/"model.joblib"),scores={})
    ref, duration = [],0.
    for k,role in info["roles"].items():
        if role == "overlay":
            continue
        b,x,idx = cases(h,k)
        sel = b[:,5] == 1  # archived predicted trill, never the reference type
        s = (raw(model,x[sel])+.30*x[sel,-1]) if sel.any() else np.empty(0)
        p = STASH/h/(k+".npz")
        arrays(p,boxes=b[sel],ix=idx[sel],score=s)
        info["scores"][k] = digest(p)
        if role=="cut":
            ref.append(s)
            duration += INV[k]["frames"]/SR-(180 if k in OPEN else 0.)
    arrays(STASH/h/"cut.npz",s=np.concatenate(ref),hours=duration/3600)
    info.update(cut_hours=duration/3600,cut_sha256=digest(STASH/h/"cut.npz"))
    save(FOLDER/(h+".json"),info)
    print(h,len(y),"overlay rows",y.sum(),"marked",note["marking_rate"],flush=True)


def train_one(h):
    try:
        with threadpool_limits(limits=1):
            fit_overlay(h)
    except Exception as exc:
        from run import incident
        incident(f"fallback {h}",exc)
        raise


@njit(cache=True)
def novel(rows, n, ranking):
    """Original .30 time AND .10 band suppression, against all primaries then accepted boxes."""
    starts = np.argsort(rows[:,0])
    times = rows[starts,0]
    live = np.zeros(len(rows),np.bool_)
    live[:n] = True
    longest = (rows[:,1]-rows[:,0]).max()
    for i in ranking:
        a,b,l,h = rows[i,:4]
        keep = True
        for pos in range(np.searchsorted(times,a-longest),np.searchsorted(times,b)):
            j = starts[pos]
            if not live[j]:
                continue
            c,d,u,v = rows[j,:4]
            if (min(b,d)-max(a,c) >= .3*(max(b,d)-min(a,c)) and
                    min(h,v)-max(l,u) >= .1*(max(h,v)-min(l,u))):
                keep = False
                break
        live[i] = keep
    return live[n:]


def backup(pool,g):
    held = []
    rec,uid,boxes,score,tail = [],[],[],[],[]
    for h in ROLES:
        info = read(FOLDER/(h+".json"))
        q = load(STASH/h/"cut.npz")
        for k, role in info["roles"].items():
            if role!="held":
                continue
            held.append(k)
            f = STASH/h/(k+".npz")
            assert digest(f)==info["scores"][k]
            z = load(f)
            if not len(z["score"]):
                continue
            ix = g.files.get(k,np.empty(0,int))
            b = z["boxes"][:,:4].astype(float)
            nondup = novel(np.vstack([g.boxes[ix],b]),len(ix),len(ix)+np.argsort(-z["score"],kind="stable"))
            s = z["score"][nondup]
            rec.extend([k]*len(s))
            uid.extend([f"box/{h}/{k}#{i}" for i in z["ix"][nondup]])
            boxes.append(b[nondup])
            score.append(s)
            tail.append(rate(q["s"],s,q["hours"].item()))
    assert len(held)==len(set(held))==150
    uid = np.array(uid)
    s,t = np.concatenate(score),np.concatenate(tail)
    order = np.lexsort((uid,-s,t))
    b = np.concatenate(boxes)
    arrays(STASH/(pool+"_all.npz"),rec=rec,uid=uid,boxes=b,score=s,tail=t,order=order)
    return np.array(rec)[order],uid[order],b[order],s[order],t[order]


def hybrid(pool,mode):
    t = parents(pool)
    part = retrieve(pool,t,mode)
    pred = predictions("events/"+pool+"/"+mode) if mode!="grown" else predictions(path(pool))
    g = part.g
    assert np.array_equal(g.pid,pred["pid"])
    n = SPEC["events"]["fallback_n"]
    protect = round(SPEC["events"]["protect_per_hour"]*hours())
    stride = SPEC["events"]["stride"]
    use = np.arange(n)>=protect
    use &= (np.arange(n)-protect+1)%stride==0
    count = int(use.sum())
    rec,uid,b,s,r = backup(pool+"_"+mode,g)
    assert count<=len(rec) and n<=len(g)
    primary = pred["order_C"][:n]
    first = g.subset(primary)
    joint = Geometry(np.r_[first.rec,rec[:count]],np.r_[first.pid,uid[:count]],np.r_[first.uid,uid[:count]],
                     np.vstack([first.boxes,b[:count]]),first.ev+[None]*count)
    types = np.r_[(pred["type_p"][primary]>.5).astype(np.int8),np.ones(count,np.int8)]
    slots = np.empty(n,int)
    slots[use] = n+np.arange(count)
    slots[~use] = np.arange(n-count)
    assert np.array_equal(slots[:protect],np.arange(protect))
    ledger = Ledger(joint)
    full = ledger.evaluate(np.arange(n),types)
    reduced = ledger.evaluate(np.arange(n-count),types)
    new = ledger.evaluate(slots,types)
    parent = Geometry.from_table(t)
    # Box-only sources can change coverage through rematching, never traversal.
    pid_ix = np.unique(part.owner[primary[:n-count]])
    pg = parent.subset(pid_ix)
    together = Geometry(np.r_[pg.rec,rec[:count]],np.r_[pg.pid,uid[:count]],np.r_[pg.uid,uid[:count]],
                        np.vstack([pg.boxes,b[:count]]),pg.ev+[None]*count)
    parent_new = Ledger(together).evaluate(np.arange(len(together)))
    parent_old = Ledger(parent).evaluate(np.unique(part.owner[primary]))
    gains = new.hit["matched"] & ~full.hit["matched"]
    lost = full.hit["matched"] & ~new.hit["matched"]
    report = dict(protected=protect,proposed=count,available=len(uid),stride=stride,
                  primary=full.summary(),retained=reduced.summary(),hybrid=new.summary(),
                  net=contrasts(new,full),marginal=contrasts(new,reduced),
                  backup_matched=counts(new.assigns["matched"]>=n),
                  gained=counts(gains),lost=counts(lost),already_found=counts(gains & full.hit["found"]),
                  parent_found_without=counts(parent_old.hit["found"]),parent_found_with=counts(parent_new.hit["found"]),
                  new_parent_finds=counts(parent_new.hit["found"] & ~parent_old.hit["found"]),
                  lost_parent_finds=counts(parent_old.hit["found"] & ~parent_new.hit["found"]))
    dest = FOLDER/pool/mode
    arrays(dest/"predictions.npz",uid=joint.uid,rec=joint.rec,pid=joint.pid,boxes=joint.boxes,primary=primary,
           type=types,score=np.r_[pred["score_C"][primary],s[:count]],rate=np.r_[pred["rate_C"][primary],r[:count]],slots=slots)
    save(dest/"summary.json",report)
    write_ledgers(dest/"assignments.npz",dict(primary=full,retained=reduced,hybrid=new))
    print(pool,mode,count,"extras",report["gained"],"gains",report["lost"],"lost",
          report["hybrid"]["matched"],"parent coverage",report["parent_found_with"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part",choices=["fit","rematch","both"],default="both")
    ap.add_argument("--workers",type=int,default=2)
    a = ap.parse_args()
    assert any(read(OUT/"partition"/p/"ceiling.json")["conservative"]["trill_only_max"]<217 for p in POOLS)
    if a.part!="rematch":
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            list(pool.map(train_one,ROLES))
    if a.part!="fit":
        for p in POOLS:
            for m in ("grown","conservative"):
                hybrid(p,m)


if __name__=="__main__":
    main()
