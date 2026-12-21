"""Split-local PU ranking, calibration transfer, exact pooled order and fold receipts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from common import (CACHE, HERE, INV, OUT, ROLES, SM, SPEC, arrays, digest, hours,
                    load, read, save, sha, source_id)
from features import targets
import name as N


def weight(rec, label):
    return N.weights(dict(rec=rec), label)


def forest(x, y, w, bags):
    # No auto early stopping on the larger PU-expanded data. All corrected
    # arms spend the same 250 iterations. Historical replay preserves auto.
    return [N.trees(s).set_params(early_stopping=False).fit(x, y, sample_weight=w)
            for s in range(bags)]


def pu_model(x, y, rec, fold, *, pu=True, train=forest, predict=N.apply):
    """Only pass fit-side rows. Re-estimate weights on each inner training subset."""
    assert len(np.unique(fold)) >= 2 and set(np.unique(y)) == {0,1}
    w = weight(rec, y)
    note = dict(fit_rows=len(y), positives=int(y.sum()), positive_weight=w[y==1].sum(),
                files=len(set(rec)), bags=SPEC["bags"], inner={})
    if not pu:
        return train(x, y, w, SPEC["bags"]), note, {}
    first = np.full(len(y), np.nan)
    for h in np.unique(fold):
        idx = fold != h
        v = weight(rec[idx], y[idx])
        assert not set(rec[idx]).intersection(rec[~idx])
        model = train(x[idx], y[idx], v, SPEC["inner_bags"])
        first[~idx] = predict(model, x[~idx])
        note["inner"][str(h)] = dict(fit=int(idx.sum()), positive=int(y[idx].sum()), scored=int((~idx).sum()))
    assert np.isfinite(first).all()
    p = expit(first)
    marked = y == 1
    rate = float(np.median(p[marked]))
    assert 0 < rate < 1
    share = np.clip((1-rate) / rate * p / (1-p+1.e-9), 0, 1)[~marked]
    rows = np.concatenate((x[marked], x[~marked], x[~marked]))
    side = np.r_[np.ones(int(marked.sum())+len(share)), np.zeros(len(share))]
    weights = np.r_[w[marked], share, 1-share]
    use = weights > 1.e-3
    note.update(marking_rate=rate, share_mean=float(share.mean()), share_sum=float(share.sum()),
                unmarked_at_one=int((share == 1).sum()), expanded_fit_rows=int(use.sum()))
    model = train(rows[use], side[use], weights[use], SPEC["bags"])
    return model, note, dict(first=first, share=share)


def threshold(values, k):
    """Largest complete tie block inside the requested cost."""
    s = np.sort(values)[::-1]
    m = min(k, len(s))
    while 0 < m < len(s) and s[m-1] == s[m]:
        m -= 1
    return float(s[m-1]) if m else None


def either(s, c, k):
    assert len(s) == len(c)
    u, v = np.sort(s)[::-1], np.sort(c)[::-1]
    m0, hi = 0, min(k, len(s))
    while m0 < hi:
        m = (m0 + hi + 1)//2
        if ((s>=u[m-1]) | (c>=v[m-1])).sum() <= k:
            m0 = m
        else:
            hi = m-1
    return (m0, float(u[m0-1]), float(v[m0-1])) if m0 else (0, None, None)


def accept(s, cut):
    return np.zeros(len(s), bool) if cut is None else s >= cut


def rate(values, query, h):
    return (len(values)-np.searchsorted(np.sort(values), query, side="left")) / h


def transfer(cal, held, h, combine=True):
    """No labels or held distribution enter a numerical cut."""
    ranks, keep, details = {}, {}, {}
    for arm, q in held.items():
        ranks[arm] = rate(cal[arm], q, h)
    if combine:
        ranks["G"] = np.minimum(ranks["S"], ranks["C"])
    for n in SPEC["transfer_rates"]:
        k = int(np.floor(n*h))
        details[n] = dict(hours=h, slots=k, cuts={})
        for arm, q in held.items():
            cut = threshold(cal[arm], k)
            keep[f"{arm}_{n}"] = use = accept(q, cut)
            details[n]["cuts"][arm] = dict(cut=cut, calibration=int(accept(cal[arm], cut).sum()), held=int(use.sum()))
        if combine:
            m, cs, cc = either(cal["S"], cal["C"], k)
            keep[f"G_{n}"] = use = accept(held["S"], cs) | accept(held["C"], cc)
            count = (accept(cal["S"], cs) | accept(cal["C"], cc)).sum()
            assert count <= k
            details[n]["cuts"]["G"] = dict(S=cs, C=cc, depth=m, calibration=int(count), held=int(use.sum()))
    return ranks, keep, details


def order(arm, score, rates, uid):
    if arm == "G":
        return np.lexsort((uid, -score["S"], -score["C"], rates["G"]))
    return np.lexsort((uid, -score[arm], rates[arm]))


def roles(rec):
    return np.array([INV[r]["group"] for r in rec])


def fold(train_x, word, rec, group, held, pu, alt=None):
    fit, cal = ROLES[held]
    train = np.isin(group, list(fit))
    # No access to the labels of calibration or held rows.
    ix = np.flatnonzero(train)
    y = targets(word[ix])
    ix, y = ix[y>=0], y[y>=0]
    models, note, extra = pu_model(train_x[ix], y, rec[ix], group[ix], pu=pu)
    test = np.flatnonzero((group == cal) | (group == held))
    scores = N.apply(models, train_x[test])
    extra.update(train=ix, test=test, score=scores)
    if alt is not None:
        extra["shift_score"] = N.apply(models, alt[test])
    note.update(fit_groups=fit, calibration_group=cal, held_group=held, pu=pu, features=train_x.shape[1])
    return models, note, extra


def types(x, word, group):
    q = np.full(len(x), np.nan)
    for h, (fit, _) in ROLES.items():
        ix = np.flatnonzero(np.isin(group, list(fit)))
        ix = ix[targets(word[ix]) == 1]
        model = N.logistic().fit(x[ix], word[ix] == "trill")
        q[group==h] = model.predict_proba(x[group==h])[:, 1]
    assert np.isfinite(q).all()
    return q


def job(path):
    try:
        with threadpool_limits(limits=1):
            return compute(path)
    except Exception as exc:
        from run import incident
        incident(f"rank fit {path}", exc)
        raise


def compute(item):
    file, folder, h, arm, version = item
    dest = folder / arm / h
    if (dest / "receipt.json").exists():
        receipt = read(dest / "receipt.json")
        if (receipt["input"] == version and digest(dest / "pred.npz") == receipt["output"]
                and digest(dest / "model.joblib") == receipt["model"]):
            return arm, h, receipt
    start = time.monotonic()
    with np.load(file) as z:
        rec, group, word = z["rec"], z["group"], z["word"]
        x = z[arm.removesuffix("_noPU")]
        alt = z["displaced_refit"] if arm == "C" and "displaced_refit" in z else None
    model, note, extra = fold(x, word, rec, group, h, not arm.endswith("_noPU"), alt)
    arrays(dest / "pred.npz", **extra)
    joblib.dump(model, dest/"model.joblib", compress=2)
    note.update(input=version, output=digest(dest / "pred.npz"), model=digest(dest / "model.joblib"))
    save(dest / "receipt.json", note)
    print(f"{folder.name} {arm} {h} {len(extra['train'])} fit rows {time.monotonic()-start:.1f}s", flush=True)
    return arm, h, note


def run_fit(tag, g, features, word, *, workers=4, full=False, no_pu=False, combine=True):
    """Cache every train/inner weight receipt, model, cal and held prediction by rotation."""
    folder = CACHE / "fits" / tag
    inputs = folder / "features.npz"
    arms = list(features)
    if no_pu:
        arms += ["S_noPU", "C_noPU"]
    group = roles(g.rec)
    assert set(group) == set(ROLES)
    arrays(inputs, rec=g.rec, uid=g.uid, group=group, word=word, **features)
    version = source_id(inputs, HERE/"fit.py", HERE/"features.py", SM/"name.py")
    jobs = [(inputs, folder, h, a, version) for h in ROLES for a in arms]
    report = {h:{} for h in ROLES}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for a, h, r in pool.map(job, jobs):
            report[h][a] = r
    score, rates, keep, cuts, rows = {}, {}, {}, {}, {}
    for h, (_, cal_group) in ROLES.items():
        cal, test = {}, {}
        for a in arms:
            f = load(folder / a / h / "pred.npz")
            ix = f["test"]
            assert np.array_equal(ix, np.flatnonzero((group == h) | (group == cal_group)))
            for arm, field in [(a, "score")] + ([("displaced","shift_score")] if "shift_score" in f else []):
                cal[arm] = f[field][group[ix]==cal_group]
                test[arm] = f[field][group[ix]==h]
                rows[f"{h}_{arm}"] = cal[arm]
        rows[f"{h}_index"] = np.flatnonzero(group == cal_group)
        r, selected, cuts[h] = transfer(cal, test, hours(cal_group, full), combine)
        for src, dest in ((test, score), (r, rates), (selected, keep)):
            for k, v in src.items():
                dest.setdefault(k, np.empty(len(g), dtype=v.dtype))[group==h] = v
    typed = types(features["S"], word, group)
    ranks = {a: order(a, score, rates, g.uid) for a in rates}
    dest = OUT / tag
    arrays(dest / "predictions.npz", uid=g.uid, pid=g.pid, rec=g.rec, boxes=g.boxes, type_p=typed,
           **{"score_"+a:v for a,v in score.items()}, **{"rate_"+a:v for a,v in rates.items()},
           **{"order_"+a:v for a,v in ranks.items()}, **{"keep_"+a:v for a,v in keep.items()})
    arrays(dest / "calibration.npz", **rows)
    save(dest / "fits.json", dict(fits=report, cuts=cuts, manifest=digest(OUT/"manifest.json"),
         prediction_sha256=digest(dest/"predictions.npz"), calibration_sha256=digest(dest/"calibration.npz")))
    return ranks, keep, (typed > .5).astype(np.int8)
