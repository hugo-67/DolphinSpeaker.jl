"""Reproduce three-group naming exactly in isolation from the corrected rotations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing

import numpy as np
from threadpoolctl import threadpool_limits

from common import (AC, CACHE, HERE, OLD, OUT, POOLS, SM, SPEC, arrays, digest, hours, load, parents, read,
                    save, sha, source_id)
from inputs import parity
from metrics import Geometry, KIND, Ledger, RID, STRATA, counts, write_ledgers, write_references
import decode
import name as N
import table as T

LEGACY = ("june_a", "june_b")
LABELS = {"S": "named by sound", "C": "named by sound and company", "ear": "ear alone"}


def refit(item):
    pool, method, corrected = item
    try:
        return fit_cached(pool, method, corrected)
    except Exception as exc:
        from run import incident
        incident(f"historical fit {item}", exc)
        raise


def fit_cached(pool, method, pu):
    root = OLD / "heard" / pool
    token = source_id(SM/"name.py", root/"table.pkl", HERE/"replay.py")
    dest = CACHE / "replay" / pool / (method + ("_PU" if pu else "_plain") + ".npz")
    if dest.exists():
        f = load(dest)
        if f["key"].item() == token:
            return pool, method, pu, f["score"]
    with threadpool_limits(limits=1):
        t = parents(pool, True)
        if pool in POOLS:
            t = N.settled(t)
        x = N.matrix(t, near=method == "C")
        s = N.held_out(x, t, learner=None if pu else N.fit)
    arrays(dest, key=token, score=s)
    print("Refit", pool, method, "PU" if pu else "plain", flush=True)
    return pool, method, pu, s


def padded():
    with (AC / "results/padded_alerts.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["review_10"] == "1"]
    t = parents("june_a", True)
    ix = np.array([int(r["parent"]) for r in rows])
    g = Geometry.from_table(t).subset(ix)
    assert list(g.rec) == [r["recording"] for r in rows]
    g.boxes = np.array([[float(r[q]) for q in ("start", "end", "low", "high")] for r in rows])
    out = Ledger(g, full=True).evaluate(np.arange(len(rows)), np.array([r["predicted"] == "trill" for r in rows]))
    assert len(rows) == 1233 and counts(out.hit["matched"]) == [595, 132]
    return out.summary()


def historical(pool, scores):
    t0 = parents(pool, True)
    t = N.settled(t0) if pool in POOLS else t0
    g = Geometry.from_table(t)
    ledger = Ledger(g, full=True)  # published gross denominator
    published = SM / "results" / f"heard_{pool}.json"
    old = read(published) if published.exists() and pool != "april_b" else None
    vectors = {"ear": np.array([decode.confidence(e) for e in t["ev"]])}
    checks = {}
    for key in ("S", "C"):
        vectors[key] = scores[pool, key, pool in POOLS]
        if pool in POOLS:
            vectors[key + "_noPU"] = scores[pool, key, False]
        path = OLD / "heard" / pool / (LABELS[key].replace(" ", "_") + ".npy")
        if old:
            saved = np.load(path)
            diff = np.abs(saved-vectors[key])
            checks[key] = dict(exact=np.array_equal(saved, vectors[key]), max_error=diff.max(),
                               published=sha(saved.tobytes()), refitted=sha(vectors[key].tobytes()))
            assert np.array_equal(saved, vectors[key]), (pool, key, checks)
    folder = OUT / "replay"
    arrays(folder / (pool + ".npz"), rec=g.rec, pid=g.pid, boxes=g.boxes, **vectors)
    out = dict(pool=pool, calls=len(g), settled_count=len(N.settled(t0)["rec"]), gross_hours=hours(full=True),
               historical_pu=pool in POOLS, refit_parity=checks, scores={})
    ledgers = {}
    sizes = sorted(set([*SPEC["pooled"], *SPEC["legacy_also"], len(g),
                        *(int(h * hours(full=True)) for h in (10, 16, 20, 24, 28, 32, 40))]))
    for arm, score in vectors.items():
        table = out["scores"][arm] = {}
        published_arm = old.get(LABELS.get(arm)) if old else None
        for n in sizes:
            cut = np.sort(score)[-n]
            hit = ledger.evaluate(np.flatnonzero(score >= cut))
            value = dict(cut=cut, **hit.summary())
            table[str(n)] = value
            ledgers[f"{arm}_{n}"] = hit
            rate = {247: "2/h", 1233: "10/h", 6166: "50/h", len(g): "ceiling"}.get(n)
            if published_arm and rate:
                exp = published_arm[rate]
                assert value["alerts"] == exp["reviewed"]
                assert value["matched"] == [exp["chirp"], exp["trill"]], (pool, arm, n, value, exp)
                assert value["found"] == [exp["found"]["chirp"], exp["found"]["trill"]]
            if published_arm:
                for ref in published_arm.get("sweep", {}).values():
                    if ref["calls"] == n:
                        assert cut == ref["score"]
                        assert [round(h/s, 3) for h, s in zip(value["found"], (834, 240))] == [ref["chirp"], ref["trill"]]
        print(pool, arm, "at 1233", table["1233"]["matched"], table["1233"]["found"], flush=True)
    if pool == "april_b":
        for k, v in read(SM / "results/june_frozen.json")["cuts"].items():
            assert out["scores"]["C"][str(int(int(k.split("/")[0])*hours(full=True)))]["cut"] == v
    if pool == "june_b2":
        for n, m, f in [(2959, [752,183], [769,215]), (3452,[758,188],[775,225]), (6166,[768,193],[785,228])]:
            point = out["scores"]["C"][str(n)]
            assert point["matched"] == m and point["found"] == f
        assert out["scores"]["C"]["1233"]["isolated10"] == 42
        assert out["scores"]["S"]["1233"]["isolated10"] == 58
        s, c = ledgers["S_2959"], ledgers["C_2959"]
        assert (s.mask & ~c.mask).sum() == 521
        assert counts(s.hit["found"] & ~c.hit["found"]) == [7,8]
        assert counts(c.hit["found"] & ~s.hit["found"]) == [37,4]
        assert ledger.evaluate(np.arange(len(g)), ref_filter=KIND==1).hit["matched"].sum() == 193
        for n, expected in [(1233, (42,58)), (3452,(78,82))]:
            for arm, ex in zip(("C", "S"), expected):
                got = ledgers[f"{arm}_{n}"].hit["found"]
                assert int((got & STRATA["isolated10"]).sum()) == ex
    write_ledgers(folder / (pool+"_assignments.npz"), ledgers)
    save(OUT / f"heard_{pool}.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    manifest = read(OUT / "manifest.json")
    assert manifest["frozen_parity"] == parity()
    write_references()
    tasks = [(p, a, b) for p in (*POOLS, *LEGACY) for a in ("S","C") for b in ((True,False) if p in POOLS else (False,))]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        v = {(p,a,b): s for p,a,b,s in pool.map(refit, tasks)}
    rep = {p: historical(p, v) for p in (*LEGACY, *POOLS)}
    pairs = {p: {a:{n: {key:r[key] for key in ("matched","found","isolated10","alerts")}
                            for n, r in s["scores"][a].items()}
                 for a in ("S", "S_noPU", "C", "C_noPU")} for p,s in rep.items() if p in POOLS}
    save(OUT / "pu_ablation.json", dict(historical_three_group_only=pairs, weights="legacy full normalization"))
    save(OUT / "replay.json", dict(padded=padded(), manifest=digest(OUT/"manifest.json"),
         published_counts=True, archive_hashes={p: digest(OUT / f"heard_{p}.json") for p in rep},
         assignments={p: digest(OUT/"replay"/(p+"_assignments.npz")) for p in rep}))
    print("Historical checks passed")


if __name__ == "__main__":
    main()
