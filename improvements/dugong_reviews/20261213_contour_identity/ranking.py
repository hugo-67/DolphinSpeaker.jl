"""Calibrated S, C and union G with equal-cost pooled diagnostics and paired controls."""
import argparse

import numpy as np

from common import (HERE, OUT, POOLS, SPEC, arrays, digest, load, parents, read, save, source_id, tsv)
from features import primary
from fit import run_fit
from metrics import (Geometry, Ledger, RID, STRATA, contrasts, counts, sensitivity,
                     write_ledgers)


def path(pool, full=False):
    return ("full/" if full else "rank/") + pool


def predictions(tag):
    f = OUT / tag / "predictions.npz"
    assert digest(f) == read(f.parent / "fits.json")["prediction_sha256"]
    return load(f)


def chosen(pred, arm, point):
    if isinstance(point, int):
        return pred["order_"+arm][:point]
    return np.flatnonzero(pred["keep_"+arm+"_"+point])


def comparisons():
    return [
        ("G24_C28", "G_24", "C_28"), ("G24_C24","G_24","C_24"), ("S24_C28","S_24","C_28"),
        ("C24_C28","C_24","C_28"), ("G24_S24","G_24","S_24"), ("C24_S24","C_24","S_24"),
        ("G1233_C1233","G_1233","C_1233"), ("S1233_C1233","S_1233","C_1233"),
        ("G1233_S1233","G_1233","S_1233"), ("G2959_C2959","G_2959","C_2959"),
        ("G3452_C3452","G_3452","C_3452")]


def analyze(points, rivals=("G","C","S")):
    c28, c24, c10 = [points["C_"+s].summary() for s in ("28","24","1233")]
    gap = max(0, points["S_1233"].summary()["isolated10"]-c10["isolated10"])
    min_iso = c10["isolated10"] + int(np.ceil(gap*SPEC["short"]["isolated_fraction_of_positive_S_minus_C_to_restore"]))
    threshold = SPEC["broad"]
    goal = np.array(threshold["found_min"])
    out = dict(short_min_isolated=min_iso, C28_at_goal=bool((c28["found"] >= goal).all()), arms={})
    for arm in rivals:
        broad, short = points[arm+"_24"].summary(), points[arm+"_1233"].summary()
        rules = dict(coverage=bool((broad["found"] >= goal).all()),
                     cost=broad["alerts"] <= c28["alerts"]*threshold["cost_ratio_max"],
                     isolated=broad["isolated10"] >= c24["isolated10"])
        brief = dict(coverage=sum(short["found"]) >= sum(c10["found"]), isolated=short["isolated10"] >= min_iso)
        out["arms"][arm] = dict(broad=rules, broad_pass=all(rules.values()), matched_coverage_open=not out["C28_at_goal"],
                                 actual_savings=1-broad["alerts"]/c28["alerts"], short=brief, short_pass=all(brief.values()))
    return out


def exchange(dest, methods, points):
    def records():
        for name, new, base in methods:
            a,b = points[new], points[base]
            for what in ("matched","found","time50","joint"):
                for i in np.flatnonzero(a.hit[what] != b.hit[what]):
                    result = a if a.hit[what][i] else b
                    witness = what
                    if what == "found":
                        witness = "matched" if result.hit["matched"][i] else "through"
                    row = result.assigns[witness][i]
                    yield name, what, "gained" if result is a else "lost", i, RID[i], witness, result.g.uid[row]
    tsv(dest / "exchanges.tsv.gz", ["contrast","metric","direction","reference","ref_id","witness","detection"], records())
    def alerts():
        for name, new, base in methods:
            a,b = points[new], points[base]
            for j in np.flatnonzero(a.mask ^ b.mask):
                yield name, ("gained" if a.mask[j] else "lost"), j, a.g.uid[j]
    tsv(dest / "exchanged_alerts.tsv.gz", ["contrast","direction","row","parent"], alerts())


def evaluate(tag, g, ranks, keep, typed, full=False, all_contrasts=True):
    dest = OUT / tag
    ledger = Ledger(g, full=full)
    points = {k: ledger.evaluate(np.flatnonzero(use), typed) for k, use in keep.items()}
    for arm, order in ranks.items():
        assert len(np.unique(order)) == len(g)
        for n in SPEC["pooled"]:
            points[f"{arm}_{n}"] = ledger.evaluate(order[:n], typed)
    write_ledgers(dest / "assignments.npz", points)
    arrays(dest / "edges.npz", **ledger.edges())
    summary = {name: obj.summary() for name, obj in points.items()}
    save(dest / "summary.json", summary)
    # Retain full date and strata counts on every score, paired intervals on the specified contrasts.
    save(dest / "by_date.json", {k:v.summary(detailed=True) for k,v in points.items()}, indent=None)
    if all_contrasts:
        methods = comparisons()
        if "displaced_24" in points:
            for a, b in [("C","displaced"),("C","displaced_refit"),("C","C_noPU"),("S","S_noPU"),
                         ("local31","S"),("both63","S"),("S","simple")]:
                methods.extend([(f"{a}_{b}_{m}",f"{a}_{m}",f"{b}_{m}") for m in (1233,24)])
        paired = {name:contrasts(points[a],points[b]) for name,a,b in methods}
        save(dest / "paired.json", paired, indent=None)
        exchange(dest, methods, points)
        save(dest / "gates.json", analyze(points))
    for label, s in summary.items():
        if label.endswith(("_24","_1233")) or label=="C_28":
            print(tag, label, s["alerts"], "found", s["found"], "matched", s["matched"], "iso", s["isolated10"])
    return points


def single(pool, full, workers, recount):
    t = parents(pool,full)
    g = Geometry.from_table(t)
    tag = path(pool,full)
    if not recount:
        features, word, meta = primary(g, t, pool, full)
        meta["features"] = {a:x.shape for a,x in features.items()}
        save(OUT / tag / "population.json", meta)
        ranks, keep, typed = run_fit(tag, g, features, word, workers=workers, full=full, no_pu=not full)
    else:
        pred = predictions(tag)
        assert np.array_equal(pred["uid"], g.uid)
        ranks = {k[6:]:v for k,v in pred.items() if k.startswith("order_")}
        keep = {k[5:]:v for k,v in pred.items() if k.startswith("keep_")}
        typed = (pred["type_p"] > .5).astype(np.int8)
    if not full:
        assert set(ranks) == set(SPEC["ranking"])
    evaluate(tag, g, ranks, keep, typed, full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=POOLS)
    ap.add_argument("--exposure", choices=("trim","full","both"), default="both")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--recount", action="store_true")
    a = ap.parse_args()
    assert read(OUT/"replay.json")["published_counts"]
    for full in [False,True]:
        if a.exposure not in ("both", "full" if full else "trim"):
            continue
        for pool in (a.pool,) if a.pool else POOLS:
            single(pool, full, a.workers, a.recount)


if __name__ == "__main__":
    main()
