"""Agreement of a ranked event list with the April Raven references.

Same convention as the earlier campaigns: one-to-one assignment at temporal
IoU >= 0.30, counted by the reference's subtype, pooled over 123.32 hours.
"""
import sys

import numpy as np

import data

sys.path.insert(0, str(data.IMPROVEMENTS / "tonal_ridge_20261128"))
from event import match  # noqa: E402

HOURS = sum(r["frames"] for r in data.inventory().values()) / data.SR / 3600
BUDGETS = {"2/h": 247, "10/h": 1233, "50/h": 6166}
STRICT = {"chirp": 751, "trill": 217}                        # strictly more than 90% of each


def _truth():
    out = {}
    for rec, rows in data.references().items():
        if rows:
            out[rec] = (np.array([(r["start"], r["end"]) for r in rows]), np.array([r["kind"] for r in rows]),
                        np.array([(r["low"], r["high"]) for r in rows]))
    return out


TRUTH = _truth()


def hits(pool, cut, iou=0.30, band=None):
    """pool: {recording: (intervals Nx2, scores N[, bands Nx2])}. Returns counts and matched reference ids."""
    found = {"chirp": 0, "trill": 0}
    ids, n = [], 0
    for rec, item in pool.items():
        keep = item[1] >= cut
        n += int(keep.sum())
        if rec not in TRUTH or not keep.any():
            continue
        span, kind, _ = TRUTH[rec]
        for i, j, _ in match(span, item[0][keep], iou):
            found[kind[i]] += 1
            ids.append((rec, i, int(np.flatnonzero(keep)[j])))
    return found, n, ids


def report(pool, budgets=BUDGETS, strict=True):
    """Counts at fixed review budgets, and the unmatched burden at >90% recall of both subtypes."""
    scores = np.sort(np.concatenate([p[1] for p in pool.values()]))[::-1]
    out = {"events": len(scores)}
    for name, n in budgets.items():
        if n <= len(scores):
            f, m, _ = hits(pool, scores[n - 1])
            out[name] = dict(chirp=f["chirp"], trill=f["trill"], total=f["chirp"] + f["trill"], reviewed=m)
    f, m, _ = hits(pool, -np.inf)
    out["ceiling"] = dict(chirp=f["chirp"], trill=f["trill"], total=f["chirp"] + f["trill"], reviewed=m)
    if strict and all(f[k] >= STRICT[k] for k in STRICT):
        lo, hi = 0, len(scores) - 1                          # smallest list that reaches both
        while lo < hi:
            mid = (lo + hi) // 2
            g, _, _ = hits(pool, scores[mid])
            if all(g[k] >= STRICT[k] for k in STRICT):
                hi = mid
            else:
                lo = mid + 1
        g, m, _ = hits(pool, scores[lo])
        out["strict"] = dict(chirp=g["chirp"], trill=g["trill"], reviewed=m, unmatched=m - g["chirp"] - g["trill"],
                             per_hour=round(m / HOURS, 1), cut=float(scores[lo]))
    return out


def show(name, rep):
    cells = [f"{b}: {rep[b]['total']} ({rep[b]['chirp']}+{rep[b]['trill']})" for b in BUDGETS if b in rep]
    c = rep["ceiling"]
    line = f"{name:34s} " + "  ".join(cells) + f"  ceiling {c['chirp']}+{c['trill']} in {c['reviewed']}"
    if "strict" in rep:
        line += f"  strict: {rep['strict']['unmatched']} unmatched"
    print(line, flush=True)
