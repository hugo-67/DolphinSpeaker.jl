"""Separate one-to-one reference matching, naming and coverage. No inference code imports labels here."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import (DT, HOP, INV, KINDS, OPEN, OUT, SPEC, SR, VER, arrays, by_file, day,
                    hours, read, tsv)

# Match the order in data.references(), within each file.
REF = sorted([r for r in read(VER / "artifacts/annotations.json") if r["disposition"] in KINDS],
             key=lambda r: r["recording"])
REC = np.array([r["recording"] for r in REF])
KIND = np.array([KINDS.index(r["disposition"]) for r in REF], np.int8)
TRUTH = np.array([[r["start_sample"]/SR, r["stop_sample"]/SR, r["low_hz"], r["high_hz"]] for r in REF])
DATE = np.array([day(k) for k in REC])
RID = np.array([r["recording"] + "#" + r["selection"] for r in REF])
DAYS = np.arange(8, 16)
BY = by_file(REC)
assert len(set(RID)) == len(RID) and np.bincount(KIND).tolist() == [834, 240]


def strata():
    mid = TRUTH[:, :2].mean(1)
    one, solo = np.zeros(len(REF), bool), np.zeros(len(REF), bool)
    for ix in BY.values():
        one[ix] = (np.abs(mid[ix, None] - mid[ix]) < 10).sum(1) == 1
        solo[ix] = ((TRUTH[ix, 0, None] - TRUTH[ix, 1] <= 30) &
                    (TRUTH[ix, 1, None] - TRUTH[ix, 0] >= -30)).sum(1) == 1
    assert one.sum() == 88
    return dict(isolated10=one, isolated30=solo, faint=np.array([r["faint"] for r in REF], bool),
                high=TRUTH[:, 2:].mean(1) >= 8000, outside11=DATE != 11,
                **{f"apr{d}": DATE == d for d in DAYS})


STRATA = strata()


def write_references():
    tsv(OUT / "references.tsv", ["ref", "id", "recording", "selection", "day", "group", "type",
        "start_sample", "stop_sample", "low", "high", "iso10", "iso30", "faint", "high8k"],
        ((i, RID[i], REC[i], r["selection"], DATE[i], r["group"], r["disposition"], r["start_sample"],
          r["stop_sample"], *TRUTH[i, 2:], *(int(STRATA[n][i]) for n in ("isolated10", "isolated30", "faint", "high")))
         for i, r in enumerate(REF)))


def counts(mask):
    return np.bincount(KIND[mask], minlength=2).tolist()


def ratio(a, b):
    return float(a / b) if b else None


def intervals(events):
    out = []
    for e in events:
        pad = max(150., .08 * float(np.median(e["freq"])))
        out.append([e["start"], e["end"], max(0, float(e["low"]) - pad), float(e["high"]) + pad])
    return np.asarray(out).reshape(-1, 4)


@dataclass
class Geometry:
    rec: np.ndarray
    pid: np.ndarray
    uid: np.ndarray
    boxes: np.ndarray
    ev: list  # discrete, *unextended* support of each exported trace. None means box only.

    @classmethod
    def from_table(cls, t):
        return cls(t["rec"], t["pid"], t["pid"], intervals(t["ev"]), t["ev"])

    def __post_init__(self):
        assert len(set(self.uid)) == len(self.rec) == len(self.pid) == len(self.boxes) == len(self.ev)
        assert (self.boxes[:, 1] > self.boxes[:, 0]).all() and (self.boxes[:, 3] > self.boxes[:, 2]).all()
        assert np.isfinite(self.boxes).all()

    def __len__(self):
        return len(self.rec)

    @cached_property
    def dates(self):
        return np.array([day(r) for r in self.rec])

    @cached_property
    def files(self):
        return by_file(self.rec)

    def subset(self, ix):
        return Geometry(self.rec[ix], self.pid[ix], self.uid[ix], self.boxes[ix], [self.ev[i] for i in ix])

    def seconds(self, mask, full=False):
        total = 0.
        for r, rows in self.files.items():
            j = rows[mask[rows]]
            if not len(j):
                continue
            start = SPEC["opening_seconds"] if r in OPEN and not full else 0.
            a, b = self.boxes[j, :2].T
            order = np.argsort(a)
            lo = np.maximum(a[order] - 1., start)
            hi = np.minimum(b[order] + 1., INV[r]["frames"] / SR)
            total += np.maximum(0., hi - np.maximum(lo, np.r_[start, np.maximum.accumulate(hi)[:-1]])).sum()
        return float(total)


def overlap(a, b):
    low = np.maximum(a[:, 0, None], b[:, 0])
    high = np.minimum(a[:, 1, None], b[:, 1])
    return np.maximum(0., high-low) / (np.maximum(a[:, 1, None], b[:, 1])-np.minimum(a[:, 0, None], b[:, 0]))


def traversal(e, mark):
    """Published 40-point interpolation. Also return a stricter no-gap count."""
    if e is None:
        return 0, 0
    from describe import contour
    grid = np.linspace(*mark[:2], 40)
    frame, freq = contour(e)
    y = np.interp(grid, frame * HOP / SR, freq, left=-1, right=-1)
    good = (y > mark[2]-150) & (y < mark[3]+150)
    observed = np.isin(np.rint(grid / DT), e["frame"])
    return int(good.sum()), int((good & observed).sum())


def solve(i, j, q):
    """Maximum cardinality first, maximum summed temporal IoU second."""
    rows, ri = np.unique(i, return_inverse=True)
    cols, ci = np.unique(j, return_inverse=True)
    score = np.zeros((len(rows), len(cols)))
    score[ri, ci] = len(rows) + 1. + q
    a, b = linear_sum_assignment(score, maximize=True)
    use = score[a, b] > 0
    return rows[a[use]], cols[b[use]]


class Ledger:
    """Precompute edges once. Every queue gets an independent assignment in each recording."""
    def __init__(self, geometry, full=False):
        self.g = g = geometry
        self.full = full
        self.blocks = []
        for k, ref in BY.items():
            if k not in g.files:
                continue
            p = g.files[k]
            p = p[np.argsort(g.boxes[p, 0], kind="stable")]
            a, b = TRUTH[ref], g.boxes[p]
            time = overlap(a[:, :2], b[:, :2])
            ri, pj = np.nonzero(time > 0)
            if not len(ri):
                continue
            band = overlap(a[:, 2:], b[:, 2:])[ri, pj]
            cov, obs = np.array([traversal(g.ev[x], TRUTH[y]) for y, x in zip(ref[ri], p[pj])]).T
            self.blocks.append((ref[ri], p[pj], time[ri, pj], band, cov, obs))

    def edges(self):
        return dict(zip(("reference", "row", "time", "band", "traversed", "observed"),
                        [np.concatenate(v) for v in zip(*self.blocks)]))

    def evaluate(self, indices, types=None, ref_filter=None):
        g = self.g
        indices = np.array(indices, int)
        mask = np.zeros(len(g), bool)
        mask[indices] = True
        assert mask.sum() == len(indices)
        matching = ["matched", "time50", "joint"] + (["typed"] if types is not None else [])
        assignment = {m: np.full(len(REF), -1, np.int32) for m in matching + ["through", "observed"]}
        compatible, traversed = np.zeros((2, len(g)), np.int32)
        for ref, p, t, b, v, o in self.blocks:
            use = mask[p]
            if ref_filter is not None:
                use &= ref_filter[ref]
            if not use.any():
                continue
            valid = use & (t >= .30)
            legal = [valid, use & (t >= .50), valid & (b >= .10)]
            if types is not None:
                legal.append(valid & (KIND[ref] == types[p]))
            for m, pick in zip(matching, legal, strict=True):
                if pick.any():
                    # Include chronological tie ordering even when fallback boxes are appended.
                    cols = p[pick]
                    order = np.argsort(g.boxes[cols, 0], kind="stable")
                    ids, inverse = np.unique(cols[order], return_index=True)
                    chrono = ids[np.argsort(inverse)]
                    sort = np.argsort(chrono)
                    rank = sort[np.searchsorted(chrono, cols, sorter=sort)]
                    i, j = solve(ref[pick], rank, t[pick])
                    assignment[m][i] = chrono[j]
            for m, q in (("through", v), ("observed", o)):
                take = use & (q >= 20)
                if take.any():
                    # Keep a deterministic witness with the highest traversal count.
                    jj = np.flatnonzero(take)
                    ii = jj[np.argsort(-q[jj], kind="stable")]
                    _, first = np.unique(ref[ii], return_index=True)
                    assignment[m][ref[ii[first]]] = p[ii[first]]
            np.add.at(compatible, p[valid], 1)
            np.add.at(traversed, p[use & (v >= 20)], 1)
        return Outcome(self, indices, mask, assignment, compatible, traversed, types)


@dataclass
class Outcome:
    ledger: Ledger
    selected: np.ndarray
    mask: np.ndarray
    assigns: dict
    compatible: np.ndarray
    traversed: np.ndarray
    types: np.ndarray | None

    @cached_property
    def hit(self):
        out = {k: x >= 0 for k, x in self.assigns.items()}
        out["found"] = out["matched"] | out["through"]
        out["found_observed"] = out["matched"] | out["observed"]
        out["only_through"] = out["through"] & ~out["matched"]
        out["only_time"] = ~out["through"] & out["matched"]
        if self.types is not None:
            out["right_on_match"] = out["matched"] & (self.types[self.assigns["matched"]] == KIND)
        return out

    @property
    def g(self):
        return self.ledger.g

    def summary(self, detailed=False):
        n = len(self.selected)
        tp = int(self.hit["matched"].sum())
        used = np.zeros(len(self.g), bool)
        used[self.assigns["matched"][self.hit["matched"]]] = True
        out = {k: counts(v) for k, v in self.hit.items()}
        out.update(alerts=n, parents=len(np.unique(self.g.pid[self.selected])),
                   hours=hours(full=self.ledger.full), per_hour=n/hours(full=self.ledger.full),
                   unmatched=n-tp, duplicates=int(((self.compatible > 0) & ~used).sum()),
                   merge_risks=int((self.compatible > 1).sum()), multi_traversals=int((self.traversed > 1).sum()),
                   reference_F2=5*tp/(4*len(REF) + n), reference_agreement=ratio(tp, n),
                   isolated10=int((self.hit["found"] & STRATA["isolated10"]).sum()),
                   listening_seconds=self.g.seconds(self.mask, self.ledger.full),
                   event_seconds=np.diff(self.g.boxes[self.mask, :2], axis=1).sum())
        if detailed:
            out["strata"] = {k: dict(total=counts(v), **{m: counts(v & self.hit[m]) for m in ("matched", "found", "joint")})
                             for k, v in STRATA.items()}
            out["sensitivity"] = sensitivity(self)
        return out

    def archive(self):
        return dict(selected=self.selected.astype(np.int32), **self.assigns)


def gain(new, old):
    return {m: {k: dict(gained=counts(v & new.hit[m] & ~old.hit[m]),
                          lost=counts(v & ~new.hit[m] & old.hit[m])) for k, v in
                dict(all=np.ones(len(REF), bool), **STRATA).items()} for m in ("matched", "found", "time50", "joint")}


def date_arrays(out):
    n = out.g.dates[out.selected]
    h = np.array([sum(max(0., v["frames"]/SR - (SPEC["opening_seconds"] if k in OPEN and not out.ledger.full else 0.))
                      for k, v in INV.items() if day(k) == d)/3600 for d in DAYS])
    a = dict(hours=h, alerts=(n[:, None] == DAYS).sum(0))
    for k, mask in dict(total=np.ones(len(REF), bool), **out.hit).items():
        if k in ("total", "found", "matched", "time50", "joint", "typed", "right_on_match"):
            a[k] = np.array([counts(mask & (DATE == d)) for d in DAYS])
    a["isolated10"] = np.array([(out.hit["found"] & (DATE == d) & STRATA["isolated10"]).sum() for d in DAYS])
    return a


def resample(out, mul):
    a = date_arrays(out)
    b = {k: mul @ v for k, v in a.items()}
    b["per_hour"] = b["alerts"]/b["hours"]
    b["reference_F2"] = 5*b["matched"].sum(1)/(4*b["total"].sum(1) + b["alerts"])
    b["unmatched"] = b["alerts"] - b["matched"].sum(1)
    for k in ("found", "matched", "time50", "joint", "typed", "right_on_match"):
        if k in a:
            b[k + "_recall"] = np.divide(b[k], b["total"], out=np.full(b[k].shape, np.nan), where=b["total"] > 0)
    return b


BOOT = np.random.default_rng(SPEC["seed"]).multinomial(len(DAYS), [1/len(DAYS)] * len(DAYS),
                                                       size=SPEC["bootstrap"]["replicates"])
OMIT = np.ones((len(DAYS), len(DAYS)), int) - np.eye(len(DAYS), dtype=int)


def sensitivity(new, old=None):
    def diff(m):
        v = resample(new, m)
        if old is not None:
            w = resample(old, m)
            v = {k: v[k] - w[k] for k in v if k in w}
            v["relative_cost_change"] = (m @ date_arrays(new)["alerts"]) / w["alerts"] - 1.
        return v
    vals = diff(BOOT)
    q = SPEC["bootstrap"]["quantiles"]
    return dict(date_order=DAYS, by_date=date_arrays(new) if old is None else None,
                omitted={k: np.where(np.isfinite(v), v, None).tolist() for k, v in diff(OMIT).items()},
                conditional_90={k: np.nanquantile(v, q, axis=0).round(6).tolist() for k, v in vals.items()},
                valid_recall_draws=np.isfinite(vals["found_recall"]).sum(0))


def contrasts(new, old):
    a, b = new.summary(), old.summary()
    gained = new.g.uid[new.selected]
    lost = old.g.uid[old.selected]
    return dict(delta={k: np.subtract(a[k], b[k]) for k in ("matched", "found", "joint", "time50", "isolated10", "alerts")},
                exchanged=[len(np.setdiff1d(gained, lost)), len(np.setdiff1d(lost, gained))],
                references=gain(new, old), sensitivity=sensitivity(new, old))


def write_ledgers(path, results):
    """Assignment indices point into the corresponding ordered prediction file."""
    arrays(path, **{name + "__" + k: v for name, obj in results.items() for k, v in obj.archive().items()})
