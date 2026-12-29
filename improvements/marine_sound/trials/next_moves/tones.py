"""How many wrong calls are there per hour, and can tones be left out that always have the same pitch?    uv run trials/next_moves/tones.py    # seconds"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np

sys.path.insert(0, str(HOME / "trials"))
from collections import Counter, defaultdict
from model_card import OUT

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
got = d["listed"][4]
cut = d["predictions"][4][1][1]
rng = np.random.default_rng(0)
print("== wrong calls per hour at the dugong site, by the verdicts, and what a constant number would say")


def est(idx):
    o = np.array([q for k in idx for q in got[k][cut]["opinions"]]).reshape(-1, 3)
    n = sum(got[k][cut]["n"] for k in idx)
    on = sum(got[k][cut]["on"] for k in idx)
    hrs = sum(rec[k]["seconds"] for k in idx) / 3600
    ma = rec[idx[0]]["marked_are"]
    sh = (o[:, 1] * o[:, 2]).sum() / max(o[:, 2].sum(), 1e-9)
    p = sh if ma is None else (on * ma + (n - on) * sh) / n
    return n / hrs, p, (1 - p) * n / hrs, (o[:, 2] > 0).sum()


A = [k for k, r in enumerate(rec) if r["source"] == "April 2026"]
J = [k for k, r in enumerate(rec) if r["source"] == "June 2026"]
parts = [("April, " + g, [k for k in A if rec[k]["group"] == g]) for g in "ABCD"] + [("April", A), ("June", J)]
for n, i in parts:
    l, p, w, c = est(i)
    bs = [est([i[j] for j in rng.integers(len(i), size=len(i))])[2] for _ in range(300)]
    print(
        f"{n:10} listed/h {l:5.1f}  real {100 * p:4.0f}%  wrong/h {w:4.1f} [{np.nanpercentile(bs, 2.5):.1f}, {np.nanpercentile(bs, 97.5):.1f}]  verdicts {c}   with 3.1 wrong per hour: real {100 * max(0, 1 - 3.1 / l):4.0f}%"
    )
print("== tones that always have the same pitch in a recording day")
# a line is level if it moves less than 150 Hz. It belongs to a fixed tone if at least MIN level lines of the same source folder/day lie within 60 Hz of it and they are much more than at neighbouring pitches
dep = lambda r: (r["source"], r["name"].rsplit("/", 1)[0])
by = defaultdict(list)
for k, r in enumerate(rec):
    by[dep(r)].append(k)


def fixed(k_all, least, times):
    lo = np.concatenate([rec[k]["h"]["low"] for k in k_all])
    hi = np.concatenate([rec[k]["h"]["high"] for k in k_all])
    mid = (lo + hi) / 2
    lev = (hi - lo) < 150
    m = np.sort(mid[lev])
    cnt = lambda a, b: np.searchsorted(m, b) - np.searchsorted(m, a)
    near = cnt(mid - 60, mid + 60)
    side = (cnt(mid - 600, mid + 600) - near) / 9.0
    return lev & (near >= least) & (near >= times * np.maximum(side, 1))


for least, times in ((10, 5), (20, 5), (20, 10), (30, 10)):
    lost = Counter()
    had = Counter()
    names = Counter()
    for dkey, ks in by.items():
        f = fixed(ks, least, times)
        at = 0
        for k in ks:
            r = rec[k]
            n = len(r["x"])
            q = f[at : at + n]
            at += n
            for w in np.unique(r["word"]):
                if w and w != "leave out":
                    had[str(w)] += int((r["word"] == w).sum())
                    lost[str(w)] += int((q & (r["word"] == w)).sum())
            for c in got[k][cut]["calls"]:
                if q[c["lines"]].all():
                    names[(r["source"], c["type"])] += 1
    print(
        f"at least {least}, {times} times as many: marked lines lost",
        {k: f"{lost[k]} of {had[k]}" for k in had},
        "\n    listed calls that would go:",
        {f"{a}: {b}": n for (a, b), n in names.most_common(9)},
    )
