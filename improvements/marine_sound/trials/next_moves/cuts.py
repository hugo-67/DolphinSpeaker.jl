"""Precision and recall at stricter cuts, with 95% intervals from drawing whole recordings again.    uv run trials/next_moves/cuts.py    # seconds"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np

sys.path.insert(0, str(HOME / "trials"))
from model_card import OUT

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
got = d["listed"][4]
base = d["predictions"][4][1][1]
rng = np.random.default_rng(0)


def stats(idx, cut):
    o = np.array([q for k in idx for q in got[k][cut]["opinions"]]).reshape(-1, 3)
    n = sum(got[k][cut]["n"] for k in idx)
    on = sum(got[k][cut]["on"] for k in idx)
    hit = [q for k in idx for _, q in got[k][cut]["found"]]
    sh = (o[:, 1] * o[:, 2]).sum() / max(o[:, 2].sum(), 1e-9)
    ma = rec[idx[0]]["marked_are"]
    hr = sum(rec[k]["seconds"] for k in idx) / 3600
    p = sh if ma is None else (on * ma + (n - on) * sh) / max(n, 1)
    return p, np.mean(hit) if hit else np.nan, (1 - p) * n / hr, n / hr, p * n / hr


for s in ("April 2026", "June 2026"):
    i = [k for k, r in enumerate(rec) if r["source"] == s]
    boot = [rng.integers(len(i), size=len(i)) for _ in range(400)]
    b0 = np.array([stats([i[j] for j in b], base)[:3] for b in boot])
    for c in (base, -3, -2, -1, 0):
        p, r, w, l, re = stats(i, c)
        b = np.array([stats([i[j] for j in q], c)[:3] for q in boot])
        D = b - b0
        f = lambda v: np.round(100 * np.nanpercentile(v, (2.5, 97.5))).astype(int).tolist()
        print(
            f"{s} cut {c:5.2f}: listed/h {l:4.1f}, real of them/h {re:4.1f}, wrong/h {w:3.1f}  precision {100 * p:3.0f}% {f(b[:, 0])}  recall {100 * r:3.0f}% {f(b[:, 1])}   change of precision {f(D[:, 0])}, of recall {f(D[:, 1])}"
        )
