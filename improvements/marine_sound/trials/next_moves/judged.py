"""What are the wrong sounds at the dugong site, by the owner's verdicts? Writes local/card/next/judged.pkl, which verdicts.py and steady.py need.    uv run trials/next_moves/judged.py    # seconds"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np, warnings

warnings.filterwarnings("ignore")
from marine_sound import name as N

sys.path.insert(0, str(HOME / "trials"))
from model_card import OUT

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
pred, cuts = d["predictions"][4]
cut = cuts[1]
F = {n: i for i, n in enumerate(N.FEATURES)}
rows = []
for k, (r, q) in enumerate(zip(rec, pred)):
    h = r["h"]
    if not r["ratings"]:
        continue
    score = q["score"]
    use = r["use"]
    lst = N.who(q["p"], cut, q["species_known"]) == N.DUGONG
    strict = (N.who(q["p"], cuts[0], q["species_known"]) == N.DUGONG) & use
    for a, b, low, high, v, w in r["ratings"]:
        both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
        like = np.where((h["low"] <= high) & (h["high"] >= low), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
        if len(like) and like.max() >= 0.5:
            j = int(like.argmax())
            x = r["x"][j]
            o = strict.copy()
            o[j] = False
            t = h["start"][j]
            near = (np.abs(h["start"] - t) < 60) & lst & use
            near[j] = False
            rows.append(
                dict(
                    src=r["source"],
                    rec=k,
                    group=r["group"],
                    j=j,
                    v=v,
                    w=w,
                    score=score[j],
                    listed=bool(lst[j]),
                    trill=bool(q["trill"][j]),
                    marked=r["word"][j] in N.KINDS,
                    x=x,
                    strict_in_rec=int(o.sum()),
                    strict60=int((o & (np.abs(h["start"] - t) < 60)).sum()),
                    listed60=int(near.sum()),
                    kHz=(h["low"][j] + h["high"][j]) / 2000,
                    len=h["end"][j] - h["start"][j],
                    db=x[F["mean_db"]],
                    odds=x[F["odds_mean"]],
                )
            )
pickle.dump(rows, open(str(PUT) + "/judged.pkl", "wb"))


def prec(sel, name):
    s = [r for r in rows if r["listed"] and sel(r)]
    if len(s) < 4:
        return
    v = np.array([r["v"] for r in s])
    w = np.array([max(r["w"], 1e-9) for r in s])
    print(
        f"   {name:38} n {len(s):4}  real {100 * (v * w).sum() / w.sum():5.0f}%  sure yes {(v == 1).sum():3} unsure {((v > 0) & (v < 1)).sum():3} no {(v == 0).sum():3}   share of the wrong ones {100 * ((1 - v) * w).sum() / T:4.0f}%"
    )


for src in ("April 2026", "June 2026"):
    base = lambda r, src=src: r["src"] == src
    T = sum((1 - r["v"]) * max(r["w"], 1e-9) for r in rows if r["listed"] and base(r))
    print("==", src)
    prec(base, "all listed and judged")
    prec(lambda r: base(r) and r["marked"], "on a mark")
    prec(lambda r: base(r) and not r["marked"], "not marked")
    u = lambda r: base(r) and not r["marked"]
    prec(lambda r: u(r) and not r["trill"], "chirps")
    prec(lambda r: u(r) and r["trill"], "trills")
    for lo, hi in ((-9, 5), (5, 7), (7, 9), (9, 12), (12, 40)):
        prec(lambda r: u(r) and lo <= r["db"] < hi, f"loudness {lo} to {hi} dB")
    for lo, hi in ((0, 2.5), (2.5, 3.5), (3.5, 5), (5, 7), (7, 14)):
        prec(lambda r: u(r) and lo <= r["kHz"] < hi, f"pitch {lo} to {hi} kHz")
    for lo, hi in ((0, 1), (1, 5), (5, 20), (20, 999)):
        prec(lambda r: u(r) and lo <= r["strict_in_rec"] < hi, f"{lo} to {hi - 1} other near-certain calls in the hour")
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 999)):
        prec(lambda r: u(r) and lo <= r["listed60"] < hi, f"{lo} to {hi - 1} other listed within a minute")
