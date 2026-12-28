"""Trial of 28 December 2026: are marked humpback whistles heard, and can dugong, humpback and Irrawaddy be told apart on trips never heard? About two minutes.

    CUDA_VISIBLE_DEVICES= /home/spin/miniconda3/bin/python species.py          # uses the old folder and the drive
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dugong_reviews" / "20261227_progress_review" / "scripts"))
from common import *
from collections import Counter
from compared import load
from more_places import MORE
import describe
from sklearn.ensemble import HistGradientBoostingClassifier as H
SHAPES = re.compile(r"^(w[ .]|upsweep|downsweep|concave|convex|sine|constant|whistle)", re.I)
trips = [t for t in MORE if t.startswith(("Dolphin", "Irrawaddy", "Sc"))]
X, sp, tr = [], [], []
print("trip: marked whistles, fundamentals | band of fundamentals | heard, all and fundamentals reaching below 14 kHz")
for trip in trips:
    rows, seen = [], set()
    for p in MORE[trip].rglob("*.txt"):
        if p.name.startswith("sel."): continue
        t = p.read_text(encoding="utf-8-sig", errors="replace")
        if "Begin Time (s)" not in t.split("\n", 1)[0]: continue
        for r in csv.DictReader(t.splitlines(), delimiter="\t"):
            l = (r.get("Types of sound") or r.get("Notes") or "").strip()
            if not SHAPES.match(l): continue
            a = float(r.get("File Offset (s)") or r["Begin Time (s)"]); b = a + float(r["End Time (s)"]) - float(r["Begin Time (s)"])
            k = (r.get("Begin File"), round(a, 2), round(float(r["Low Freq (Hz)"])))
            if k in seen: continue
            seen.add(k); rows.append((r.get("Begin File") or p.name.split(".Table")[0], a, b, float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]), not re.search(r"har", l, re.I)))
    if not rows: print(trip, "none"); continue
    kept = {p.stem.split("__")[1]: p for p in (WORK / "more").glob(f"{trip}__*.npz")}
    hs, got, use, lines = {}, [], [], set()
    for f, a, b, lo, hi, base in rows:
        stem = f.rsplit(".", 1)[0]
        key = next((k for k in kept if k == stem or k.endswith(stem)), None)
        if key is None: got.append(None); continue
        h = hs.setdefault(key, load(kept[key]))
        on = (np.minimum(b, h["end"]) - np.maximum(a, h["start"]) > 0.3 * (b - a)) & (np.minimum(hi + 300, h["high"]) > np.maximum(lo - 300, h["low"]))
        got.append(bool(on.any()))
        if base: lines |= {(key, int(i)) for i in np.flatnonzero(on)}
    base = np.array([r[5] for r in rows]); lo, hi = (np.array([r[i] for r in rows]) for i in (3, 4)); ok = np.array([g is not None for g in got]); g = np.array([bool(v) for v in got])
    inn = base & ok & (hi < 14000)
    print(f"{trip:18s} {len(rows):5d}, {base.sum():5d} | median {np.median(lo[base]):6.0f}-{np.median(hi[base]):6.0f} Hz, wholly in range {100*(hi[base]<14000).mean():3.0f}%, start below 14 kHz {100*(lo[base]<14000).mean():3.0f}% | heard: base {100*g[base&ok].mean():3.0f}%, base in range {100*g[inn].mean() if inn.any() else float('nan'):3.0f}% (matched files {ok.mean():.2f})")
    for k, i in lines: X.append(hs[k]["x"][i]); sp.append("Irrawaddy" if trip.startswith("Irr") else "humpback"); tr.append(trip)
d = april("april_b"); q = np.isin(d["word"], KINDS); xa = np.asarray(d["t"]["x"])[q]
X, sp, tr = np.concatenate((np.array(X), xa)), np.array(sp + ["dugong"] * len(xa)), np.array(tr + [f"April{g}" for g in d["group"][q]])
drop = [describe.NAMES.index(n) for n in ("peak_db", "mean_db", "decoy_db", "odds_mean", "odds_max", "odds_low", "log_score")]
for label, cols in (("all measurements of the sound itself", np.arange(X.shape[1])), ("without loudness", np.setdiff1d(np.arange(X.shape[1]), drop))):
    c = Counter(); per = {}
    for t in np.unique(tr):
        te = tr == t; trn = ~te
        w = np.zeros(len(tr))
        for s in np.unique(sp):
            ts = np.unique(tr[trn & (sp == s)])
            for v in ts: w[trn & (tr == v)] = 1 / len(ts) / (tr == v).sum()
        m = H(max_iter=200, learning_rate=0.05, max_leaf_nodes=10, min_samples_leaf=20, l2_regularization=5, random_state=0).fit(X[trn][:, cols], sp[trn], sample_weight=w[trn] * trn.sum() / w.sum())
        p = m.predict(X[te][:, cols]); per[t] = Counter(p); c.update(zip(sp[te], p))
    print("\nEach trip judged without itself,", label)
    for t, v in per.items(): print(f"   {t:18s} n {sum(v.values()):5d}  " + "  ".join(f"{k} {100*v[k]/sum(v.values()):3.0f}%" for k in ("dugong", "humpback", "Irrawaddy")))
