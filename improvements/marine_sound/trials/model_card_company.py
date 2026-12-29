"""Does the naming step go by the sound itself or by its company?    OMP_NUM_THREADS=2 uv run trials/model_card_company.py    # a minute. Prints areas under the curves and writes local/card/company.json

Held-out models of version 4, heard lines. For comparison: one measurement alone, and small models taught here with what a sound is by itself, each group of trips
or dates judged by one that never heard it.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import pickle

import numpy as np

from marine_sound import find, name as N, teach
from model_card import GROUPS, H, I, OUT, auc, flat, models

COMPANY = ["calls nearby, 2 s to 10 min", "surroundings, 1 and 10 min"]


def way(job):
    how, seed, recordings = job
    pick, _ = models(4)
    x = np.concatenate([r["x"] for r in recordings]).copy()
    c = [N.FEATURES.index(n) for g in (COMPANY if how == "company shuffled" else [g for g in GROUPS if g not in COMPANY]) for n in GROUPS[g]]
    if how.endswith("shuffled"):
        x[:, c] = x[np.random.default_rng(seed).permutation(len(x))][:, c]
    if how == "as if alone":
        x = find.alone(x)
    p, at = [], 0
    for r in recordings:
        p.append(N.chances(pick(r), x[at:at + len(r["x"])]) if len(r["x"]) else np.zeros((0, 4)))
        at += len(r["x"])
    return how, np.concatenate(p)


def small(job):
    """A model of trees for two classes, taught without one group."""
    x, y, w, test = job
    keep = ~test
    return teach.trees(0).fit(x[keep], y[keep], sample_weight=w[keep]).predict_proba(x[test])[:, 1]


def main():
    d = pickle.load((OUT / "predictions.pkl").open("rb"))
    rec, f = d["recordings"], flat(d["recordings"], d["predictions"])
    x, group = np.concatenate([r["x"] for r in rec]), np.repeat([r["group"] for r in rec], [len(r["x"]) for r in rec])
    calls, h, i, places = np.isin(f["word"], N.KINDS) & f["home"] & f["use"], f["word"] == H, f["word"] == I, ~f["home"] & (f["species"] == "")
    out, pitch = {}, x[:, N.FEATURES.index("log_f")]
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn")) as pool:
        ways = [("as it is", 0), ("as if alone", 0), *(("company shuffled", s) for s in range(3)), *(("the sound itself shuffled", s) for s in range(3))]
        got = {}
        for how, p in pool.map(way, [(*w, rec) for w in ways]):
            which = p[:, 3] / np.maximum(p[:, 2] + p[:, 3], 1e-12)              # species: neither, dugong, Irrawaddy dolphin, humpback dolphin
            out[f"{how}: humpback whistles called humpback, Irrawaddy whistles called Irrawaddy"] = [float((which[h] > 0.5).mean()), float((which[i] < 0.5).mean())]
            got.setdefault(how, []).append([auc(which[h], which[i]), float(((which[h] > 0.5).mean() + (which[i] < 0.5).mean()) / 2), auc(p[calls, 1], p[i, 1]), auc(p[calls, 1], p[h, 1]), auc(p[calls, 1], p[places, 1])])
        out |= {k: np.mean(v, 0).tolist() for k, v in got.items()}
        own = teach.own(x)
        for name, a, b, col in (("humpback against Irrawaddy", h, i, 0), ("calls against Irrawaddy whistles", calls, i, 2)):
            q = a | b
            y, g = a[q].astype(int), group[q]
            w = np.where(y == 1, 1 / y.sum(), 1 / (1 - y).sum()) * len(y) / 2
            for what, z in (("own measurements", own[q]), ("with company", x[q])):
                p = np.zeros(len(y))
                parts = [g == k for k in np.unique(g[g != ""])]
                parts = [t | (g == "") if n == 0 else t for n, t in enumerate(parts)] if (g == "").any() else parts
                for t, s in zip(parts, pool.map(small, [(z, y, w, t) for t in parts])):
                    p[t] = s
                if b is i and a is calls:                            # how many whistles of each trip are recognised if 2% of the calls may be lost, by this model and by version 4
                    for label, v in ((f"small model, {what}", p), ("version 4", f["dug4"][q] - f["dol4"][q])):
                        line = np.quantile(v[y == 1], 0.02)
                        out[f"whistles recognised at the price of 2% of the calls, {label}"] = {t: float((v[f["source"][q] == t] < line).mean()) for t in np.unique(f["source"][i])} | {"all": float((v[y == 0] < line).mean())}
                out[f"small model, {what}: {name}"] = dict(auc=auc(p[y == 1], p[y == 0]), balanced=float(((p[y == 1] > 0.5).mean() + (p[y == 0] < 0.5).mean()) / 2))
    out["pitch alone: humpback against Irrawaddy"] = auc(pitch[h], pitch[i])
    out["pitch alone: calls against Irrawaddy whistles"] = auc(-pitch[calls], -pitch[i])
    (OUT / "company.json").write_text(json.dumps(out, indent=1))
    print("AUC humpback/Irrawaddy, balanced right, AUC calls/Irrawaddy, calls/humpback, calls/places")
    for k, v in out.items():
        print(k, np.round(v, 4) if isinstance(v, list) else v)


if __name__ == "__main__":
    main()
