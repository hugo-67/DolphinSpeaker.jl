"""A second judge that sees only the sound itself, without its company: for the species, and for dugong or dolphin (as a share, or as a veto). All checks of the gate.

uv run trials/next_moves/own_judge.py          # twenty minutes. With --one: only the species, one draw, three minutes
"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import numpy as np, csv, pickle, multiprocessing, warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from marine_sound import find, gate, name as N, sources, train, teach

S = str(PUT)
quiet = lambda *a: None
plain = N.chances
WAY = dict(share=0.0, veto=0.0, species=0.0)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ex = lambda z: 1 / (1 + np.exp(-z))


def chances(m, x):
    """The chances of version 4, with a second judge that sees only the sound itself. WAY: how much it says about dugong or dolphin (share), or below which chance of a dugong it takes one away (veto), and how much about the species."""
    p = plain(m, x)
    if "own_dug" not in m or not len(x):
        return p
    z = teach.own(x).astype(np.float32)
    names = list(m["species"])
    h, i = names.index("humpback dolphin"), names.index("Irrawaddy dolphin")
    a, b = p[:, 1].copy(), p[:, 2:].sum(1)
    both = a + b
    q = a / np.maximum(both, 1e-12)
    if WAY["share"] or WAY["veto"]:
        o = np.mean([c.predict_proba(z)[:, 1] for c in m["own_dug"]], 0)
        q = ex((1 - WAY["share"]) * lg(q) + WAY["share"] * lg(o)) if WAY["share"] else np.where((o < WAY["veto"]) & (q > o), o, q)
    s = p[:, h] / np.maximum(b, 1e-12)
    s = ex((1 - WAY["species"]) * lg(s) + WAY["species"] * lg(np.mean([c.predict_proba(z)[:, 1] for c in m["own_which"]], 0)))
    out = p.copy()
    out[:, 1] = both * q
    out[:, h] = both * (1 - q) * s
    out[:, i] = both * (1 - q) * (1 - s)
    return out


N.chances = chances


def small(rec, without, seed):
    """dugong or dolphin, humpback or Irrawaddy, by the sound itself"""
    xs, ys, ws, x2, y2, w2 = [], [], [], [], [], []
    for r in rec:
        if r["exam"] or r["group"] == without:
            continue
        if r["home"]:
            q = np.isin(r["word"], N.KINDS) & r["use"]
            if q.any():
                n = q.sum()
                w = np.full(n, n**-0.5)
                up, uw = teach.octave_up(r["x"][q], w, seed)
                xs += [r["x"][q], up]
                ys += [np.ones(n), np.ones(len(up))]
                ws += [w, uw * 0.2]
        else:
            for c, k in (("humpback dolphin", 1), ("Irrawaddy dolphin", 0)):
                q = (r["word"] == c) & r["use"]
                if q.any():
                    n = q.sum()
                    z = teach.up_and_down(r["x"][q], seed)
                    w = np.full(len(z), n**-0.5 / 3)
                    x2.append(z)
                    y2.append(np.full(len(z), k))
                    w2.append(w)
    x2, y2, w2 = map(np.concatenate, (x2, y2, w2))
    for k in (0, 1):
        w2[y2 == k] *= 1000 / w2[y2 == k].sum()
    x1 = np.concatenate(xs)
    w1 = np.concatenate(ws)
    w1 *= 1000 / w1.sum()
    a = teach.trees(seed).fit(teach.own(np.r_[x1, x2]), np.r_[np.ones(len(x1)), np.zeros(len(x2))], sample_weight=np.r_[w1, w2 / 2])
    b = teach.trees(seed).fit(teach.own(x2), y2, sample_weight=w2)
    return a, b


def card(job):
    from threadpoolctl import threadpool_limits

    way, ks = job
    WAY.update(way)
    with threadpool_limits(4):
        s, w = sources.read(HOME / "sources.toml")
        rec, tests = sources.material(s, w, find.EAR, quiet), sources.selftests(s, find.EAR, quiet)
        out = []
        for k in ks:
            ms = train.kept(train.MODELS / ("names_v4" + (f"_again_{k}" if k else "")))
            if any(way.values()):
                for m in ms:
                    g = str(m["without"])
                    t = [small(rec, g, 10 * k + j) for j in range(3)]
                    m["own_dug"], m["own_which"] = [a for a, _ in t], [b for _, b in t]
            ms = gate.finish(ms, rec)
            c, table, wh = gate.card(ms, rec, tests)
            # a whistle judged as if it were alone: is the species right?
            al = []
            for r in rec:
                for c1 in ("humpback dolphin", "Irrawaddy dolphin"):
                    q = r["word"] == c1
                    if q.any() and not r["home"]:
                        m = gate.judge(ms, r)
                        p = chances(m, find.alone(r["x"][q]))
                        n = list(m["species"])
                        al.append((c1, (p[:, n.index(c1)] > p[:, 2:].sum(1) / 2).sum(), q.sum()))
            alone = {c1: sum(a for c, a, _ in al if c == c1) / sum(b for c, _, b in al if c == c1) for c1 in ("humpback dolphin", "Irrawaddy dolphin")}
            out.append(({a: v[0] for a, v in c.items()}, wh, alone))
    return way, ks, out


WAYS = [dict(species=1.0), dict(share=0.5, species=1.0), dict(share=1.0, species=1.0), dict(veto=0.1, species=1.0), dict(veto=0.25, species=1.0), dict(veto=0.4, species=1.0)]
if __name__ == "__main__":
    draws = (0,) if "--one" in sys.argv else (0, 1)
    ways = WAYS[:1] if "--one" in sys.argv else WAYS
    jobs = [(w, (k,)) for w in ways for k in draws]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        got = list(pool.map(card, jobs))
    pickle.dump(got, open(PUT / "own_judge.pkl", "wb"))
    for r in csv.DictReader(open(HOME / "spread.tsv"), delimiter="\t"):
        k = r["check"]
        print(f"{k[:76]:76} version 4: {r['again_0']:>7}{r['again_1']:>7} |", " | ".join(f"{out[0][0].get(k, float('nan')):6.2f}" for _, _, out in got))
    for way, ks, out in got:
        print(way, "draw", ks[0], "single whistles, judged as if alone, right:", {a: round(100 * b) for a, b in out[0][2].items()})
