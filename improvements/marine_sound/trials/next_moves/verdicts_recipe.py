"""April's verdicts in the real recipe: a judged sound counts as what it was judged to be. Against the same draws of version 4.

uv run trials/next_moves/verdicts_recipe.py    # twenty minutes. With --one: one draw, ten minutes
"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
# verdicts of April in the real recipe: the judged lines count as what they were judged to be. Three draws, against the same draws of version 4
import numpy as np, time, pickle, warnings

warnings.filterwarnings("ignore")
from marine_sound import find, gate, name as N, sources, train, teach

DRAWS = (0,) if "--one" in sys.argv else (0, 1, 2)
S = str(PUT)
quiet = lambda *a: None
W = 3.0  # a verdict weighs as much as three unmarked sounds
src = open(teach.__file__, encoding="utf-8").read()
a = """    marked, free = y == 1, y == 0
    rate = np.median(p[marked])                                      # how often a call gets marked
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[free]
    models = fit(BAGS, [(x[marked], 1, w[marked]), (x[free], 1, share), (x[free], 0, 1 - share), *others, *copies(marked)], seed)
"""
assert src.count(a) == 1
b = """    marked, free = y == 1, y == 0
    rate = np.median(p[marked])
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[free]
    said = home["said"][free]; known = said >= 0
    before = share.copy()
    share = np.where(known, said, share); mass = np.where(known, VERDICT, 1.0)
    models = fit(BAGS, [(x[marked], 1, w[marked]), (x[free], 1, share * mass), (x[free], 0, (1 - share) * mass), *others, *copies(marked)], seed)
    global SEEN
    SEEN = (before[known], said[known], before[~known].mean())
"""
src = (
    src.replace(a, b)
    .replace('for k in ("x", "start", "end", "word")}', 'for k in ("x", "start", "end", "word", "said")}')
    .replace(
        'return dict({k: r[k] for k in ("id", "source", "group", "home", "species", "seconds")}, ',
        'return dict({k: r[k] for k in ("id", "source", "group", "home", "species", "seconds")}, said=r["said"][r["use"]], ',
    )
    .replace("from . import", "from marine_sound import")
    .replace("from .sound", "from marine_sound.sound")
)
src = src.replace("def fit(bags", "VERDICT = 3.0\n\ndef fit(bags", 1)
open(S + "/teach_verdicts.py", "w").write(src)
sys.path.insert(0, S)
sys.path.insert(0, "trials")
import teach_verdicts as T
from model_card import auc


def run(job):
    kind, seed = job
    s, w = sources.read(HOME / "sources.toml")
    rec = [r for r in sources.material(s, w, find.EAR, quiet)]
    old = {str(m["without"]): m for m in train.kept(train.MODELS / ("names_v4" + (f"_again_{seed}" if seed else "")))}
    ms = [old[g] for g in ("", "A", "B", "C", "D")] if kind == "version 4" else [m for m, (k, g, _) in pickle.load(open(str(PUT) + "/verdict_models.pkl", "rb")) if k == seed]
    keep = [r for r in rec if r["home"]]
    ms = gate.finish(ms, rec)
    cut = float(ms[0]["cuts"][1])
    out = {}
    J = gate.judged(ms, keep)
    for src in ("April 2026", "June 2026"):
        q = [r for r in J if r["source"] == src]
        calls = [gate.dugongs(gate.listed(r, cut)) for r in q]
        hit = [v for r, c in zip(q, calls) for _, v in gate.found(r, c)]
        out[src] = (np.mean(hit), gate.real(q, calls), sum(map(len, calls)))
        A = []
        for g in sorted({r["group"] for r in q}):
            sc, vv = [], []
            for r in q:
                if r["group"] != g:
                    continue
                h = r["h"]
                for a, b, lo, hi, v, _ in r["ratings"]:
                    both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
                    like = np.where((h["low"] <= hi) & (h["high"] >= lo), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
                    if len(like) and like.max() >= 0.5:
                        sc.append(r["score"][int(like.argmax())])
                        vv.append(v)
            sc, vv = np.array(sc), np.array(vv)
            A.append((auc(sc, sc, vv, 1 - vv), vv.sum() * (1 - vv).sum()))
        out[src] += (np.average([a for a, _ in A], weights=[n for _, n in A]),)
    # places without dugongs: only the final model, which has heard them for both kinds: a comparison, not a test
    away = [r for r in rec if not r["home"] and not r["species"]]
    n = 0
    for r in away:
        p = N.chances(ms[0], r["x"])
        sc, tr = N.score(ms[0], r["x"], p) if len(r["x"]) else (np.zeros(0), np.zeros(0, bool))
        n += len(gate.dugongs(gate.listed(dict(r, species_known=ms[0]["species"], p=p, score=sc, trill=tr, lines=find.lines(r["h"])), cut)))
    out["away"] = n / sum(r["seconds"] for r in away) * 3600
    return kind, seed, out


def one(job):
    from threadpoolctl import threadpool_limits

    rec, seed, g = job
    with threadpool_limits(2):
        m = T.teach(rec, seed)
    return dict(m, without=np.array(g)), (seed, g, T.SEEN)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    t = time.time()
    s, w = sources.read(HOME / "sources.toml")
    rec = sources.material(s, w, find.EAR, quiet)
    n = 0
    for r in rec:
        said = np.full(len(r["x"]), -1.0)
        h = r["h"]
        if r["home"] and not r["exam"]:
            for a, b, low, high, v, _ in r["ratings"]:
                both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
                like = np.where((h["low"] <= high) & (h["high"] >= low), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
                if len(like) and like.max() >= 0.5:
                    said[int(like.argmax())] = v
                    n += 1
        r["said"] = said
    print("verdicts used", n, flush=True)
    jobs = [([T.lesson(r) for r in rec if not r["exam"] and r["group"] != g], seed, g) for seed in DRAWS for g in ("", "A", "B", "C", "D")]
    with ProcessPoolExecutor(7, mp_context=multiprocessing.get_context("spawn")) as p:
        got = list(p.map(one, jobs))
    pickle.dump(got, open(S + "/verdict_models.pkl", "wb"))
    print("taught", round(time.time() - t), "s", flush=True)
    for _, (seed, g, (b, v, rest)) in got:
        if seed == 0:
            print(
                f"without {g or '-'}: before, a rejected sound counted as {b[v == 0].mean():.2f} of a call, an unsure one {b[(v > 0) & (v < 1)].mean():.2f}, a confirmed one {b[v == 1].mean():.2f}, all other unmarked sounds {rest:.2f}"
            )
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as p:
        got = list(p.map(run, [(k, s) for k in ("version 4", "with verdicts") for s in DRAWS]))
    pickle.dump(got, open(str(PUT) + "/verdict_result.pkl", "wb"))
    for k in ("version 4", "with verdicts"):
        for src in ("April 2026", "June 2026"):
            v = np.array([o[src] for a, _, o in got if a == k])
            print(
                f"{k:14}{src}: recall {100 * v[:, 0].mean():.1f}%  precision {100 * v[:, 1].mean():.1f}% {np.round(100 * v[:, 1], 1).tolist()}  listed {v[:, 2].mean():.0f}  AUC of the verdicts {v[:, 3].mean():.3f} {np.round(v[:, 3], 3).tolist()}"
            )
        print("   taught places, false per hour", round(np.mean([o["away"] for a, _, o in got if a == k]), 2))
