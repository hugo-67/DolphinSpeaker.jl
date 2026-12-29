"""The numbers of the model card: every version of the naming step on the same recordings, always with a model that never heard them.

    uv run trials/model_card.py                    # two minutes. Writes local/card/predictions.pkl and local/card/numbers.json
    uv run trials/model_card_figures.py            # then the figures and the sound examples

Versions 1 and 2 come from the old folder (dugong_reviews) and need its artifacts. They use the first 42 and 48 of today's measurements, and are read here
with today's rules for joining lines and for telling dugongs from dolphins, so that only the naming models differ.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import pickle
import time

import numpy as np

from marine_sound import HOME, LOCAL, find, gate, name as N, near, around, beside, selftest, sources, train

OUT, OLD = LOCAL / "card", HOME.parent / "dugong_reviews"
VERSIONS, SPECIES = (1, 2, 3, 4), [N.NEITHER, N.DUGONG, N.DOLPHIN]
CUTS_V1 = [0.7916780197928548, -2.6027089115259328, -4.7626252717434365]                                 # find_calls.py
SWEEP = [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7]                                         # cuts for the curves, at dugong sites and at places without anything to follow
H, I = "humpback dolphin", "Irrawaddy dolphin"
quiet = lambda *a: None


def old(path):
    with np.load(path) as f:
        m = {k: f[k] for k in f.files}
    assert list(m["features"]) == N.FEATURES[:len(m["features"])]
    m.setdefault("classes", np.array(1))
    m.setdefault("species", np.array(SPECIES))
    return m


def models(v):
    """(which model judges a recording, the cuts of the stored version)"""
    if v >= 3:
        ms = train.kept(train.MODELS / f"names_v{v}")
        return lambda r: gate.judge(ms, r), [float(c) for c in N.load(HOME / f"weights/names_v{v}.npz")["cuts"]]
    if v == 1:
        m = old(OLD / "20261212_signal_machine/weights/names_april.npz")
        return lambda r: m, CUTS_V1
    at = OLD / "20261227_progress_review/artifacts/taught"
    ms = {k: old(at / f"names_version2_{k}.npz") for k in (*"ABCD", *(f"without_{p}_final" for p in ("LGK2021", "LGK2023", "LGK2025", "Sc1", "Sc6")))}
    ms["final"] = old(OLD / "20261212_signal_machine/weights/names_v2.npz")                              # the stored one has its cuts, too
    own = {"Langkawi 2021": "LGK2021", "Langkawi 2023": "LGK2023", "Langkawi 2025": "LGK2025", "Humpback 2024-05-22": "Sc1", "Humpback 2024-05-14": "Sc6"}
    return lambda r: ms[r["group"] if r["group"] in "ABCD" and r["group"] else f"without_{own[r['source']]}_final" if r["source"] in own else "final"], [float(c) for c in ms["final"]["cuts"]]


def chances(m, x):
    n = len(m["kind_weight"])
    if not len(x):
        return np.zeros((0, len(m["species"]))), np.zeros(0), np.zeros(0, bool)
    p = N.chances(m, x[:, :n])
    p = p if p.shape[1] > 2 else np.c_[p, np.zeros(len(p))]
    return p, *N.score(m, x[:, :n], p)


def predict(v, recordings):
    pick, cuts = models(v)
    out = []
    for r in recordings:
        m = pick(r)
        p, score, trill = chances(m, r["x"])
        out.append(dict(p=p, score=score, trill=np.asarray(trill, bool), species_known=m["species"]))
    return out, cuts


def taken(r, calls):
    """What each mark is taken for, dugong calls and whistles alike: (mark, type), "not heard" or "not listed"."""
    h, out = r["h"], []
    for a, b, low, high, means in r["marks"]:
        if means not in (*N.KINDS, H, I):
            continue
        on = lambda s, e, lo, hi: (np.minimum(b, e) - np.maximum(a, s) > 0.3 * (b - a)) & (np.minimum(high + 300, hi) > np.maximum(low - 300, lo))
        types = [c["type"] for c in calls if on(c["start"], c["end"], c["low"], c["high"])]
        dugong = [t for t in types if t in N.KINDS]
        said = ("not heard" if not on(h["start"], h["end"], h["low"], h["high"]).any() else means if means in types else dugong[0] if dugong else types[0] if types else "not listed")
        out.append((means, said, a, b, low, high))
    return out


def lists(job):
    """All that is counted in lists of calls, for one recording and one version at every cut."""
    r, cuts = job
    r, out = dict(r, lines=find.lines(r["h"])), {}
    for cut in cuts:
        calls = gate.listed(r, cut)
        d = gate.dugongs(calls)
        out[cut] = dict(n=len(d), types=Counter(c["type"] for c in calls), found=gate.found(r, d) if r["home"] else [], opinions=gate.opinions(r, d) if r["home"] else [],
                        on=sum(gate.on_mark(r, c) for c in d) if r["home"] else 0, whistles=gate.taken_for(r, calls) if r["species"] else [], calls=calls if cut == cuts[1] else None, taken=taken(r, calls) if cut == cuts[1] else None)
    return out


def auc(pos, neg, wp=None, wn=None):
    """Chance that a positive scores above a negative."""
    wp, wn = (np.ones(len(v)) if w is None else np.asarray(w, float) for v, w in ((pos, wp), (neg, wn)))
    o = np.argsort(neg)
    s, c = np.asarray(neg)[o], np.r_[0, np.cumsum(wn[o])]
    below, upto = c[np.searchsorted(s, pos, "left")], c[np.searchsorted(s, pos, "right")]
    return float((wp * (below + upto) / 2).sum() / wp.sum() / c[-1])


def between(pos, neg, of_pos, of_neg, n=300, wp=None, wn=None):
    """95% interval of the area under the curve, drawing whole recordings again."""
    rng, got = np.random.default_rng(0), []
    ups, uns = np.unique(of_pos, return_inverse=True), np.unique(of_neg, return_inverse=True)
    for _ in range(n):
        a = np.bincount(rng.integers(len(ups[0]), size=len(ups[0])), minlength=len(ups[0]))[ups[1]].astype(float)
        b = np.bincount(rng.integers(len(uns[0]), size=len(uns[0])), minlength=len(uns[0]))[uns[1]].astype(float)
        a, b = a * (1 if wp is None else wp), b * (1 if wn is None else wn)
        if a.sum() and b.sum():
            got.append(auc(pos, neg, a, b))
    return [round(float(q), 4) for q in np.percentile(got, [2.5, 97.5])]


def flat(recordings, predictions):
    """All heard lines of all recordings end to end. dug, dol: log-odds of a dugong, of any dolphin. which: share of the humpback dolphin among the two."""
    size = [len(r["x"]) for r in recordings]
    of = lambda k: np.repeat([str(r[k]) for r in recordings], size)
    out = dict(source=of("source"), species=of("species"), home=np.repeat([r["home"] for r in recordings], size), rec=np.repeat(np.arange(len(size)), size), word=np.concatenate([r["word"] for r in recordings]).astype("U40"), use=np.concatenate([r["use"] for r in recordings]))
    for v, (rows, _) in predictions.items():
        p = [q["p"] for q in rows]
        out[f"dug{v}"] = N.odds(np.concatenate([q[:, 1] for q in p]))
        out[f"dol{v}"] = N.odds(np.concatenate([q[:, 2:].sum(1) for q in p]))
    names = list(predictions[4][0][0]["species_known"])
    q = np.concatenate([q["p"] for q in predictions[4][0]])
    out["which"] = q[:, names.index(H)] / np.maximum(q[:, names.index(H)] + q[:, names.index(I)], 1e-12)
    return out


GROUPS = {"pitch and length": ["log_dur", "log_f", "log_fmin", "log_fmax"], "shape of the line": [*(f"shape{i}" for i in range(1, 6)), "rough", "bend_rate", "start_slope", "end_slope"], "loudness and clarity": ["peak_db", "mean_db", "decoy_db", "odds_mean", "odds_max", "odds_low", "filled", "log_score"],
          "harmonics": ["h2_db", "h3_db", "h05_db", "h15_db", "lines", "harmonic"], "envelope": ["attack", "centre", "am", "am_fast", "steady"], "calls nearby, 2 s to 10 min": list(near.NAMES), "surroundings, 1 and 10 min": list(around.NAMES), "what sounds beside it": [*beside.NAMES, *beside.COMPANY]}


def shuffled(job):
    """Areas under the curves when one group of measurements is shuffled among all heard lines."""
    group, recordings = job
    pick, _ = models(4)
    x = np.concatenate([r["x"] for r in recordings]).copy()
    rng = np.random.default_rng(1)
    if group:
        c = [N.FEATURES.index(n) for n in GROUPS[group]]
        x[:, c] = x[rng.permutation(len(x))][:, c]
    at, p = 0, []
    for r in recordings:
        n = len(r["x"])
        p.append(N.chances(pick(r), x[at:at + n]) if n else np.zeros((0, 4)))
        at += n
    names = list(pick(recordings[0])["species"])
    p, word, home = np.concatenate(p), np.concatenate([r["word"] for r in recordings]), np.repeat([r["home"] for r in recordings], [len(r["x"]) for r in recordings])
    species, use = np.repeat([r["species"] for r in recordings], [len(r["x"]) for r in recordings]), np.concatenate([r["use"] for r in recordings])
    pos, d = np.isin(word, N.KINDS) & home & use, p[:, 1]
    which = p[:, names.index(H)] / np.maximum(p[:, names.index(H)] + p[:, names.index(I)], 1e-12)
    return group, dict(places=auc(d[pos], d[~home & (species == "")]), humpback=auc(d[pos], d[word == H]), irrawaddy=auc(d[pos], d[word == I]), which=auc(which[word == H], which[word == I]))


def main():
    t = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    s, words = sources.read(HOME / "sources.toml")
    recordings, tests = sources.material(s, words, find.EAR, quiet), sources.selftests(s, find.EAR, quiet)
    with ProcessPoolExecutor(24, mp_context=multiprocessing.get_context("spawn")) as pool:
        importance = [pool.submit(shuffled, (g, recordings)) for g in ("", *GROUPS)]
        predictions = dict(zip(VERSIONS, pool.map(predict, VERSIONS, [recordings] * 4)))
        print(f"predicted, {time.time() - t:.0f} s", flush=True)
        jobs = [(dict(r, **p), predictions[v][1] + (SWEEP if r["home"] or not r["species"] else [])) for v in VERSIONS for r, p in zip(recordings, predictions[v][0])]
        got, order = [None] * len(jobs), sorted(range(len(jobs)), key=lambda i: -len(jobs[i][0]["x"]) * len(jobs[i][1]))             # the longest first
        for i, out in zip(order, pool.map(lists, (jobs[i] for i in order))):
            got[i] = out
        importance = dict(f.result() for f in importance)
    n = len(recordings)
    listed = {v: got[i * n:(i + 1) * n] for i, v in enumerate(VERSIONS)}
    print(f"listed, {time.time() - t:.0f} s", flush=True)
    hours = defaultdict(float)
    for r in recordings:
        hours[r["source"]] += r["seconds"] / 3600
    # calls added to every place, fainter and fainter
    sensitivity = []
    for v in (3, 4):
        pick, cuts = models(v)
        for source, z in tests.items():
            r = next(r for r in recordings if r["source"] == source)
            said, _ = selftest.judge(z, pick(r), cuts[1])
            for k in N.KINDS:
                for db in np.unique(z["fainter"]):
                    q = (z["fainter"] == db) & (z["kind"] == k)
                    sensitivity.append(dict(version=v, source=source, species=r["species"], home=r["home"], kind=k, db=int(db), n=int(q.sum()), **{w: int((said[q] == w).sum()) for w in ("dugong", "either", "dolphin", "heard", "missed")}))
    pickle.dump(dict(recordings=recordings, predictions=predictions, listed=listed, hours=dict(hours), sensitivity=sensitivity, importance=importance), (OUT / "predictions.pkl").open("wb"))
    print(f"done, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
