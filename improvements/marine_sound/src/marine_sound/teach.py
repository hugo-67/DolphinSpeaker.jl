"""Teach the naming step: which sounds are dugongs, which are dolphins of which species, and which are neither.

Only a part of it comes from marks:

  marked calls      are what they are marked as. Dugong calls are taught an octave higher, too, and with dolphins, fish and people around them. Whistles are
                    taught a little higher and lower, too. They weigh as much as their number, but no more than all marked dugong calls
  unmarked sounds   where dugongs live count partly as calls, by the chance that a first model gives them (Elkan and Noto 2008)
  other places      nothing there is a dugong. In a whistling stretch it is a dolphin, elsewhere a first model says how much of it is one
  single sounds     a few whistles laid over recordings of dugongs are still dolphins, and a few voices and fish are nothing

Which dolphin it is decides a second step, taught only with sounds that are certainly from one of them.

So the model cannot go by company alone: a run of high calls need not be dolphins, dolphins do not always come in a crowd, and a dugong may call among
them. Without marks of dolphins and with DRAWS = 1 this is the recipe of version 3 of the dugong tool, to the last digit.

A recording is a dict: x (one row of name.FEATURES for each sound), start, end, seconds, word (what each sound is marked as, "" if it is not marked),
home (do dugongs live there?), species (the animal that was followed there, or ""), source, group and id. `lesson` makes it from what sources.py gives.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np

from . import around, beside, computer, describe, name as N, near
from .sound import BINS

OCTAVE_UP, AMONG_DOLPHINS, AMONG_OTHERS = 0.2, 0.3, 0.1              # weight of these copies of the marked dugong calls, as a share of the marked calls. Among others up to twice as much, see `teach`
AROUND, COPIES = 1 / 3, 3                                            # octaves up or down to which whistles are moved, and how many there are of each then, with itself
WHISTLES, VOICES, VISITS = 200, 200, 80                              # weight of all single whistles, and of all single voices and fish. Over how many recordings each are laid
DRAWS = 5                                                            # so many times more examples are drawn, with the same weight in all. With 1 it is luck how the model does where people talk
PLACES, MORE_OTHERS, MOST = 1200, 6, 800                             # weight of all places without dugongs, and of all trips. How much more a sound counts there that is no whistle. Sounds from one recording
MANY, SHARE, LOW = 10, 0.4, np.log2(4000)                            # a whistling stretch: so many sounds within a minute, and this share of them above 7 kHz
CROWD = 100                                                          # sounds that are no whistles, for a recording to serve as company of fish or people
OUT = "leave out"                                                    # word for a mark that teaches nothing
SPECIES = 1000                                                       # weight of each species in the second step
FIRST, BAGS = 2, 6                                                   # models whose mean is taken, for the first look and in the end
OWN, INDEX = len(describe.NAMES), {n: i for i, n in enumerate(N.FEATURES)}
SIDE = slice(INDEX["comb"], INDEX["comb"] + len(beside.NAMES))       # what sounds beside the line itself
MEMORY = 1.5                                                         # GB for teaching one model

own = lambda x: np.concatenate((x[:, :OWN], x[:, SIDE]), 1)          # what a sound is by itself, without its company


def whistling(x, low=False):
    """Which sounds are in a whistling stretch: 60 to 97% of a meeting with humpback dolphins, 8% of April at the dugong site.

    low: a crowd around 4 kHz and higher counts, too. Only for trips with dolphins: Irrawaddy dolphins whistle at 4 to 6 kHz, but elsewhere this could be dugongs or fish.
    """
    return (np.expm1(x[:, INDEX["n60"]]) >= MANY) & ((x[:, INDEX["high60"]] >= SHARE) | (x[:, INDEX["pitch60"]] >= LOW) & low)


def octave_up(x, w, seed):
    """Each call twice more, 0.8 to 1.25 octaves up, together with everything around it."""
    rng, z = np.random.default_rng(seed), np.repeat(x, 2, 0)
    d = rng.uniform(0.8, 1.25, len(z)).astype(z.dtype)
    for n in ("log_f", "log_fmin", "log_fmax", "pitch60", "pitch600"):
        z[:, INDEX[n]] += d
    for s in (60, 600):
        h, up = z[:, INDEX[f"high{s}"]], z[:, INDEX[f"pitch{s}"]] > around.HIGH
        z[:, INDEX[f"high{s}"]] = np.where(up, np.maximum(h, rng.uniform(0.6, 1, len(z))), h)
    return z, np.repeat(w, 2) / 2


def up_and_down(x, seed):
    """Each marked whistle and two copies up to a third of an octave higher or lower, together with everything around them. Few trips must do for a species, and the next group may whistle at another pitch."""
    z = np.repeat(x, COPIES, 0)
    d = np.where(np.arange(len(z)) % COPIES == 0, 0, np.random.default_rng(seed).uniform(-AROUND, AROUND, len(z))).astype(z.dtype)
    for n in ("log_f", "log_fmin", "log_fmax", "pitch60", "pitch600"):
        z[:, INDEX[n]] += d
    return z


def in_company(guests, hosts, only):
    """The measurements of some guests when both sets of sounds are heard together. Each set: `own` measurements, start, end."""
    x, a, b = (np.concatenate(v) for v in zip(guests, hosts))
    g = guests[0][only]
    return np.concatenate((g[:, :OWN], near.setting([dict(start=s, end=e) for s, e in zip(a, b)], x, only), around.surroundings(x, a, b, only), g[:, OWN:], beside.company(x[:, OWN], a, b, only)), 1)


def with_others(home, marked, hosts, rng):
    """Marked calls with others around them: every recording with marks laid over one of the hosts, twice for each of DRAWS. Returns the rows, and which marked call each is.

    hosts: recordings, each with which of its sounds are the company. It is moved in time and repeated end to end.
    """
    rows, which = [], []
    for _ in range(2 * DRAWS):
        for r in np.unique(home["rec"][marked]):
            i = np.flatnonzero(home["rec"] == r)
            h, those = hosts[rng.integers(len(hosts))]
            shift, only = rng.uniform(0, h["seconds"]), np.flatnonzero(marked[i])
            k = np.arange(-1, int(home["end"][i].max() / h["seconds"]) + 2)[:, None] * h["seconds"] - shift
            others = np.tile(own(h["x"])[those], (len(k), 1)), (h["start"][those] + k).ravel(), (h["end"][those] + k).ravel()
            rows.append(in_company((own(home["x"][i]), home["start"][i], home["end"][i]), others, only))
            which.append(i[only])
    return np.concatenate(rows), np.concatenate(which)


def singly(home, use, hosts, rng, total):
    """A few of the hosts' sounds, 0.3 to 15%, laid over a recording from where dugongs live, where they have no company of their kind. Returns the rows and their weight."""
    rows, load, recs = [], [], np.unique(home["rec"][use])
    for _ in range(VISITS * DRAWS):
        h, those = hosts[rng.integers(len(hosts))]
        z = np.flatnonzero(those)
        z = z[rng.random(len(z)) < np.exp(rng.uniform(np.log(0.003), np.log(0.15)))]
        i, shift = np.flatnonzero(home["rec"] == recs[rng.integers(len(recs))]), rng.uniform(0, 3000)
        if len(z):
            a = (h["start"][z] + shift) % 3000
            rows.append(in_company((own(h["x"])[z], a, a + h["end"][z] - h["start"][z]), (own(home["x"][i]), home["start"][i], home["end"][i]), np.arange(len(z))))
            load.append(np.full(len(z), len(z) ** -0.5))
    load = np.concatenate(load)
    return np.concatenate(rows), load * total / load.sum()


def loads(away):
    """Weight of the sounds of each recording from elsewhere. All places together weigh as much as all trips together, and every trip the same, however long it
    was. Within a place or a trip, a recording counts with the square root of what was heard in it, so that one chorus cannot own the model."""
    size = defaultdict(float)
    for r in away:
        size[r["source"], r["species"]] += len(r["x"]) ** 0.5
    trips, places = [k for k in size if k[1]], sum(v for k, v in size.items() if not k[1])
    share = lambda r: 1 / size[r["source"], r["species"]] / len(trips) if r["species"] else 1 / places
    return [np.full(len(r["x"]), len(r["x"]) ** 0.5 * share(r) * PLACES / len(r["x"])) for r in away]


def trees(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier      # needed to teach names, not to use them
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=5.0, max_features=0.4, random_state=seed)


def fit(bags, parts, seed=0):
    """parts: (rows, class of all or of each, weight)"""
    x, y, w = (np.concatenate(v) for v in zip(*[(r, np.broadcast_to(k, len(r)), v) for r, k, v in parts]))
    keep = w > 1e-3
    return [trees(s + seed).fit(x[keep], y[keep], sample_weight=w[keep]) for s in range(bags)]


def chirp_or_trill(x, trill):
    """A rule for calls that are known to be dugongs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=min(200, len(x)), subsample=None), LogisticRegression(C=0.05, max_iter=2000)).fit(x, trill)


def pack(models, step=""):
    """Tree nodes of all bags end to end, as plain arrays that any version of the library can read. There is one tree for each class and stage, or one for both if there are two classes."""
    nodes, start, bag = [], [0], []
    for b, m in enumerate(models):
        for stage in m._predictors:
            for c, tree in enumerate(stage):
                nodes.append(tree.nodes)
                start.append(start[-1] + len(nodes[-1]))
                bag.append(b * len(stage) + c)
    n = np.concatenate(nodes)
    out = dict(tree_start=np.array(start), tree_bag=np.array(bag, np.int16), feature=n["feature_idx"].astype(np.int16), threshold=n["num_threshold"].astype(np.float64), left=n["left"].astype(np.int32),
                right=n["right"].astype(np.int32), leaf=n["is_leaf"].astype(bool), value=n["value"].astype(np.float64), base=np.concatenate([np.ravel(m._baseline_prediction) for m in models]).astype(np.float64),
               classes=len(models[0]._predictors[0]))
    return {step + k: v for k, v in out.items()}


def apart(sure, names):
    """The second step: which species of a family it is. sure: (rows, species) of the sounds in each recording that are certainly from one of these. Every species weighs the same, and a recording counts with the square root of its sounds. Nothing if no family has two."""
    which = [n for n in names if sum(N.family(n) == N.family(k) for k in names) > 1]
    parts = [(x[q], np.array([which.index(n) for n in of[q]]), np.full(q.sum(), q.sum() ** -0.5)) for x, of in sure if (q := np.isin(of, which)).any()]
    if not parts:
        return {}
    x, y, w = (np.concatenate(v) for v in zip(*parts))
    for c in range(len(which)):
        w[y == c] *= SPECIES / w[y == c].sum()
    return dict(pack(fit(BAGS, [(x, y, w)]), "which_"), which=np.array(which))


def lesson(r):
    """What a recording teaches, without anything else that is known about it."""
    return dict({k: r[k] for k in ("id", "source", "group", "home", "species", "seconds")}, x=r["x"][r["use"]], word=r["word"][r["use"]], start=r["h"]["start"][r["use"]], end=r["h"]["end"][r["use"]])


def teach(recordings, seed=0):
    """A naming model from these recordings, as plain arrays. Its cuts and the curve for the chance in percent are still missing."""
    home, away = ([r for r in recordings if r["home"] == at and len(r["x"])] for at in (True, False))
    if seed:                                                         # which examples are drawn depends on the order of the places, too
        away = [away[i] for i in np.random.default_rng(seed).permutation(len(away))]
    trip = [N.family(r["species"]) == N.DOLPHIN for r in away]
    stretch = [whistling(r["x"], t) & (r["word"] == "") for r, t in zip(away, trip)]
    # what each sound is for certain, or "". A whistling stretch where nobody followed a dolphin is of an unknown one
    certain = [np.where(q, r["species"] if t else N.DOLPHIN, r["word"]).astype("U40") for r, q, t in zip(away, stretch, trip)]
    names = {str(n) for c in certain for n in np.unique(c)} - {"", OUT}
    names = sorted(n for n in names if n != N.family(n) or not any(k != n and N.family(k) == n for k in names))              # a dolphin that nobody has named is one of those that have a name, if there are any
    classes = [N.NEITHER, N.DUGONG, *sorted({N.family(n) for n in names})]                               # the first step knows only families
    if len(classes) == 2 or not any(np.isin(r["word"], N.KINDS).any() for r in home):
        raise SystemExit("the sources need marked dugong calls, and at least one other animal that is marked or whistles")
    number = {c: i for i, c in enumerate(classes)}
    dolphin = number.get(N.DOLPHIN, -1)

    # where dugongs live. y: 1 a marked call, 0 not marked, -1 marked as something else
    size = [len(r["x"]) for r in home]
    fold, home = np.repeat([r["group"] for r in home], size), dict({k: np.concatenate([r[k] for r in home]) for k in ("x", "start", "end", "word")}, rec=np.repeat(np.arange(len(home)), size))
    x, y = home["x"], np.where(np.isin(home["word"], N.KINDS), 1, np.where(home["word"] == "", 0, -1))
    use, w, rng = y >= 0, np.ones(len(y)), np.random.default_rng(seed + 2)
    for r in np.unique(home["rec"][y == 1]):                         # each recording counts with the square root of its marks, so that one long bout cannot own the model
        q = (home["rec"] == r) & (y == 1)
        w[q] = 1 / np.sqrt(q.sum())
    w[y == 1] *= (y == 1).sum() / w[y == 1].sum()

    # elsewhere. kinds: the class of each sound, -2 nobody knows what, -3 marked as something that teaches nothing
    kinds = [np.array([-3 if v == OUT else number[N.family(v)] if v else -2 for v in c]) for c in certain]
    meetings = [(r, k == dolphin) for r, k, t in zip(away, kinds, trip) if t and (k == dolphin).any()]
    loud = [(r, k == -2) for r, k in zip(away, kinds) if (k == -2).sum() >= CROWD]                       # fish, people
    company, single = [], []                                         # (rows, which marked call each is, weight), and (rows, class, weight)
    for hosts, share, total, kind in ((meetings, AMONG_DOLPHINS, WHISTLES, dolphin), (loud, AMONG_OTHERS, VOICES, 0)):
        if hosts:
            company.append((*with_others(home, y == 1, hosts, rng), share))
            rows, load = singly(home, use, hosts, rng, total)
            single.append((rows, kind, load))
    free, marks = [], []                                             # (rows, class of each, weight)
    for r, load, k in zip(away, loads(away), kinds):
        i, j = np.flatnonzero(r["word"] == ""), np.flatnonzero(~np.isin(r["word"], ("", OUT)))
        some = i[np.sort(rng.choice(len(i), MOST, replace=False))] if len(i) > MOST else i               # enough of a long recording. What is left stands for the rest
        free.append((r["x"][some], k[some], load[some] * len(i) / max(len(some), 1) * np.where(k[some] == -2, MORE_OTHERS, 1)))
        marks.append((up_and_down(r["x"][j], seed + 7 + len(marks)), np.repeat(k[j], COPIES), np.full(COPIES * len(j), max(len(j), 1) ** -0.5 / COPIES)))
    m, kind, l = (np.concatenate(v) for v in zip(*free, *marks))
    marked = np.arange(len(m)) >= sum(len(f[0]) for f in free)
    more = 1.0                                                       # the more the marks of other animals weigh, the more the dugong calls among them do. Otherwise those are lost
    for c in np.unique(kind[marked]):
        q = marked & (kind == c)
        weight = min(q.sum() / COPIES, (y == 1).sum())
        l[q] *= weight / l[q].sum()
        more = max(more, 1 + weight / (y == 1).sum())
    sure = kind >= 0

    def copies(marked):
        up, up_w = octave_up(x[marked], w[marked], seed + 1)
        return (up, 1, up_w * OCTAVE_UP), *((rows[q], 1, w[which[q]] / (2 * DRAWS) * (share * more)) for rows, which, share in company for q in [marked[which]]), *single

    def chance(models, rows):
        """Mean chance of each class. One that a model was not taught has none."""
        out = np.zeros((len(rows), len(classes)))
        for v in models if len(rows) else ():
            out[:, v.classes_] += v.predict_proba(rows)
        return out / len(models)

    s = chance(fit(FIRST, [(x[use], y[use], w[use]), (m[sure], kind[sure], l[sure]), *copies(y == 1)], seed), m[~sure])
    s[:, :2] = 0                                                     # how much of each other sound is what. Nothing there is a dugong
    s[:, 0] = 1 - s[:, 2:].sum(1)
    others = (m[sure], kind[sure], l[sure]), *((m[~sure], c, l[~sure] * s[:, c]) for c in range(len(classes)) if c != 1)

    p = np.full(len(x), np.nan)
    for f in np.unique(fold[use]):                                   # each group of dates by a model of the others
        a, q = use & (fold != f), use & (fold == f)
        p[q] = chance(fit(FIRST, [(x[a], y[a], w[a]), *others, *copies(a & (y == 1))], seed), x[q])[:, 1]
    marked, free = y == 1, y == 0
    rate = np.median(p[marked])                                      # how often a call gets marked
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[free]
    models = fit(BAGS, [(x[marked], 1, w[marked]), (x[free], 1, share), (x[free], 0, 1 - share), *others, *copies(marked)], seed)
    spread, line = chirp_or_trill(x[marked], home["word"][marked] == "trill")
    return dict(pack(models), **apart([(r["x"], c) for r, c in zip(away, certain)], names), families=np.array(classes), species=np.array([*classes[:2], *names]), features=np.array(N.FEATURES), kind_quantiles=spread.quantiles_,
                kind_levels=spread.references_, kind_weight=line.coef_[0], kind_offset=line.intercept_[0], bins=BINS, marks=int(marked.sum()), heard=np.array([r["id"] for r in recordings]))


def one(job):
    """One model, in a process of its own."""
    from threadpoolctl import threadpool_limits
    recordings, seed, threads = job
    with threadpool_limits(threads):
        return teach(recordings, seed)


def together(jobs, say=lambda n: None):
    """Models for several lists of recordings, side by side on all cores. jobs: (recordings, seed). say: gets the number of those that are finished."""
    n = min(len(jobs), computer.workers(MEMORY))
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
        work = [pool.submit(one, (*j, max(1, computer.cores() // n))) for j in jobs]
        for k, w in enumerate(as_completed(work), 1):
            w.result()                                               # stops at the first error
            say(k)
        return [w.result() for w in work]


def with_tests(recordings, seeds=(0,), say=lambda n, of: None):
    """The final model, taught with all of these recordings that are not for the exam, and after it one model for each group, taught without that group. For each seed such a list."""
    recordings = [r for r in recordings if not r["exam"]]
    groups = ["", *sorted({r["group"] for r in recordings})]
    jobs = [([lesson(r) for r in recordings if r["group"] != g], seed) for seed in seeds for g in groups]
    models = [dict(m, without=g) for m, g in zip(together(jobs, lambda n: say(n, len(jobs))), groups * len(seeds))]
    return [models[i:i + len(groups)] for i in range(0, len(models), len(groups))]
