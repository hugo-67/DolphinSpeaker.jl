"""Known June calls added to recordings: what how_loud.py, among_dolphins.py and high_runs.py share.

What is heard does not depend on the naming model. So the GPU is needed once: the measurements of every heard sound that runs
along an added call are kept in artifacts/added/. Judging them with any naming model then takes a second (`judge`).
"""
import torch

from common import *
import describe                                                                    # noqa: E402
import ear                                                                         # noqa: E402
import selftest                                                                    # noqa: E402
from selftest import along, sound                                                  # noqa: E402

SR, STEP = 48000, 256
COL = {k: i for i, k in enumerate(describe.NAMES)}
KEPT = WORK / "added"


def on_marks(d):
    """Which June detections run through a marked call."""
    out = np.full(len(d["ev"]), "", "U5")
    refs = marks("june")
    for i, e in enumerate(d["ev"]):
        f, c = describe.contour(e)
        t = f * STEP / SR
        for a, b, lo, hi, kind in refs.get(d["rec"][i], []):
            if ((t >= a - 0.02) & (t <= b + 0.02) & (c >= lo - 150) & (c <= hi + 150)).mean() >= 0.6:
                out[i] = kind
    return out


redraw = lambda e, env: selftest.redraw(describe.contour(e)[1], env[:, 0])                                # a call without its background
put = lambda add, at, s, db, e: selftest.put(add, at, s, db, describe.contour(e)[1])                      # add one call at this level. Returns where it is


def bank(d, kinds=KINDS):
    """June's marked calls that stand out by 12 dB or more, redrawn: {kind: [(row, sound)]}. Neither the ear nor the names have ever used them."""
    kind, x = on_marks(d), d["t"]["x"]
    return {k: [(i, redraw(d["ev"][i], d["t"]["env"][i])) for i in np.flatnonzero((kind == k) & (x[:, COL["mean_db"]] >= 12))] for k in kinds}


def quiet(d):
    """June recordings with few voices and no marked call, in a fixed random order."""
    kind = on_marks(d)
    out = [k for k in np.unique(d["rec"]) if (d["rec"] == k).sum() < 25 and not (kind[d["rec"] == k] != "").any()]
    np.random.default_rng(11).shuffle(out)
    return out


class Listener:
    """The tool's ear: heard sounds and their own measurements, what sounds beside them at the end."""

    def __init__(self):
        self.net, self.front = ear.load(SM / "weights" / "ear_april.pt"), ear.Front()

    def __call__(self, w):
        return selftest.listen(self.net, self.front, w)


def scatter(rng, n, calls_, d, size, levels, busy=()):
    """Calls at random places in n samples of sound, alone or in runs of `size`, nowhere near `busy`: the sound to add and [(level, [call])]."""
    add, groups, at = np.zeros(n, np.float32), [], 6.0
    while at < n / SR - 20:
        db, g = levels[rng.integers(len(levels))], []
        for _ in range(size):
            i, s = calls_[rng.integers(len(calls_))]
            end = at + len(s) / SR
            if not any(a < end + 0.1 and b > at - 0.1 for a, b in busy):
                g.append(put(add, at, s, db, d["ev"][i]))
            at = end + (rng.uniform(0.45, 0.9) if size > 1 else 0)
        groups.append((db, g))
        at += rng.uniform(9, 13)
    return add, groups


class Notes:
    """What was heard of every added call: its tag, and the measurements of the sounds that follow it."""

    def __init__(self):
        self.tag, self.rows, self.call = [], [], []

    def add(self, tag, rows):
        self.rows += list(rows)
        self.call += [len(self.tag)] * len(rows)
        self.tag.append(tag)

    def groups(self, tag, groups, base, bx, ev, fx):
        """Each group is judged as if only it had been added: what else was added elsewhere must not count as company."""
        for db, g in groups:
            on = [along(ev, c) for c in g]
            use = sorted({i for q in on for i in q})
            m = dict(zip(use, measurements(base + [ev[i] for i in use], np.concatenate((bx, fx[use])))[len(base):])) if use else {}
            for q in on:
                self.add(f"{tag}|{db}", [m[i] for i in q])

    def save(self, path, **more):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, tag=np.array(self.tag), call=np.array(self.call, int), rows=np.array(self.rows, np.float32).reshape(len(self.rows), len(MEASURED)), **more)


def tool(version):
    """The naming model of this version of the tool, and its default cut."""
    names = N.load(SM / "weights" / ("names_april.npz" if version == 1 else f"names_v{version}.npz"))
    return names, BALANCED if version == 1 else float(names["cuts"][1])


def judge(paths, names, cut):
    """{tag: [added, heard, listed as a dugong, as dolphin or dugong, as a dolphin]}. names: a model, or a function that gives one for a file."""
    out = defaultdict(lambda: np.zeros(5, int))
    for p in paths:
        with np.load(p) as z:
            tag, call, rows, m = z["tag"], z["call"], z["rows"], names(z) if callable(names) else names
        kind = N.who(N.chances(m, given(m, rows)), cut) if len(rows) else np.zeros(0, int)
        best = {k: np.isin(np.arange(len(tag)), call[kind == k]) for k in (N.DUGONG, N.EITHER, N.DOLPHIN)}
        best[N.EITHER] &= ~best[N.DUGONG]
        best[N.DOLPHIN] &= ~best[N.DUGONG] & ~best[N.EITHER]
        got = np.stack((np.ones(len(tag), int), np.isin(np.arange(len(tag)), call), best[N.DUGONG], best[N.EITHER], best[N.DOLPHIN]), 1)
        for t in np.unique(tag):
            out[str(t)] += got[tag == t].sum(0)
    return out
