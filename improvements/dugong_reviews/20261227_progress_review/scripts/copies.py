"""Is any recording a copy or a cut-out of another? Then it would count twice, and a place that a test model never heard could have been heard after all.

    python scripts/copies.py       # ten seconds, reads only what was heard

A copy holds the same sounds, all shifted by the same time. Found on 28 December 2026: one, a cut-out of 32 minutes among the recordings of the humpback trip of
9 February 2020. Version 3 was taught with it, so its trip has a little more weight and counts 35 of its entries twice. Leave it out of the next version.
"""
from concurrent.futures import ProcessPoolExecutor

from common import *
from answers import NAMES, deployment

SAME, LOUD = 0.02, 1.0                                               # largest difference in length and pitch (as logarithms), and in dB
PITCH, PEAK = MEASURED.index("log_f"), MEASURED.index("peak_db")


def heard():
    out = []
    for name in NAMES:
        for p, kept in deployment(name)[1].items():
            with np.load(kept) as z:
                out.append((name, p.name, z["start"], z["x"][:, :4], z["x"][:, PEAK]))
    return out


def shifted(i):
    """Recordings after the i-th that hold at least five of its sounds, and one in ten, in the same order: how many, and how much later."""
    out, (name, file, s, x, loud) = [], ALL[i]
    for name2, file2, t, y, loud2 in ALL[i + 1:] if len(s) >= 5 else ():
        order = np.argsort(y[:, PITCH])
        lo, hi = (np.searchsorted(y[order, PITCH], x[:, PITCH] + d) for d in (-SAME / 5, SAME / 5))
        if (hi - lo).sum() < 5:
            continue
        a, b = np.repeat(np.arange(len(s)), hi - lo), order[np.concatenate([np.arange(u, v) for u, v in zip(lo, hi)])]
        like = (np.abs(x[a] - y[b]) < SAME).all(1) & (np.abs(loud[a] - loud2[b]) < LOUD)
        a, later = a[like], np.round((s[a[like]] - t[b[like]]) / 0.05)
        if len(a):
            value, many = np.unique(later, return_counts=True)
            k = value[many.argmax()]
            n = len(np.unique(a[np.abs(later - k) <= 1]))
            if n >= max(5, 0.1 * min(len(s), len(t))):
                out.append(f"{n} sounds are the same, {k * 0.05:.1f} s apart: {name}, {file} ({len(s)} sounds) and {name2}, {file2} ({len(t)} sounds)")
    return out


ALL = heard()                                                         # the processes below share it

if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        found = [q for v in pool.map(shifted, range(len(ALL)), chunksize=4) for q in v]
    print(f"{len(ALL)} recordings, {sum(len(q[2]) for q in ALL)} sounds, {len(found)} copies or cut-outs")
    print("\n".join(found))
