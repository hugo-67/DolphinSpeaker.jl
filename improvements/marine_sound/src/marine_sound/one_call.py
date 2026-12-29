"""Which heard lines make up one call, and which are machine tones.

One heard line is one call (the owner, 27 December 2026). Lines are joined when they
  - run together at the same pitch, or at two or three times the pitch: harmonics,
  - follow each other without a gap at the same pitch,
  - are trills at the same pitch with a pause of at most half a second.
Lines that sound together at any other ratio stay apart, because more than one
animal can call at the same time.
"""
import numpy as np

from .sound import FRAME

SAME, HARMONIC = 0.10, 0.06                                          # octaves
HARMONICS = (2, 3)                                                   # no peak at 1.5 or 4 among 710 pairs that sound together
TOUCH, PAUSE = 0.02, 0.5                                             # seconds
STEP = 0.15                                                          # octaves between the end of one line and the start of the next
FLAT = ((100.0, 0.0, 0.3), (0.0, 0.04, 1.0))                         # spans at most this many Hz, or this share of its pitch, for at least so many seconds


def flat(low, high, start, end):
    """Almost level and not short: an engine or a boat."""
    return np.any([(high - low <= hz) & (end - start >= s) if hz else (high - low <= part * low) & (end - start >= s) for hz, part, s in FLAT], 0)


def shared(fa, fb):
    """Frames in which both lines sound."""
    return np.arange(max(fa[0], fb[0]), min(fa[-1], fb[-1]) + 1)


def together(fa, ya, fb, yb):
    """Two lines that overlap in time: do they move as one?"""
    g = shared(fa, fb)
    base = np.interp(g, fa, ya)
    for shift in range(-2, 3):                                       # a few milliseconds change the ratio of steep sweeps
        q = np.log2(np.interp(g + shift, fb, yb) / base)
        m = np.median(q)
        off = np.median(np.abs(q - m))
        if off + abs(m) < SAME or any(off + abs(abs(m) - np.log2(r)) < HARMONIC for r in HARMONICS):
            return True
    return False


def same_call(a, b, trills=False):
    """Two lines (frame, freq). `trills`: both are trills, so a short pause does not separate them."""
    (fa, ya), (fb, yb) = (a, b) if a[0][-1] <= b[0][-1] else (b, a)
    gap = (max(fa[0], fb[0]) - min(fa[-1], fb[-1])) * FRAME
    if gap <= -2 * FRAME:
        return together(fa, ya, fb, yb)
    if gap <= TOUCH:
        return abs(np.log2(yb[0] / ya[-1])) < STEP
    return bool(trills and gap <= PAUSE and abs(np.log2(np.median(yb[:5]) / np.median(ya[-5:]))) < STEP)


def join(lines, start, end, trill):
    """Lists of line numbers, one list per call, for the lines of one recording."""
    up = list(range(len(lines)))

    def root(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    order = np.argsort(start, kind="stable")
    reach = end + np.where(trill, PAUSE, TOUCH)
    longest = max(reach - start, default=0)
    for n, i in enumerate(order):
        for j in order[n + 1:]:
            if start[j] > start[i] + longest:
                break
            if start[j] <= reach[i] and root(i) != root(j) and same_call(lines[i], lines[j], trill[i] and trill[j]):
                up[root(j)] = root(i)
    out = {}
    for i in order:
        out.setdefault(root(i), []).append(int(i))
    return list(out.values())


def lowest(lines):
    """Which lines of one call are not a harmonic of another one. They set the box in the table."""
    keep = []
    for i, (fi, yi) in enumerate(lines):
        above = False
        for j, (fj, yj) in enumerate(lines):
            g = shared(fi, fj)
            if i != j and len(g) > 2 and np.median(np.interp(g, fi, yi) / np.interp(g, fj, yj)) > 1.5:
                above = True
        if not above:
            keep.append(i)
    return keep or [0]
