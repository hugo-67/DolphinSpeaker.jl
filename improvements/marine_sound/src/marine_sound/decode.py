"""Turn the ear's cell-wise voice odds into events with a contour.

Best-path linking over the sparse set of plausible cells. A link may skip a few
frames (a snap, a fade) at a cost, and must agree with the predicted slope. The
event score is the sum of log-odds along its path.
"""
from numba import njit
import numpy as np
import torch
import torch.nn.functional as F

from .sound import B0, BINS, DF, FRAME

TOP = 6.0                                                            # a single cell counts at most this much


@njit(cache=True)
def _link(t, k, v, s, first, reach, gap_cost, off_cost, drop):
    """Cells sorted by frame. first[f] is the index of the first cell of frame f."""
    n = len(t)
    score = np.empty(n, np.float32)
    peak = np.empty(n, np.float32)
    prev = np.full(n, -1, np.int64)
    for i in range(n):
        best, arg = 0.0, -1
        for d in range(1, reach + 1):
            f = t[i] - d
            if f < 0:
                break
            for j in range(first[f], first[f + 1]):
                drift = 0.5 * (s[i] + s[j]) * d
                off = abs(k[i] - k[j] - drift)
                if off > 1.5 + 0.75 * d:
                    continue
                c = score[j] - gap_cost * (d - 1) - off_cost * max(0.0, off - 0.75)
                if c > best and c > peak[j] - drop:
                    best, arg = c, j
        score[i] = best + v[i]
        prev[i] = arg
        peak[i] = max(peak[arg], score[i]) if arg >= 0 else score[i]
    return score, prev


@njit(cache=True)
def _harvest(t, k, score, prev, floor, frames, bins, guard):
    order = np.argsort(-score)
    used = np.zeros((frames, bins), np.bool_)
    n = len(t)
    cells = np.empty(n, np.int64)
    start, length, value = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.float32)
    count = filled = 0
    for i in order:
        if score[i] < floor:
            break
        if used[t[i], k[i]]:
            continue
        j, end, base = i, filled, 0.0
        while j >= 0:
            if used[t[j], k[j]]:
                base = score[j]
                break
            cells[end] = j
            end += 1
            j = prev[j]
        for c in range(filled, end):
            a = cells[c]
            used[t[a], max(0, k[a] - guard):min(bins, k[a] + guard + 1)] = True
            b = prev[a]                                              # also claim skipped frames
            if b >= 0 and t[a] - t[b] > 1:
                for f in range(t[b] + 1, t[a]):
                    m = int(round(k[b] + (k[a] - k[b]) * (f - t[b]) / (t[a] - t[b])))
                    used[f, max(0, m - guard):min(bins, m + guard + 1)] = True
        if score[i] - base >= floor:
            start[count], length[count], value[count] = filled, end - filled, score[i] - base
            count += 1
            filled = end
    return start[:count], length[:count], value[:count], cells[:filled]


@njit(cache=True)
def _grow(t, k, v, s, first, end, way, claimed, most=60):
    """Follow the ridge outward from one end of an event through cells the detector itself would not count."""
    out = []
    i, misses = end, 0
    f, b, slope = t[i], float(k[i]), s[i]
    for _ in range(most):
        f += way
        if f < 0 or f + 1 >= len(first):
            break
        want = b + way * slope
        best, arg = -1e9, -1
        for j in range(first[f], first[f + 1]):
            off = abs(k[j] - want)
            if off <= 1.5 + misses and v[j] - off > best:
                best, arg = v[j] - off, j
        if arg < 0:
            misses += 1
            b = want
            if misses > 2:
                break
            continue
        if claimed[t[arg], k[arg]]:
            break
        misses = 0
        b, slope = float(k[arg]), 0.5 * (slope + s[arg])
        out.append(arg)
    return out


def ridges(logit, slope, order, faint=-3.0, prior=1.6, some=2 ** 16):
    """The few cells that matter, from maps [frames, BINS] on any device: above `faint`, and no weaker than their two neighbours in frequency.

    Gives plain arrays in order of time: frame, bin, log-odds, slope, harmonic. `prior` undoes the training weight on voice cells.
    """
    out = []
    for a in range(0, len(logit), some):
        v = logit[a:a + some].float() - prior
        w = F.pad(v, (1, 1), value=-99.0)
        t, k = torch.nonzero((v > faint) & (v >= w[:, :-2]) & (v >= w[:, 2:]), as_tuple=True)
        out.append((t + a, k, v[t, k], slope[a:a + some][t, k].float(), order[a:a + some][t, k]))
    return [torch.cat(q).cpu().numpy() for q in zip(*out)]


def decode(cells, frames, floor=6.0, cell=-1.0, reach=10, gap_cost=1.0, off_cost=1.0, drop=12.0):
    """Events from the cells of `ridges`.

    Cells above `cell` decide whether there is an event. Its ends are then
    followed outward through the fainter ones.
    """
    tf, kf, vf, sf, order = cells
    sf = sf * 50000.0 * FRAME / DF                                    # bins per frame
    strong = np.flatnonzero(vf > cell)
    if not len(strong):
        return []
    t, k = tf[strong], kf[strong]
    first = np.searchsorted(t, np.arange(frames + 1))
    score, prev = _link(t, k, np.minimum(vf[strong], TOP), sf[strong], first, reach, gap_cost, off_cost, drop)
    a, n, s, linked = _harvest(t, k, score, prev, floor, frames, BINS, 3)
    ff = np.searchsorted(tf, np.arange(frames + 1))
    claimed = np.zeros((frames, BINS), bool)
    for i in range(len(s)):
        c = linked[a[i]:a[i] + n[i]]
        claimed[t[c], k[c]] = True
    out = []
    for i in range(len(s)):
        c = strong[linked[a[i]:a[i] + n[i]][::-1]]
        before = _grow(tf, kf, vf, sf, ff, c[0], -1, claimed)
        after = _grow(tf, kf, vf, sf, ff, c[-1], 1, claimed)
        core = len(before), len(before) + len(c)                      # what the detector itself linked
        c = np.concatenate((np.array(before[::-1], np.int64), c, np.array(after, np.int64)))
        tt, kk = tf[c], kf[c]
        f = (kk + B0) * DF
        out.append(dict(score=float(s[i]), frame=tt.astype(np.int32), freq=f.astype(np.float32), odds=vf[c],
                        slope=(sf[c] * DF / FRAME).astype(np.float32), order=np.bincount(order[c], minlength=6)[1:6], core=core,
                        start=float((tt[0] - 0.5) * FRAME), end=float((tt[-1] + 0.5) * FRAME),
                        low=float(f.min()), high=float(f.max())))
    return sorted(out, key=lambda e: e["start"])
