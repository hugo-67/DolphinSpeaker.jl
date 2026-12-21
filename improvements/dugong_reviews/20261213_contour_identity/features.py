"""Features computed before fitting. A query never counts itself or one of its siblings."""
import numpy as np

from common import HOP, INV, KINDS, SPEC, SR, by_file
import data
import describe
import table as T


def words(rec, ev):
    """Same half-track rule as table.note, with multi-disposition conflicts masked."""
    out = []
    notes = data.annotations()
    for k, e in zip(rec, ev, strict=True):
        rows = [r for r in notes.get(k, []) if r["start"] <= e["end"] and r["end"] >= e["start"]]
        labels = set()
        if rows:
            f, c = describe.contour(e)
            tt = f * HOP / SR
            for r in rows:
                slack = .15*(r["high"]-r["low"]) + 100
                inside = ((tt >= r["start"]-.02) & (tt <= r["end"]+.02) &
                          (c >= r["low"]-slack) & (c <= r["high"]+slack))
                if inside.mean() >= .5:
                    labels.add(r["kind"])
        out.append("conflict" if len(labels) > 1 else next(iter(labels), ""))
    return np.array(out)


def targets(word):
    return np.where(np.isin(word, KINDS), 1, np.where(word == "", 0, -1))


def context(box, feats, parent, duration, shift=0.):
    """Reproduce SM table.setting, excluding all siblings also when the timeline is rotated."""
    t = box[:, :2].mean(1)
    u = (t + duration * shift) % duration if shift else t
    cols = [describe.NAMES.index(n) for n in ("log_f","log_dur","shape1","shape2")]
    z = np.stack([feats[:, j] / s for j,s in zip(cols, (.25,.6,.08,.06))], 1)
    out = np.empty((len(t), len(T.NEAR)), np.float32)
    # Encode strings once. Equality is within a recording.
    p = np.unique(parent, return_inverse=True)[1]
    for i, x in enumerate(t):
        d = np.abs(u-x)
        away = (d > .06) & (p != p[i])
        for j, w in enumerate((2, 10, 60, 600)):
            out[i,j] = np.log1p((away & (d < w)).sum())
        sim = np.exp(-.5*((z-z[i])**2).sum(1))*away
        for j,w in enumerate((10, 60, 600)):
            out[i,j+4] = np.log1p((sim*(d<w)).sum())
        before, after = u[(u < x-.06) & (p != p[i])], u[(u > x+.06) & (p != p[i])]
        a = x-before.max() if len(before) else 600.
        b = after.min()-x if len(after) else 600.
        out[i,7:] = np.log(min(a,600)), np.log(min(b,600)), abs(np.log(a/b))
    return out


def neighbors(g, x, shifted=False):
    result = np.zeros((len(g), len(T.NEAR)), np.float32)
    for k, ix in g.files.items():
        result[ix] = context(g.boxes[ix], x[ix], g.pid[ix], INV[k]["frames"]/SR,
                             SPEC["shift"] if shifted else 0.)
    return result


def primary(g, t, pool, full=False):
    from projection import energy_rows
    from common import OUT
    from collections import Counter
    word = words(g.rec, g.ev)
    conflict = word == "conflict"
    assert np.array_equal(word[~conflict], t["word"][~conflict])
    x = t["x"]
    near = neighbors(g, x)
    changed = (near != t["near"]).any(1)
    if full:
        assert not changed.any()
    report = dict(conflicts=int(conflict.sum()), removed=dict(Counter(t["word"][conflict])),
                  label_counts=dict(Counter(word)), context_changed=int(changed.sum()),
                  changed_files=sorted(set(g.rec[changed])))
    features = {"S": x, "C": np.c_[x, near]}
    if not full:
        _, own = energy_rows(pool, t)
        features.update(displaced_refit=np.c_[x, neighbors(g, x, shifted=True)],
                        simple=np.c_[x[:, :2], near[:, 1]], local31=own, both63=np.c_[x, own])
    assert all(np.isfinite(v).all() for v in features.values())
    return features, word, report
