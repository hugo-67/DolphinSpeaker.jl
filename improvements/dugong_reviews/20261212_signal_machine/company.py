"""How many unannotated detections are calls? Estimated from company, not from labels or eyes.

Dugongs call in runs of similar calls. Accidents have similar neighbours only as
often as chance. For a group of detections let p be the share with a similar
voice within ten seconds. If calls have share a and other voices share b, the
group holds about (p - b) / (a - b) calls. `a` comes from annotated calls in
the same recordings' dates, `b` from the same detections against neighbour times
displaced within the file, so the recording's own density is kept.
"""
import numpy as np

import describe
import name as N
import score as S
import table as T

WINDOW = 10.0


def alike(t):
    """Per call: does a similar voice start within WINDOW seconds, really and at displaced times?"""
    col = describe.NAMES.index
    x = t["x"]
    z = np.stack([x[:, col("log_f")] / 0.35, x[:, col("log_dur")] / 1.0, x[:, col("shape2")] / 0.15, x[:, col("shape1")] / 0.25], 1)
    mid = np.array([(e["start"] + e["end"]) / 2 for e in t["ev"]])
    real, displaced = np.zeros(len(mid), bool), np.zeros(len(mid))
    for r in np.unique(t["rec"]):
        i = np.flatnonzero(t["rec"] == r)
        like = (np.abs(z[i][:, None] - z[i][None]) < 1).all(-1)
        gap = np.abs(mid[i][:, None] - mid[i][None])
        real[i] = (like & (gap > 0.06) & (gap < WINDOW)).any(1)
        length = 3000.0
        for shift in (0.23, 0.37, 0.61, 0.79):
            g = np.abs((mid[i][:, None] + shift * length) % length - mid[i][None])
            displaced[i] += (like & (g < WINDOW)).any(1) / 4
    return real, displaced


def estimate(t, score, bands=((0, 1233), (1233, 3000), (3000, 6166)), seed=0):
    real, displaced = alike(t)
    order = np.argsort(-score)
    marked = np.isin(t["word"], ("chirp", "trill"))
    free = t["word"] == ""
    rng = np.random.default_rng(seed)
    recs = np.unique(t["rec"])
    out = {}
    for lo, hi in bands:
        band = np.zeros(len(score), bool)
        band[order[lo:hi]] = True
        u, m = band & free, marked & band if (marked & band).sum() > 40 else marked
        share = lambda w: ((w * u * real).sum() / (w * u).sum(), (w * m * real).sum() / (w * m).sum(), (w * u * displaced).sum() / (w * u).sum())
        one = np.ones(len(score))
        p, a, b = share(one)
        boots = []
        for _ in range(400):                                          # whole recordings
            c = dict(zip(recs, rng.multinomial(len(recs), np.full(len(recs), 1 / len(recs)))))
            w = np.array([c[r] for r in t["rec"]], float)
            if (w * u).sum() and (w * m).sum():
                pp, aa, bb = share(w)
                boots.append((pp - bb) / max(aa - bb, 1e-3))
        out[f"{lo}-{hi}"] = dict(free=int(u.sum()), with_company=p, annotated_with_company=a, chance=b,
                                 calls=(p - b) / (a - b), low=float(np.percentile(boots, 5)), high=float(np.percentile(boots, 95)))
    return out


if __name__ == "__main__":
    import sys
    t = N.settled(T.load(sys.argv[1]))
    s = np.load(T.ART / sys.argv[1] / "named_by_sound.npy")
    for k, v in estimate(t, s).items():
        print(f"rank {k}: {v['free']} unannotated; company {v['with_company']:.2f} (annotated {v['annotated_with_company']:.2f}, "
              f"chance {v['chance']:.2f}) -> {100 * v['calls']:.0f}% calls [{100 * v['low']:.0f}, {100 * v['high']:.0f}]")
