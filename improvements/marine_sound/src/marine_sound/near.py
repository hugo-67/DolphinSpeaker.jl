"""What else is heard near a sound: how many others, how similar, how regular."""
import numpy as np

from . import describe

NAMES = ("n2", "n10", "n60", "n600", "alike10", "alike60", "alike600", "gap_before", "gap_after", "beat")
ALONE = (*[0.0] * 7, *[np.log(600)] * 2, 0.0)                        # the same for a sound without any company


def setting(ev, feats, only=None):
    """Company of each call: how many others, how similar, how regular. Self excluded. only: measure just these calls, among all."""
    n = len(ev)
    only = np.arange(n) if only is None else only
    out = np.zeros((len(only), len(NAMES)), np.float32)
    if not n:
        return out
    t = np.array([(e["start"] + e["end"]) / 2 for e in ev])
    col = {k: i for i, k in enumerate(describe.NAMES)}
    z = np.stack([feats[:, col["log_f"]] / 0.25, feats[:, col["log_dur"]] / 0.6, feats[:, col["shape1"]] / 0.08,
                  feats[:, col["shape2"]] / 0.06], 1)
    for k, i in enumerate(only):
        d = np.abs(t - t[i])
        away = d > 0.06
        for j, w in enumerate((2, 10, 60, 600)):
            out[k, j] = np.log1p((away & (d < w)).sum())
        like = np.exp(-0.5 * ((z - z[i]) ** 2).sum(1)) * away
        for j, w in enumerate((10, 60, 600)):
            out[k, 4 + j] = np.log1p((like * (d < w)).sum())
        before, after = t[(t < t[i] - 0.06)], t[(t > t[i] + 0.06)]
        a = t[i] - before.max() if len(before) else 600.0
        b = after.min() - t[i] if len(after) else 600.0
        out[k, 7], out[k, 8] = np.log(min(a, 600)), np.log(min(b, 600))
        out[k, 9] = abs(np.log(a / b))
    return out
