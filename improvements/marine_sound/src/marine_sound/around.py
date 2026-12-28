"""How high are the sounds around this one?

Dolphins whistle in dense groups with most sounds above 7 kHz. The dugong site has about one sound a minute, most of them
around 4 kHz. So a high chirp among high whistles is a dolphin, and the same chirp among low ones may be a dugong. Taught
with whole dolphin recordings, no annotation needed.
"""
import numpy as np

from . import describe

NAMES = tuple(f"{what}{seconds}" for seconds in (60, 600) for what in ("pitch", "high", "above"))
HIGH = np.log2(7000)
MANY, WINDOW = 50, 600                                               # high sounds within so many seconds. Dolphin groups made 200 to 1,400, the harmonics of a busy dugong 30
PITCH = describe.NAMES.index("log_f")


def surroundings(x, start, end, only=None):
    """For every sound: median pitch (octaves) of what is heard within 1 and within 10 minutes, the share of it above 7 kHz, and how far this one lies above that median.

    only: measure just these sounds, among all.
    """
    t, f = (start + end) / 2, x[:, PITCH]
    order = np.argsort(t, kind="stable")
    only = np.arange(len(t)) if only is None else only
    ts, fs, out = t[order], f[order], np.zeros((len(only), len(NAMES)), np.float32)
    for n, i in enumerate(only):
        for k, w in enumerate((60, 600)):
            a, b = np.searchsorted(ts, t[i] - w, "right"), np.searchsorted(ts, t[i] + w, "left")
            g = fs[a:b][np.abs(ts[a:b] - t[i]) > 0.06]                # not itself, nor what sounds at the same moment
            out[n, 3 * k] = np.median(g) if len(g) else f[i]
            out[n, 3 * k + 1] = (g > HIGH).mean() if len(g) else 0
            out[n, 3 * k + 2] = f[i] - out[n, 3 * k]
    return out


def alone(x):
    """The same for a sound without any company."""
    out = np.zeros((len(x), len(NAMES)), np.float32)
    out[:, 0] = out[:, 3] = x[:, PITCH]
    return out


def dolphins(x, start, end, level):
    """Is there a stretch of ten minutes with many high sounds, more than low ones, as dolphins make them? Level tones (`level`) do not count: they are machines."""
    if not len(start):
        return False
    t, high = (start + end)[~level] / 2, x[~level, PITCH] > HIGH
    every, those = np.sort(t), np.sort(t[high])
    for i, a in enumerate(those):
        n = np.searchsorted(those, a + WINDOW, "left") - i
        if n >= MANY and n > (np.searchsorted(every, a + WINDOW, "left") - np.searchsorted(every, a, "left")) / 2:
            return True
    return False
