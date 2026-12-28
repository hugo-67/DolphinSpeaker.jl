"""Measure a voice by riding its own contour.

Multiplying the sound by exp(-i * phase of the contour) turns the call into a
standing tone. Low-passing that gives its complex envelope with the full
coherent gain. The same ride at 2x, 3x, 1/2x the frequency measures harmonics,
and rides at unrelated ratios measure the noise.
"""
import numpy as np
import torch
import torch.nn.functional as F

import decode
import dream
from voice import instantaneous_level

SR, HOP = dream.SR, dream.HOP
RIDES = (1.0, 2.0, 3.0, 0.5, 1.5, 1.23, 0.81)                        # the last two are decoys
SHAPE = 6                                                            # Legendre terms of the log-frequency curve


def contour(e, pad=0):
    """Frequency on every frame, gaps filled, lightly smoothed to sub-bin precision."""
    f = np.arange(e["frame"][0], e["frame"][-1] + 1)
    y = np.interp(f, e["frame"], e["freq"])
    if len(y) >= 5:
        k = np.array([1, 2, 3, 2, 1.0])
        y = np.convolve(np.pad(y, 2, mode="edge"), k / k.sum(), "valid")
    return f, y


def precise(dev):
    """Where to compute with 64 bits. Apple's graphics chips cannot."""
    return torch.device("cpu") if dev.type == "mps" else dev


@torch.no_grad()
def ride(w, events, batch_seconds=200.0):
    """Complex envelopes per event: array [frames, len(RIDES)], in units where noise has unit mean power."""
    dev = w.device
    g = instantaneous_level(w, SR)
    y, inv = w / g, 1 / g
    hann = torch.hann_window(1024, device=dev)
    out = [None] * len(events)
    span = [int(e["frame"][-1] - e["frame"][0] + 1) for e in events]
    order = sorted(range(len(events)), key=span.__getitem__)
    a = 0
    while a < len(order):
        b, size = a, 0
        while b < len(order):
            n = span[order[b]]
            if b > a and (b - a + 1) * (n + 4) * HOP / SR > batch_seconds:
                break
            size = n
            b += 1
        ids = order[a:b]
        a = b
        T = size
        samples = (T - 1) * HOP + 1024
        curves = np.zeros((len(ids), T + 4), np.float32)
        begin = np.zeros(len(ids), np.int64)
        count = []
        for r, i in enumerate(ids):
            f, c = contour(events[i])
            curves[r] = np.pad(c, (2, T + 2 - len(c)), mode="edge")
            begin[r] = f[0] * HOP - 512
            count.append(len(c))
        freq = F.interpolate(torch.as_tensor(curves, device=dev)[:, None], size=(T + 3) * HOP + 1, mode="linear",
                             align_corners=True)[:, 0]               # node j sits at sample j * HOP
        freq = freq[:, 2 * HOP - 512:2 * HOP - 512 + samples]
        phase = 2 * np.pi * torch.cumsum(freq.to(precise(dev)).double(), 1) / SR
        at = torch.as_tensor(begin, device=dev)[:, None] + torch.arange(samples, device=dev)
        inside = (at >= 0) & (at < len(w))
        at = at.clamp(0, len(w) - 1)
        s, v = y[at] * inside, inv[at] * inside + (~inside)
        norm = v.unfold(1, 1024, HOP) @ hann.square()
        env = []
        for m in RIDES:
            ph = (phase * m) % (2 * np.pi)
            alive = freq * m < 0.48 * SR
            re = ((s * alive) * torch.cos(ph).float().to(dev)).unfold(1, 1024, HOP) @ hann
            im = ((s * alive) * -torch.sin(ph).float().to(dev)).unfold(1, 1024, HOP) @ hann
            env.append(torch.complex(re, im) / norm.sqrt())
        env = torch.stack(env, -1).cpu().numpy()
        for r, i in enumerate(ids):
            out[i] = env[r, :count[r]]
    return out


NAMES = (["log_dur", "log_f", "log_fmin", "log_fmax"] + [f"shape{i}" for i in range(1, SHAPE)] +
         ["rough", "bend_rate", "peak_db", "mean_db", "decoy_db", "h2_db", "h3_db", "h05_db", "h15_db", "attack", "centre",
          "am", "am_fast", "steady", "odds_mean", "odds_max", "odds_low", "filled", "log_score", "lines", "harmonic",
          "start_slope", "end_slope"])


def features(e, env):
    f, c = contour(e)
    n = len(c)
    u = np.linspace(-1, 1, n)
    lf = np.log2(c)
    deg = min(SHAPE - 1, max(1, n // 3), n - 1)
    co = np.zeros(SHAPE)
    co[:deg + 1] = np.polynomial.legendre.legfit(u, lf, deg)
    rest = lf - np.polynomial.legendre.legval(u, co)
    p = np.abs(env) ** 2
    q = p.mean(0)
    db = lambda v: 10 * np.log10(max(v - 1, 0.05))
    main = p[:, 0]
    smooth = np.convolve(np.pad(main, 1, mode="edge"), np.ones(3) / 3, "valid")
    top = smooth.max()
    on = np.flatnonzero(smooth >= 0.25 * top)
    step = np.angle(env[1:, 0] * np.conj(env[:-1, 0])) if n > 1 else np.zeros(1)   # residual phase advance
    weight = np.sqrt(main[1:] * main[:-1]) if n > 1 else np.ones(1)
    steady = np.abs((weight * np.exp(1j * step)).sum()) / (weight.sum() + 1e-9)
    third = max(1, n // 4)
    d = np.diff(lf) / decode.FRAME if n > 1 else np.zeros(1)
    o = e["odds"]
    order = e.get("harmonic", 1)
    return np.array([np.log2((e["end"] - e["start"]) * 1000), lf.mean(), lf.min(), lf.max(), *co[1:],
                     np.log10(rest.std() + 1e-4), np.log10(np.abs(d).mean() + 1e-2), db(top), db(q[0]), db((q[5] + q[6]) / 2),
                     db(q[1]) - db(q[0]), db(q[2]) - db(q[0]), db(q[3]) - db(q[0]), db(q[4]) - db(q[0]),
                     on[0] / n, (u * main).sum() / main.sum(), main.std() / main.mean(),
                     np.abs(np.diff(np.sqrt(main))).mean() / np.sqrt(main).mean() if n > 1 else 0, steady,
                     o.mean(), o.max(), np.percentile(o, 20), len(o) / n, np.log(e["score"]), e.get("lines", 1), order,
                     d[:third].mean(), d[-third:].mean()], np.float32)
