"""How faint a call can each detector hear? Known calls injected into scrambled April noise.

Level is E / sigma^2 in dB: the call's energy over the noise variance per sample.
All detectors are compared where the same scrambled hour without calls yields
five events per hour.

The reference line is a matched filter that already knows the shape of the call
and only searches time and frequency. No detector of unknown calls can reach it.
"""
import argparse
import json
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import ncx2
import torch

import data
import ear
import hear
import voice

SR = 48000
RECS = ["D1_080426/20260409_130000.flac", "D1_080426/20260410_220000.flac", "D1_120426/20260412_110000.flac",
        "D1_120426/20260413_130000.flac", "D1_120426/20260414_100000.flac", "D1_120426/20260415_020000.flac"]
LEVELS = dict(chirp=(12, 14, 16, 18, 20, 22, 24, 26), trill=(16, 18, 20, 22, 24, 26, 28, 30))
RATE = 5.0


def call(rng, kind):
    """Shapes drawn independently of the dream's generator."""
    if kind == "chirp":
        n = int(rng.uniform(0.07, 0.16) * SR)
        u = np.linspace(-1, 1, n)
        f = rng.uniform(2800, 8000) + rng.normal(0, 400) * u - rng.uniform(200, 1800) * u ** 2
        a = np.hanning(n + 2)[1:-1] ** rng.uniform(0.3, 1)
    else:
        d = rng.uniform(0.3, 1.8)
        n = int(d * SR)
        t = np.arange(n) / SR
        k = np.cumsum(rng.normal(0, 120, int(d / 0.1) + 4))
        f = rng.uniform(2200, 5000) + CubicSpline(np.arange(len(k)), k)(t / 0.1)
        a = np.interp(t / 0.15, np.arange(int(d / 0.15) + 3), rng.uniform(0.35, 1, int(d / 0.15) + 3)) * np.minimum(1, np.minimum(t, d - t) / 0.02)
    s = a * np.sin(2 * np.pi * np.cumsum(f) / SR + rng.uniform(0, 6.28))
    return (s / np.sqrt((s ** 2).sum())).astype(np.float32), float(np.median(f))


def inject(n, kind, seed):
    rng = np.random.default_rng(seed)
    out, truth, t, i = np.zeros(n, np.float32), [], 1.0, 0
    while t < n / SR - 3:
        s, f = call(rng, kind)
        db = LEVELS[kind][i % len(LEVELS[kind])]
        a = int(t * SR)
        out[a:a + len(s)] += s * 10 ** (db / 20)
        truth.append((t, t + len(s) / SR, f, db))
        t += len(s) / SR + rng.uniform(0.5, 1.2)
        i += 1
    return out, truth


def ideal(db, rate=RATE):
    """Detection probability of a known shape of unknown phase, after searching all times and 13 kHz."""
    threshold = 2 * math.log(13000 * 3600 / rate)                     # |matched filter|^2 in units of variance per quadrature
    return float(ncx2.sf(threshold, 2, 10 ** (db / 10)))


def brief(e):
    n = e["frame"][-1] - e["frame"][0] + 1
    return e["odds"].mean() * min(1, n / 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ears", nargs="+")
    args = ap.parse_args()
    noise = [voice.scramble(ear.whitened(data.read(r, 600, 600)), SR, period=0.0007, seed=7) for r in RECS]
    hours = sum(map(len, noise)) / SR / 3600
    front = ear.Front()
    tracker = voice.Voice()

    def by_tracker(x):                                                # already white, so whitening again is harmless
        return [(v["start"], v["end"], float(np.median(v["freq"])), v["score"]) for v in voice.detect(tracker, x.cpu().numpy(), floor=5)]

    methods = {"evidence tracker": by_tracker}
    for path in args.ears:
        net = ear.load(hear.ART / path)
        methods[path.split("/")[-1][:-3]] = lambda x, net=net: [
            (e["start"], e["end"], float(np.median(e["freq"])), brief(e)) for e in hear.hear(net, front, x)]
    out = dict(levels=LEVELS, ideal={k: [ideal(d) for d in v] for k, v in LEVELS.items()}, hours=hours, rate=RATE)
    for name, f in methods.items():
        quiet = np.sort([e[3] for x in noise for e in f(x)])[::-1]
        k = int(RATE * hours)
        cut = quiet[k] if len(quiet) > k else -np.inf
        out[name] = dict(cut=float(cut), quiet_events=len(quiet))
        for kind in LEVELS:
            hit = {d: [] for d in LEVELS[kind]}
            for i, x in enumerate(noise):
                s, truth = inject(len(x), kind, 100 + i)
                ev = np.array([e for e in f(x + torch.as_tensor(s, device=x.device)) if e[3] >= cut]).reshape(-1, 4)
                for a, b, fr, d in truth:
                    over = (np.minimum(ev[:, 1], b) - np.maximum(ev[:, 0], a)).clip(0)
                    iou = over / (np.maximum(ev[:, 1], b) - np.minimum(ev[:, 0], a))
                    hit[d].append(bool(((iou >= 0.3) & (np.abs(ev[:, 2] - fr) < 800)).any()))
            out[name][kind] = [round(float(np.mean(hit[d])), 3) for d in LEVELS[kind]]
            print(f"{name:18s} {kind}", out[name][kind], flush=True)
    for kind in LEVELS:
        print(f"{'ideal':18s} {kind}", np.round(out["ideal"][kind], 3).tolist())
    (data.HERE / "results" / "limits.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
