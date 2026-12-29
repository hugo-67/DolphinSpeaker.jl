"""Steepness and loudness, each by itself.    uv run trials/model_card_sweeps.py    # two minutes. Writes local/card/sweeps.json and docs/model_card/sweeps.png

Artificial straight sweeps of 0.1 s around 7 kHz in even noise, and the real whistles that were missed (wholly in the band). Each is heard as usual, and once more with
the values of the spectrograms cut off at some loudness, so that the network never gets a value above it.
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from marine_sound import ear, find, hear, selftest
from marine_sound.sound import FRAME, LOOK, SR
from model_card import H, OUT
from model_card_examples import paths
from model_card_figures import INK, RAMP, save
from model_card_loud import heard, loudness

RATES, LEVELS, EACH, LONG = (0, 20, 40, 60, 80, 100), (6, 12, 18, 24, 30, 36, 42), 24, 0.1
CAPS = (None, 24, 18)


def capped(front, db):
    return front if db is None else lambda x: front(x).clamp(max=float(np.log(10 ** (db / 10) + 0.05)))


def sweeps(net, front, rate, db, seed):
    """Share of the sweeps that are followed for at least 30% of their time, within 300 Hz."""
    rng, n = np.random.default_rng(seed), int(LONG * SR)
    x, at, t = rng.standard_normal((EACH + 2) * SR).astype(np.float32), [], np.arange(n) / SR - LONG / 2
    for k in range(EACH):
        r, start = rate * 1000 * (-1) ** k, k + 1 + rng.uniform(0, 0.5)
        x[int(start * SR):int(start * SR) + n] += (10 ** (db / 10) / LOOK) ** 0.5 * np.cos(2 * np.pi * (7000 * t + r * t * t / 2) + rng.uniform(0, 6.3)) * np.hanning(n) ** 0.25
        at.append((start, r))
    ev, _ = hear.voices(net, front, torch.as_tensor(x, device=ear.DEVICE))
    good = lambda s, r: any((abs(e["freq"] - (7000 + r * (e["frame"] * FRAME - s - LONG / 2)))[(e["frame"] * FRAME >= s) & (e["frame"] * FRAME <= s + LONG)] < 300).sum() * FRAME > 0.3 * LONG for e in ev)
    return float(np.mean([good(*a) for a in at]))


def main():
    net, front, out = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE), {}
    for cap in CAPS:
        out[f"sweeps, cap {cap}"] = [[sweeps(net, capped(front, cap), r, db, 100 * i + j) for j, db in enumerate(LEVELS)] for i, r in enumerate(RATES)]
    d, where, rows = pickle.load((OUT / "predictions.pkl").open("rb")), paths(), []
    cut = d["predictions"][4][1][1]
    for r, g in zip(d["recordings"], d["listed"][4]):
        for means, said, a, b, low, high in g[cut]["taken"]:
            if means == H and said == "not heard" and low > 600 and high < 13500 and b - a > 0.03 and a > 1:
                lo = max(0, a // hear.STEP - 1) * hear.STEP
                w = ear.whitened(selftest.sound(where[r["source"], r["name"]][0], lo, 3 * hear.STEP, where[r["source"], r["name"]][1]), ear.DEVICE)
                db = loudness(front, w, a - lo, b - lo, low, high)
                if db is not None and b - lo < len(w) / SR - 0.2:
                    rows.append([db, *(heard(net, capped(front, c), w, a - lo, b - lo, low, high) for c in CAPS)])
    z = np.array(rows, float)
    for name, q in (("louder than 18 dB", z[:, 0] >= 18), ("up to 18 dB", z[:, 0] < 18)):
        out[f"missed whistles, {name}"] = dict(n=int(q.sum()), **{f"cap {c}": round(100 * float(z[q, 1 + i].mean()), 1) for i, c in enumerate(CAPS)})
    (OUT / "sweeps.json").write_text(json.dumps(out, indent=1))
    f, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, cap, t in zip(ax, (None, 24), ("As the tool works now", "Input values cut off at 24 dB")):
        m = 100 * np.array(out[f"sweeps, cap {cap}"])
        a.imshow(m, cmap=RAMP, vmin=0, vmax=100, aspect="auto", origin="lower")
        for i in range(len(RATES)):
            for j in range(len(LEVELS)):
                a.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", color="white" if m[i, j] > 45 else INK)
        a.set_xticks(range(len(LEVELS)), LEVELS)
        a.set_yticks(range(len(RATES)), RATES)
        a.set(title=t + ": sweeps heard, %", xlabel="loudness, dB above the noise")
        a.grid(False)
    ax[0].set_ylabel("steepness, kHz per second")
    f.tight_layout()
    save("sweeps", f)
    for k, v in out.items():
        print(k, np.round(100 * np.array(v)).astype(int).tolist() if isinstance(v, list) else v)


if __name__ == "__main__":
    main()
