"""Is the upper limit of 14 kHz a matter of the grid or of what the ear was taught?    uv run trials/model_card_pitch.py    # two minutes. Writes local/card/pitch.json and docs/model_card/pitch.png

The same ear, not taught again, once with 288 rows (to 14 kHz) and once with 480 (to 23 kHz). Artificial sweeps at every pitch, and real humpback whistles that were
missed and lie above 8.6 kHz: as they are, and moved down by 8 kHz.
"""
import json
import os
import pickle
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from marine_sound import ear, find, hear, selftest
from marine_sound.sound import BINS, FRAME, LOOK, SR
from model_card import H, OUT
from model_card_examples import paths
from model_card_figures import AQUA, BLUE, GREY, ORANGE, save
from model_card_loud import heard, loudness

PITCHES, LEVELS, EACH, LONG, SOME, DOWN = (1, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22), (9, 12, 18, 24), 24, 0.1, 400, 8000


def sweeps(net, front, pitch, db, seed):
    """Share of gentle sweeps (10 kHz per second) around this pitch that are followed for at least 30% of their time, within 300 Hz."""
    rng, n = np.random.default_rng(seed), int(LONG * SR)
    x, at, t = rng.standard_normal((EACH + 2) * SR).astype(np.float32), [], np.arange(n) / SR - LONG / 2
    for k in range(EACH):
        r, start = 10000 * (-1) ** k, k + 1 + rng.uniform(0, 0.5)
        x[int(start * SR):int(start * SR) + n] += (10 ** (db / 10) / LOOK) ** 0.5 * np.cos(2 * np.pi * (pitch * 1000 * t + r * t * t / 2) + rng.uniform(0, 6.3)) * np.hanning(n) ** 0.25
        at.append((start, r))
    ev, _ = hear.voices(net, front, torch.as_tensor(x, device=ear.DEVICE))
    good = lambda s, r: any((abs(e["freq"] - (pitch * 1000 + r * (e["frame"] * FRAME - s - LONG / 2)))[(e["frame"] * FRAME >= s) & (e["frame"] * FRAME <= s + LONG)] < 300).sum() * FRAME > 0.3 * LONG for e in ev)
    return float(np.mean([good(*a) for a in at]))


def lower(w, by):
    """The same sound with every pitch moved down by this many Hz. What lies below it is taken away before."""
    z = torch.fft.fft(w)
    f = torch.fft.fftfreq(len(w), 1 / SR, device=w.device)
    z = torch.where(f > by + 300, 2 * z, 0)                          # only positive pitches, then a plain shift
    y = torch.fft.ifft(z) * torch.exp(-2j * np.pi * by * torch.arange(len(w), device=w.device, dtype=torch.float64) / SR)
    return y.real.float() + 0 * w


def half():
    """Everything with the number of rows of this process."""
    torch.manual_seed(0)
    net, front, out = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE), {}
    out["sweeps"] = {str(db): [sweeps(net, front, p, db, 100 * i + db) for i, p in enumerate(PITCHES)] for db in LEVELS}
    d, where = pickle.load((OUT / "predictions.pkl").open("rb")), paths()
    cut = d["predictions"][4][1][1]
    marks = [(r["source"], r["name"], a, b, low, high) for r, g in zip(d["recordings"], d["listed"][4]) for means, said, a, b, low, high in g[cut]["taken"]
             if means == H and said == "not heard" and low > DOWN + 600 and 14000 < high < 22500 and b - a > 0.03 and a > 1]
    out["of"] = len(marks)
    marks, rows = [marks[i] for i in sorted(np.random.default_rng(0).permutation(len(marks))[:SOME])], []
    for source, name, a, b, low, high in marks:
        lo = max(0, a // hear.STEP - 1) * hear.STEP
        w = ear.whitened(selftest.sound(where[source, name][0], lo, 3 * hear.STEP, where[source, name][1]), ear.DEVICE)
        rows.append([int(heard(net, front, w, a - lo, b - lo, low, high)), int(heard(net, front, lower(w, DOWN), a - lo, b - lo, low - DOWN, high - DOWN)) if BINS == 288 else 0, (low + high) / 2000,
                     int(heard(net, front, (w + 10 ** 0.6 * torch.randn_like(w)) / (1 + 10 ** 1.2) ** 0.5, a - lo, b - lo, low, high)), loudness(front, w, a - lo, b - lo, low, high) or 0.0])           # with 12 dB more noise
    out["whistles"] = rows
    (OUT / f"pitch_{BINS}.json").write_text(json.dumps(out))


def main():
    jobs = [subprocess.Popen([sys.executable, __file__, "--half"], env=dict(os.environ, MARINE_SOUND_BINS=str(n))) for n in (288, 480)]
    if any(j.wait() for j in jobs):
        sys.exit("one half failed")
    now, wide = (json.loads((OUT / f"pitch_{n}.json").read_text()) for n in (288, 480))
    a, b = np.array(now["whistles"]), np.array(wide["whistles"])
    out = {"pitches": PITCHES, "to 14 kHz": now["sweeps"], "to 23 kHz": wide["sweeps"], "missed whistles above 8.6 kHz that reach above 14": now["of"], "tried": len(a),
           "heard, %": {"as it is": round(100 * a[:, 0].mean(), 1), "moved down by 8 kHz": round(100 * a[:, 1].mean(), 1), "grid to 23 kHz": round(100 * b[:, 0].mean(), 1), "grid to 23 kHz, with or without 12 dB more noise": round(100 * np.maximum(b[:, 3], b[:, 0]).mean(), 1)}}
    out["grid to 23 kHz, by loudness: number, heard, heard with or without more noise"] = {t: [int(q.sum()), round(100 * b[q, 0].mean(), 1), round(100 * np.maximum(b[q, 3], b[q, 0]).mean(), 1)] for t, q in (("up to 18 dB", b[:, 4] < 18), ("18 to 24 dB", (b[:, 4] >= 18) & (b[:, 4] < 24)), ("louder", b[:, 4] >= 24))}
    by = {}
    for lo, hi in ((11, 14), (14, 16), (16, 18), (18, 23)):
        q = (a[:, 2] >= lo) & (a[:, 2] < hi)
        if q.sum() >= 10:
            by[f"{lo}–{hi} kHz"] = [int(q.sum()), round(100 * a[q, 1].mean(), 1), round(100 * b[q, 0].mean(), 1)]
    out["by the middle of the mark: number, moved down, grid to 23 kHz"] = by
    (OUT / "pitch.json").write_text(json.dumps(out, indent=1))
    f, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=(1, 1, 0.8)))
    for x, z, t, edge in ((ax[0], now, "Grid to 14 kHz, as the tool works", 14.06), (ax[1], wide, "The same ear, grid to 23 kHz", 23.06)):
        for (db, v), c in zip(z["sweeps"].items(), (GREY, AQUA, ORANGE, BLUE)):
            x.plot(PITCHES, 100 * np.array(v), "o-", color=c, ms=6, mec="white", label=f"{db} dB above the noise")
        x.axvspan(1, 11.5, color="#f1f5fa", zorder=0)
        x.axvline(edge, color="#ec4647", lw=1, ls=":")
        x.set(ylim=(-3, 105), xlim=(0, 24), xlabel="pitch of the sweep, kHz", title=t + ": heard, %")
    ax[0].text(1.3, 6, "pitches of the artificial calls\nit was taught with", fontsize=8.5, color="#666666")
    ax[0].legend(loc="center right", fontsize=8.5)
    v = list(out["heard, %"].items())
    ax[2].bar(range(4), [n for _, n in v], color=[GREY, ORANGE, BLUE, BLUE], width=0.6)
    for i, (_, n) in enumerate(v):
        ax[2].text(i, n + 2, f"{n:.0f}%", ha="center")
    ax[2].set_xticks(range(4), ["as it is", "moved down\n8 kHz", "grid to\n23 kHz", "and once with\nmore noise"])
    ax[2].set(ylim=(0, 105), title=f"{len(a)} real whistles missed so far: heard, %")
    f.tight_layout()
    save("pitch", f)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    half() if "--half" in sys.argv else main()
