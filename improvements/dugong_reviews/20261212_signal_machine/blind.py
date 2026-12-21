"""Blind contact sheets: shuffled close-ups without box, score, label or source.

Every panel is cut from the same whitened waveform the ear heard. Scrambled
controls are detections in the phase-scrambled copy, drawn from that copy, so
they look like the real ones in every way except that no call can be there.
The key is written next to the sheets. Read it only after judging.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft
import torch

import data
import ear
import voice


def cut(recording, items):
    """Attach the heard waveform around each item of one recording."""
    w = ear.whitened(data.read(recording))
    s = voice.scramble(w, ear.SR, period=0.0007, seed=1) if any(i["tag"] == "scrambled" for i in items) else None
    for i in items:
        mid, half = (i["start"] + i["end"]) / 2, max(0.12, (i["end"] - i["start"]) * 0.7) + 1.0
        a, n = int((mid - half) * ear.SR), int(2 * half * ear.SR)
        src = (s if i["tag"] == "scrambled" else w)[max(0, a):max(0, a + n)].cpu().numpy()
        i["wave"] = np.pad(src, (max(0, -a), max(0, n - len(src) - max(0, -a))))
        i["half"] = half - 1.0
    del w, s
    torch.cuda.empty_cache()


def close_up(ax, i, number, win=1024, hop=96):
    f, t, z = stft(i["wave"], ear.SR, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    c = float(np.median(i["freq"]))
    keep = (f >= max(300, min(c * 0.55, i["low"] - 400))) & (f <= min(15000, max(c * 1.8, i["high"] + 1200)))
    p = np.abs(z[keep]) ** 2
    p = 10 * np.log10(p / np.median(p, axis=1, keepdims=True) + 1e-9)[:, np.abs(t - i["half"] - 1.0) <= i["half"]]
    ax.imshow(p, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=19, interpolation="bilinear",
              extent=[0, 2e3 * i["half"], f[keep][0] / 1e3, f[keep][-1] / 1e3])
    ax.set_title(str(number), fontsize=10, pad=1)
    ax.tick_params(labelsize=5, pad=1)


def view(i, win, hop=48, nfft=4096):
    """One window length on a common frequency grid, each frequency levelled against its own median."""
    f, t, z = stft(i["wave"], ear.SR, nperseg=win, noverlap=win - hop, nfft=nfft, boundary=None, padded=False)
    c = float(np.median(i["freq"]))
    keep = (f >= max(300, min(c * 0.6, i["low"] - 400))) & (f <= min(15000, max(c * 1.6, i["high"] + 900)))
    p = np.abs(z[keep]) ** 2
    p = 10 * np.log10(p / np.median(p, axis=1, keepdims=True) + 1e-9)[:, np.abs(t - i["half"] - 1.0) <= i["half"]]
    return p, [0, 2e3 * i["half"], f[keep][0] / 1e3, f[keep][-1] / 1e3]


WINDOWS = (256, 512, 1024, 2048)                                     # 5, 11, 21 and 43 ms: sweeps show in short ones, trills in long


def many_views(axes, i, number):
    """The same sound at every window length, as a person would flip through them."""
    for ax, win in zip(axes, WINDOWS):
        p, ext = view(i, win)
        ax.imshow(p, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=17, interpolation="bilinear", extent=ext)
        ax.tick_params(labelsize=4, pad=1, length=1)
        ax.set_xticks([])
        if win != WINDOWS[0]:
            ax.set_yticks([])
    axes[0].set_title(str(number), fontsize=9, pad=1, loc="left")


def sheets_many(items, folder, name, seed, rows=6, cols=3):
    """Like `sheets`, with four window lengths per item."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by = {}
    for i in items:
        by.setdefault(i["recording"], []).append(i)
    for rec, some in by.items():
        cut(rec, some)
    order = np.random.default_rng(seed).permutation(len(items)) if seed is not None else np.arange(len(items))
    key, per, w = [], rows * cols, len(WINDOWS)
    for s in range(0, len(items), per):
        fig = plt.figure(figsize=(cols * 7.0, rows * 2.0))
        grid = fig.add_gridspec(rows, cols, left=0.015, right=0.998, top=0.985, bottom=0.005, wspace=0.05, hspace=0.12)
        for n in range(s, min(len(items), s + per)):
            item = items[order[n]]
            inner = grid[(n - s) // cols, (n - s) % cols].subgridspec(1, w, wspace=0.02)
            many_views([fig.add_subplot(inner[0, j]) for j in range(w)], item, n)
            key.append({k: v for k, v in dict(item, number=n).items() if isinstance(v, (int, float, str, bool, type(None)))})
        fig.savefig(folder / f"{name}_{s // per}.png", dpi=80)
        plt.close(fig)
    (folder / f"{name}_key.json").write_text(json.dumps(key, indent=0))


def sheets(items, folder, name, seed, rows=5, cols=8):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by = {}
    for i in items:
        by.setdefault(i["recording"], []).append(i)
    for rec, some in by.items():
        cut(rec, some)
    order = np.random.default_rng(seed).permutation(len(items))
    key = []
    for s in range(0, len(items), rows * cols):
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 2.5), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, n in zip(axes.flat, range(s, min(len(items), s + rows * cols))):
            item = items[order[n]]
            ax.axis("on")
            close_up(ax, item, n)
            key.append({k: v for k, v in dict(item, number=n).items() if isinstance(v, (int, float, str, bool, type(None)))})
        fig.tight_layout(pad=0.25)
        fig.savefig(folder / f"{name}_{s // (rows * cols)}.png", dpi=75)
        plt.close(fig)
    (folder / f"{name}_key.json").write_text(json.dumps(key, indent=0))
