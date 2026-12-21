"""Contact sheets of spectrograms for reading by eye."""
import argparse
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

import data


def spectrogram(x, sr=data.SR, win=512, hop=96, top=16000):
    f, t, z = stft(x, sr, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    keep = f <= top
    p = 10 * np.log10(np.abs(z[keep]) ** 2 + 1e-14)
    return f[keep], t, p


def panel(ax, item, pad=0.4, whiten=True, win=512, top=16000):
    mid = (item["start"] + item["end"]) / 2
    half = max(0.5, (item["end"] - item["start"]) / 2 + pad)
    x = data.read(item["recording"], mid - half, 2 * half)
    f, t, p = spectrogram(x, win=win, top=top)
    if whiten:
        p = p - np.median(p, axis=1, keepdims=True)
        lo, hi = -3, 22
    else:
        lo, hi = np.percentile(p, [20, 99.7])
    ax.imshow(p, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
              extent=[mid - half + t[0], mid - half + t[-1], f[0] / 1e3, f[-1] / 1e3])
    ax.add_patch(plt.Rectangle((item["start"], item["low"] / 1e3), item["end"] - item["start"],
                               (item["high"] - item["low"]) / 1e3, fill=False, ec="cyan", lw=0.7))
    ax.set_title(f'{item.get("tag", "")} {item["recording"][3:9]}{item["recording"][-20:-5]} {item["start"]:.1f}s '
                 f'{1e3 * (item["end"] - item["start"]):.0f}ms', fontsize=6)
    ax.tick_params(labelsize=5)


def sheet(items, path, cols=6, **kw):
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 1.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, items):
        ax.axis("on")
        panel(ax, item, **kw)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("chirp", "trill", "distant", "joint"))
    ap.add_argument("path")
    ap.add_argument("-n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--win", type=int, default=512)
    args = ap.parse_args()
    if args.what in data.KINDS:
        pool = [r for v in data.references().values() for r in v if r["kind"] == args.what]
    else:
        pool = [a for a in data.alerts() if a["association"] == args.what]
    random.Random(args.seed).shuffle(pool)
    items = [dict(p, tag=p.get("note") or p["kind"]) for p in pool[:args.n]]
    sheet(items, args.path, win=args.win)


if __name__ == "__main__":
    main()
