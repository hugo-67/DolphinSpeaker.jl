"""What the hearing part gets and gives, for real sounds.    uv run trials/model_card_front.py    # seconds. Writes docs/model_card/front_*.png

Made with the tool's own functions: a minute around each sound is levelled, cut on the network's own grid of 9.984 s, and turned into its eight channels.
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from marine_sound import ear, find, hear, selftest
from marine_sound.sound import B0, BINS, DF, FRAME, SR
from model_card import OUT
from model_card_examples import paths
from model_card_figures import INK, RAMP, SOFT, save

CHANNELS = ["1: tilted −40 kHz/s", "2: tilted −20 kHz/s", "3: not tilted, 21 ms", "4: tilted +20 kHz/s", "5: tilted +40 kHz/s", "6: short window, 11 ms", "7: long window, 43 ms", "8: as 3, snaps not weighed down"]
LOW, HIGH = B0 * DF / 1000, (B0 + BINS) * DF / 1000
# name, source, recording, second, seconds shown before and after, title
SOUNDS = [("chirp", "April 2026", "20260411_020000", 2390.11, 0.75, 0.75, "A run of dugong chirps"),
          ("trill", "April 2026", "20260412_150000", 2754.82, 0.4, 2.9, "A dugong trill"),
          ("humpback", "Humpback 2022-03-16", "0316_123442", 593.97, 0.4, 1.1, "Humpback whistles that were heard"),
          ("steep", "Humpback 2023-02-07", "0207_160943", 218.72, 0.9, 0.9, "Humpback whistles. The one at 0 s was not heard"),
          ("irrawaddy", "Irrawaddy 2023-08-19", "0819_124534", 1617.74, 0.6, 1.2, "An Irrawaddy whistle that was listed as a dugong trill")]


def run(path, channel, second, net, front):
    """(first second, eight channels, odds of a tone, sound as recorded) for about a minute around this second."""
    a = max(0, int((second - 25) // hear.STEP)) * hear.STEP
    x = selftest.sound(path, a, 6 * hear.STEP, channel)
    w = ear.whitened(x, ear.DEVICE)
    logit, *_ = ear.listen(net, front, w)
    with torch.no_grad():
        maps = front(w[None])[0].float().cpu().numpy()
    return a, maps, logit.float().cpu().numpy().T, x


def show(ax, z, a, t0, before, after, lo=-1.0, hi=4.0, cmap="gray_r"):
    """The part of a map around t0, on the network's own grid, every point as it is."""
    i, k = (int(round((t0 + d - a) / FRAME)) for d in (-before, after))
    ax.imshow(z[:, max(i, 0):k], origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest", extent=(-before, after, LOW, HIGH))
    ax.set_ylim(LOW, HIGH)
    ax.grid(False)


def main():
    d, where = pickle.load((OUT / "predictions.pkl").open("rb")), paths()
    net, front = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE)
    chance = lambda logit: 1 / (1 + np.exp(-(logit - 1.6)))          # in teaching, tones weighed about five times as much. The decoder takes that back, too
    for name, source, rec, t0, before, after, title in SOUNDS:
        r = next(r for r in d["recordings"] if r["source"] == source and r["name"].endswith(rec))
        a, maps, logit, x = run(*where[source, r["name"]], t0, net, front)
        f, ax = plt.subplots(2, 5, figsize=(15, 6.2), sharex=True, sharey=True)
        for n, k in enumerate((0, 1, 2, 3, 4)):
            show(ax[0, n], maps[k], a, t0, before, after)
            ax[0, n].set_title(CHANNELS[k], fontsize=9.5)
        for n, k in enumerate((5, 6, 7)):
            show(ax[1, n], maps[k], a, t0, before, after)
            ax[1, n].set_title(CHANNELS[k], fontsize=9.5)
        show(ax[1, 3], chance(logit), a, t0, before, after, 0, 1, RAMP)
        ax[1, 3].set_title("comes out: is there a tone here?", fontsize=9.5)
        show(ax[1, 4], maps[2], a, t0, before, after, -1, 8)
        for q, p in find.lines(r["h"]):
            if q[-1] * FRAME > t0 - before and q[0] * FRAME < t0 + after:
                ax[1, 4].plot(q * FRAME - t0, p / 1000, color="#257de0", lw=2)
        ax[1, 4].set_xlim(-before, after)
        for q in ax[1]:
            q.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, prune="both"))
        ax[1, 4].set_title("the lines that the tool wrote down", fontsize=9.5)
        for q in ax[:, 0]:
            q.set_ylabel("kHz")
        for q in ax[1]:
            q.set_xlabel("s")
        f.suptitle(f"{title}. {source}, {rec}, {int(t0 // 60)}:{t0 % 60:05.2f}", x=0.01, ha="left", fontsize=12)
        f.tight_layout()
        save(f"front_{name}", f)
        if name == "chirp":                                          # the steps before, and all that the network hears at once
            i = int((t0 - a) // hear.STEP)
            s = a + (i + 0.5) * hear.STEP
            half = hear.STEP / 2 + 1
            f, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
            with torch.no_grad():
                raw = front(torch.as_tensor(x, device=ear.DEVICE)[None] / float(np.std(x)))[0, 7].float().cpu().numpy()
            show(ax[0], raw, a, s, half, half, *np.percentile(raw, (5, 99.7)))
            show(ax[1], maps[7], a, s, half, half)
            show(ax[2], maps[2], a, s, half, half)
            show(ax[3], chance(logit), a, s, half, half, 0, 1, RAMP)
            for q, t in zip(ax, ("As recorded: an ordinary spectrogram", "Levelled: every frequency divided by its median (channel 8)", "Snaps weighed down as well (channel 3)", "What the network makes of it: chance of a tone at every point")):
                q.set_title(t, fontsize=10.5)
                q.set_ylabel("kHz")
                for e in (-half + 1, half - 1):
                    q.axvline(e, color="#ec4647", lw=1, ls=":")
            ax[3].set_xlabel("s")
            f.suptitle(f"One piece as the network gets it: 288 rows, 2,256 columns. {source}, {rec}, middle at {int(s // 60)}:{s % 60:05.2f}", x=0.01, ha="left", fontsize=12)
            f.tight_layout()
            save("front_piece", f)
        print(name, maps.shape, logit.shape, "values 1st, 50th, 99th percentile", np.round(np.percentile(maps[2], (1, 50, 99)), 2))


if __name__ == "__main__":
    main()
