"""Why are clear whistles not heard: because they are steep, or because they are loud?    uv run trials/model_card_loud.py    # seven minutes. With --draw only the picture. Writes local/card/loud.json and docs/model_card/loud.png

Loudness: signal-to-noise of one 21 ms look, median over the mark, as in the teaching of the ear (which used up to 18 dB at the peak). Then an experiment: noise is
added to the missed whistles that lie wholly in the band. If one is heard when it is fainter, it was too loud before.
"""
import json
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from marine_sound import ear, find, hear, name as N
from marine_sound.sound import B0, BINS, DF, FRAME, HOP, SR
from model_card import H, OUT
from model_card_examples import paths
from model_card_figures import BLUE, ORANGE, save

NAMES = ["<6", "6–9", "9–12", "12–15", "15–18", "18–21", "21–24", ">24"]
NOISE = (0, 6, 12, 18)                                               # dB by which the noise is raised


def loudness(front, w, a, b, low, high):
    """dB above the noise, median over the columns of a mark of the loudest point in its band."""
    lo = int(max(0, (a - 0.1) * SR)) // HOP * HOP
    with torch.no_grad():
        z = front(w[None, lo:int((b + 0.1) * SR)])[0, 2]
    i, k = int((a - lo / SR) / FRAME), int(np.ceil((b - lo / SR) / FRAME)) + 1
    r, s = max(0, int(low / DF) - B0), min(BINS, int(high / DF) - B0 + 1)
    if s - r < 1 or k <= i:
        return None
    p = np.exp(z[r:s, i:k].float().cpu().numpy()) - 0.05
    return float(10 * np.log10(max(np.median(p.max(0)), 1e-3)))


def heard(net, front, w, a, b, low, high):
    """Is any line heard on this mark? The same rule as in model_card.taken."""
    ev, _ = hear.voices(net, front, w)
    return any(min(b, e["frame"][-1] * FRAME) - max(a, e["frame"][0] * FRAME) > 0.3 * (b - a) and e["freq"].min() < high + 300 and e["freq"].max() > low - 300 for e in ev)


def main():
    d, where = pickle.load((OUT / "predictions.pkl").open("rb")), paths()
    net, front, cut = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE), d["predictions"][4][1][1]
    rows, trials = [], []
    torch.manual_seed(0)
    for r, g in zip(d["recordings"], d["listed"][4]):
        marks = [m for m in g[cut]["taken"] if m[4] > 600 and m[5] < 13500 and m[3] - m[2] > 0.03 and (m[0] == H or m[0] in N.KINDS)]
        if not marks:
            continue
        path, channel = where[r["source"], r["name"]]
        for at, x, *_ in hear.pieces(path, channel):
            w = ear.whitened(x, ear.DEVICE)
            for means, said, a, b, low, high in marks:
                a, b = a - at, b - at
                if a < 1 or b > len(w) / SR - 1:
                    continue
                db = loudness(front, w, a, b, low, high)
                if db is None:
                    continue
                rows.append((means == H, said != "not heard", db, (high - low) / (b - a) / 1000, (low + high) / 2000))
                if means == H and said == "not heard":
                    lo = int(max(0, a // hear.STEP - 1) * ear.CHUNK)
                    y, t = w[lo:lo + 3 * ear.CHUNK], lo / SR
                    trials.append([db, (high - low) / (b - a) / 1000, *(heard(net, front, (y + k * torch.randn_like(y)) / (1 + k * k) ** 0.5, a - t, b - t, low, high) for k in ((10 ** (n / 10) - 1) ** 0.5 for n in NOISE))])
    z, t = np.array(rows, float), np.array(trials, float)
    out, edges = {}, [-99, 6, 9, 12, 15, 18, 21, 24, 99]
    for h, who in ((1, "humpback whistles"), (0, "dugong calls")):
        q = z[z[:, 0] == h]
        k = np.digitize(q[:, 2], edges) - 1
        out[f"heard by loudness, {who}"] = {NAMES[n]: [round(100 * float(q[k == n, 1].mean()), 1), int((k == n).sum())] for n in range(8) if (k == n).sum() >= 8}
    q = z[z[:, 0] == 1]
    out["humpback whistles heard, steepness and loudness"] = {f"{steep}, {loud}": [round(100 * float(q[s & l, 1].mean()), 1), int((s & l).sum())] for steep, s in (("up to 40 kHz/s", q[:, 3] < 40), ("steeper", q[:, 3] >= 40)) for loud, l in (("up to 18 dB", q[:, 2] < 18), ("louder", q[:, 2] >= 18))}
    for loud, l in (("louder than 18 dB", t[:, 0] >= 18), ("up to 18 dB", t[:, 0] < 18)):
        out[f"missed whistles that are heard with more noise, {loud}"] = dict(n=int(l.sum()), **{f"+{n} dB": round(100 * float(t[l, 2 + i].mean()), 1) for i, n in enumerate(NOISE)}, any=round(100 * float((t[l, 3:].max(1)).mean()), 1))
    (OUT / "loud.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def draw():
    out = json.loads((OUT / "loud.json").read_text())
    f, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    h, c = (out[f"heard by loudness, {who}"] for who in ("humpback whistles", "dugong calls"))
    for v, other, color, who in ((h, c, ORANGE, "humpback whistles"), (c, h, BLUE, "dugong calls")):
        ax[0].plot([NAMES.index(n) for n in v], [p for p, _ in v.values()], "o-", color=color, ms=8, mec="white", label=who)
        for n, (p, m) in v.items():
            ax[0].text(NAMES.index(n), p + (3 if p >= other.get(n, [0])[0] else -8), f"{m:,}", ha="center", fontsize=8, color=color)
    ax[0].axvline(4.5, color="#666666", lw=1, ls=":")
    ax[0].text(4.55, 6, "louder than anything\nit was taught with", fontsize=8.5, color="#666666")
    ax[0].set_xticks(range(8), NAMES)
    ax[0].set(ylim=(0, 108), xlabel="loudness, dB above the noise", title="Marks wholly in the band: heard at all, %")
    ax[0].legend(loc="lower left")
    for loud, color in (("louder than 18 dB", "#ec4647"), ("up to 18 dB", "#a9a9a9")):
        v = out[f"missed whistles that are heard with more noise, {loud}"]
        ax[1].plot(range(len(NOISE)), [v[f"+{n} dB"] for n in NOISE], "o-", color=color, ms=8, mec="white", label=f"{loud} ({v['n']})")
    ax[1].set_xticks(range(len(NOISE)), ["as it is", *(f"+{n} dB" for n in NOISE[1:])])
    ax[1].set(ylim=(0, 100), xlabel="noise added", title="Humpback whistles that were missed: heard now, %")
    ax[1].legend(loc="upper left")
    f.tight_layout()
    save("loud", f)


if __name__ == "__main__":
    if "--draw" not in sys.argv:
        main()
    draw()
