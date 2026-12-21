"""Figures for the report, drawn from results/*.json. `python figures.py ear` also redraws the listening example (GPU)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data

OUT = data.HERE / "results" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b9b9b9"
INK, SOFT = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "figure.facecolor": "white"})


def read(name):
    return json.loads((data.HERE / "results" / f"{name}.json").read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def review():
    r = read("heard_june_b2")
    sets = [("Best earlier queue, all labels", (107, 436, 802), GREY), ("Ear alone, no labels", [r["ear alone"][b]["total"] for b in ("2/h", "10/h", "50/h")], AQUA),
            ("Ear, named from existing marks", [r["named by sound and company"][b]["total"] for b in ("2/h", "10/h", "50/h")], BLUE)]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for i, (name, v, c) in enumerate(sets):
        x = np.arange(3) + (i - 1) * 0.27
        ax.bar(x, v, 0.25, color=c, label=name)
        for a, b in zip(x, v):
            ax.text(a, b + 12, str(b), ha="center", fontsize=9)
    ax.set_xticks(range(3), ["2 per hour", "10 per hour", "50 per hour"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("annotated calls matched, of 1,074")
    ax.set_xlabel("detections reviewed")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("April, dates the naming model never saw", loc="left", fontsize=11)
    save(fig, "review_yield")


def operating():
    s = read("heard_june_b2")["named by sound and company"]["sweep"]
    p = read("blind3/precision")["cumulative"]
    x = [int(k[:-2]) for k in s]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5), sharex=True)
    for k, c in (("chirp", BLUE), ("trill", ORANGE)):
        y = [100 * v[k] for v in s.values()]
        a.plot(x, y, color=c, lw=2, marker="o", ms=5, label=f"{k}s")
    a.axhline(90, color=SOFT, lw=1, ls=":")
    a.text(40, 88.2, "goal: 90%", ha="right", va="top", color=SOFT, fontsize=9)
    a.set(ylim=(50, 100), xlabel="detections per hour", ylabel="%", title="Annotated calls found")
    a.legend(frameon=False, loc="lower right")
    q = [10, 20, 28]
    y = np.array([100 * v["clear"] for v in p.values()])
    e = np.array([[100 * t for t in v["clear_90_percent"]] for v in p.values()])
    b.errorbar(q, y, yerr=[y - e[:, 0], e[:, 1] - y], color=BLUE, lw=2, marker="o", ms=7, capsize=4, label="clear calls (90% interval)")
    b.plot(q, [100 * v["clear_or_possible"] for v in p.values()], color=AQUA, lw=2, marker="o", ms=5, label="with possible calls")
    b.axhline(80, color=SOFT, lw=1, ls=":")
    b.text(40, 79, "goal: 80%", ha="right", va="top", color=SOFT, fontsize=9)
    b.set(ylim=(50, 102), xlabel="detections per hour", title="Detections that are calls (blind audit)")
    b.legend(frameon=False, loc="lower left")
    for ax in (a, b):
        ax.title.set(fontsize=11, ha="left")
        ax.title.set_position((0, 1))
    save(fig, "operating_point")


def limits():
    r = read("limits")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    for ax, kind in zip(axes, ("chirp", "trill")):
        x = r["levels"][kind]
        for name, y, c in (("ideal filter that knows the shape", r["ideal"][kind], GREY), ("ear", r["june_b"][kind], BLUE),
                           ("hand-built tracker", r["evidence tracker"][kind], ORANGE)):
            ax.plot(x, [100 * v for v in y], color=c, lw=2, marker="o", ms=5, label=name)
        ax.set_title(f"Synthetic {kind}s in scrambled sea noise", loc="left", fontsize=11)
        ax.set_xlabel("call energy / noise variance (dB)")
    axes[0].set_ylabel("% found at 5 false per hour")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3)
    save(fig, "sensitivity")


def labels():
    r = read("few_heard_june_b2")["marks"]
    k = [1, 3, 10, 30, 100]
    m, lo, hi = (np.array([r[str(i)][w][1] for i in k]) for w in ("mean", "low", "high"))
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.fill_between(k, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(k, m, color=BLUE, lw=2, marker="o", ms=6)
    ax.axhline(436, color=SOFT, lw=1, ls=":")
    ax.text(100, 428, "best earlier queue, about 1,000 labels", ha="right", va="top", color=SOFT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(k, [str(i) for i in k])
    ax.minorticks_off()
    ax.set(ylim=(0, 700), xlabel="marked chirps, and as many marked trills", ylabel="annotated calls matched at 10/h")
    ax.set_title("How few labels are enough (mean and range of 8 draws)", loc="left", fontsize=11)
    save(fig, "few_labels")


def listening(rec="D1_080426/20260411_020000.flac", at=2314.0, seconds=12.0):
    import torch
    import ear
    net, front = ear.load(data.HERE / "artifacts" / "ears" / "june_b.pt"), ear.Front()
    w = ear.whitened(data.read(rec, at - 20, seconds + 40))
    logit, _, _ = ear.listen(net, front, w, batch=2)
    a, n = int(20 * ear.SR / ear.HOP), int(seconds * ear.SR / ear.HOP)
    with torch.no_grad():
        sound = front(w[int(20 * ear.SR):int((20 + seconds) * ear.SR)][None])[0, 2].cpu().numpy()
    odds = logit[a:a + n].float().cpu().numpy().T - 1.6
    ext = [at, at + seconds, ear.B0 * ear.dream.DF / 1e3, (ear.B0 + ear.BINS) * ear.dream.DF / 1e3]
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, sharey=True)
    ax[0].imshow(sound, origin="lower", aspect="auto", cmap="magma", vmin=-1, vmax=4, extent=ext)
    ax[1].imshow(odds, origin="lower", aspect="auto", cmap="magma", vmin=-5, vmax=4, extent=ext)
    for r in data.references()[rec]:
        if at < r["start"] < at + seconds:
            ax[1].add_patch(plt.Rectangle((r["start"], r["low"] / 1e3), r["end"] - r["start"], (r["high"] - r["low"]) / 1e3, fill=False, ec="white", lw=1))
    ax[0].set_title("What the recorder heard", loc="left", fontsize=11)
    ax[1].set_title("What the ear hears: odds that a voice passes through (white boxes: the annotator)", loc="left", fontsize=11)
    for x in ax:
        x.grid(False)
        x.set(ylim=(1, 10), ylabel="kHz")
    ax[1].set_xlabel(f"seconds into {rec}")
    save(fig, "listening")


if __name__ == "__main__":
    review(), operating(), limits(), labels()
    if "ear" in sys.argv:
        listening()
