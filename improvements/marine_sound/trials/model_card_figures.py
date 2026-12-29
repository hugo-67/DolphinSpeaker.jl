"""Figures of the model card, from what model_card.py and model_card_numbers.py stored.    uv run trials/model_card_figures.py    # writes docs/model_card/*.png"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

from marine_sound import HOME, find, name as N
from model_card import H, I, OUT, VERSIONS, flat
from model_card_numbers import judged_lines

TO = HOME / "docs/model_card"
BLUE, ORANGE, AQUA, YELLOW, RED, GREY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#a9a9a9", "#191919", "#666666"
OF = {1: GREY, 2: AQUA, 3: ORANGE, 4: BLUE}
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2f9", "#7fb2ee", "#257de0", "#123f73"])
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True, "axes.titlesize": 11,
                     "axes.titlelocation": "left", "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2, "text.color": INK})


def save(name, f=None):
    (f or plt.gcf()).savefig(TO / f"{name}.png", facecolor="white")
    plt.close("all")


def steps(pos, neg, wp=None, wn=None):
    """False and true positive rate at every threshold."""
    s = np.r_[pos, neg]
    a, b = np.r_[np.ones(len(pos)) if wp is None else wp, np.zeros(len(neg))], np.r_[np.zeros(len(pos)), np.ones(len(neg)) if wn is None else wn]
    o = np.argsort(-s, kind="stable")
    last = np.r_[np.diff(s[o]) != 0, True]
    return np.r_[0, np.cumsum(b[o])[last]] / b.sum(), np.r_[0, np.cumsum(a[o])[last]] / a.sum()


def main():
    TO.mkdir(parents=True, exist_ok=True)
    d, q = pickle.load((OUT / "predictions.pkl").open("rb")), json.loads((OUT / "numbers.json").read_text())
    rec, x = d["recordings"], flat(d["recordings"], d["predictions"])
    calls = np.isin(x["word"], N.KINDS) & x["home"] & x["use"]
    june, april = calls & (x["source"] == "June 2026"), calls & (x["source"] == "April 2026")
    places, hump, irra = ~x["home"] & (x["species"] == ""), x["species"] == H, x["species"] == I
    cut = d["predictions"][4][1]
    s4 = x["dug4"]

    # ROC of version 4
    f, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    for a in ax[:2]:
        for neg, c, label in ((places, BLUE, "places without dugongs or trips"), (hump, ORANGE, "humpback dolphin trips"), (irra, AQUA, "Irrawaddy dolphin trips")):
            fpr, tpr = steps(s4[calls], s4[neg])
            a.plot(fpr, tpr, color=c, label=f"{label}, AUC {np.trapezoid(tpr, fpr):.3f}")
            a.plot((s4[neg] >= cut[1]).mean(), (s4[calls] >= cut[1]).mean(), "o", ms=9, color=c, mec="white", mew=1.5)
    ax[0].set(title="Marked dugong calls against every sound heard at …", xlim=(-0.01, 1), ylim=(0, 1.01))
    ax[1].set(title="The same, first tenth. Dots: default setting", xlim=(0, 0.1), ylim=(0.5, 1.005))
    ax[0].legend(loc="lower right", fontsize=8.5)
    fpr, tpr = steps(s4[calls], s4[x["word"] == I])
    ax[2].plot(fpr, tpr, color=AQUA, label=f"marked calls against marked Irrawaddy whistles, {np.trapezoid(tpr, fpr):.2f}")
    fpr, tpr = steps(s4[calls], s4[x["word"] == H])
    ax[2].plot(fpr, tpr, color=ORANGE, label=f"marked calls against marked humpback whistles, {np.trapezoid(tpr, fpr):.2f}")
    for s, c in (("April 2026", BLUE), ("June 2026", RED)):
        j = judged_lines(rec, d["predictions"][4][0], s)
        fpr, tpr = steps(j[:, 0], j[:, 0], j[:, 2] * j[:, 1], j[:, 2] * (1 - j[:, 1]))
        ax[2].plot(fpr, tpr, color=c, label=f"dugong site, {s.split()[0]}: judged real or wrong, {np.trapezoid(tpr, fpr):.2f}")
    ax[2].set(title="The hard questions", xlim=(-0.01, 1), ylim=(0, 1.01))
    ax[2].legend(loc="lower right", fontsize=7.6)
    for a in (ax[0], ax[2]):
        a.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls="--", zorder=0)
    for a in ax:
        a.set(xlabel="false positive rate (share of the other sounds)", ylabel="true positive rate (share of the calls)")
    f.tight_layout()
    save("roc", f)

    # ROC of all versions, June only
    f, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for a, neg, t in zip(ax, (places, hump, irra), ("places without dugongs or trips", "humpback dolphin trips", "Irrawaddy dolphin trips")):
        for v in VERSIONS:
            fpr, tpr = steps(x[f"dug{v}"][june], x[f"dug{v}"][neg])
            a.step(np.maximum(fpr, 1e-5), tpr, where="post", color=OF[v], label=f"version {v}, AUC {np.trapezoid(tpr, fpr):.3f}", lw=2.4 if v == 4 else 1.8)
        a.set(xscale="log", xlim=(1e-4, 1), ylim=(0, 1.01), title=f"June calls against {t}", xlabel="false positive rate, log scale")
        a.legend(loc="upper left" if neg is places else "upper left", fontsize=8.5)
    ax[0].legend(loc="lower right", fontsize=8.5)
    ax[0].set_ylabel("share of the marked, heard June calls")
    f.tight_layout()
    save("roc_versions", f)

    # precision and recall
    f, ax = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for a, neg, t in zip(ax, (places, ~x["home"]), ("84.6 hours of places without dugongs", "all 109.6 hours without dugongs, trips included")):
        for v in VERSIONS:
            s = np.r_[x[f"dug{v}"][june], x[f"dug{v}"][neg]]
            y = np.r_[np.ones(june.sum()), np.zeros(neg.sum())][np.argsort(-s, kind="stable")]
            r, p = np.cumsum(y) / y.sum(), np.cumsum(y) / np.arange(1, len(y) + 1)
            a.plot(r[20:], p[20:], color=OF[v], label=f"version {v}, average precision {p[y == 1].mean():.2f}", lw=2.4 if v == 4 else 1.8)
        a.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="recall: marked, heard June calls", title="June calls mixed with\n" + t)
        a.legend(fontsize=8.5, loc="lower left" if neg is places else "upper right")
    ax[0].set_ylabel("precision in this mixture")
    f.tight_layout()
    save("precision_recall", f)

    # recall against false calls per hour, whole calls
    f, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for a, s in zip(ax, ("June 2026", "April 2026")):
        for v in VERSIONS:
            if v == 1 and s.startswith("April"):
                continue
            w = q["sweep"][f"v{v}"]
            a.plot([max(k["places"]["false_per_hour"], 0.02) for k in w], [100 * k[s]["recall"] for k in w], color=OF[v], label=f"version {v}", lw=2.4 if v == 4 else 1.8)
            for n, m in zip(find.SETTINGS, "vos"):
                k = q["settings"][f"v{v} {n}"]
                a.plot(k["places"]["false_per_hour"], 100 * k[s]["recall"], m, color=OF[v], ms=8, mec="white", mew=1.2)
        a.set(xscale="log", xlim=(0.02, 300), ylim=(30, 100), title=f"{s}: marked calls found in the list, %", xlabel="false dugong calls per hour at places without dugongs, log scale")
        a.legend(loc="lower right", fontsize=9)
    ax[0].text(0.022, 97, "▾ clean   ● balanced (default)   ■ complete", fontsize=8.5, color=SOFT, family="DejaVu Sans")
    f.tight_layout()
    save("found_against_false", f)

    # confusion matrix
    rows, cols = ["chirp", "trill", H, I], ["chirp", "trill", H, I, "dolphin", "dolphin or dugong?", "not listed", "not heard"]
    m = np.array([[q["confusion"][r].get(c, 0) for c in cols] for r in rows])
    p = m / m.sum(1, keepdims=True)
    f, a = plt.subplots(figsize=(10, 3.7))
    a.imshow(p, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for k in range(8):
            a.text(k, i, f"{100 * p[i, k]:.0f}%\n{m[i, k]:,}" if m[i, k] else "0", ha="center", va="center", fontsize=9, color="white" if p[i, k] > 0.45 else INK)
    a.set_xticks(range(8), [c.replace(" dolphin", "\ndolphin").replace(" or dugong?", "\nor dugong?") for c in cols])
    a.set_yticks(range(4), [f"{r} ({n:,})" for r, n in zip(rows, m.sum(1))])
    a.set(xlabel="listed as", ylabel="marked as", title="What marked sounds are taken for, at the default setting")
    a.xaxis.set_label_position("bottom")
    a.grid(False)
    a.tick_params(length=0)
    for z in a.spines.values():
        z.set_visible(False)
    save("confusion", f)

    # chance in percent against the verdicts
    f, ax = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for a, both, t in zip(ax, (("April 2026", "June 2026"), ("April by the curve of June", "June by the curve of April")), ("As the tool writes it (mean of both curves)", "With the curve of the other month only")):
        a.plot([0.3, 1], [30, 100], color="#cccccc", lw=1, ls="--", transform=a.transData)
        for s, c in zip(both, (BLUE, RED)):
            z = q["calibration"][s]
            a.plot([b["said"] for b in z["bins"]], [100 * b["real"] for b in z["bins"]], "o-", color=c, ms=8, mec="white", label=f"{s.split()[0]}: {z['n']} verdicts" + (" and the marked calls" if "June" in s.split()[0] else "") + f", Brier {z['brier']:.3f}, ECE {z['ece']:.2f}")
        a.set(xlim=(0.4, 1), ylim=(30, 102), xlabel="chance that the tool gives", title=t)
        a.set_xticks([0.4, 0.6, 0.8, 1.0], ["40%", "60%", "80%", "100%"])
        a.legend(loc="lower right", fontsize=8.5)
    ax[0].set_ylabel("really a call, % by the owner's verdicts")
    f.tight_layout()
    save("calibration", f)

    # what becomes of marks, by pitch
    f, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    detail = [(m, s, (lo + hi) / 2000) for r in d["listed"][4] for m, s, a, b, lo, hi in r[cut[1]]["taken"]]
    edges = [0, 3, 4, 5, 6, 8, 10, 14, 24]
    for a, who, t in zip(ax, (N.KINDS, (H,), (I,)), ("Dugong calls", "Humpback dolphin whistles", "Irrawaddy dolphin whistles")):
        parts = {"right": BLUE, "dugong and dolphin mixed up": RED, "undecided, or only “dolphin”": YELLOW, "heard, not listed": "#cfcfcf", "not heard": "#8a8a8a"}
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            z = [s for m, s, y in detail if m in who and lo <= y < hi]
            if len(z) < 5:
                continue
            right = sum(s in N.KINDS if who == N.KINDS else s == who[0] for s in z)
            wrong = sum(s in (H, I, N.DOLPHIN) if who == N.KINDS else s in N.KINDS or (s in (H, I) and s != who[0]) for s in z)
            none, deaf = z.count("not listed"), z.count("not heard")
            base = 0
            for (label, c), n in zip(parts.items(), (right, wrong, len(z) - right - wrong - none - deaf, none, deaf)):
                a.bar(k, 100 * n / len(z), bottom=base, color=c, width=0.8, edgecolor="white", lw=1.5, label=label if k == 4 else None)
                base += 100 * n / len(z)
            a.text(k, 101, f"{len(z):,}", ha="center", fontsize=7.5, color=SOFT)
        a.set_xticks(range(8), ["<3", "3+", "4+", "5+", "6+", "8+", "10+", "14+"])
        a.set(title=t + "\n", xlabel="middle of the mark, kHz. Above: how many", ylim=(0, 106), xlim=(-0.6, 7.6))
        a.grid(False)
    ax[0].set_ylabel("% of the marks")
    f.tight_layout()
    f.legend(*ax[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=5, fontsize=9)
    save("by_pitch", f)

    # pitch and length of everything heard and marked
    pitch, long = np.concatenate([r["x"][:, N.FEATURES.index("log_f")] for r in rec]), np.concatenate([r["x"][:, N.FEATURES.index("log_dur")] for r in rec])
    secs = np.concatenate([r["h"]["end"] - r["h"]["start"] for r in rec])
    mid = np.concatenate([(r["h"]["low"] + r["h"]["high"]) / 2000 for r in rec])
    f, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
    for a, those, c, t in zip(ax, (calls, x["word"] == I, x["word"] == H), (BLUE, AQUA, ORANGE), ("Marked dugong calls", "Marked Irrawaddy whistles", "Marked humpback whistles")):
        a.scatter(secs[calls], mid[calls], s=5, color="#d5d5d5", lw=0)
        as_dugong = those & (s4 >= cut[1]) & (s4 >= x["dol4"]) if c != BLUE else those & (s4 < cut[1])
        a.scatter(secs[those & ~as_dugong], mid[those & ~as_dugong], s=7, color=c, lw=0, alpha=0.6)
        a.scatter(secs[as_dugong], mid[as_dugong], s=11, color=RED, lw=0)
        a.set(xscale="log", yscale="log", title=f"{t} ({those.sum():,} heard lines)", xlabel="length, s")
        a.set_yticks([1, 2, 4, 8, 14], ["1", "2", "4", "8", "14"])
        a.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
        a.minorticks_off()
        a.text(0.03, 0.04, "red: below the default cut" if c == BLUE else "red: rather a dugong to the model\ngrey: the dugong calls again", transform=a.transAxes, fontsize=8.5, color=SOFT)
    ax[0].set_ylabel("middle of the line, kHz")
    f.tight_layout()
    save("pitch_and_length", f)

    # distribution of the score
    f, ax = plt.subplots(5, 1, figsize=(9, 7.4), sharex=True, gridspec_kw=dict(hspace=0.35))
    for a, those, c, t in zip(ax, (calls, x["home"] & (x["word"] == "") & x["use"], places, x["word"] == I, x["word"] == H), (BLUE, "#7fb2ee", GREY, AQUA, ORANGE), ("marked dugong calls", "unmarked sounds at the dugong site", "places without dugongs", "marked Irrawaddy whistles", "marked humpback whistles")):
        a.hist(s4[those], np.linspace(-16.2, 6, 90), color=c)
        a.set_yticks([])
        a.grid(False)
        a.spines["left"].set_visible(False)
        a.text(0.005, 0.98, f"{t} ({those.sum():,})", transform=a.transAxes, fontsize=9.5)
        for k, n in zip(cut, find.SETTINGS):
            a.axvline(k, color=INK, lw=1, ls=":")
            if a is ax[0]:
                a.text(k, a.get_ylim()[1] * 1.02, n, ha="center", fontsize=8.5, color=SOFT)
    ax[-1].set_xlabel("score: log-odds of a dugong call")
    save("scores", f)

    # calls added, fainter and fainter
    f, ax = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for a, k in zip(ax, N.KINDS):
        for w, c in (("dugong site, June", BLUE), ("other places", GREY), ("humpback trips", ORANGE), ("Irrawaddy trips", AQUA)):
            z = [(db, q["sensitivity"][f"v4 | {w} | {k} | {db}"]) for db in (-12, -9, -6, -3, 0)]
            a.plot([b for b, _ in z], [100 * (r.get("dugong", 0)) / r["n"] for _, r in z], "o-", color=c, ms=7, mec="white", label=w)
            a.plot([b for b, _ in z], [100 * (r["n"] - r.get("missed", 0)) / r["n"] for _, r in z], ":", color=c, lw=1.4)
        a.set(title=f"Added {k}s listed as dugongs, %   (dotted: heard at all)", xlabel="loudness against June's marked calls, dB", ylim=(0, 101))
        a.set_xticks([-12, -9, -6, -3, 0])
    ax[0].legend(loc="upper left", fontsize=9)
    f.tight_layout()
    save("loudness", f)

    # false dugongs per hour by source
    z = {k: v for k, v in q["by source"].items() if "2026" not in k}
    f, a = plt.subplots(figsize=(9.5, 6.2))
    for i, (k, v) in enumerate(reversed(z.items())):
        r = [max(v[f"v{n}"] / v["hours"], 0.05) for n in VERSIONS]
        a.plot([min(r), max(r)], [i, i], color="#dddddd", lw=1.5, zorder=1)
        for n, y in zip(VERSIONS, r):
            a.plot(y, i, "o", color=OF[n], ms=10 if n == 4 else 8, mec="white", mew=1.2, zorder=2 + n, label=f"version {n}" if not i else None)
    a.set_yticks(range(len(z)), [f"{k}  ({v['hours']:.1f} h)" for k, v in reversed(z.items())])
    a.set(xscale="log", xlabel="sounds listed as dugongs per hour, default setting, log scale. All of them are wrong", title="False dugongs at each place and trip, by models that never heard it")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    save("false_by_place", f)

    # what the model goes by
    drop = q["importance"]["drop"]
    m = np.array([[v["places"], v["humpback"], v["irrawaddy"]] for v in drop.values()])
    f, a = plt.subplots(figsize=(7.6, 4.2))
    a.imshow(m, cmap=RAMP, vmin=0, vmax=0.16, aspect="auto")
    for i in range(len(m)):
        for k in range(3):
            a.text(k, i, f"{m[i, k]:+.3f}".replace("+", "−") if m[i, k] > 0 else f"+{-m[i, k]:.3f}", ha="center", va="center", fontsize=9.5, color="white" if m[i, k] > 0.075 else INK)
    a.set_yticks(range(len(m)), list(drop))
    a.set_xticks(range(3), ["against places\nwithout dugongs", "against marked\nhumpback whistles", "against marked\nIrrawaddy whistles"])
    a.set_title("Change of the AUC when a group of measurements is shuffled")
    a.grid(False)
    a.tick_params(length=0)
    for w in a.spines.values():
        w.set_visible(False)
    save("importance", f)

    # progress over the versions
    s = [q["settings"][f"v{v} balanced"] for v in VERSIONS]
    irr = [100 * sum(w.get("dugong", 0) for k, w in q["whistles"].items() if k.startswith(f"v{v} ") and w["species"] == I) / 453 for v in VERSIONS]
    hum = [100 * sum(w.get("dugong", 0) for k, w in q["whistles"].items() if k.startswith(f"v{v} ") and w["species"] == H) / 6586 for v in VERSIONS]
    f, ax = plt.subplots(2, 3, figsize=(12, 6.2))
    for a, y, t, log in zip(ax.flat, ([100 * k["June 2026"]["recall"] for k in s], [100 * k["June 2026"]["precision"] for k in s], [k["places"]["false_per_hour"] for k in s], hum, irr, [k["Irrawaddy trips"]["false_per_hour"] for k in s]),
                            ("Marked June calls found, %", "Real calls in June's list, %", "False dugongs per hour, places without dugongs", "Humpback whistles taken for dugongs, %", "Irrawaddy whistles taken for dugongs, %", "False dugongs per hour, Irrawaddy trips"), (0, 0, 0, 0, 0, 0)):
        a.bar(range(4), y, color=[GREY] * 3 + [BLUE], width=0.62)
        for i, v in enumerate(y):
            a.text(i, v + max(y) * 0.02, f"{v:.1f}" if v < 20 else f"{v:.0f}", ha="center", fontsize=10)
        a.set_xticks(range(4), ["version 1", "2", "3", "4"])
        a.set(title=t, ylim=(0, max(y) * 1.15), yticks=[])
        a.spines["left"].set_visible(False)
        a.grid(False)
    f.tight_layout()
    save("progress", f)

    # what it was taught with
    f, ax = plt.subplots(1, 2, figsize=(12.5, 6), sharey=True)
    names = list(d["hours"])[::-1]
    color = lambda k: BLUE if "2026" in k else ORANGE if "Humpback" in k else AQUA if "Irrawaddy" in k else GREY
    n = {k: int(((x["source"] == k) & (np.isin(x["word"], (*N.KINDS, H, I)))).sum()) for k in names}
    for a, v, t in ((ax[0], [d["hours"][k] for k in names], "hours of recordings"), (ax[1], [n[k] for k in names], "heard lines with a mark that teaches something")):
        a.barh(range(len(names)), v, color=[color(k) for k in names], height=0.7)
        for i, w in enumerate(v):
            a.text(w + max(v) * 0.01, i, f"{w:.1f}" if a is ax[0] else f"{w:,}", va="center", fontsize=8.5, color=SOFT)
        a.set(title=t, xlim=(0, max(v) * 1.12), xticks=[])
        a.grid(False)
        a.spines["bottom"].set_visible(False)
    ax[0].set_yticks(range(len(names)), [k + (" (exam only)" if k.startswith("June") else "") for k in names])
    f.tight_layout()
    save("data", f)


if __name__ == "__main__":
    main()
