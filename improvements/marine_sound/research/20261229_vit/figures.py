"""The figures of the notebook. Each function gives one.    uv run figures.py    # seconds. Writes results/*.png, and artifacts/views.png with real sounds, which is not for git

Pictures made from recordings do not go into git. So the notebook shows artificial sounds, made and cut out in the same way.
"""
import json

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from bird import SLOWER, sound
from marine_sound import ear
from marine_sound.example import tone
from marine_sound.sound import B0, DF, FRAME, HOP, SR
from pictures import ARTIFACTS, NOISE, RESULTS, SIZE, close_up, data, on_line, only_line, picture
from tune import JOBS, file

BLUE, ORANGE, AQUA, GREY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#a9a9a9", "#191919", "#666666"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2f9", "#7fb2ee", "#257de0", "#123f73"])
STYLE = {"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.titlesize": 10.5, "axes.titlelocation": "left", "text.color": INK, "legend.frameon": False}
NAMES = {"S": "DINOv3 ViT-S", "L": "DINOv3 ViT-L", "C": "DINOv3 ConvNeXt", "B": "Bird-MAE ViT-B"}
VERSION_4, OURS, WITH_COMPANY = "version 4 as it is", "our 34 measurements of the sound itself", "our 34 measurements and 17 of its company"
SHORT = {"Dugong call or Irrawaddy whistle?": "Dugong call or\nIrrawaddy whistle?", "Humpback or Irrawaddy dolphin?": "Humpback or\nIrrawaddy dolphin?", "Dugong call or a sound from a place without dugongs?": "Dugong call or sound\nfrom elsewhere?",
         "At the dugong site in April: real or wrong?": "Dugong site, April:\nreal or wrong?", "At the dugong site in June: real or wrong?": "Dugong site, June:\nreal or wrong?",
         "April, taught with the owner's verdicts": "April, taught with\nthe verdicts", "June, taught with April's verdicts": "June, taught with\nApril's verdicts"}
answers = lambda: json.loads((RESULTS / "answers.json").read_text())
plt.rcParams.update(STYLE)


def artificial():
    """{name: (row as in crops.py, crop from 0 to 1)} of four sounds drawn by the computer in even noise with some snaps."""
    rng, out = np.random.default_rng(3), {}
    t = lambda seconds: np.linspace(0, 1, int(seconds * SR))
    shapes = {"chirp": 4200 - 1500 * (2 * t(0.11) - 1) ** 2, "trill": 3000 + 250 * np.sin(2 * np.pi * 5 * t(1.1)) + 400 * t(1.1), "level whistle": 5800 + 500 * t(0.6) ** 0.4, "steep whistle": 6500 * 2 ** (0.95 * t(0.35) ** 1.5)}
    front = ear.Front("cuda")
    for name, pitch in shapes.items():
        x = rng.standard_normal(6 * SR)
        for at in rng.uniform(0, 6, 60):                             # snaps
            n = int(at * SR)
            x[n:n + 60] += rng.standard_normal(len(x[n:n + 60])) * 12 * np.exp(-np.arange(len(x[n:n + 60])) / 15)
        first = 3 * SR - len(pitch) // 2
        x[first:first + len(pitch)] += tone(pitch, 0.5)
        w = ear.whitened(x.astype(np.float32), "cuda")
        with torch.no_grad():
            z = front(w[None])[:, (2, 5, 6)]
        k = round(3 / FRAME) - SIZE // 2
        frames = np.arange(first // HOP, (first + len(pitch)) // HOP)
        out[name] = dict(col=frames - k, row=np.interp(frames * HOP, first + np.arange(len(pitch)), pitch) / DF - B0), ((z[..., k:k + SIZE] + 1) / 6).clamp(0, 1)[0]
    return out


def views(real=False):
    """What the vision transformers get to see. real: sounds of the trial instead of artificial ones, not for git."""
    if real:
        rows, crops = data()
        pick = {n: next(j for j, r in enumerate(rows) if k in r["roles"] and len(r["col"]) > m) for n, k, m in (("dugong call", "call", 18), ("Irrawaddy whistle", "irrawaddy", 60), ("humpback whistle", "humpback", 40))}
        some = {n: (rows[j], torch.as_tensor(np.array(crops[j]), device="cuda").float() / 255) for n, j in pick.items()}
    else:
        some = artificial()
    rows, x = [r for r, _ in some.values()], torch.stack([c for _, c in some.values()])
    line = on_line(rows, 1)
    f, ax = plt.subplots(len(some), 5, figsize=(14, 2.75 * len(some)), gridspec_kw=dict(width_ratios=(1, 1, 1, 0.62, 1.05)))
    for a, z, name in zip(ax.T, (x, only_line(x, on_line(rows, 6)), close_up(x, rows, NOISE)), ("DINOv3: whole crop", "DINOv3: only the line", "DINOv3: close-up")):
        p, _ = picture(z, line)
        for b, q, n in zip(a, p, some):
            q = (q - p.amin()) / (p.amax() - p.amin())
            b.imshow(q.permute(1, 2, 0).cpu().numpy())
            b.set_title(name, fontsize=9)
            if name == "DINOv3: whole crop":
                b.set_ylabel(n, fontsize=10)
    for a, speed in zip(ax.T[3:], SLOWER):
        z, _ = sound(x, line, speed)
        for b, q in zip(a, z):
            q = q[0].T.cpu().numpy()
            used = np.flatnonzero(np.ptp(q, 0) > 0)
            b.imshow(q[:, used[0]:used[-1] + 1], origin="lower", cmap="gray_r", vmin=-0.3, vmax=0.3, aspect="auto")
            b.set_title(f"Bird-MAE: {speed}", fontsize=9)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    f.tight_layout()
    return f


def settings(which):
    """Every setting that was tried with the models whose name begins with `which`: mean AUC over the questions, one panel for each view."""
    tried = {m: v for m, v in answers()["tried"].items() if m.startswith(which) and "frozen" in m}
    f, ax = plt.subplots(1, len(tried), figsize=(3 * len(tried) + 0.6, 2.5), sharey=False)
    ours = answers()["methods"][OURS]
    for a, (m, v) in zip(np.atleast_1d(ax), tried.items()):
        layers, strengths = (list(dict.fromkeys(k.split(", ")[n] for k in v)) for n in (0, 1))
        z = np.array([[np.mean(list(v[f"{l}, {s}"].values())) for s in strengths] for l in layers])
        a.imshow(z, cmap=RAMP, vmin=0.72, vmax=0.95, aspect="auto")
        for i in range(len(layers)):
            for j in range(len(strengths)):
                a.text(j, i, f"{z[i, j]:.3f}", ha="center", va="center", fontsize=9, color="white" if z[i, j] > 0.84 else INK, fontweight="bold" if z[i, j] == z.max() else None)
        a.set_xticks(range(len(strengths)), [s.replace("strength ", "") for s in strengths])
        a.set_yticks(range(len(layers)), layers)
        a.set_title(m.split(" ")[1].replace(",", "") + ": " + m.split(", ")[-1], fontsize=9.5)
        a.set_xlabel("strength of the regression")
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    f.suptitle(f"Mean AUC over all questions. Our 34 measurements have {np.mean([e['auc'] for q, e in ours.items() if q != 'in use']):.3f}", x=0.01, ha="left", fontsize=10.5, y=1.04)
    f.tight_layout()
    return f


def learning():
    """How the two that were taught end to end got on: the loss of every step, and the answers at three stages."""
    d, f, ax = answers()["tried"], *plt.subplots(1, 4, figsize=(17, 3.4))
    for size, way, draw in JOBS:
        if draw == 1 and file(size, way).exists():
            with np.load(file(size, way)) as z:
                loss = z["loss"].mean(0)
            k = np.convolve(loss, np.ones(25) / 25, "valid")
            ax[0].plot(np.arange(len(k)) + 25, k, color={"S": ORANGE, "B": AQUA, "C": GREY}[size], ls="-" if way == "mixed" else ":", lw=2, label=NAMES[size] + (", swapped water" if way == "swapped" else ""))
    ax[0].set(title="Loss, mean of the four models", xlabel="steps", ylim=(0, None))
    ax[0].legend(fontsize=8.5)
    for a, name in zip(ax[1:], ("DINOv3 ViT-S", "Bird-MAE ViT-B", "DINOv3 ConvNeXt")):
        v = d[f"{name}, taught end to end"]
        for n, q in enumerate(next(iter(v.values()))):
            a.plot([int(k.split()[0]) for k in v], [e[q] for e in v.values()], "o-", ms=6, mec="white", color=(BLUE, GREY, AQUA, ORANGE, "#ec4647")[n], label=SHORT[q].replace("\n", " "))
        a.set(title=f"{name}: AUC on new sounds", xlabel="steps", ylim=(0.5, 1.01))
        a.grid(axis="y", color="#eeeeee")
    ax[3].legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1, 0.5))
    f.tight_layout()
    return f


def shown():
    """The methods for the comparison: [(name in answers.json, short name, colour)]. Of the frozen ones the best view of each kind."""
    m = answers()["methods"]
    mean = lambda k: np.mean([e["auc"] for q, e in m[k].items() if q in SHORT])
    best = lambda kind, start: max((k for k in m if k.startswith(start) and kind in k), key=mean)
    out = [(VERSION_4, "Version 4", BLUE), (OURS, "Our 34 measurements", BLUE), (best("frozen", "DINOv3 ViT"), "Photo ViT, as it is", ORANGE), ("DINOv3 ViT-S, taught end to end", "Photo ViT, taught", ORANGE),
           (best("frozen", "Bird"), "Bird-sound ViT, as it is", ORANGE), ("Bird-MAE ViT-B, taught end to end", "Bird-sound ViT, taught", ORANGE),
           (best("frozen", "DINOv3 ConvNeXt"), "No transformer, as it is", GREY), ("DINOv3 ConvNeXt, taught end to end", "No transformer, taught", GREY),
           ("DINOv3 ViT-S, taught with swapped water", "Photo ViT, swapped water", AQUA), ("Bird-MAE ViT-B, taught with swapped water", "Bird-sound ViT, swapped water", AQUA), ("DINOv3 ConvNeXt, taught with swapped water", "No transformer, swapped water", AQUA)]
    return [k for k in out if k[0] in m]


def comparison(lead=False):
    """One panel for each question, one line for each method. lead: by how much each is better than our 34 measurements, instead of the AUC."""
    m, some = answers()["methods"], shown()
    asked = [q for q in SHORT if q in m[OURS]]
    f, ax = plt.subplots(1, len(asked), figsize=(2.35 * len(asked), 0.42 * len(some) + 0.9), sharey=True)
    for a, q in zip(ax, asked):
        if lead:
            a.axvline(0, color=BLUE, lw=1, ls=":", zorder=0)
        for y, (k, _, c) in enumerate(reversed(some)):
            if q not in m[k] or lead and k == OURS:
                continue
            e = m[k][q]
            v, lo, hi = e["better than ours by"] if lead else (e["auc"], *e["between"])
            a.plot([lo, hi], [y, y], color=c, lw=2.5, solid_capstyle="round", alpha=0.4)
            a.plot(v, y, "o", color=c, ms=7.5, mec="white", mew=1.2)
            a.text(v, y + 0.25, f"{v:+.3f}" if lead else f"{v:.3f}", ha="center", fontsize=8)
        a.set(title=SHORT[q], ylim=(-0.5, len(some) - 0.25), xlabel="lead in AUC" if lead else "AUC")
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.grid(axis="x", color="#eeeeee")
        a.set_axisbelow(True)
        a.locator_params(axis="x", nbins=4)
        a.title.set_fontsize(9.5)
    ax[0].set_yticks(range(len(some)), [n for _, n, _ in reversed(some)])
    f.tight_layout()
    return f


CHECKS = {"Only background: is it the dugong site or another place?": "Only background:\ndugong site or\nelsewhere?", "Only background: is it the dugong site or an Irrawaddy trip?": "Only background:\ndugong site or\nIrrawaddy trip?",
          "Dugong call or Irrawaddy whistle?": "Call or whistle,\nas recorded", "Dugong call or Irrawaddy whistle, both moved within their water?": "Call or whistle,\nboth moved within\ntheir water", "Dugong call or Irrawaddy whistle, each moved into the other's water?": "Call or whistle,\neach moved into the\nother's water"}


def table(names, questions=SHORT):
    """AUC and interval of these methods for these questions, for the notebook."""
    import pandas as pd
    m = answers()["methods"]
    cell = lambda e: f"{e['auc']:.3f} ({e['between'][0]:.2f} to {e['between'][1]:.2f})"
    return pd.DataFrame({k: {q.replace("\n", " "): cell(m[k][n]) if n in m[k] else "" for n, q in questions.items()} for k in names}).T


def in_use(names):
    """What the numbers mean when the tool is used, for the notebook."""
    import pandas as pd
    m = answers()["methods"]
    return pd.DataFrame({k: {q: round(v, 1) for q, v in m[k]["in use"].items()} for k in names}).T


def new_water():
    """Of the dugong calls, how many are recognised in their own water, and how many in other water?"""
    d = answers()["new_water"]
    own, other = "calls recognised, moved within their water, %", "calls recognised, in the water of Irrawaddy trips, %"
    names = sorted(d, key=lambda k: d[k][other])
    f, a = plt.subplots(figsize=(8.5, 0.33 * len(names) + 0.9))
    for y, k in enumerate(names):
        c = BLUE if k in (OURS, VERSION_4) else AQUA if "swapped" in k else ORANGE if "ViT" in k else GREY
        a.plot([d[k][other], d[k][own]], [y, y], color=c, lw=2, alpha=0.35)
        a.plot(d[k][own], y, "o", ms=7, mfc="white", mec=c, mew=1.6)
        a.plot(d[k][other], y, "o", ms=8, color=c, mec="white")
        right = d[k][other] > d[k][own]
        a.text(d[k][other] + (1.8 if right else -1.8), y, f"{d[k][other]:.0f}", ha="left" if right else "right", va="center", fontsize=8.5)
    a.set_yticks(range(len(names)), names, fontsize=9)
    a.set(xlim=(-4, 104), xlabel="dugong calls still taken for one, %", title="Full: in the water of Irrawaddy trips. Empty: moved within their own water")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color="#eeeeee")
    a.set_axisbelow(True)
    return f


def second_opinion():
    """Version 4 together with one more method at the dugong site, for the notebook."""
    import pandas as pd
    d = answers()["second_opinion"]
    return pd.DataFrame({k: {q.split(" in ")[1].split(":")[0]: f"{e['auc']:.3f}, lead {e['lead'][0]:+.3f} ({e['lead'][1]:+.2f} to {e['lead'][2]:+.2f}), {e['removed']:.0f}% of the wrong ones go" for q, e in v.items()} for k, v in d.items()}).T


def cheating():
    """Do the networks know the sound or the place?"""
    m = answers()["methods"]
    some = [k for k in m if "Only background: is it the dugong site or another place?" in m[k]]
    f, a = plt.subplots(figsize=(9.5, 0.38 * len(some) + 1.1))
    z = np.array([[m[k][q]["auc"] for q in CHECKS] for k in some])
    good = np.c_[2 * np.abs(z[:, :2] - 0.5), 2 * (1 - z[:, 2:])].clip(0, 1)                           # 0: as it should be. Background should tell nothing, sounds everything
    a.imshow(good, cmap=LinearSegmentedColormap.from_list("bad", ["#ffffff", "#f8c9a9", "#f47230", "#a63d06"]), vmin=0, vmax=1, aspect="auto")
    for i in range(len(some)):
        for j in range(z.shape[1]):
            a.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center", fontsize=9.5, color="white" if good[i, j] > 0.6 else INK)
    a.set_yticks(range(len(some)), some)
    a.set_xticks(range(z.shape[1]), CHECKS.values(), fontsize=9)
    a.xaxis.tick_top()
    a.axvline(1.5, color="white", lw=6)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    return f


if __name__ == "__main__":
    matplotlib.use("Agg")
    RESULTS.mkdir(exist_ok=True)
    for name, f in dict(views=views, answers=comparison, leads=lambda: comparison(True), learning=learning, cheating=cheating, new_water=new_water, settings_photo=lambda: settings("DINOv3 ViT"), settings_no_transformer=lambda: settings("DINOv3 ConvNeXt"), settings_birds=lambda: settings("Bird")).items():
        f().savefig(RESULTS / f"{name}.png", facecolor="white")
    views(True).savefig(ARTIFACTS / "views.png", facecolor="white")
