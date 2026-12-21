"""An atlas of everything heard: voices sorted into kinds without any label.

    python atlas.py heard/june_b

Mixture model on the physical description. The number of kinds is chosen by
BIC. Each kind is shown by calls near its centre from different recordings.
A person can name a kind once instead of judging its members one by one.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer

import data
import describe
import name as N
import table as T

USE = dict(log_dur=1.6, log_f=1.4, shape1=1.4, shape2=1.4, shape3=0.6, rough=0.8, bend_rate=1.0, h2_db=0.5, h3_db=0.4,
           h05_db=0.5, h15_db=0.4, am=0.5, steady=0.5, start_slope=0.7, end_slope=0.7, lines=1.2)


def clear(t, cut=1.0):
    """Calls that scrambled audio yields less than about once an hour."""
    col = describe.NAMES.index
    n = np.array([e["frame"][-1] - e["frame"][0] + 1 for e in t["ev"]])
    return ((t["x"][:, col("odds_mean")] * np.minimum(1, n / 8) >= cut) |
            ((t["x"][:, col("log_score")] > np.log(40)) & (n >= 24)))


def kinds(x, most=32, seed=0):
    col = [describe.NAMES.index(k) for k in USE]
    z = QuantileTransformer(output_distribution="normal", n_quantiles=300).fit_transform(x[:, col]).clip(-3, 3) * list(USE.values())
    best = None
    for k in range(8, most + 1, 4):
        g = GaussianMixture(k, covariance_type="diag", reg_covar=0.1, n_init=2, random_state=seed).fit(z)
        b = g.bic(z)
        if best is None or b < best[0]:
            best = b, g
    g = best[1]
    return g.predict(z), g.score_samples(z), z, g


def picture(ax, rec, e, win=1024, hop=128, context=2.0):
    """The call on a level background: each frequency is divided by its own median over a few seconds."""
    mid, half = (e["start"] + e["end"]) / 2, max(0.12, (e["end"] - e["start"]) * 0.7)
    wide = half + context
    x = data.read(rec, mid - wide, 2 * wide)
    f, s, z = stft(x, data.SR, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    c = np.median(e["freq"])
    keep = (f >= max(300, min(c * 0.55, e["low"] - 400))) & (f <= min(15000, max(c * 1.8, e["high"] + 1200)))
    p = np.abs(z[keep]) ** 2
    p = 10 * np.log10(p / np.median(p, axis=1, keepdims=True) + 1e-9)
    p = p[:, np.abs(s - wide) <= half]
    p = np.maximum(p, np.roll(p, 1, 0)) if p.shape[0] > 150 else p
    ax.imshow(p, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=19, interpolation="bilinear",
              extent=[0, 2 * half, f[keep][0] / 1e3, f[keep][-1] / 1e3])
    ax.set_title(f"{2e3 * half:.0f} ms", fontsize=6, pad=1)
    ax.tick_params(labelsize=5, pad=1)
    ax.set_xticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    t = N.settled(T.load(args.folder))
    keep = np.flatnonzero(clear(t))
    kind, _, z, g = kinds(t["x"][keep])
    used, size = np.unique(kind, return_counts=True)
    order = used[np.argsort(-size)]
    col = describe.NAMES.index
    fig, axes = plt.subplots(len(order), args.examples, figsize=(args.examples * 1.9, len(order) * 1.25), squeeze=False)
    out = data.HERE / "results" / f"atlas_{args.folder.replace('/', '_')}"
    rows = []
    for r, k in enumerate(order):
        m = np.flatnonzero(kind == k)
        far = ((z[m] - g.means_[k]) ** 2 / g.covariances_[k]).sum(1)
        seen, pick = set(), []
        for j in m[np.argsort(far)]:
            rec = t["rec"][keep[j]]
            if rec not in seen:
                seen.add(rec)
                pick.append(keep[j])
            if len(pick) == args.examples:
                break
        for ax in axes[r]:
            ax.axis("off")
        for ax, i in zip(axes[r], pick):
            ax.axis("on")
            picture(ax, t["rec"][i], t["ev"][i])
        x = t["x"][keep[m]]
        word = t["word"][keep[m]]
        chirp, trill = (word == "chirp").sum(), (word == "trill").sum()
        rows.append(dict(kind=r + 1, calls=len(m), recordings=len(set(t["rec"][keep[m]])),
                         duration_ms=round(2 ** np.median(x[:, col("log_dur")])), centre_hz=round(2 ** np.median(x[:, col("log_f")])),
                         slope=round(float(np.median(x[:, col("shape1")])), 2), arch=round(float(np.median(x[:, col("shape2")])), 2),
                         lines=round(float(x[:, col("lines")].mean()), 1), marked_chirp=int(chirp), marked_trill=int(trill)))
        axes[r, 0].text(-0.25, 0.5, f"{r + 1}\nn={len(m)}\nC {chirp}  T {trill}", transform=axes[r, 0].transAxes, fontsize=6,
                        ha="right", va="center")
    fig.subplots_adjust(left=0.09, right=0.995, top=0.995, bottom=0.005, hspace=0.45, wspace=0.18)
    fig.savefig(f"{out}.png", dpi=110)
    with open(f"{out}.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    number = {k: r + 1 for r, k in enumerate(order)}
    np.savez(T.ART / args.folder / "kinds.npz", index=keep, kind=np.array([number[k] for k in kind]))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
