"""Plot a validity_summary.csv (ClickerCalibration.validity_summary_2) as stacked status fractions over time.

    .venv/bin/python -I tools/plot_validity_summary_2.py validity_summary.csv validity_summary.png [--title T]

One panel per `kind` ("all" first). Bars: fraction of detection rows per status in each time bin; the row count
per bin is drawn as a line on the right axis. The program itself draws this plot with src/validity_plot.jl (same look). Reads only the CSV; writes only the PNG.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATUSES = [  # (column, label, colour): good first
    ("n_ok", "in frame (ok)", "#2e7d32"),
    ("n_outside_image", "outside the frame", "#9ccc65"),
    ("n_outside_image_circle", "outside the image circle", "#ffb74d"),
    ("n_invalid_distortion", "beyond the lens model", "#ff8a65"),
    ("n_behind_camera", "behind the camera", "#8d6e63"),
    ("n_impossible_tdoa", "impossible delays", "#c62828"),
    ("n_no_direction", "no direction (delays not kept)", "#ad1457"),
    ("n_invalid_reference", "bad reference channel", "#6a1b9a"),
    ("n_nonfinite_tdoa", "no delay", "#424242"),
    ("n_nonfinite", "unknown (nonfinite)", "#9e9e9e"),
    ("n_other", "other", "#bdbdbd"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("png")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    kinds = []
    for r in rows:
        if r["kind"] not in kinds:
            kinds.append(r["kind"])
    kinds = sorted(kinds, key=lambda k: (k != "all", k))
    fig, axes = plt.subplots(len(kinds) or 1, 1, figsize=(11, 2.6 * max(1, len(kinds)) + 0.6), sharex=True, squeeze=False)
    for ax, kind in zip(axes[:, 0], kinds):
        rs = [r for r in rows if r["kind"] == kind]
        x = [float(r["bin_start_s"]) for r in rs]
        w = [float(r["bin_end_s"]) - float(r["bin_start_s"]) for r in rs]
        n = [max(1, int(r["n_total"])) for r in rs]
        bottom = [0.0] * len(rs)
        for col, label, colour in STATUSES:
            v = [int(r.get(col, 0) or 0) / k for r, k in zip(rs, n)]
            if any(v):
                ax.bar(x, v, width=w, bottom=bottom, align="edge", color=colour, label=label, linewidth=0)
                bottom = [b + y for b, y in zip(bottom, v)]
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{kind}\nfraction of rows")
        ax2 = ax.twinx()
        ax2.plot([xi + wi / 2 for xi, wi in zip(x, w)], [int(r["n_total"]) for r in rs], color="black", lw=1)
        ax2.set_ylabel("rows per bin")
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(1.08, 1.0), fontsize=8, frameon=False)
    axes[-1, 0].set_xlabel("time in the overlay video (s)")
    if a.title:
        fig.suptitle(a.title)
    fig.tight_layout()
    fig.savefig(a.png, dpi=110)


if __name__ == "__main__":
    main()
