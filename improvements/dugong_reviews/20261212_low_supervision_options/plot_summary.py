"""Draw the field-data diagnostics from saved counts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from archive import RESULTS


def run():
    context = json.loads((RESULTS / "context.json").read_text())["groups"]["10_per_h_30_s"]["all"]
    replay = json.loads((RESULTS / "seed_replay.json").read_text())["variants"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(3)
    def coverage(mode):
        return np.array([context[f"{mode}_seconds"] / context["seconds"],
                         context[f"chirp_{mode}"] / context["chirp_total"],
                         context[f"trill_{mode}"] / context["trill_total"]]) * 100
    for offset, mode, color, label in ((-0.18, "actual", "#24726a", "Automatic seeds"),
                                       (0.18, "shift", "#b7c8c6", "Time-shifted seeds")):
        bars = left.barh(y+offset, coverage(mode), height=0.33, color=color, label=label)
        left.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    left.set(yticks=y, yticklabels=["Recording time", "Chirp centers", "Trill centers"],
             xlabel="Fraction inside search windows (%)", xlim=(0, 104),
             title="Coverage within 30 s of a 10/h alert")
    left.invert_yaxis()
    left.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False, fontsize=9)

    arms = [("global_rank", "Archived"), ("local_rank", "Local rank"), ("shifted_rank", "Shifted rank"),
            ("local_shape", "Local patch"), ("sham_shape", "Swapped patch"),
            ("geometry_only_posthoc", "Geometry (post hoc)")]
    y = np.arange(len(arms))
    chirps = np.array([replay[key]["total"]["time30_chirp"] for key, _ in arms])
    trills = np.array([replay[key]["total"]["time30_trill"] for key, _ in arms])
    right.barh(y, chirps, color="#376990", label="Chirp")
    bars = right.barh(y, trills, left=chirps, color="#dda352", label="Trill")
    right.bar_label(bars, labels=chirps+trills, padding=3, fontsize=9)
    right.set(yticks=y, yticklabels=[label for _, label in arms], xlim=(0, 475),
              xlabel="Distinct reference matches at 1,233 output slots",
              title="Fixed-budget replay from 2/h seeds")
    right.invert_yaxis()
    right.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
        ax.set_axisbelow(True)
    fig.savefig(RESULTS / "april_diagnostics.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    run()
