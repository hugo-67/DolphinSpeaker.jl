"""Bout-level screening from saved queues only (no audio, no training).

Non-overlapping windows of W seconds per file; window score = number of
saved queue alerts inside. Sweep threshold until both subtype call
coverages reach 90%; report flagged/false windows and review reduction.
This is the simple density scorer; a learned window scorer is out of scope.
"""
import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / "dugong_contour_verifier_20261203" / "artifacts"
inv = json.loads((ART / "inventory.json").read_text())["recordings"]
ann = json.loads((ART / "annotations.json").read_text())
refs = defaultdict(list)
for r in ann:
    if r["disposition"] in ("chirp", "trill"):
        refs[r["recording"]].append(((r["start_sample"] + r["stop_sample"]) / 2 / 48000, r["disposition"]))


def queue(b):
    out = {}
    for rec in inv:
        rows = []
        for row in csv.DictReader(open(ART / "nuisance_rank_20261210" / "predictions" / "selected_geometry" / f"review_{b}" / "raven" / f"{rec}.Table.1.selections.txt"), delimiter="\t"):
            rows.append(((int(row["Begin Sample"]) + int(row["End Sample"])) / 2 / 48000, float(row["Rank Score"])))
        out[rec] = rows
    return out


def main():
    hours = sum(m["frames"] for m in inv.values()) / 48000 / 3600
    results = {}
    for budget in (10, 50):
        q = queue(budget)
        for W in (60, 300):
            wins = []
            for rec, meta in inv.items():
                dur = meta["frames"] / 48000
                if dur == 0:
                    continue
                centers = np.array([c for c, _ in q[rec]]) if q[rec] else np.array([])
                for wi in range(int(dur // W)):
                    a, b = wi * W, (wi + 1) * W
                    s = int(np.sum((centers >= a) & (centers < b))) if len(centers) else 0
                    rc = [k for c, k in refs.get(rec, []) if a <= c < b]
                    wins.append((s, rc.count("chirp"), rc.count("trill")))
            wins.sort(key=lambda x: -x[0])
            tot_c = sum(w[1] for w in wins); tot_t = sum(w[2] for w in wins)
            cum_c = cum_t = 0
            best = None
            for i, (s, c, t) in enumerate(wins):
                cum_c += c; cum_t += t
                if cum_c >= 0.9 * tot_c and cum_t >= 0.9 * tot_t:
                    best = (s, i + 1, cum_c, cum_t); break
            flagged = wins[:best[1]]
            false_w = sum(1 for _, c, t in flagged if c + t == 0)
            key = f"budget{budget}_W{W}"
            results[key] = {"threshold_alerts": best[0], "flagged_windows": best[1],
                            "false_windows": false_w, "false_windows_per_hour": false_w / hours,
                            "total_windows": len(wins), "chirp_coverage": [best[2], tot_c],
                            "trill_coverage": [best[3], tot_t],
                            "review_reduction": 1 - best[1] / len(wins)}
            print(key, results[key])
    (HERE / "results" / "bout_density.json").write_text(json.dumps(results, indent=2))
    print("wrote results/bout_density.json")


if __name__ == "__main__":
    main()
