"""Rank-band analysis of stage-4 tail features: per-band joint-vs-distant AUC."""
import csv, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_probe import auc, fnum  # noqa: E402

FEATS = ["score", "duration", "mid_hz", "raw_contrast_med", "frac_gt3", "frac_gt6",
         "path_mean_abs_step_hz", "upsweep_frac", "path_excursion_oct", "lowband_ratio",
         "highband_ratio", "pulse_frac", "contrast_nonpulse_med", "contrast_med15_retrack_med",
         "drop_med15", "cont_far_med_db", "cont_far_frac3"]
BANDS = [(0, 10), (10, 50), (50, 200), (200, 1000), (1000, 3000)]


def main():
    rows = list(csv.DictReader(open(HERE / "results" / "probe_tail_features.tsv"), delimiter="\t"))
    for r in rows:
        for k in list(r.keys()):
            if k not in ("recording", "group", "association", "ref_type"):
                r[k] = fnum(r[k])
    print("rows", len(rows))
    print("association x band:")
    for bi in range(5):
        c = Counter(r["association"] for r in rows if r["band"] == bi)
        print(f" band{bi} {BANDS[bi]}: {dict(c)}")
    out = {}
    for bi in range(5):
        sub = [r for r in rows if r["band"] == bi]
        pos = [r for r in sub if r["association"] in ("joint", "time_only")]
        neg = [r for r in sub if r["association"] == "distant"]
        out[str(bi)] = {"n_pos": len(pos), "n_neg": len(neg), "features": {}}
        for f in FEATS:
            if f == "score":
                continue
            a, np_, nn_ = auc([r[f] for r in pos], [r[f] for r in neg])
            out[str(bi)]["features"][f] = {"auc": a, "best": max(a, 1 - a) if np.isfinite(a) else None}
        ranked = sorted(out[str(bi)]["features"].items(), key=lambda kv: -(kv[1]["best"] or 0))
        parts = []
        for k, v in ranked[:5]:
            if v["best"] is None:
                parts.append(f"{k}=--")
            else:
                parts.append(f"{k}={v['best']:.2f}({v['auc']:.2f})")
        print(f"band{bi} top: " + ", ".join(parts))
    # pooled across bands 2-4 (deep tail) with band-stratified AUC (mean of per-band)
    pooled = {}
    for f in FEATS:
        if f == "score":
            continue
        vals = [out[str(bi)]["features"][f]["auc"] for bi in (2, 3, 4)
                if out[str(bi)]["features"][f]["auc"] is not None and np.isfinite(out[str(bi)]["features"][f]["auc"])]
        pooled[f] = float(np.mean(vals)) if vals else None
    deep = {k: round(v, 3) for k, v in pooled.items() if v is not None}
    print("deep-tail(bands2-4) mean AUC:", deep if deep else "not estimable (n_pos<5 per band)")
    pooled01 = {}
    for f in FEATS:
        if f == "score":
            continue
        vals = [out[str(bi)]["features"][f]["auc"] for bi in (0, 1)
                if out[str(bi)]["features"][f]["auc"] is not None and np.isfinite(out[str(bi)]["features"][f]["auc"])]
        pooled01[f] = float(np.mean(vals)) if vals else None
    print("top-tail(bands0-1) mean AUC:", {k: round(v, 3) for k, v in sorted(pooled01.items(), key=lambda kv: -abs(kv[1] - 0.5)) if v is not None})
    out["deep_tail_mean_auc"] = pooled
    (HERE / "results" / "tail_band_auc.json").write_text(json.dumps(out, indent=2))
    print("wrote results/tail_band_auc.json")


if __name__ == "__main__":
    main()
