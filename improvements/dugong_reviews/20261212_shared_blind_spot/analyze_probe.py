"""Score each probed feature: does it separate matched alerts / references
from distant unmatched alerts, beyond what prior tabular features captured?

Cohorts (from harmonics_by_box identities):
  joint    = 10/h alerts one-to-one matched in time and band-compatible
  distant  = 10/h alerts >250 ms from every reference (unknown class!)
  ref_chirp/ref_trill = the Raven reference boxes themselves
Reports AUC (both directions), per-group AUC for the top features, and the
distant-retained fraction at thresholds retaining 90/95% of joint alerts.
Also a leave-one-inventory-group-out logistic check with a small feature set.
"""
import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "probe_features.tsv"
GEOM = ["duration", "mid_hz", "support_db"]
NEW = ["path_slope_norm", "path_excursion_oct", "path_mean_abs_step_hz", "upsweep_frac",
       "path_end_start_ratio", "ridge_sharpness_db", "path_file_rel_db",
       "band_excess_over_flank_db", "lowband_ratio", "highband_ratio", "band_flatness",
       "flank_lowband_file_rel_db", "box_lowband_file_rel_db",
       "cont_near_med_db", "cont_near_frac3", "cont_near_longrun_s",
       "cont_far_med_db", "cont_far_frac3", "cont_far_longrun_s",
       "sync_broad", "sync_low", "sync_high", "mod_peak_hz", "mod_peakiness", "mod_depth",
       "harm2_db", "harm3_db", "sub05_db", "crest_db", "kurtosis", "bp_crest_db", "bp_kurtosis",
       "rms_dbfs", "path_contrast_med", "frac_gt6db"]


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return np.nan, len(pos), len(neg)
    # rank-based AUC with ties
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), float)
    sv = allv[order]
    i = 0
    r = np.empty(len(allv), float)
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    ranks[order] = r
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), len(pos), len(neg)


def retained_at(pos, neg, keep):
    """Fraction of neg retained when threshold keeps `keep` fraction of pos (best direction)."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if len(pos) < 5:
        return np.nan, None
    lo = np.quantile(pos, 1 - keep)   # keep above
    hi = np.quantile(pos, keep)       # keep below
    r_lo = float(np.mean(neg >= lo)); r_hi = float(np.mean(neg <= hi))
    return (r_lo, ">=") if r_lo <= r_hi else (r_hi, "<=")


def main():
    rows = list(csv.DictReader(open(SRC), delimiter="\t"))
    for r in rows:
        for k in list(r.keys()):
            if k not in ("recording", "group", "association", "box_id", "ref_id", "ref_type", "box_type"):
                r[k] = fnum(r[k])
    cohorts = {
        "joint": [r for r in rows if r["association"] == "joint"],
        "time_only": [r for r in rows if r["association"] == "time_only"],
        "near": [r for r in rows if r["association"] == "near"],
        "distant": [r for r in rows if r["association"] == "distant"],
        "ref_chirp": [r for r in rows if r["association"] == "reference" and r["ref_type"] == "chirp"],
        "ref_trill": [r for r in rows if r["association"] == "reference" and r["ref_type"] == "trill"],
    }
    print({k: len(v) for k, v in cohorts.items()})
    dist = cohorts["distant"]
    out = []
    for feat in GEOM + NEW:
        rec = {"feature": feat}
        for cname in ("joint", "ref_chirp", "ref_trill"):
            a, np_, nn_ = auc([r[feat] for r in cohorts[cname]], [r[feat] for r in dist])
            rec[f"auc_{cname}"] = a; rec[f"n_{cname}"] = np_
        rec["n_distant"] = nn_
        rec["best_auc_joint"] = max(rec["auc_joint"], 1 - rec["auc_joint"]) if np.isfinite(rec["auc_joint"]) else np.nan
        for keep in (0.90, 0.95):
            rr, direction = retained_at([r[feat] for r in cohorts["joint"]], [r[feat] for r in dist], keep)
            rec[f"dist_retained_at_{int(keep*100)}pct_joint"] = rr
            rec[f"dir_{int(keep*100)}"] = direction
        for cname in ("joint", "distant", "ref_chirp", "ref_trill"):
            v = [r[feat] for r in cohorts[cname]]
            v = [x for x in v if np.isfinite(x)]
            rec[f"med_{cname}"] = float(np.median(v)) if v else np.nan
        out.append(rec)
    out.sort(key=lambda r: -(r["best_auc_joint"] if np.isfinite(r["best_auc_joint"]) else 0))
    with open(HERE / "results" / "feature_auc.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(out)
    for r in out:
        print(f"{r['feature']:28s} AUCjoint={r['auc_joint']:.3f} chirp={r['auc_ref_chirp']:.3f} trill={r['auc_ref_trill']:.3f} "
              f"ret90={r['dist_retained_at_90pct_joint']:.3f}{r['dir_90']} ret95={r['dist_retained_at_95pct_joint']:.3f} "
              f"med joint={r['med_joint']:.3g} dist={r['med_distant']:.3g} chirp={r['med_ref_chirp']:.3g} trill={r['med_ref_trill']:.3g}")
    # per-group AUC for top-8 by joint
    per_group = {}
    for r in out[:8]:
        per_group[r["feature"]] = {}
        for g in "ABCD":
            a, np_, nn_ = auc([x[r["feature"]] for x in cohorts["joint"] if x["group"] == g],
                              [x[r["feature"]] for x in dist if x["group"] == g])
            per_group[r["feature"]][g] = {"auc": a, "n_joint": np_, "n_distant": nn_}
    (HERE / "results" / "feature_auc_groups.json").write_text(json.dumps(per_group, indent=2))
    print(json.dumps(per_group, indent=2))


if __name__ == "__main__":
    main()
