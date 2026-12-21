"""Generic cohort AUC report for a probe TSV (stage 2/3)."""
import csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_probe import auc, retained_at, fnum  # noqa: E402


def report(tsv, features, tag):
    rows = list(csv.DictReader(open(HERE / "results" / tsv), delimiter="\t"))
    for r in rows:
        for k in list(r.keys()):
            if k not in ("recording", "group", "association", "box_id", "ref_id", "ref_type", "box_type"):
                r[k] = fnum(r[k])
    cohorts = {
        "joint": [r for r in rows if r["association"] == "joint"],
        "distant": [r for r in rows if r["association"] == "distant"],
        "ref_chirp": [r for r in rows if r["association"] == "reference" and r.get("ref_type") == "chirp"],
        "ref_trill": [r for r in rows if r["association"] == "reference" and r.get("ref_type") == "trill"],
    }
    print(tag, {k: len(v) for k, v in cohorts.items()})
    out = []
    for feat in features:
        rec = {"feature": feat}
        for cname in ("joint", "ref_chirp", "ref_trill"):
            a, np_, nn_ = auc([r[feat] for r in cohorts[cname]], [r[feat] for r in cohorts["distant"]])
            rec[f"auc_{cname}"] = a; rec[f"n_{cname}"] = np_
        rec["best_auc_joint"] = max(rec["auc_joint"], 1 - rec["auc_joint"]) if np.isfinite(rec["auc_joint"]) else np.nan
        for keep in (0.90, 0.95):
            rr, d = retained_at([r[feat] for r in cohorts["joint"]], [r[feat] for r in cohorts["distant"]], keep)
            rec[f"dist_retained_{int(keep*100)}"] = rr; rec[f"dir_{int(keep*100)}"] = d
        for cname in cohorts:
            v = [r[feat] for r in cohorts[cname] if np.isfinite(r[feat])]
            rec[f"med_{cname}"] = float(np.median(v)) if v else np.nan
        # per-group joint AUC
        rec["auc_joint_by_group"] = {}
        for g in "ABCD":
            a, np_, nn_ = auc([r[feat] for r in cohorts["joint"] if r["group"] == g],
                              [r[feat] for r in cohorts["distant"] if r["group"] == g])
            rec["auc_joint_by_group"][g] = a
        out.append(rec)
    out.sort(key=lambda r: -(r["best_auc_joint"] if np.isfinite(r["best_auc_joint"]) else 0))
    for r in out:
        g = " ".join(f"{k}={v:.2f}" if np.isfinite(v) else f"{k}=--" for k, v in r["auc_joint_by_group"].items())
        print(f"{r['feature']:34s} AUCj={r['auc_joint']:.3f} chirp={r['auc_ref_chirp']:.3f} trill={r['auc_ref_trill']:.3f} "
              f"ret90={r['dist_retained_90']:.3f}{r['dir_90']} ret95={r['dist_retained_95']:.3f} | {g} | "
              f"med j={r['med_joint']:.3g} d={r['med_distant']:.3g} c={r['med_ref_chirp']:.3g} t={r['med_ref_trill']:.3g}")
    dst = HERE / "results" / f"feature_auc_{tag}.tsv"
    keys = [k for k in out[0] if k != "auc_joint_by_group"] + ["auc_joint_by_group"]
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in out:
            r = dict(r); r["auc_joint_by_group"] = json.dumps(r["auc_joint_by_group"])
            w.writerow(r)
    print("wrote", dst)
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "recurrence":
        report("probe_recurrence.tsv",
               ["excess_5min_db", "nn_far_same_inbox", "nn_far_dict_context", "nn_other_inbox",
                "alerts50_near120s", "alerts50_near600s", "duration", "mid_hz"], "recurrence")
    elif which == "pulse":
        report("probe_pulse.tsv",
               ["raw_contrast_med", "frac_gt3_raw", "longrun_gt3_s", "pulse_frac",
                "contrast_nonpulse_med", "frac_gt3_nonpulse", "contrast_pulse_med",
                "longrun_gt3_nonpulse_s", "contrast_sham_excl_med", "contrast_clean_samepath_med",
                "frac_gt3_clean", "contrast_clean_retrack_med", "contrast_med15_retrack_med",
                "contrast_med31_retrack_med", "contrast_freqmed_sham_med", "drop_clean", "drop_med15"], "pulse")
