"""Multivariate residual check: can all probe features together separate
joint alerts from distant alerts (and refs from distant) under
leave-one-inventory-group-out CV, beyond the best single feature?
Also: within-date (random recording-grouped) CV for contrast.
"""
import csv, json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

FEATS = {
    "probe_features.tsv": ["duration", "mid_hz", "support_db", "path_contrast_med", "frac_gt6db",
        "path_slope_norm", "path_excursion_oct", "path_mean_abs_step_hz", "upsweep_frac",
        "path_end_start_ratio", "ridge_sharpness_db", "path_file_rel_db", "band_excess_over_flank_db",
        "lowband_ratio", "highband_ratio", "band_flatness", "flank_lowband_file_rel_db",
        "box_lowband_file_rel_db", "cont_near_med_db", "cont_near_frac3", "cont_near_longrun_s",
        "cont_far_med_db", "cont_far_frac3", "cont_far_longrun_s", "sync_broad", "sync_low", "sync_high",
        "mod_peak_hz", "mod_peakiness", "mod_depth", "harm2_db", "harm3_db", "sub05_db",
        "crest_db", "kurtosis", "bp_crest_db", "bp_kurtosis", "rms_dbfs"],
    "probe_recurrence.tsv": ["excess_5min_db", "nn_far_same_inbox", "nn_far_dict_context", "nn_other_inbox",
        "alerts50_near120s", "alerts50_near600s"],
    "probe_pulse.tsv": ["raw_contrast_med", "frac_gt3_raw", "longrun_gt3_s", "pulse_frac",
        "contrast_nonpulse_med", "frac_gt3_nonpulse", "contrast_pulse_med", "longrun_gt3_nonpulse_s",
        "contrast_sham_excl_med", "contrast_clean_samepath_med", "frac_gt3_clean",
        "contrast_clean_retrack_med", "contrast_med15_retrack_med", "contrast_med31_retrack_med",
        "contrast_freqmed_sham_med", "drop_clean", "drop_med15"],
}


def load():
    base = None
    cols = []
    for fn, feats in FEATS.items():
        rows = list(csv.DictReader(open(RES / fn), delimiter="\t"))
        key = {(r["recording"], r["box_id"], r["association"]): r for r in rows}
        if base is None:
            base = {k: dict(r) for k, r in key.items()}
            cols = list(feats)
        else:
            for k, r in base.items():
                src = key.get(k)
                if src:
                    for f in feats:
                        r[f] = src[f]
            cols += feats
    rows = list(base.values())
    def fv(r, f):
        try:
            v = float(r[f]); return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan
    X = np.array([[fv(r, f) for f in cols] for r in rows], float)
    return rows, X, cols


def retained(pos_scores, neg_scores, keep=0.90):
    thr = np.quantile(pos_scores, 1 - keep)
    return float(np.mean(neg_scores >= thr))


def run(name, mask_pos, rows, X):
    pos_idx = np.where(mask_pos)[0]
    neg_idx = np.where(np.array([r["association"] == "distant" for r in rows]))[0]
    idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    groups_date = np.array([rows[i]["group"] for i in idx])
    groups_rec = np.array([rows[i]["recording"] for i in idx])
    Xsub = X[idx]
    out = {"task": name, "n_pos": len(pos_idx), "n_neg": len(neg_idx)}
    for cvname, gname, splitter in (("leave_one_group_out", groups_date, None), ("groupkfold_recording", groups_rec, GroupKFold(5))):
        scores = np.full(len(idx), np.nan)
        if splitter is None:
            folds = [(np.where(groups_date != g)[0], np.where(groups_date == g)[0]) for g in "ABCD"]
        else:
            folds = list(splitter.split(Xsub, y, groups_rec))
        for tr, te in folds:
            if y[tr].sum() == 0 or y[te].sum() == 0:
                continue
            clf = make_pipeline(SimpleImputer(strategy="median"),
                                HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=3, random_state=0))
            clf.fit(Xsub[tr], y[tr])
            scores[te] = clf.predict_proba(Xsub[te])[:, 1]
        m = np.isfinite(scores)
        out[cvname] = {"auc": float(roc_auc_score(y[m], scores[m])) if m.sum() else None,
                       "dist_retained_at_90pct_pos": retained(scores[m & (y == 1)], scores[m & (y == 0)]) if m.sum() else None,
                       "per_group_auc": {}}
        if cvname == "leave_one_group_out":
            for g in "ABCD":
                mg = m & (groups_date == g)
                if len(np.unique(y[mg])) == 2:
                    out[cvname]["per_group_auc"][g] = float(roc_auc_score(y[mg], scores[mg]))
    # single best existing-score comparator: support_db (harmonic probe) and lowband_ratio, LOGO not needed (no fit)
    print(json.dumps(out, indent=1))
    return out


def main():
    rows, X, cols = load()
    print("rows", len(rows), "features", len(cols))
    results = []
    assoc = np.array([r["association"] for r in rows])
    results.append(run("joint_vs_distant", assoc == "joint", rows, X))
    results.append(run("ref_all_vs_distant", assoc == "reference", rows, X))
    results.append(run("ref_chirp_vs_distant", (assoc == "reference") & np.array([r.get("ref_type") == "chirp" for r in rows]), rows, X))
    results.append(run("ref_trill_vs_distant", (assoc == "reference") & np.array([r.get("ref_type") == "trill" for r in rows]), rows, X))
    (RES / "multivariate_logo.json").write_text(json.dumps(results, indent=2))
    print("wrote results/multivariate_logo.json")


if __name__ == "__main__":
    main()
