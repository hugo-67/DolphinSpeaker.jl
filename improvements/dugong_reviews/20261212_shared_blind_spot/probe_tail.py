"""Stage 4: the deep score tail, which no prior review profiled.

Part A (cluster collapse): take the archived extent pool at the published
retrospective strict cutoff (751 chirps + 217 trills, 233,380 unmatched;
encounter_replay.json "unchanged/high"). Cluster the selected boxes per
recording (time gap <= g AND band IoU >= 0.10, transitive) and export one
box per cluster (highest score). Recount hits/unmatched. Question: how much
of the tail burden is duplicate boxes of the same episode?

Part B (rank-band features): sample extent boxes by within-file score rank
bands [0,10) [10,50) [50,200) [200,1000) [1000,3000), label by existing
Raven refs, and compute the stage-1 + stage-3 feature subsets per band.
Question: does any feature separate matched from distant boxes in the deep
tail, where qualification is decided?
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parents[1] / "dugong_paired_source_20261212"
sys.path.insert(0, str(PAIRED))
sys.path.insert(0, str(HERE.parents[1] / "tonal_ridge_20261128"))
from event import match as iou_match  # noqa: E402
from project import inputs  # noqa: E402
from recount_archive import archive_extent  # noqa: E402

SR = 48000
STRICT_CUTOFF = 0.0013250223128125072


def load_refs():
    inv = json.loads((HERE.parents[1] / "dugong_contour_verifier_20261203" / "artifacts" / "inventory.json").read_text())["recordings"]
    ann = json.loads((HERE.parents[1] / "dugong_contour_verifier_20261203" / "artifacts" / "annotations.json").read_text())
    refs = defaultdict(list)
    for r in ann:
        if r["disposition"] in ("chirp", "trill"):
            refs[r["recording"]].append(dict(kind=r["disposition"], start=r["start_sample"] / SR,
                                             end=r["stop_sample"] / SR, low=r["low_hz"], high=r["high_hz"]))
    return inv, refs


def label_boxes(refs_rec, boxes):
    """boxes: Nx4 (start,end,low,high) seconds/Hz. Returns labels + matched ref kind."""
    n = len(boxes)
    lab = ["distant"] * n
    refkind = [""] * n
    if refs_rec and n:
        t = np.array([[r["start"], r["end"]] for r in refs_rec])
        a = boxes[:, :2]
        for i, j, _ in iou_match(t, a, 0.30):
            biou = (max(0.0, min(refs_rec[i]["high"], boxes[j, 3]) - max(refs_rec[i]["low"], boxes[j, 2]))
                    / (max(refs_rec[i]["high"], boxes[j, 3]) - min(refs_rec[i]["low"], boxes[j, 2])))
            lab[j] = "joint" if biou >= 0.10 else "time_only"
            refkind[j] = refs_rec[i]["kind"]
    for j in range(n):
        if lab[j] == "distant" and refs_rec:
            gap = min(max(r["start"] - boxes[j, 1], boxes[j, 0] - r["end"], 0.0) for r in refs_rec)
            if gap <= 0.25:
                lab[j] = "near"
    return lab, refkind


def cluster_counts(boxes, scores, gap_s, band_min=0.10):
    """Union-find over boxes sorted by start; link if time gap<=gap_s (or overlap) and band IoU>=band_min.
    Returns representative indices (highest score per cluster)."""
    n = len(boxes)
    if n == 0:
        return np.array([], dtype=int)
    order = np.argsort(boxes[:, 0])
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    # sweep: active window of boxes whose end >= current start - gap
    active = []
    for idx in order:
        s, e, lo, hi = boxes[idx]
        active = [j for j in active if boxes[j, 1] >= s - gap_s]
        for j in active:
            ov = max(0.0, min(hi, boxes[j, 3]) - max(lo, boxes[j, 2]))
            biou = ov / max(max(hi, boxes[j, 3]) - min(lo, boxes[j, 2]), 1e-9)
            if biou >= band_min:
                union(idx, j)
        active.append(idx)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    reps = [max(members, key=lambda i: scores[i]) for members in groups.values()]
    return np.array(reps), len(groups)


def recount(refs_by_rec, selected_by_rec):
    hits = {"chirp": 0, "trill": 0}
    unmatched = 0
    for rec, boxes in selected_by_rec.items():
        if len(boxes) == 0:
            continue
        lab, rk = label_boxes(refs_by_rec.get(rec, []), boxes)
        for l, k in zip(lab, rk):
            if l in ("joint", "time_only"):
                hits[k] += 1
            else:
                unmatched += 1
    return hits, unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cluster", "features"), required=True)
    ap.add_argument("--per-band", type=int, default=3)
    args = ap.parse_args()
    inv, refs = load_refs()
    inv2, _ = inputs()
    pools = {}
    for ri, rec in enumerate(sorted(inv2)):
        g = inv2[rec]["group"]
        if inv2[rec]["frames"] == 0:
            continue
        sc, _ = archive_extent(g, g, rec)
        pools[rec] = (sc.boxes[:, :4].astype(float), sc.scores.astype(float), sc.boxes[:, 5] if sc.boxes.shape[1] > 5 else None)
        print(f"pool [{ri+1}] {rec} boxes={len(sc.boxes)}", flush=True)
    if args.mode == "cluster":
        selected = {rec: (b[s >= STRICT_CUTOFF], s[s >= STRICT_CUTOFF]) for rec, (b, s, _) in pools.items()}
        total_boxes = sum(len(b) for b, _ in selected.values())
        hits, unm = recount(refs, {r: b for r, (b, _) in selected.items()})
        print(f"strict pool boxes={total_boxes} hits={hits} unmatched={unm}")
        results = {"strict_boxes": total_boxes, "strict_hits": hits, "strict_unmatched": unm, "variants": {}}
        for gap in (0.0, 0.35, 1.0, 2.0):
            exp = {}
            ncl = 0
            sizes = []
            for rec, (b, s) in selected.items():
                reps, nc = cluster_counts(b, s, gap)
                ncl += nc
                exp[rec] = b[reps] if len(reps) else b[:0]
                if nc:
                    sizes.append(len(b) / nc)
            h2, u2 = recount(refs, exp)
            results["variants"][str(gap)] = {"clusters": int(ncl), "hits": h2, "unmatched": int(u2),
                                             "mean_boxes_per_cluster": float(np.mean(sizes)) if sizes else 0}
            print(f"gap={gap}: clusters={ncl} hits={h2} unmatched={u2}")
        (HERE / "results" / "cluster_collapse.json").write_text(json.dumps(results, indent=2))
        print("wrote results/cluster_collapse.json")
        return
    # features mode: reduced single-read measure (stage1 subset + pulse subset)
    import math as _math
    import soundfile as sf
    from scipy.ndimage import median_filter as _mf
    ROOT = HERE.parents[1] / "dugong_paired_source_20261212"  # placeholder, ROOT below
    ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
    FFT_, HOP_, BIN_ = 1024, 192, 48000 / 1024
    TAP_ = np.hanning(FFT_).astype(np.float64)
    DECOYS_ = (-14, -8, 8, 14)

    def _track(power):
        previous = power[0].copy(); back = np.zeros(power.shape, dtype=np.int8)
        bins = power.shape[1]; shifts = np.arange(-4, 5)
        for i in range(1, len(power)):
            padded = np.pad(previous, 4, constant_values=-np.inf)
            choices = np.lib.stride_tricks.sliding_window_view(padded, 9) - abs(shifts) * 0.65
            best = choices.argmax(axis=1); back[i] = shifts[best]
            previous = choices[np.arange(bins), best] + power[i]
        path = np.empty(len(power), dtype=int); path[-1] = previous.argmax()
        for i in range(len(power) - 1, 0, -1):
            path[i - 1] = path[i] + back[i, path[i]]
        return path

    def _on(data, centers, off):
        c = np.clip(centers[:, None] + off + np.arange(-1, 2), 0, data.shape[1] - 1)
        return data[np.arange(len(centers))[:, None], c].max(axis=1)

    def _con(data, centers):
        return _on(data, centers, 0) - np.median([_on(data, centers, d) for d in DECOYS_], axis=0)

    def reduced_measure(stream, box):
        first, last = round(box[0] * SR), round(box[1] * SR)
        left = max(0, first - int(3 * SR) - FFT_ // 2); right = min(stream.frames, last + int(3 * SR) + FFT_ // 2)
        stream.seek(left); audio = stream.read(right - left, dtype="float64")
        frames = np.lib.stride_tricks.sliding_window_view(audio, FFT_)[::HOP_]
        centers = np.arange(len(frames)) * HOP_ + left + FFT_ // 2
        db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAP_, axis=1)), 1e-9))
        inside = (centers >= first) & (centers < last); flank = ~inside
        low = max(1, int(_math.ceil(box[2] / BIN_))); high = min(FFT_ // 2 - 1, int(_math.floor(box[3] / BIN_)))
        f = {}
        if inside.sum() < 5 or low >= high or flank.sum() < 20:
            return f
        z = db - np.median(db[flank], axis=0); zin = z[inside]
        path = _track(zin[:, low:high + 1]) + low
        con = _con(zin, path)
        f["raw_contrast_med"] = float(np.median(con)); f["frac_gt3"] = float(np.mean(con > 3)); f["frac_gt6"] = float(np.mean(con > 6))
        fh = path * BIN_
        f["path_mean_abs_step_hz"] = float(np.mean(np.abs(np.diff(fh)))) if len(fh) > 1 else np.nan
        f["upsweep_frac"] = float(np.mean(np.diff(fh) > 0)) if len(fh) > 1 else np.nan
        f["path_excursion_oct"] = float(np.log2(max(fh.max(), 1) / max(fh.min(), 1)))
        p = 10 ** (db[inside] / 10); tot = max(p.mean(axis=0).sum(), 1e-18)
        f["lowband_ratio"] = float(p[:, 1:int(1000 / BIN_)].mean(axis=0).sum() / tot)
        f["highband_ratio"] = float(p[:, int(10000 / BIN_):].mean(axis=0).sum() / tot)
        broad = np.median(db[:, int(250 / BIN_):int(16000 / BIN_)], axis=1)
        rmed = _mf(broad, size=251, mode="nearest"); pulse = (broad - rmed) > 6.0; pin = pulse[inside]
        f["pulse_frac"] = float(pin.mean())
        if pin.sum() >= 2 and (~pin).sum() >= 5:
            f["contrast_nonpulse_med"] = float(np.median(con[~pin]))
        zm = _mf(z, size=(15, 1), mode="nearest"); pm = _track(zm[inside][:, low:high + 1]) + low
        f["contrast_med15_retrack_med"] = float(np.median(_con(zm[inside], pm)))
        f["drop_med15"] = f["raw_contrast_med"] - f["contrast_med15_retrack_med"]
        # far-flank continuation along constant edge extension
        samt = centers / SR; t_in = samt[inside]
        el = float(np.median(fh[:3])); er = float(np.median(fh[-3:]))
        ext = np.where(samt < t_in[0], el, np.where(samt > t_in[-1], er, np.nan))
        ebin = np.clip(np.round(np.nan_to_num(ext, nan=el) / BIN_).astype(int), 2, FFT_ // 2 - 16)
        con_all = _con(z, ebin); dtv = np.where(samt < t_in[0], t_in[0] - samt, samt - t_in[-1])
        m = flank & (dtv >= 1.0) & (dtv <= 3.0)
        if m.sum() >= 5:
            f["cont_far_med_db"] = float(np.median(con_all[m])); f["cont_far_frac3"] = float(np.mean(con_all[m] > 3))
        return f

    bands = [(0, 10), (10, 50), (50, 200), (200, 1000), (1000, 3000)]
    rows = []
    noref_counter = 0
    for rec, (b, s, typ) in sorted(pools.items()):
        has_refs = len(refs.get(rec, [])) > 0
        if not has_refs:
            noref_counter += 1
            if noref_counter % 3 != 0:
                continue
        order = np.argsort(-s)
        lab, rk = label_boxes(refs.get(rec, []), b)
        path = ROOT / rec
        picks = []
        for bi, (lo_, hi_) in enumerate(bands):
            cand = order[lo_:hi_]
            if len(cand) == 0:
                continue
            take = cand[np.linspace(0, len(cand) - 1, min(args.per_band, len(cand))).astype(int)]
            for ridx in take:
                picks.append((bi, int(ridx)))
        rank_of = {int(v): i for i, v in enumerate(order)}
        with sf.SoundFile(path) as stream:
            for bi, ridx in picks:
                box = (float(b[ridx, 0]), float(b[ridx, 1]), float(b[ridx, 2]), float(b[ridx, 3]))
                f1 = reduced_measure(stream, box)
                rows.append(dict(recording=rec, group=inv[rec]["group"], band=bi, rank_in_file=rank_of[ridx],
                                 score=float(s[ridx]), association=lab[ridx], ref_type=rk[ridx],
                                 box_id=ridx, start=box[0], end=box[1], low_hz=box[2], high_hz=box[3],
                                 duration=box[1] - box[0], mid_hz=(box[2] + box[3]) / 2, **f1))
        print(f"features {rec} rows={len(rows)}", flush=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    dst = HERE / "results" / "probe_tail_features.tsv"
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print("wrote", dst, len(rows))


if __name__ == "__main__":
    main()
