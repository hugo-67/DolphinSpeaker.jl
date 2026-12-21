"""Stage 2: time-scale probes the stage-1 battery could not reach.

For the 10/h alerts and the Raven references (same identities as stage 1):
  A. Band excess over a +-1..5 min soundscape median (10 s block spectra
     from one sequential pass per file), vs the +-3 s flank excess.
  B. In-box patch recurrence: nearest-neighbour cosine distance to patches
     of other boxes from the SAME recording >120 s away (pool: 50/h queue),
     and to boxes from other recordings.
  C. Context patch recurrence: +-15 s coarse soundscape patch NN distance
     to far patches from the same recording (dictionary: one patch per
     minute over the file from the same sequential pass), and episode
     density of 50/h alerts within +-120 s / +-600 s.
Labels are the existing Raven matches only. No new annotation.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
FFT, HOP = 1024, 192
BIN = SR / FFT
TAPER = np.hanning(FFT).astype(np.float64)
HERE = Path(__file__).resolve().parent
ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
ART = HERE.parents[1] / "dugong_contour_verifier_20261203" / "artifacts"
sys.path.insert(0, str(HERE.parents[1] / "tonal_ridge_20261128"))
from event import match as iou_match  # noqa: E402

BAND_EDGES = np.geomspace(250, 16000, 33)
F2048 = np.fft.rfftfreq(2048, 1 / SR)
BAND_MASKS = [((F2048 >= BAND_EDGES[i]) & (F2048 < BAND_EDGES[i + 1])) for i in range(32)]
H2048 = np.hanning(2048)


def load_boxes():
    inv = json.loads((ART / "inventory.json").read_text())["recordings"]
    ann = json.loads((ART / "annotations.json").read_text())
    refs = defaultdict(list)
    for r in ann:
        if r["disposition"] in ("chirp", "trill"):
            refs[r["recording"]].append(dict(kind=r["disposition"], start=r["start_sample"] / SR,
                                             end=r["stop_sample"] / SR, low=r["low_hz"], high=r["high_hz"], key=r["selection"]))
    def queue(budget):
        out = {}
        base = ART / "nuisance_rank_20261210" / "predictions" / "selected_geometry" / f"review_{budget}" / "raven"
        for rec in inv:
            rows = []
            for row in csv.DictReader(open(base / (rec + ".Table.1.selections.txt")), delimiter="\t"):
                rows.append(dict(kind=row["Estimated Type"], start=int(row["Begin Sample"]) / SR,
                                 end=int(row["End Sample"]) / SR, low=float(row["Low Freq (Hz)"]),
                                 high=float(row["High Freq (Hz)"]), key=row["Candidate ID"],
                                 rank=float(row["Rank Score"])))
            out[rec] = rows
        return out
    return inv, refs, queue(10), queue(50)


def match_labels(refs_rec, alerts_rec):
    if not refs_rec or not alerts_rec:
        return {}
    t = np.array([[r["start"], r["end"]] for r in refs_rec])
    a = np.array([[r["start"], r["end"]] for r in alerts_rec])
    lab = {}
    for i, j, _ in iou_match(t, a, 0.30):
        biou = (max(0.0, min(refs_rec[i]["high"], alerts_rec[j]["high"]) - max(refs_rec[i]["low"], alerts_rec[j]["low"]))
                / (max(refs_rec[i]["high"], alerts_rec[j]["high"]) - min(refs_rec[i]["low"], alerts_rec[j]["low"])))
        lab[j] = "joint" if biou >= 0.10 else "time_only"
    for j, a_ in enumerate(alerts_rec):
        if j not in lab:
            gap = min([max(r["start"] - a_["end"], a_["start"] - r["end"], 0.0) for r in refs_rec], default=9e9)
            lab[j] = "near" if gap <= 0.25 else "distant"
    return lab


def spec_segment(stream, first, last):
    left = max(0, first - 3 * SR - FFT // 2)
    right = min(stream.frames, last + 3 * SR + FFT // 2)
    stream.seek(left)
    audio = stream.read(right - left, dtype="float64")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    centers = np.arange(len(frames)) * HOP + left + FFT // 2
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAPER, axis=1)), 1e-9))
    return centers, db


def inbox_patch(centers, db, box):
    inside = (centers >= box["start"] * SR) & (centers < box["end"] * SR)
    flank = ~inside
    if inside.sum() < 3 or flank.sum() < 10:
        return None
    z = db - np.median(db[flank], axis=0)
    lo = max(1, int(box["low"] * 0.6 / BIN)); hi = min(FFT // 2 - 1, int(box["high"] * 1.7 / BIN))
    sub = z[inside][:, lo:hi + 1]
    ti = np.linspace(0, len(sub) - 1, 24).astype(int)
    fi = np.linspace(0, sub.shape[1] - 1, 16).astype(int)
    v = sub[np.ix_(ti, fi)].astype(np.float64).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def context_vec_from_block(audio2048_frames_db, med_b):
    bands = np.column_stack([audio2048_frames_db[:, m].max(axis=1) for m in BAND_MASKS]) - med_b
    ti = np.linspace(0, len(bands) - 1, 30).astype(int)
    v = bands[ti].ravel().astype(np.float64)
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def nn_cos(vec, pool):
    if vec is None or len(pool) == 0:
        return np.nan
    return float(1.0 - (pool @ vec).max())


def sequential_pass(stream):
    """One decode of the file: 10 s block centre spectra (FFT1024) and
    30 s blocks (step 60 s) of FFT2048 frames for context dictionary,
    plus a file-median FFT2048 spectrum from subsampled frames."""
    block_specs, block_times = [], []
    med_frames = []
    ctx_blocks = []   # (center_time, frames_db2048)
    pos = 0
    blk10 = SR * 10
    frame_no = 0
    while True:
        audio = stream.read(blk10, dtype="float64")
        if len(audio) < FFT:
            break
        t0 = pos / SR
        mid = len(audio) // 2
        d = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(audio[mid - FFT // 2:mid + FFT // 2] * TAPER)), 1e-9))
        block_specs.append(d); block_times.append(t0 + 5)
        pos += len(audio)
        frame_no += 1
    stream.seek(0)
    # context dictionary + file median2048 in 30 s reads stepping 60 s
    pos = 0
    while True:
        audio = stream.read(SR * 30, dtype="float64")
        if len(audio) < 4096:
            break
        frames = np.lib.stride_tricks.sliding_window_view(audio, 2048)[::1536]
        db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * H2048, axis=1)), 1e-9))
        ctx_blocks.append((pos / SR + 15, db))
        med_frames.append(db[::37])
        # skip 30 s
        skipped = stream.read(SR * 30, dtype="float64")
        pos += len(audio) + len(skipped)
        if len(skipped) < SR * 30:
            break
    fmed = np.median(np.concatenate(med_frames), axis=0) if med_frames else np.zeros(1025)
    med_b = np.array([np.median(fmed[m]) for m in BAND_MASKS])
    dict_vecs, dict_times = [], []
    for tc, db in ctx_blocks:
        v = context_vec_from_block(db, med_b)
        if v is not None:
            dict_vecs.append(v); dict_times.append(tc)
    return (np.array(block_times), np.array(block_specs), fmed, med_b,
            np.array(dict_vecs) if dict_vecs else np.zeros((0, 960)), np.array(dict_times))


def target_context_vec(stream, center_s, med_b):
    nfft = 2048
    a = int(max(0.0, center_s - 15) * SR); b = int(min(stream.frames / SR, center_s + 15) * SR)
    stream.seek(a)
    audio = stream.read(b - a, dtype="float64")
    if len(audio) < nfft * 4:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(audio, nfft)[::1536]
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * H2048, axis=1)), 1e-9))
    return context_vec_from_block(db, med_b)


def band_excess(block_times, block_specs_db, centers, db, box):
    inside = (centers >= box["start"] * SR) & (centers < box["end"] * SR)
    lo = max(1, int(box["low"] / BIN)); hi = min(FFT // 2 - 1, int(box["high"] / BIN))
    if inside.sum() < 1:
        return np.nan
    pin = float(np.mean(10 ** (db[inside][:, lo:hi + 1] / 10)))
    c = (box["start"] + box["end"]) / 2
    far = np.abs(block_times - c)
    m = (far >= 60) & (far <= 300)
    if m.sum() < 5:
        return np.nan
    pfar = float(np.median(np.mean(10 ** (block_specs_db[m][:, lo:hi + 1] / 10), axis=1)))
    return float(10 * np.log10(pin / max(pfar, 1e-18)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", type=Path, default=ROOT)
    ap.add_argument("--limit-recordings", type=int, default=0)
    args = ap.parse_args()
    inv, refs, alerts10, alerts50 = load_boxes()
    targets = []
    for rec, rlist in refs.items():
        for r in rlist:
            targets.append(dict(recording=rec, group=inv[rec]["group"], association="reference",
                                ref_type=r["kind"], box_type=r["kind"], **r))
    for rec, alist in alerts10.items():
        lab = match_labels(refs.get(rec, []), alist)
        for j, a_ in enumerate(alist):
            targets.append(dict(recording=rec, group=inv[rec]["group"], association=lab.get(j, "distant"),
                                ref_type="", box_type=a_["kind"], **a_))
    print("targets", len(targets), flush=True)
    by_rec_t = defaultdict(list)
    for i, t in enumerate(targets):
        by_rec_t[t["recording"]].append(i)
    out = []
    recs_all = sorted(by_rec_t)
    if args.limit_recordings:
        recs_all = recs_all[:args.limit_recordings]
    for ri, rec in enumerate(recs_all):
        path = args.audio_root / rec
        with sf.SoundFile(path) as s:
            bt, bs, fmed, med_b, dict_mat, dict_times = sequential_pass(s)
            pool_vecs, pool_centers = [], []
            for a_ in alerts50.get(rec, []):
                centers, db = spec_segment(s, round(a_["start"] * SR), round(a_["end"] * SR))
                v = inbox_patch(centers, db, a_)
                if v is not None:
                    pool_vecs.append(v); pool_centers.append((a_["start"] + a_["end"]) / 2)
            pool_mat = np.array(pool_vecs) if pool_vecs else np.zeros((0, 384))
            pool_centers = np.array(pool_centers)
            c50 = np.array([(a_["start"] + a_["end"]) / 2 for a_ in alerts50.get(rec, [])])
            for i in by_rec_t[rec]:
                t = targets[i]
                centers, db = spec_segment(s, round(t["start"] * SR), round(t["end"] * SR))
                v = inbox_patch(centers, db, t)
                c = (t["start"] + t["end"]) / 2
                far = pool_mat[np.abs(pool_centers - c) > 120] if len(pool_centers) else pool_mat
                cv = target_context_vec(s, c, med_b)
                far_dict = dict_mat[np.abs(dict_times - c) > 120] if len(dict_times) else dict_mat
                out.append(dict(
                    recording=rec, group=t["group"], association=t["association"], ref_type=t["ref_type"],
                    box_type=t["box_type"], box_id=t["key"], start=t["start"], end=t["end"],
                    duration=t["end"] - t["start"], mid_hz=(t["low"] + t["high"]) / 2,
                    excess_5min_db=band_excess(bt, bs, centers, db, t),
                    nn_far_same_inbox=nn_cos(v, far),
                    nn_far_dict_context=nn_cos(cv, far_dict),
                    alerts50_near120s=float(np.sum(np.abs(c50 - c) <= 120)) if len(c50) else 0.0,
                    alerts50_near600s=float(np.sum(np.abs(c50 - c) <= 600)) if len(c50) else 0.0,
                    _vec=v))
        print(f"[{ri+1}/{len(recs_all)}] {rec} total={len(out)}", flush=True)
    all_vecs, all_rec = [], []
    for r in out:
        if r["_vec"] is not None:
            all_vecs.append(r["_vec"]); all_rec.append(r["recording"])
    all_vecs = np.array(all_vecs); all_rec = np.array(all_rec)
    rng = np.random.default_rng(0)
    for r in out:
        v = r["_vec"]
        if v is None or len(all_vecs) == 0:
            r["nn_other_inbox"] = np.nan
        else:
            idx = np.where(all_rec != r["recording"])[0]
            if len(idx) > 4000:
                idx = rng.choice(idx, 4000, replace=False)
            r["nn_other_inbox"] = float(1.0 - (all_vecs[idx] @ v).max())
        r.pop("_vec")
    dst = HERE / "results" / ("probe_recurrence.tsv" if not args.limit_recordings else "probe_recurrence_smoke.tsv")
    keys = list(out[0].keys())
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print("wrote", dst, len(out))


if __name__ == "__main__":
    main()
