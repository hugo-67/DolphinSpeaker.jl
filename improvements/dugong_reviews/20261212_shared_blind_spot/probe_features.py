"""Probe candidate acoustic factors no prior dugong review measured on the boxes.

Cohorts come from the saved 10/h review queue + references table produced by
../20261212_low_supervision_options/results/harmonics_by_box.tsv (identical box
identities; association joint/time_only/near/distant, plus the Raven refs).
No new labels. April only.

Per box, from the 48 kHz waveform in box +-3 s:
  ridge path shape (slope, excursion, step) and contrast statistics,
  ridge continuation along the constant-frequency extension into the flanks
    (persistent-tone test: fraction of far-flank frames >3 dB over decoys),
  absolute and file-relative level, band-power excess over flanks,
  waveform crest/kurtosis (raw and 0.8-12 kHz bandpassed),
  low/high band energy ratios and flank low-band surge vs the file median,
  broadband synchrony (corr of ridge contrast with broadband/low/high series),
  ridge-amplitude modulation spectrum peakiness,
  spectral flatness in band, ridge sharpness, 2x/3x/0.5x harmonic support.
File median spectra are estimated by one sequential pass per recording
(one 1024-FFT per 10 s block).
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats

SR = 48000
FFT, HOP, STEP = 1024, 192, 4
BIN = SR / FFT
TAPER = np.hanning(FFT).astype(np.float64)
DECOYS = (-14, -8, 8, 14)
ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261212_low_supervision_options" / "results" / "harmonics_by_box.tsv"


def track(power):
    previous = power[0].copy()
    back = np.zeros(power.shape, dtype=np.int8)
    bins = power.shape[1]
    shifts = np.arange(-STEP, STEP + 1)
    for i in range(1, len(power)):
        padded = np.pad(previous, STEP, constant_values=-np.inf)
        choices = np.lib.stride_tricks.sliding_window_view(padded, 2 * STEP + 1) - abs(shifts) * 0.65
        best = choices.argmax(axis=1)
        back[i] = shifts[best]
        previous = choices[np.arange(bins), best] + power[i]
    path = np.empty(len(power), dtype=int)
    path[-1] = previous.argmax()
    for i in range(len(power) - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]]
    return path


def on_track(data, centers, offset):
    c = np.clip(centers[:, None] + offset + np.arange(-1, 2), 0, data.shape[1] - 1)
    return data[np.arange(len(centers))[:, None], c].max(axis=1)


def contrast_series(data, centers):
    return on_track(data, centers, 0) - np.median([on_track(data, centers, d) for d in DECOYS], axis=0)


def seg_spectra(stream, first, last):
    left = max(0, first - 3 * SR - FFT // 2)
    right = min(stream.frames, last + 3 * SR + FFT // 2)
    stream.seek(left)
    audio = stream.read(right - left, dtype="float64")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    centers = np.arange(len(frames)) * HOP + left + FFT // 2
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAPER, axis=1)), 1e-9))
    return audio, left, centers, db


def bp_crest_kurt(audio):
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1 / SR)
    spec[(freqs < 800) | (freqs > 12000)] = 0
    bp = np.fft.irfft(spec)
    out = []
    for x in (audio, bp):
        rms = math.sqrt(max(float(np.mean(x * x)), 1e-18))
        crest = 20 * math.log10(max(np.max(np.abs(x)), 1e-12) / rms)
        kurt = float(np.mean(((x - x.mean()) / rms) ** 4)) if rms > 0 else np.nan
        out += [crest, kurt]
    return out  # raw crest, raw kurt, bp crest, bp kurt


def measure(stream, box, file_med_db):
    first, last = round(box["start"] * SR), round(box["end"] * SR)
    audio, left, centers, db = seg_spectra(stream, first, last)
    inside = (centers >= first) & (centers < last)
    flank = ~inside
    low = max(1, int(math.ceil(box["low_hz"] / BIN)))
    high = min(FFT // 2 - 1, int(math.floor(box["high_hz"] / BIN)))
    f = {}
    if inside.sum() < 3 or low >= high or flank.sum() < 10:
        return f
    data = db - np.median(db[flank], axis=0)          # flank-normalised, for tracking
    path = track(data[inside][:, low:high + 1]) + low
    t_in = centers[inside] / SR
    f_hz = path * BIN
    con = contrast_series(data[inside], path)         # decoy-subtracted ridge contrast (dB)
    f["path_contrast_med"] = float(np.median(con))
    f["path_contrast_p90"] = float(np.quantile(con, 0.9))
    f["frac_gt3db"] = float(np.mean(con > 3))
    f["frac_gt6db"] = float(np.mean(con > 6))
    # path shape
    tc = t_in - t_in.mean()
    slope = float(np.sum(tc * (f_hz - f_hz.mean())) / max(np.sum(tc * tc), 1e-9)) if len(path) > 2 else np.nan
    f["path_slope_hz_s"] = slope
    f["path_slope_norm"] = slope / max(float(np.median(f_hz)), 1.0)
    f["path_excursion_oct"] = float(np.log2(max(f_hz.max(), 1) / max(f_hz.min(), 1)))
    f["path_mean_abs_step_hz"] = float(np.mean(np.abs(np.diff(f_hz)))) if len(f_hz) > 1 else np.nan
    steps = np.diff(f_hz)
    f["upsweep_frac"] = float(np.mean(steps > 0)) if len(steps) else np.nan
    f["path_end_start_ratio"] = float(f_hz[-3:].mean() / max(f_hz[:3].mean(), 1))
    # sharpness: centre minus +-3-bin neighbours
    sharp = on_track(data[inside], path, 0) - 0.5 * (on_track(data[inside], path, -3) + on_track(data[inside], path, 3))
    f["ridge_sharpness_db"] = float(np.median(sharp))
    # absolute + file-relative level along path (raw db)
    path_db = db[inside][np.arange(int(inside.sum())), path]
    f["path_abs_db_med"] = float(np.median(path_db))
    f["path_file_rel_db"] = float(np.median(path_db - file_med_db[path]))
    band_pow_in = np.mean(10 ** (db[inside][:, low:high + 1] / 10))
    band_pow_fl = np.mean(10 ** (db[flank][:, low:high + 1] / 10))
    f["band_excess_over_flank_db"] = float(10 * np.log10(band_pow_in / max(band_pow_fl, 1e-18)))
    # band energy ratios inside box (raw power)
    p = 10 ** (db[inside] / 10)
    tot = max(p.mean(axis=0).sum(), 1e-18)
    f["lowband_ratio"] = float(p[:, 1:int(1000 / BIN)].mean(axis=0).sum() / tot)
    f["highband_ratio"] = float(p[:, int(10000 / BIN):].mean(axis=0).sum() / tot)
    # spectral flatness in band
    bp = p[:, low:high + 1].mean(axis=0)
    f["band_flatness"] = float(np.exp(np.mean(np.log(np.maximum(bp, 1e-18)))) / max(bp.mean(), 1e-18))
    # flank low-band surge vs file median (context +-3 s, outside box)
    lf = db[flank][:, 1:int(1000 / BIN)] - file_med_db[1:int(1000 / BIN)]
    f["flank_lowband_file_rel_db"] = float(np.median(lf))
    f["box_lowband_file_rel_db"] = float(np.median(db[inside][:, 1:int(1000 / BIN)] - file_med_db[1:int(1000 / BIN)]))
    # continuation: constant/linear extension of edge frequencies into flanks
    edge_l = float(np.median(f_hz[:3])); edge_r = float(np.median(f_hz[-3:]))
    slope_c = np.clip(slope, -2000, 2000)
    all_t = centers / SR
    ext_hz = np.where(all_t < t_in[0], edge_l + slope_c * (all_t - t_in[0]), np.where(all_t > t_in[-1], edge_r + slope_c * (all_t - t_in[-1]), np.nan))
    ext_bin = np.clip(np.round(ext_hz / BIN).astype(int), 2, FFT // 2 - 16)
    con_all = contrast_series(data, ext_bin)
    dt = np.where(all_t < t_in[0], t_in[0] - all_t, all_t - t_in[-1])
    for name, lo, hi in (("near", 0.3, 1.0), ("far", 1.0, 3.0)):
        m = flank & (dt >= lo) & (dt <= hi)
        if m.sum() >= 5:
            f[f"cont_{name}_med_db"] = float(np.median(con_all[m]))
            f[f"cont_{name}_frac3"] = float(np.mean(con_all[m] > 3))
            # longest run above 3 dB
            runs, cur = [], 0
            for v in con_all[m] > 3:
                cur = cur + 1 if v else 0
                runs.append(cur)
            f[f"cont_{name}_longrun_s"] = float(max(runs) * HOP / SR) if runs else 0.0
    # broadband synchrony inside box
    broad_db = db[inside].mean(axis=1)
    lo_db = db[inside][:, 1:int(1000 / BIN)].mean(axis=1)
    hi_db = db[inside][:, int(10000 / BIN):].mean(axis=1)
    for name, s in (("broad", broad_db), ("low", lo_db), ("high", hi_db)):
        f[f"sync_{name}"] = float(np.corrcoef(con, s)[0, 1]) if np.std(s) > 0 and np.std(con) > 0 else np.nan
    # ridge amplitude modulation spectrum (inside box)
    amp = on_track(data[inside], path, 0)
    amp_lin = 10 ** (amp / 20)
    if len(amp_lin) >= 40:
        a = amp_lin - amp_lin.mean()
        psd = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
        mf = np.fft.rfftfreq(len(a), HOP / SR)
        sel = (mf >= 5) & (mf <= 150)
        if sel.sum() > 3:
            f["mod_peak_hz"] = float(mf[sel][np.argmax(psd[sel])])
            f["mod_peakiness"] = float(psd[sel].max() / max(np.median(psd[sel]), 1e-18))
        f["mod_depth"] = float(amp_lin.std() / max(amp_lin.mean(), 1e-12))
    # harmonics of the tracked path (outside fitting band only, like prior probe)
    for name, mult, lo_f, hi_f in (("harm2", 2, 0, 0), ("harm3", 3, 0, 0), ("sub05", 0.5, 0, 0)):
        bins = np.round(mult * path).astype(int)
        ok = (bins - 15 > high) & (bins + 15 <= FFT // 2) if mult > 1 else (bins - 15 >= 2) & (bins + 15 < low)
        if ok.sum() >= max(3, len(path) // 2):
            f[name + "_db"] = float(np.median(contrast_series(data[inside][ok], bins[ok])))
    # waveform shape inside box
    i0 = max(0, first - left); i1 = min(len(audio), last - left)
    if i1 - i0 >= 256:
        c, k, cb, kb = bp_crest_kurt(audio[i0:i1])
        f["crest_db"], f["kurtosis"], f["bp_crest_db"], f["bp_kurtosis"] = c, k, cb, kb
        f["rms_dbfs"] = float(20 * np.log10(max(math.sqrt(float(np.mean(audio[i0:i1] ** 2))), 1e-12)))
    return f


def file_median(path):
    acc = []
    with sf.SoundFile(path) as s:
        while True:
            blk = s.read(SR * 10, dtype="float64")
            if len(blk) < FFT:
                break
            mid = len(blk) // 2
            fr = blk[mid - FFT // 2: mid + FFT // 2] * TAPER
            acc.append(20 * np.log10(np.maximum(np.abs(np.fft.rfft(fr)), 1e-9)))
    return np.median(np.array(acc), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", type=Path, default=ROOT)
    ap.add_argument("--limit-recordings", type=int, default=0)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(SRC), delimiter="\t"))
    for r in rows:
        for k in ("start", "end", "low_hz", "high_hz"):
            r[k] = float(r[k])
    by_rec = defaultdict(list)
    for i, r in enumerate(rows):
        by_rec[r["recording"]].append(i)
    med_cache = {}
    out = []
    recs = sorted(by_rec)
    if args.limit_recordings:
        recs = recs[:args.limit_recordings]
    for ri, rec in enumerate(recs):
        path = args.audio_root / rec
        med_cache[rec] = file_median(path)
        with sf.SoundFile(path) as s:
            for i in by_rec[rec]:
                r = rows[i]
                f = measure(s, r, med_cache[rec])
                out.append({**{k: r[k] for k in ("recording", "group", "association", "box_id", "ref_id", "ref_type", "box_type", "start", "end", "duration", "low_hz", "high_hz", "mid_hz", "support_db")}, **f})
        print(f"[{ri+1}/{len(recs)}] {rec} rows={len(out)}", flush=True)
    keys = list(out[0].keys())
    dst = HERE / "results" / "probe_features.tsv"
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print("wrote", dst, len(out))


if __name__ == "__main__":
    main()
