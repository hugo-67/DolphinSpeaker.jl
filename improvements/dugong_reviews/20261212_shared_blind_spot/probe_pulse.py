"""Stage 3: pulse-frame erasure test.

April spectrograms are dominated by dense broadband pulse stripes. Every prior
model fed raw or mean-background-subtracted spectra (pulses intact) to its
classifier. Here, per box:
  - flag pulse frames inside the box: broadband median level jumping >6 dB
    over a rolling 1 s median;
  - path contrast (tracked ridge vs decoy bands) on all frames vs only
    non-pulse frames vs only pulse frames;
  - contrast after replacing pulse frames with per-bin neighbour medians,
    and after time-median filtering (15/31 frames);
  - shams: frequency-median filtering (must hurt true ridges) and exclusion
    of a random same-size frame set (must change nothing).
If distant boxes' ridge evidence lives in pulse frames while true ridges
survive erasure, pulse-excluded contrast separates where raw contrast cannot.
Same 2,307 box identities as stage 1. No new labels.
"""
import argparse, csv, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d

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


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def measure(stream, box):
    first, last = round(box["start"] * SR), round(box["end"] * SR)
    left = max(0, first - int(1.5 * SR) - FFT // 2)
    right = min(stream.frames, last + int(1.5 * SR) + FFT // 2)
    stream.seek(left)
    audio = stream.read(right - left, dtype="float64")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    centers = np.arange(len(frames)) * HOP + left + FFT // 2
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAPER, axis=1)), 1e-9))
    inside = (centers >= first) & (centers < last)
    flank = ~inside
    low = max(1, int(math.ceil(box["low_hz"] / BIN)))
    high = min(FFT // 2 - 1, int(math.floor(box["high_hz"] / BIN)))
    f = {}
    if inside.sum() < 5 or low >= high or flank.sum() < 20:
        return f
    z = db - np.median(db[flank], axis=0)
    zin = z[inside]
    path = track(zin[:, low:high + 1]) + low
    con = contrast_series(zin, path)
    f["raw_contrast_med"] = float(np.median(con))
    f["frac_gt3_raw"] = float(np.mean(con > 3))
    f["longrun_gt3_s"] = float(longest_run(con > 3) * HOP / SR)
    # pulse frames: broadband (250 Hz-16 kHz median bin level) jump over rolling median (51 fr ~0.2 s? use 251 fr ~1 s)
    blo, bhi = int(250 / BIN), int(16000 / BIN)
    broad = np.median(db[:, blo:bhi], axis=1)
    roll = uniform_filter1d(broad, size=251, mode="nearest")  # mean approx of rolling level; jump vs neighbours below
    # rolling median via median_filter on broad (1-D, cheap)
    from scipy.ndimage import median_filter as mf1
    rmed = mf1(broad, size=251, mode="nearest")
    pulse = (broad - rmed) > 6.0
    pin = pulse[inside]
    f["pulse_frac"] = float(pin.mean())
    f["pulse_frames_mean_jump_db"] = float(np.mean((broad - rmed)[inside][pin])) if pin.any() else 0.0
    if pin.sum() >= 2 and (~pin).sum() >= 5:
        f["contrast_nonpulse_med"] = float(np.median(con[~pin]))
        f["frac_gt3_nonpulse"] = float(np.mean(con[~pin] > 3))
        f["contrast_pulse_med"] = float(np.median(con[pin]))
        f["longrun_gt3_nonpulse_s"] = float(longest_run((con > 3) & (~pin)) * HOP / SR)
        # sham: exclude random same-size set (deterministic per box length)
        rng = np.random.default_rng(12345 + len(con))
        keep = np.ones(len(con), bool)
        idx = rng.choice(len(con), int(pin.sum()), replace=False)
        keep[idx] = False
        f["contrast_sham_excl_med"] = float(np.median(con[keep]))
    # cleaned spectrogram: replace pulse frames (all frames in segment) by per-bin median of +-15 neighbouring non-pulse frames
    zc = z.copy()
    pidx = np.where(pulse)[0]
    good = np.where(~pulse)[0]
    if len(pidx) and len(good) > 30:
        for t in pidx:
            near = good[np.abs(good - t) <= 15]
            if len(near):
                zc[t] = np.median(z[near], axis=0)
    con_c = contrast_series(zc[inside], path)
    f["contrast_clean_samepath_med"] = float(np.median(con_c))
    f["frac_gt3_clean"] = float(np.mean(con_c > 3))
    path_c = track(zc[inside][:, low:high + 1]) + low
    f["contrast_clean_retrack_med"] = float(np.median(contrast_series(zc[inside], path_c)))
    # time-median filtered (15 and 31 frames = 60/124 ms), retracked
    for name, k in (("med15", 15), ("med31", 31)):
        zm = median_filter(z, size=(k, 1), mode="nearest")
        pm = track(zm[inside][:, low:high + 1]) + low
        f[f"contrast_{name}_retrack_med"] = float(np.median(contrast_series(zm[inside], pm)))
    # frequency-median sham (17 bins ~800 Hz): destroys tonal ridges, keeps pulses
    zf = median_filter(z, size=(1, 17), mode="nearest")
    f["contrast_freqmed_sham_med"] = float(np.median(contrast_series(zf[inside], path)))
    # derived drops
    if "contrast_clean_retrack_med" in f:
        f["drop_clean"] = f["raw_contrast_med"] - f["contrast_clean_retrack_med"]
    if "contrast_med15_retrack_med" in f:
        f["drop_med15"] = f["raw_contrast_med"] - f["contrast_med15_retrack_med"]
    return f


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
    recs = sorted(by_rec)
    if args.limit_recordings:
        recs = recs[:args.limit_recordings]
    out = []
    for ri, rec in enumerate(recs):
        with sf.SoundFile(args.audio_root / rec) as s:
            for i in by_rec[rec]:
                r = rows[i]
                f = measure(s, r)
                out.append({**{k: r[k] for k in ("recording", "group", "association", "box_id", "ref_id", "ref_type", "box_type", "start", "end")}, **f})
        print(f"[{ri+1}/{len(recs)}] {rec} rows={len(out)}", flush=True)
    keys = list(out[0].keys())
    dst = HERE / "results" / "probe_pulse.tsv"
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print("wrote", dst, len(out))


if __name__ == "__main__":
    main()
