"""Visual diagnostic sample: 18 distant + 6 joint 10/h alerts, raw vs pulse-cleaned.

Deterministic stride sample across recordings. Views per box: +-1 s raw
(FFT1024) and +-1 s after broadband pulse-frame replacement (stage-3 cleaning).
The reader (this review, by eye) records morphology per box in the script
output notes; no labels are created for training.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

SR = 48000
FFT, HOP = 1024, 192
ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "results" / "probe_features.tsv"), delimiter="\t"))


def sample(cohort, n):
    sel = [r for r in rows if r["association"] == cohort]
    idx = np.linspace(0, len(sel) - 1, n).astype(int)
    return [sel[i] for i in idx]


def cleaned_db(stream, box):
    c = (box[0] + box[1]) / 2
    a = max(0.0, c - 1.0); b = min(stream.frames / SR, c + 1.0)
    stream.seek(int(a * SR))
    audio = stream.read(int((b - a) * SR), dtype="float64")
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1)), 1e-9))
    freqs = np.fft.rfftfreq(FFT, 1 / SR)
    sel = (freqs >= 250) & (freqs <= 16000)
    db = db[:, sel]
    dbn = db - np.median(db, axis=0, keepdims=True)
    # pulse cleaning on normalised spectrogram: broadband jump frames -> neighbour median
    broad = np.median(dbn, axis=1)
    rmed = median_filter(broad, size=151, mode="nearest")
    pulse = (broad - rmed) > 4.0
    zc = dbn.copy()
    good = np.where(~pulse)[0]
    for t in np.where(pulse)[0]:
        near = good[np.abs(good - t) <= 12]
        if len(near):
            zc[t] = np.median(dbn[near], axis=0)
    times = a + np.arange(db.shape[0]) * HOP / SR
    return times, freqs[sel], dbn, zc, float(pulse.mean())


def main():
    items = [(r, "distant") for r in sample("distant", 18)] + [(r, "joint") for r in sample("joint", 6)]
    fig, axes = plt.subplots(len(items), 2, figsize=(13, 3.2 * len(items)))
    for i, (r, cohort) in enumerate(items):
        box = (float(r["start"]), float(r["end"]), float(r["low_hz"]), float(r["high_hz"]))
        with sf.SoundFile(ROOT / r["recording"]) as s:
            times, freqs, dbn, zc, pf = cleaned_db(s, box)
        for col, mat in ((0, dbn), (1, zc)):
            ax = axes[i, col]
            ax.imshow(mat.T, origin="lower", aspect="auto", cmap="magma", vmin=-5, vmax=28,
                      extent=[times[0], times[-1], freqs[0], freqs[-1]])
            ax.plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]], "c-", lw=1.2)
            ax.set_xlim(times[0], times[-1]); ax.set_ylim(250, 16000)
        axes[i, 0].set_title(f"{cohort} #{i} {Path(r['recording']).name[:13]} box {box[0]:.0f}s {box[2]:.0f}-{box[3]:.0f}Hz raw", fontsize=8, loc="left")
        axes[i, 1].set_title(f"pulse-cleaned (pulse frames {pf:.0%})", fontsize=8, loc="left")
    fig.tight_layout()
    dst = HERE / "results" / "montage_distant.png"
    fig.savefig(dst, dpi=85)
    print("wrote", dst)
    for i, (r, cohort) in enumerate(items):
        print(i, cohort, r["recording"], r["box_id"], f"{float(r['start']):.1f}-{float(r['end']):.1f}", f"{float(r['low_hz']):.0f}-{float(r['high_hz']):.0f}")


if __name__ == "__main__":
    main()
