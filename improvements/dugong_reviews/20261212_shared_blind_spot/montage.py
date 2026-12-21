"""Render spectrogram strips for matched vs distant alerts and references.

Two views per example: +-1 s (1024 FFT) and +-6 s (2048 FFT, 250 Hz-16 kHz,
per-bin flank median removed), with the box outlined. Selection is
deterministic from probe_features.tsv cohorts. Images only; no new labels.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

SR = 48000
ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "results" / "probe_features.tsv"), delimiter="\t"))


def spec(db_audio, nfft, hop):
    frames = np.lib.stride_tricks.sliding_window_view(db_audio, nfft)[::hop]
    z = np.fft.rfft(frames * np.hanning(nfft), axis=1)
    return 20 * np.log10(np.maximum(np.abs(z), 1e-9))


def strip(ax_t, stream, box, half, nfft, hop, title):
    c = (box[0] + box[1]) / 2
    a = max(0.0, c - half); b = min(stream.frames / SR, c + half)
    stream.seek(int(a * SR))
    audio = stream.read(int((b - a) * SR), dtype="float64")
    db = spec(audio, nfft, hop)
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    sel = (freqs >= 250) & (freqs <= 16000)
    db = db[:, sel]
    db = db - np.median(db, axis=0, keepdims=True)
    times = a + np.arange(db.shape[0]) * hop / SR
    ax_t.imshow(db.T, origin="lower", aspect="auto", cmap="magma", vmin=-5, vmax=28,
                extent=[times[0], times[-1], freqs[sel][0], freqs[sel][-1]])
    ax_t.plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]], "c-", lw=1.2)
    ax_t.set_title(title, fontsize=8, loc="left")
    ax_t.set_xlim(a, b); ax_t.set_ylim(250, 16000)


def pick(cohort, n, key="recording"):
    sel, seen = [], {}
    for r in rows:
        if r["association"] != cohort:
            continue
        if seen.get(r["recording"], 0) >= 1:
            continue
        seen[r["recording"]] = seen.get(r["recording"], 0) + 1
        sel.append(r)
        if len(sel) >= n:
            break
    return sel


def main():
    groups = [("joint", pick("joint", 6)), ("distant", pick("distant", 6)),
              ("ref_chirp", [r for r in pick("reference", 30) if r["ref_type"] == "chirp"][:6]),
              ("ref_trill", [r for r in pick("reference", 30) if r["ref_type"] == "trill"][:6])]
    fig, axes = plt.subplots(8, 6, figsize=(24, 22))
    for gi, (name, items) in enumerate(groups):
        for j, r in enumerate(items[:6]):
            box = (float(r["start"]), float(r["end"]), float(r["low_hz"]), float(r["high_hz"]))
            with sf.SoundFile(ROOT / r["recording"]) as s:
                t = f"{name} {Path(r['recording']).name[:15]} {r['group']} box {box[0]:.1f}-{box[1]:.1f}s {box[2]:.0f}-{box[3]:.0f}Hz"
                strip(axes[2 * gi + 0, j] if False else axes[gi, j], s, box, 1.0, 1024, 192, t + " | +-1s")
                strip(axes[4 + gi, j], s, box, 6.0, 2048, 768, t + " | +-6s")
        for rr in (2 * gi, 4 + gi):
            pass
    # simpler: rows 0-3 are +-1s views of 4 groups, rows 4-7 are +-6s views
    dst = HERE / "results" / "montage.png"
    fig.tight_layout()
    fig.savefig(dst, dpi=90)
    print("wrote", dst)


if __name__ == "__main__":
    main()
