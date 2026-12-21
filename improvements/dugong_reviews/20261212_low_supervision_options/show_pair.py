"""Make one inspectable training-pair illustration from two previously reviewed April sounds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

from archive import ARTIFACTS, RESULTS, SR, write_json
from batch import ROOT as ORIGINAL_AUDIO_ROOT
from probe_harmonics import FFT, HOP, track


def read(audio_root, case, start, count):
    with sf.SoundFile(audio_root / case["file"]) as source:
        source.seek(start)
        data = source.read(count, dtype="float64")
        assert len(data) == count and source.samplerate == SR and source.channels == 1
        return data


def spectrum(data):
    return signal.stft(data, fs=SR, nperseg=FFT, noverlap=FFT-HOP)


def extract(audio_root, case, first, last):
    pad = SR // 4
    data = read(audio_root, case, first - pad, last - first + 2*pad)
    f, t, coeff = spectrum(data)
    start, end = pad / SR, (pad + last - first) / SR
    flank = (t < start - FFT / (2*SR)) | (t > end + FFT / (2*SR))
    inside = (t >= start) & (t <= end)
    band = (f >= case["box"]["low"]) & (f <= case["box"]["high"])
    db = 20 * np.log10(np.maximum(abs(coeff), 1e-12))
    local = (db - np.median(db[:, flank], axis=1, keepdims=True))[band][:, inside]
    ridge_hz = f[band][track(local.T)]
    mask = np.zeros_like(db)
    mask[:, inside] = np.exp(-0.5 * ((f[:, None] - ridge_hz) / 100.0) ** 2)
    _, recovered = signal.istft(coeff * mask, fs=SR, nperseg=FFT, noverlap=FFT-HOP)
    stem = recovered[pad:pad+last-first]
    return stem * signal.windows.tukey(len(stem), alpha=0.10)


def run(audio_root):
    export = ARTIFACTS / "review/public/human_annotation/april-b409d89fc5282a9d-review.json"
    review = json.loads(export.read_text())
    cases = {c["id"]: c for c in review["cases"]}
    donor, recipient = cases["case-07"], cases["case-08"]
    marks = {m["tool"]: m["sample"] for m in review["answers"][donor["id"]]["marks"]}
    first, last = marks["Call start"], marks["Call end"]
    stem = extract(audio_root, donor, first, last)
    length = round(0.8 * SR)
    center = (recipient["box"]["start"] + recipient["box"]["end"]) // 2
    bed_start = center - length // 2
    bed = read(audio_root, recipient, bed_start, length)
    insertion = (length - len(stem)) // 2
    region = slice(insertion, insertion + len(stem))
    band = [donor["box"]["low"], donor["box"]["high"]]
    sos = signal.butter(3, band, btype="bandpass", fs=SR, output="sos")
    bed_level = np.linalg.norm(signal.sosfiltfilt(sos, bed)[region])
    gain = 10 ** (3/20) * bed_level / np.linalg.norm(signal.sosfiltfilt(sos, stem))
    stem *= gain
    # The sham shares the stem's long-term spectrum before tapering, then its RMS after tapering.
    rng = np.random.default_rng(61212)
    coeff = np.fft.rfft(stem)
    phases = rng.uniform(-np.pi, np.pi, len(coeff))
    phases[0] = np.angle(coeff[0])
    if len(stem) % 2 == 0:
        phases[-1] = np.angle(coeff[-1])
    sham = np.fft.irfft(abs(coeff) * np.exp(1j * phases), n=len(stem))
    sham *= signal.windows.tukey(len(stem), alpha=0.10)
    sham *= np.linalg.norm(stem) / np.linalg.norm(sham)
    mix, control = bed.copy(), bed.copy()
    mix[region] += stem
    control[region] += sham
    signals = [bed, mix, control]
    silence = np.zeros(round(SR * 0.30))
    montage = np.concatenate([bed, silence, mix, silence, control])
    playback_gain = 0.9 / max(abs(montage))
    sf.write(RESULTS / "paired_example.wav", montage * playback_gain, SR, subtype="PCM_16")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 3.2), layout="constrained")
    f, t, coeff = spectrum(bed)
    show = (f >= 900) & (f <= 4200)
    db_floor = np.median(20 * np.log10(np.maximum(abs(coeff[show]), 1e-12)))
    for ax, data, title in zip(axes, signals, ("Original recipient", "Same audio + extracted chirp", "Same audio + scrambled chirp")):
        _, _, coeff = spectrum(data)
        levels = 20 * np.log10(np.maximum(abs(coeff[show]), 1e-12)) - db_floor
        plot = ax.pcolormesh(t, f[show]/1000, levels, cmap="magma", vmin=-4, vmax=23, shading="nearest",
                             rasterized=True)
        for edge in (insertion/SR, (insertion+len(stem))/SR):
            ax.axvline(edge, linewidth=0.9, color="white", linestyle=":")
        ax.set(xlabel="Time (s)", title=title)
    axes[0].set_ylabel("Frequency (kHz)")
    fig.colorbar(plot, ax=axes, label="dB relative to recipient median", shrink=0.85)
    fig.savefig(RESULTS / "paired_example.png", dpi=155)
    plt.close(fig)
    write_json("paired_example.json", dict(
        purpose="Constructed illustration from existing reviewed cases. No performance measurement.",
        review_export_sha256=sha256(export.read_bytes()).hexdigest(), donor=donor["file"],
        donor_id=donor["id"], donor_samples=[first, last], band_hz=band,
        recipient=recipient["file"], recipient_id=recipient["id"],
        recipient_samples=[bed_start, bed_start+length], insertion_samples=[region.start, region.stop],
        stem_gain=float(gain), relative_band_rms_db=3, waveform_playback_gain=float(playback_gain),
        difference_identity_max_abs=float(np.max(abs((mix[region]-bed[region])-stem))),
        sample_rate=SR, audio_order=["recipient", "recipient plus estimated chirp", "recipient plus sham"],
        seconds_per_clip=length/SR, silence_seconds=0.30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=ORIGINAL_AUDIO_ROOT)
    run(parser.parse_args().audio_root)
