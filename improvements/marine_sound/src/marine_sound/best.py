"""The sounds most like a dugong in one file, best first, for a quick look at a new place."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import soundfile as sf

from .find import COLUMNS, DUGONG
from .name import OR_DUGONG
from .sound import SR

MOST, PER_RECORDING = 59, 6
AROUND, GAP = 3.0, 0.6                                               # seconds before and after each sound, and of silence between two
HEAD = COLUMNS[:COLUMNS.index("Label")]


def cut(path, a, b, channel=1):
    """Sound at 48 kHz between a and b seconds without the rumble below 300 Hz, and the time it starts at."""
    with sf.SoundFile(path) as f:
        i = max(0, round(a * f.samplerate))
        f.seek(min(i, f.frames))
        x = f.read(round((b - i / f.samplerate) * f.samplerate), dtype="float32", always_2d=True)[:, channel - 1]
        if f.samplerate != SR:
            g = np.gcd(f.samplerate, SR)
            x = resample_poly(x, SR // g, f.samplerate // g)
        x = sosfiltfilt(butter(4, 300, "high", fs=SR, output="sos"), x) if len(x) > 100 else x
        return x, i / f.samplerate


def listed(results):
    """Dugong calls of a results folder and what could be one, best first."""
    if not (results / "calls.csv").exists():
        sys.exit(f"there is no calls.csv in {results}. Use marine-sound run first.")
    with (results / "calls.csv").open() as f:
        return sorted((r for r in csv.DictReader(f) if r["type"] in DUGONG or r["type"].endswith(OR_DUGONG)), key=lambda r: -float(r["score"]))


def write(recordings, results, channel=1, without=(), label="Label"):
    """At most a few sounds per recording, so that one chorus cannot fill the file.

    without: parts of file names to leave out, for example of the recording in which people put the recorder into the water.
    """
    if label in (*HEAD, "Chance (%)", "Recording", "Time there (s)"):
        sys.exit(f"--label-column {label!r}: choose a name that no other column has")
    source, results, taken, items = Path(recordings), Path(results), {}, []
    for c in listed(results):
        if taken.get(c["file"], 0) < PER_RECORDING and len(items) < MOST and not any(w in c["file"] for w in without):
            taken[c["file"]] = taken.get(c["file"], 0) + 1
            items.append(c)
    if not items:
        sys.exit(f"nothing is listed in {results}")
    base, sound, table, at = source.parent if source.is_file() else source, [], [], 0.0
    for n, c in enumerate(items, 1):
        start, end = float(c["start_s"]), float(c["end_s"])
        x, t0 = cut(base / c["file"], start - AROUND, end + AROUND, channel)
        x = np.tanh(x * 0.2 / (np.percentile(np.abs(x), 99) + 1e-9) / 0.8) * 0.8
        a = at + start - t0
        table.append([n, "Spectrogram 1", 1, f"{a - 0.02:.4f}", f"{a + end - start + 0.02:.4f}", f"{max(0, float(c['low_hz']) - 200):.0f}", f"{float(c['high_hz']) + 200:.0f}", "best_sounds.flac",
                      c["type"], c["chance"], c["file"], f"{start:.1f}", *[""] * (label != "Notes")])
        sound += [x.astype(np.float32), np.zeros(int(GAP * SR), np.float32)]
        at += (len(x) + int(GAP * SR)) / SR
    out, sound = results / "best_sounds", np.concatenate(sound)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "best_sounds.flac", sound, SR, subtype="PCM_16")
    with (out / "best_sounds.Table.1.selections.txt").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow([*HEAD, label, "Chance (%)", "Recording", "Time there (s)", *["Notes"] * (label != "Notes")])
        w.writerows(table)
    print(f"{len(items)} sounds from {len(taken)} recordings, {len(sound) / SR / 60:.1f} minutes, best first: {out / 'best_sounds.flac'}")
