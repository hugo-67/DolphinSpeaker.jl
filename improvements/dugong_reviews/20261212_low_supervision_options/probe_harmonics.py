"""Measure out-of-band second-harmonic support on actual mono HydroMoth recordings."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf

from archive import SR, band_iou, gap, input_digests, load_queue, load_reference, time_matches, write_json, write_tsv
from batch import ROOT as ORIGINAL_AUDIO_ROOT

FFT = 1024
HOP = 192
STEP = 4
BIN_HZ = SR / FFT
CONTEXT = SR // 4
TAPER = np.hanning(FFT)
DECOYS = (-14, -8, 8, 14)


def track(power):
    """Trace a smooth path in a bounded band using time-varying spectral contrast."""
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


def contrast(spectra, centers):
    def on_track(offset):
        bins = centers[:, None] + offset + np.arange(-1, 2)
        return spectra[np.arange(len(centers))[:, None], bins].max(axis=1)
    return on_track(0) - np.median([on_track(d) for d in DECOYS], axis=0)


def measure(stream, box):
    first, last = round(box.start * SR), round(box.end * SR)
    left = max(0, first - CONTEXT - FFT // 2)
    right = min(stream.frames, last + CONTEXT + FFT // 2)
    stream.seek(left)
    audio = stream.read(right - left, dtype="float32")
    assert len(audio) == right - left
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    centers = np.arange(len(frames)) * HOP + left + FFT // 2
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAPER)), 1e-9))
    flank = (centers + FFT // 2 <= first) | (centers - FFT // 2 >= last)
    inside = (centers >= first) & (centers < last)
    low = max(1, int(np.ceil(box.low / BIN_HZ)))
    high = min(FFT // 2 - 1, int(np.floor(box.high / BIN_HZ)))
    empty = dict(frames=int(inside.sum()), support_db=None, reversed_db=None, eligible_frames=0)
    if not flank.any() or not inside.any() or low > high:
        return empty
    data = (db - np.median(db[flank], axis=0))[inside]
    path = track(data[:, low:high + 1]) + low
    predicted = 2 * path
    margin = max(DECOYS) + 1
    valid = (predicted - margin > high) & (predicted + margin <= FFT // 2)
    n = int(valid.sum())
    empty["eligible_frames"] = n
    if n < max(3, np.ceil(len(path) / 2)):
        return empty
    data, bins = data[valid], predicted[valid]
    return dict(frames=len(path),
                support_db=float(np.median(contrast(data, bins))),
                reversed_db=float(np.median(contrast(data, bins[::-1]))), eligible_frames=n)


def classify(refs, alerts):
    pairs = {j: refs[i] for i, j, _ in time_matches(refs, alerts)}
    for j, a in enumerate(alerts):
        if j in pairs:
            ref = pairs[j]
            label = "joint" if band_iou(a, ref) >= 0.10 else "time_only"
            yield a, label, ref.kind, ref.key
        else:
            near = any(gap(a, r) <= 0.25 for r in refs)
            yield a, "near" if near else "distant", "", ""


def pair_recording(rows):
    actual = [r for r in rows if r["association"] == "joint"]
    distant = [r for r in rows if r["association"] == "distant"]
    if not actual or not distant:
        return []
    def ratios(key, bound):
        a = np.array([r[key] for r in actual])
        b = np.array([r[key] for r in distant])
        return abs(np.log(a[:, None] / b[None, :])) / np.log(bound)
    dur = ratios("duration", 1.5)
    freq = ratios("mid_hz", 1.25)
    allowed = (dur <= 1) & (freq <= 1)
    # Prefer maximum feasible cardinality, then minimum total standardized distance.
    cost = np.where(allowed, dur + freq, 3 * (len(actual) + 1))
    left, right = linear_sum_assignment(cost)
    return [(actual[i], distant[j]) for i, j in zip(left, right) if allowed[i, j]]


def summarize(rows):
    scored = [r for r in rows if r["support_db"] is not None]
    def median(key):
        return float(np.median([r[key] for r in scored])) if scored else None
    return dict(n=len(rows), scored=len(scored), files=len({r["recording"] for r in rows}),
                above_3db=sum(r["support_db"] >= 3 for r in scored),
                reversed_above_3db=sum(r["reversed_db"] >= 3 for r in scored),
                median_db=median("support_db"), median_reversed_db=median("reversed_db"))


def run(audio_root):
    inventory, refs = load_reference()
    alerts, digest = load_queue(inventory, 10)
    rows, pairs = [], []
    for recording, metadata in sorted(inventory.items()):
        boxes = [(r, "reference", r.kind, r.key) for r in refs[recording]]
        boxes.extend(classify(refs[recording], alerts[recording]))
        if not boxes:
            continue
        current = []
        with sf.SoundFile(audio_root / recording) as stream:
            assert (stream.frames, stream.samplerate, stream.channels) == (metadata["frames"], SR, 1)
            for box, association, kind, ref_key in sorted(boxes, key=lambda item: item[0].start):
                row = dict(recording=recording, group=metadata["group"], association=association,
                           box_id=box.key, ref_id=ref_key, ref_type=kind, box_type=box.kind,
                           start=box.start, end=box.end, duration=box.end-box.start,
                           low_hz=box.low, high_hz=box.high, mid_hz=(box.low+box.high)/2,
                           **measure(stream, box))
                current.append(row)
        pairs.extend(pair_recording(current))
        rows.extend(current)
    assert len(rows) == 1074 + 1233
    counts = Counter(r["association"] for r in rows)
    assert counts["joint"] + counts["time_only"] == 384
    write_tsv("harmonics_by_box.tsv", rows)
    pair_rows = []
    for a, b in pairs:
        pair_rows.append(dict(recording=a["recording"], group=a["group"], type=a["ref_type"],
                              matched_id=a["box_id"], distant_id=b["box_id"],
                              matched_db=a["support_db"], distant_db=b["support_db"]))
    write_tsv("harmonics_pairs.tsv", pair_rows)
    summary = {"inputs": input_digests(), "queue_digest": digest, "by_cohort": {}}
    for cohort in ("reference", "joint", "time_only", "near", "distant"):
        group = [r for r in rows if r["association"] == cohort]
        summary["by_cohort"][cohort] = {
            "all": summarize(group),
            "by_ref_type": {kind: summarize([r for r in group if r["ref_type"] == kind])
                            for kind in ("chirp", "trill")} if cohort not in ("near", "distant") else {},
            "by_april_group": {g: summarize([r for r in group if r["group"] == g]) for g in "ABCD"}}
    summary["pairs"] = {}
    for group in ("all", "A", "B", "C", "D", "chirp", "trill"):
        sub = [p for p in pair_rows if group == "all" or group in (p["group"], p["type"])]
        valid = [p for p in sub if p["matched_db"] is not None and p["distant_db"] is not None]
        diff = [p["matched_db"] - p["distant_db"] for p in valid]
        summary["pairs"][group] = dict(total=len(sub), valid=len(diff),
                                       wins=sum(d > 0 for d in diff),
                                       files=len({p["recording"] for p in valid}),
                                       median_delta_db=float(np.median(diff)) if diff else None)
    write_json("harmonics.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=ORIGINAL_AUDIO_ROOT)
    run(parser.parse_args().audio_root)
