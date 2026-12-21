"""Build reusable, recording-local source and recipient banks from the April archive."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from numba import njit
from scipy import signal
from scipy.ndimage import maximum_filter1d
from scipy.special import expit

from project import (ART, CFG, HERE, FFT, GROUPS, KINDS, ROOT, SAMPLES, SR, artifact_hashes,
                     atomic_npz, audio, box, candidate_path, digest, dump, inputs, interval,
                     is_target, proposals, read, segment, stable_seed, verify_or_write)

EST_HOP = 192
PADDING = round(CFG["source"]["flank_s"] * SR)
SOURCE = CFG["source"]
BANK = CFG["bank"]


def encounter_index(rows):
    result = {}
    previous_end = -1e12
    for row in sorted(filter(is_target, rows), key=lambda x: x["start_sample"]):
        start, stop = interval(row)
        if start - previous_end > SOURCE["encounter_gap_s"] * SR:
            encounter = start
        result[row["selection"]] = f'{row["recording"]}:{encounter}'
        previous_end = max(previous_end, stop)
    return result


@njit(cache=True)
def ridge(values):
    """Smooth path prior influences location only. The mask separately admits gaps."""
    bins, frames = values.shape
    paths = np.zeros((frames, bins), np.int32)
    previous = values[:, 0].copy()
    for t in range(1, frames):
        current = np.empty_like(previous)
        for f in range(bins):
            best, parent = -1e14, f
            for k in range(max(0, f-5), min(bins, f+6)):
                option = previous[k] - .80 * abs(k-f)
                if option > best:
                    best, parent = option, k
            current[f] = best + values[f, t]
            paths[t, f] = parent
        previous = current
    indices = np.zeros(frames, np.int32)
    indices[-1] = np.argmax(previous)
    for t in range(frames-1, 0, -1):
        indices[t-1] = paths[t, indices[t]]
    return indices


def spectrum(wave, fft):
    return signal.stft(wave, fs=SR, nperseg=fft, noverlap=fft-EST_HOP)


def contrast(coefficients, flanks):
    power_db = 20 * np.log10(np.maximum(abs(coefficients), 1e-9))
    relative = power_db - np.median(power_db[:, flanks], axis=1, keepdims=True)
    broadband = np.clip(np.median(relative, axis=0), 0, 16)
    return relative - .75 * broadband


def trusted_support(f, t, coeff, duration, target_band):
    start, end = PADDING, PADDING + duration
    positions = np.rint(t * SR).astype(int)
    inside = (start <= positions) & (positions <= end)
    flanks = (positions < start - round(.026*SR)) | (positions > end + round(.026*SR))
    low, high = target_band
    band = (f >= max(65., low-70)) & (f <= min(SR/2, high+70))
    excess = contrast(coeff, flanks)
    return inside, band, excess


def reconstruct(coeff, mask, length):
    _, wave = signal.istft(coeff * mask, fs=SR, nperseg=FFT, noverlap=FFT-EST_HOP)
    return wave[PADDING:PADDING+length].copy()


def rms(wave):
    return float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))


def estimate(raw, flank, duration, band):
    f, t, coeff = spectrum(raw, FFT)
    active, allowed, excess = trusted_support(f, t, coeff, duration, band)
    f2, t2, coeff2 = spectrum(raw, 2048)
    active2, allowed2, excess2 = trusted_support(f2, t2, coeff2, duration, band)
    if not allowed.any() or not allowed2.any() or not active.any():
        return None, None, {"reason": "unresolved band"}
    assert np.array_equal(active, active2)
    ridge_bins = ridge(np.ascontiguousarray(np.clip(excess[allowed][:, active], -10, 28)))
    hz = f[allowed][ridge_bins]
    longer = maximum_filter1d(excess2[:, active], size=7, axis=0)
    long_bins = np.clip(np.rint(hz / (f2[1]-f2[0])).astype(int), 0, len(f2)-1)
    track_power = excess[allowed][:, active][ridge_bins, np.arange(len(hz))]
    supported = np.minimum(track_power, longer[long_bins, np.arange(len(hz))])
    # Remove the local shoulder at the tracked frequency to suppress broadband bursts.
    track_i = np.rint(hz / (f[1]-f[0])).astype(int)
    shoulder = np.median([excess[np.clip(track_i+d, 0, len(f)-1)][:, active].diagonal()
                          for d in (-8, -5, 5, 8)], axis=0)
    confidence = expit((supported - 3.5) / 2.4) * expit((track_power - shoulder - 2.5) / 2.6)
    selected = (supported >= SOURCE["min_contrast_db"]) & (track_power - shoulder >= 2.5)
    smooth = confidence[None, :] * np.exp(-.5 * ((f[:, None] - hz) / 92)**2)
    relative = excess[:, active]
    for multiple in (2, 3):
        h = hz * multiple
        near = np.exp(-.5 * ((f[:, None] - h) / 95)**2)
        smooth += .60 * near * confidence[None, :] * expit((relative - 8) / 2)
    mask = np.zeros(coeff.shape, np.float32)
    mask[:, active] = (np.minimum(smooth, .98) * expit((relative-1.5)/2.5) * allowed[:, None])
    estimated = reconstruct(coeff, mask, duration)
    _, _, flank_coeff = spectrum(flank, FFT)
    masked_flank = reconstruct(flank_coeff, mask, duration)
    leakage = 20*np.log10(max(rms(estimated), 1e-12) / max(rms(masked_flank), 1e-12))
    inactive = ~selected
    gaps = np.flatnonzero(np.diff(np.r_[False, inactive, False]))
    gap_lengths = gaps[1::2] - gaps[::2]
    # The interrupted proxy asks for a weak run with support before and after.
    gap_inside = (gaps[::2] > 0) & (gaps[1::2] < len(selected))
    interrupted = bool(np.any((gap_lengths >= 10) & gap_inside))
    quality = dict(reason="usable", contrast_db=float(np.median(supported)),
                   covered=float(selected.mean()), stem_to_flank_db=float(leakage),
                   masked_flank_rms=rms(masked_flank), stem_rms=rms(estimated),
                   interrupted=interrupted, duration_s=duration/SR,
                   ridge_min_hz=float(np.min(hz)), ridge_max_hz=float(np.max(hz)))
    if quality["covered"] < SOURCE["min_active_fraction"]:
        quality["reason"] = "low ridge coverage"
    elif leakage < SOURCE["min_stem_to_flank_db"] or rms(estimated) < 1e-7:
        quality["reason"] = "flank bleed proxy"
    return estimated, masked_flank, quality


def clean_neighbor(start, duration, frames, all_rows):
    """Use an annotation-clear neighboring span as a sham source, with unknown true contents."""
    for gap_s in (.32, .65, 1.3, 2.6, 5.2, 10.4, 20.8, 41.6, 83.2):
        shift = round(gap_s * SR)
        for a in (start - shift - duration, start + duration + shift):
            if a-PADDING < 0 or a+duration+PADDING > frames:
                continue
            if all(a+duration+PADDING <= u or a-PADDING >= v for u, v in all_rows):
                return a
    return None


def prepare_source(key, group, root):
    out = ART / "banks" / "source" / key
    doc = out.with_suffix(".json")
    dest = out.with_suffix(".npz")
    if doc.exists() and dest.exists():
        if read(doc)["arrays_sha256"] == digest(dest):
            return
        raise ValueError(f"Source cache changed for {key}")
    rows = inputs()[1][key]
    encounters = encounter_index(rows)
    natural, nat_rows, wave, sham, lengths, estimates = [], [], [], [], [], []
    target = [r for r in rows if is_target(r)]
    all_times = [interval(r) for r in rows if r["stop_sample"] > r["start_sample"]]
    if target:
        with audio(key, root) as stream:
            margin = round(SOURCE["overlap_guard_s"] * SR)
            for row in target:
                first, last, low, high = box(row)
                duration = last - first
                count = max(1, int(np.ceil(duration/(.86*SAMPLES))))
                for a, b in zip(np.linspace(first, last, count+1, dtype=int)[:-1],
                                np.linspace(first, last, count+1, dtype=int)[1:], strict=True):
                    crop = (int(a) + int(b) - SAMPLES) // 2
                    natural.append(segment(stream, crop, SAMPLES))
                    nat_rows.append(dict(row=row, start=crop, box=[int(a-crop), int(b-crop), low, high],
                                         encounter=encounters[row["selection"]], tiles=count))
                encounter = encounters[row["selection"]]
                overlapping = [r for r in target if r is not row and r["start_sample"] < last+margin
                               and r["stop_sample"] > first-margin
                               and max(low, r["low_hz"]) < min(high, r["high_hz"])]
                flank = clean_neighbor(first, duration, stream.frames, all_times)
                entry = dict(row=row, encounter=encounter, flank_start=flank, stem_id=None)
                if overlapping:
                    entry["reason"] = "possible overlapping labelled source"
                elif flank is None:
                    entry["reason"] = "no local annotation-clear matched flank"
                elif first < PADDING or last+PADDING > stream.frames:
                    entry["reason"] = "short flanking support at file boundary"
                else:
                    raw = segment(stream, first-PADDING, duration+2*PADDING)
                    reference = segment(stream, flank-PADDING, duration+2*PADDING)
                    stem, matched_sham, quality = estimate(raw, reference, duration, (low, high))
                    entry.update(quality)
                    if quality["reason"] == "usable":
                        entry["stem_id"] = len(lengths)
                        lengths.append(len(stem))
                        wave.append(stem)
                        sham.append(matched_sham)
                estimates.append(entry)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    atomic_npz(dest, natural=np.asarray(natural, np.float32).reshape(-1, SAMPLES),
               stem=np.concatenate(wave) if wave else np.zeros(0, np.float32),
               sham=np.concatenate(sham) if sham else np.zeros(0, np.float32), offsets=offsets)
    dump(doc, dict(key=key, group=group, natural=nat_rows, estimates=estimates, arrays_sha256=digest(dest)))


def choose_centers(key, group, generator, frames):
    rng = np.random.default_rng(stable_seed("bed", key, generator))
    rows = inputs()[1][key]
    target = [interval(r) for r in rows if is_target(r)]
    all_intervals = [interval(r) for r in rows if not r["disposition"] == "checkpoint"]
    centers = []
    if generator is None:
        for center in rng.integers(0, frames, BANK["random_per_file"]):
            a = int(center) - SAMPLES//2
            centers.append(dict(start=a, kind="random", box=None,
                                weak=all(a+SAMPLES <= u or a >= v for u, v in all_intervals)))
    else:
        rows = proposals(generator, group, key)
        if len(rows):
            # Mix high CNN confidence and broad confuser ranks without labelled-target overlaps.
            ids = np.argsort(-rows[:, 4], kind="stable")
            short = ids[:max(len(ids)//5, min(120, len(ids)))]
            order = np.r_[rng.permutation(short), rng.permutation(ids)]
            used = set()
            for index in order:
                row = rows[index]
                j = round((row[0] + row[1]) * SR / 2)
                a = j - SAMPLES//2
                if j//SR in used or any(a+SAMPLES > u and a < v for u, v in target):
                    continue
                used.add(j//SR)
                local = [max(0, round(row[0]*SR)-a), min(SAMPLES, round(row[1]*SR)-a),
                         row[2], row[3]]
                centers.append(dict(start=a, kind="confuser", box=local, candidate=int(index),
                                    weak=all(a+SAMPLES <= u or a >= v for u, v in all_intervals)))
                if len(centers) == BANK["confuser_per_file"]:
                    break
    return centers


def prepare_beds(key, group, frames, generator, root):
    name = generator if generator else "random"
    out = ART / "banks" / "beds" / name / key
    doc, dest = out.with_suffix(".json"), out.with_suffix(".npz")
    if doc.exists() and dest.exists():
        if read(doc)["arrays_sha256"] == digest(dest):
            return
        raise ValueError(f"Recipient cache changed for {name}/{key}")
    rows = choose_centers(key, group, generator, frames) if frames else []
    data = []
    if rows:
        with audio(key, root) as stream:
            data = [segment(stream, row["start"], SAMPLES) for row in rows]
    atomic_npz(dest, wave=np.asarray(data, np.float32).reshape(-1, SAMPLES))
    dump(doc, dict(key=key, group=group, generator=generator, centers=rows, arrays_sha256=digest(dest),
                   proposal_sha256=digest(candidate_path(generator, group, key)) if generator else None))


def prepare_record(job):
    key, identity, root = job
    g = identity["group"]
    prepare_source(key, g, root)
    prepare_beds(key, g, identity["frames"], None, root)
    for fit, _ in CFG["split"].values():
        if g in fit:
            partner, = set(fit) - {g}
            prepare_beds(key, g, identity["frames"], partner, root)
    return key


def bank_summary():
    inv, _ = inputs()
    rows, beds = [], {}
    for key, item in inv.items():
        base = ART / "banks"
        rows.extend(read((base / "source" / key).with_suffix(".json"))["estimates"])
        for path in (base / "beds").glob(f"*/{key}"):
            raise AssertionError(f"Unexpected beds layout: {path}")
        for directory in (base / "beds").iterdir():
            p = (directory / key).with_suffix(".json")
            if p.exists():
                r = read(p)
                beds[f"{directory.name}/{key}"] = dict(
                    total=len(r["centers"]), weak=sum(x["weak"] for x in r["centers"]))
    summary = {}
    for g in GROUPS:
        summary[g] = {}
        for k in KINDS:
            current = [x for x in rows if x["row"]["group"] == g and x["row"]["disposition"] == k]
            usable = [x for x in current if x["reason"] == "usable"]
            summary[g][k] = dict(total=len(current), usable=len(usable),
                                  encounter_count=len({x["encounter"] for x in usable}),
                                  file_count=len({x["row"]["recording"] for x in usable}),
                                  faint_usable=sum(x["row"]["faint"] for x in usable),
                                  interrupted_usable=sum(x["interrupted"] for x in usable),
                                  reason=dict(Counter(x["reason"] for x in current)))
    dump(ART / "banks" / "summary.json", dict(groups=summary, beds=beds, estimates=rows))
    print(summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--audio-root", type=type(ROOT), default=ROOT)
    args = p.parse_args()
    inventory, _ = inputs()
    verify_or_write(ART / "banks" / "inputs.json", dict(
        archive=artifact_hashes(), protocol=digest(HERE / "protocol.json"),
        preparation_sha256=digest(HERE / "prepare.py")))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((key, identity, args.audio_root) for key, identity in inventory.items())
        for index, key in enumerate(pool.map(prepare_record, jobs), 1):
            print(f"{index}/150 {key} {time.monotonic()-start:.1f}s", flush=True)
    bank_summary()


if __name__ == "__main__":
    main()
