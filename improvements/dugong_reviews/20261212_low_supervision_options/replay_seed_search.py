"""Fixed-budget probe using automatic April seeds and the frozen 50/h candidate pool."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates
import soundfile as sf

from archive import ARTIFACTS, SR, input_digests, load_queue, load_reference, write_json, write_tsv
from batch import ROOT as ORIGINAL_AUDIO_ROOT
from probe_harmonics import BIN_HZ, CONTEXT, FFT, HOP, TAPER

sys.path.insert(0, str(ARTIFACTS.parent))
from metrics import _matching

SLOTS = 1233
LOCAL_SLOTS = 493
RADIUS = 30.0


def indexed(queue):
    return {(rec, box.key): box for rec, boxes in queue.items() for box in boxes}


def frequency(box):
    return (box.low + box.high) / 2


def geometry_distance(a, b):
    # One half octave in frequency or one doubling in duration gives unit squared distance.
    return ((np.log2(frequency(a) / frequency(b)) / 0.5) ** 2
            + np.log2((a.end - a.start) / (b.end - b.start)) ** 2)


def neighbors(pool, seed_queue, seeds, inventory, shifted=False):
    by_query = {}
    for key, box in pool.items():
        if key in seeds:
            continue
        rec = key[0]
        duration = inventory[rec]["frames"] / SR
        adjacent = []
        for seed in seed_queue[rec]:
            center = seed.center
            if shifted:
                center = (center + 0.37 * duration) % duration
            half = (seed.end - seed.start) / 2
            gap = max(box.start - center - half, center - half - box.end)
            if abs(box.center - center) <= RADIUS and gap >= 0.35:
                adjacent.append((rec, seed.key))
        if adjacent:
            by_query[key] = adjacent
    return by_query


def patch(stream, box):
    first, last = round(box.start * SR), round(box.end * SR)
    left = max(0, first - CONTEXT - FFT // 2)
    right = min(stream.frames, last + CONTEXT + FFT // 2)
    stream.seek(left)
    audio = stream.read(right - left, dtype="float32")
    assert len(audio) == right - left
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::HOP]
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(frames * TAPER)), 1e-9))
    times = (left + np.arange(len(db)) * HOP + FFT // 2) / SR
    flank = (times <= box.start - FFT / (2 * SR)) | (times >= box.end + FFT / (2 * SR))
    relative = db - np.median(db[flank], axis=0)
    relative -= np.median(relative, axis=1, keepdims=True)
    query_t = (np.linspace(box.start, box.end, 24) - times[0]) * SR / HOP
    query_f = frequency(box) * 2 ** np.linspace(-0.65, 0.65, 48) / BIN_HZ
    coords = np.meshgrid(query_t, query_f, indexing="ij")
    values = map_coordinates(relative, coords, order=1, mode="constant", cval=0)
    values = np.clip(values, 0, 25).ravel()
    values -= values.mean()
    return values / max(np.linalg.norm(values), 1e-12)


def shape_scores(pool, seeds, near, inventory, audio_root):
    # Fix the sham without examining reference associations or acoustic patches.
    replacements = {}
    for key, box in seeds.items():
        options = [other for other in seeds if other[0] != key[0] and seeds[other].kind == box.kind]
        replacements[key] = min(options, key=lambda other: (geometry_distance(box, seeds[other]), other))
    needed = set(seeds) | set(near)
    features = {}
    for rec in sorted({k[0] for k in needed}):
        with sf.SoundFile(audio_root / rec) as stream:
            assert (stream.frames, stream.samplerate, stream.channels) == (inventory[rec]["frames"], SR, 1)
            for key in sorted((k for k in needed if k[0] == rec), key=lambda k: pool[k].start):
                features[key] = patch(stream, pool[key])
    results = {}
    for key, anchor_ids in near.items():
        candidates = []
        for anchor in anchor_ids:
            weight = np.exp(-0.5 * geometry_distance(pool[key], seeds[anchor]))
            real = max(0.0, float(features[key] @ features[anchor])) * weight
            sham = max(0.0, float(features[key] @ features[replacements[anchor]])) * weight
            candidates.append((real, sham))
        results[key] = np.max(candidates, axis=0)
    write_tsv("seed_replacements.tsv", [
        dict(seed_recording=k[0], seed_id=k[1], donor_recording=v[0], donor_id=v[1])
        for k, v in sorted(replacements.items())])
    return results


def evaluate(selected, pool, refs, inventory):
    by_file = defaultdict(list)
    for key in selected:
        by_file[key[0]].append(pool[key])
    total = Counter()
    per_date = defaultdict(Counter)
    for rec in inventory:
        counts = Counter(slots=len(by_file[rec]))
        boxes = sorted(by_file[rec], key=lambda b: (b.start, b.end, int(b.key)))
        rows = np.asarray([(b.start, b.end, b.low, b.high) for b in boxes]).reshape(-1, 4)
        for label, iou, band in (("time30", 0.30, None), ("joint30", 0.30, 0.10), ("time50", 0.50, None)):
            pairs = _matching(refs[rec], rows, iou, band)
            for i, j, _ in pairs:
                counts[f"{label}_{refs[rec][i].kind}"] += 1
                counts[f"{label}_correct_type"] += refs[rec][i].kind == boxes[j].kind
        total.update(counts)
        per_date[Path(rec).name[:8]].update(counts)
    return dict(total=total, by_date=per_date)


def run(audio_root):
    inventory, refs = load_reference()
    seed_queue, seed_hash = load_queue(inventory, 2)
    medium_queue, medium_hash = load_queue(inventory, 10)
    long_queue, long_hash = load_queue(inventory, 50)
    seeds, archived, pool = map(indexed, (seed_queue, medium_queue, long_queue))
    assert seeds.keys() <= archived.keys() <= pool.keys()
    def rank(key):
        b = pool[key]
        return -b.rank_score, key[0], b.start, b.end, b.low, b.high, int(key[1])
    ordered = sorted(pool, key=rank)
    assert set(ordered[:SLOTS]) == set(archived)
    near = neighbors(pool, seed_queue, seeds, inventory)
    moved = neighbors(pool, seed_queue, seeds, inventory, shifted=True)
    scores = shape_scores(pool, seeds, near, inventory, audio_root)
    variants = dict(global_rank=[], local_rank=sorted(near, key=rank), shifted_rank=sorted(moved, key=rank))
    for i, name in enumerate(("local_shape", "sham_shape")):
        variants[name] = sorted(near, key=lambda k: (-scores[k][i], rank(k)))
    best_geometry = {k: min(geometry_distance(pool[k], seeds[a]) for a in anchors)
                     for k, anchors in near.items()}
    variants["geometry_only_posthoc"] = sorted(near, key=lambda k: (best_geometry[k], rank(k)))
    report = dict(inputs=input_digests(), queue_digests={2:seed_hash, 10:medium_hash, 50:long_hash},
                  candidate_pool=len(pool), eligible=len(near), shifted_eligible=len(moved), variants={})
    outputs = []
    for name, priority in variants.items():
        selected = set(seeds) | set(priority[:LOCAL_SLOTS])
        fill = [k for k in ordered if k not in selected][:SLOTS-len(selected)]
        selected.update(fill)
        assert len(selected) == SLOTS
        report["variants"][name] = evaluate(selected, pool, refs, inventory)
        report["variants"][name]["changed_from_archive"] = len(selected - archived.keys())
        for key in sorted(selected, key=rank):
            outputs.append(dict(variant=name, recording=key[0], candidate_id=key[1]))
    base = report["variants"]["global_rank"]["total"]
    assert (base["time30_chirp"], base["time30_trill"]) == (270, 114)
    # Condition on the saved queues. Removing a date does not reallocate its slots.
    for variant in report["variants"].values():
        baseline_dates = report["variants"]["global_rank"]["by_date"]
        compared = {}
        for date, counts in variant["by_date"].items():
            compared[date] = sum(counts.get(field, 0) - baseline_dates[date].get(field, 0)
                                 for field in ("time30_chirp", "time30_trill"))
        variant["delta_matches_by_date"] = compared
        variant["delta_omitting_each_date"] = {date: sum(compared.values()) - delta
                                               for date, delta in compared.items()}
    write_json("seed_replay.json", report)
    write_tsv("seed_replay_outputs.tsv", outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=ORIGINAL_AUDIO_ROOT)
    run(parser.parse_args().audio_root)
