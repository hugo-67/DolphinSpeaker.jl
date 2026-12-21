"""Local proposals, context from detector alerts, and independent waveform company."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
from scipy.special import logit
from numba import njit

from company import ROLES
from listen import ARCHIVE, CACHE, HERE, OUT, SR, cache_path, digest, read, save
from name_words import code_path

sys.path.insert(0, str(HERE.parents[1] / "dugong_paired_source_20261212"))
from project import ASSEMBLY, proposals
from recount_archive import Saved, acoustic_groups, extents
from cache import cached_path

LOCAL = ["log_duration", "log_frequency", "octaves", "cnn", "long_head", "type",
         "acoustic", "event", "trace", "mined", "lower_event", "lower_trace", "consensus"]
MARKS = ["top", "second", "total", "similar_pitch", "same_shape", "before_after", "clutter", "nearest"]
SOUNDS = ["pair", "pair_peak", "chirp", "trill", "chirp_peak", "trill_peak",
          "oscillator", "transient", "near_frequency", "clan"]
WINDOWS = (5, 30)
GUARD = .35


def role_map():
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    reserved = set()
    seen = Counter()
    for key in sorted(inventory):
        day = key.split("/")[-1][:8]
        if seen[day] % 3 == 0:
            reserved.add(key)
        seen[day] += 1
    return {g: {k: "held" if r["group"] == g else "cut" if k in reserved else "overlay"
                for k, r in inventory.items() if r["group"] in (g, v["calibration"])}
            for g, v in ROLES.items()}


def inputs(group, key, info):
    saved = Saved(ARCHIVE, group, info["group"], key)
    raw, reduced, boxes = proposals(ROLES[group]["fit"], info["group"], key, stages=True)
    lower = reduced[reduced[:, 4] >= .05]
    high = lower[:, 4] >= .075
    np.testing.assert_array_equal(lower[high], boxes)
    src = dict(proposals=digest(saved.proposal))
    scores = {}
    for floor, candidate in ((.075, boxes), (.05, lower)):
        root = ARCHIVE / "verifiers/box-only" / f"floor-{floor}" / group
        path = root / "scores" / info["group"] / f"{key}.npz"
        meta = read(path.with_suffix(".receipt.json"))
        assert meta["recording"] == info and meta["admission_floor"] == floor
        assert meta["proposal_sha256"] == src["proposals"]
        assert meta["model_manifest_sha256"] == digest(root / "models.json")
        with np.load(path) as z:
            np.testing.assert_array_equal(z["cnn"], candidate[:, 4])
            scores[floor] = {name: z[name] for name in z.files}
        src[str(floor)] = digest(path)
    weak, main = scores[.05], scores[.075]
    path = cached_path(ASSEMBLY, saved)
    meta = read(path.with_suffix(".json"))
    assert meta["recording"] == info and meta["arrays_sha256"] == digest(path)
    assert meta["proposal_sha256"] == src["proposals"]
    src["assembly"] = meta["arrays_sha256"]
    with np.load(path) as z:
        tracks, paths = z["summary"], z["tracks"]
    boxes[:, 5] = main["type_trace_mined"]
    rank = np.lexsort((np.arange(len(boxes)), -main["trace_mined"]))
    rep = acoustic_groups(boxes, rank, paths, tracks)
    chosen = np.flatnonzero(rep == np.arange(len(rep)))
    strong = extents(boxes, rep, paths, tracks, info["frames"])[chosen]
    lower[:, 5] = weak["type_trace"]
    rows = np.concatenate([strong, lower[~high]])
    ids = np.r_[np.flatnonzero(high)[chosen], np.flatnonzero(~high)]
    duration = rows[:, 1] - rows[:, 0]
    freq = rows[:, 2:4].mean(1)
    def logits(value):
        return logit(np.clip(value.astype(float), 1e-7, 1-1e-7))
    def both(name):
        backoff = "trace" if name == "trace_mined" else name
        return logits(np.r_[main[name][chosen], weak[backoff][~high]])
    a, e, t, m = [both(name) for name in ("acoustic", "event", "trace", "trace_mined")]
    le, lt = [logits(weak[name][ids]) for name in ("event", "trace")]
    consensus = (e + t + m + le + lt) / 5
    local = np.column_stack([np.log(duration), np.log2(freq), np.log2(rows[:, 3]/rows[:, 2]),
                             logits(rows[:, 4]), rows[:, 7], rows[:, 5], a, e, t, m, le, lt, consensus])
    assert np.isfinite(local).all()
    return rows, ids, local.astype(np.float32), len(chosen), src


@njit(cache=True)
def marks(rows, local, strong, seconds, shifted):
    """Evidence from separated neighbors. Charge at most one mark per half second."""
    out = np.zeros((len(rows), 16), np.float32)
    centers = (rows[:, 0] + rows[:, 1]) / 2
    times = centers[:strong].copy()
    if shifted:
        times = (times + .37 * seconds) % seconds
    ordered = np.argsort(times)
    sorted_t = times[ordered]
    for i in range(len(rows)):
        mid = centers[i]
        for window in range(2):
            width = 5 if window == 0 else 30
            lo = np.searchsorted(sorted_t, mid-width)
            hi = np.searchsorted(sorted_t, mid+width)
            top, second, before, after = 0., 0., 0., 0.
            near_pitch, near_shape, total, clutter = 0., 0., 0., 0.
            dist = 0.
            last_bin, in_bin = -1, 0.
            for q in range(lo, hi):
                j = ordered[q]
                if i == j:
                    continue
                dt = times[j] - mid
                gap = abs(dt) - .5 * ((rows[i, 1]-rows[i, 0]) + (rows[j, 1]-rows[j, 0]))
                if gap < GUARD:
                    continue
                # Smooth salience from the five fixed verifier logits.
                value = 1 / (1 + np.exp(-local[j, -1] / 2))
                cell = int(times[j] * 2)
                if cell != last_bin:
                    total += in_bin
                    in_bin, last_bin = 0., cell
                in_bin = max(in_bin, value)
                if value > top:
                    second, top = top, value
                else:
                    second = max(second, value)
                df = (local[j, 1] - local[i, 1]) / .5
                dl = (local[j, 0] - local[i, 0]) / .8
                near_pitch = max(near_pitch, value*np.exp(-.5*df*df))
                near_shape = max(near_shape, value*np.exp(-.5*(df*df+dl*dl)))
                clutter += 1
                dist = max(dist, value / (1+gap))
                if dt < 0:
                    before = max(before, value)
                else:
                    after = max(after, value)
            base = window * 8
            out[i, base] = top
            out[i, base+1] = second
            out[i, base+2] = np.log1p(total + in_bin)
            out[i, base+3] = near_pitch
            out[i, base+4] = near_shape
            out[i, base+5] = min(before, after)
            out[i, base+6] = np.log1p(clutter)
            out[i, base+7] = dist
    return out


@njit(cache=True)
def company(rows, words, codes, logits, odds, clans, shifted):
    out = np.zeros((len(rows), 20), np.float32)
    n = len(codes)
    for i in range(len(rows)):
        a, b = rows[i, 0], rows[i, 1]
        query = codes[min(n-1, int((a+b)*5))]
        freq = (rows[i, 2] + rows[i, 3]) * .5
        for window in range(2):
            width = 50 if window == 0 else 300
            stride = 1 if window == 0 else 4
            peak, chirp, trill, peak_c, peak_t = 0., 0., 0., 0., 0.
            tone, pulse, aligned, related, pair, count = 0., 0., 0., 0., 0., 0.
            for side in range(2):
                edge = int(np.floor((a-GUARD)*10))-1 if not side else int(np.ceil((b+GUARD)*10))
                for d in range(0, width, stride):
                    j = edge-d if not side else edge+d
                    if j < 0 or j >= n:
                        continue
                    if shifted:
                        j = (j + int(.37*n)) % n
                    partner = codes[j]
                    affinity = odds[query, partner]
                    pair += affinity
                    peak = max(peak, affinity)
                    related += clans[query] == clans[partner]
                    c = 1 / (1 + np.exp(-logits[j, 0]))
                    t = 1 / (1 + np.exp(-logits[j, 1]))
                    chirp += c
                    trill += t
                    peak_c = max(peak_c, c)
                    peak_t = max(peak_t, t)
                    tone += words[j, 2] >= 12
                    pulse += words[j, 5] >= 16
                    if abs(words[j, 0] - freq) < .25*freq:
                        aligned += max(c, t)
                    count += 1
            base = window * 10
            count = max(count, 1.)
            out[i, base] = pair / count
            out[i, base+1] = peak
            out[i, base+2] = chirp / count
            out[i, base+3] = trill / count
            out[i, base+4] = peak_c
            out[i, base+5] = peak_t
            out[i, base+6] = tone / count
            out[i, base+7] = pulse / count
            out[i, base+8] = aligned / count
            out[i, base+9] = related / count
    return out


def cache_file(group, key):
    return CACHE / "events" / group / (key + ".npz")


def process(job):
    group, key, info = job
    rows, ids, local, strong, src = inputs(group, key, info)
    parts = dict(boxes=rows, ids=ids, local=local, strong=strong)
    if len(rows):
        path = code_path(group, key)
        with np.load(OUT / f"dictionary_{group}.npz") as data:
            odds, clans = data["odds"], data["community"]
        with np.load(path) as data:
            codes = data["codes"]
        logits = np.load(path.with_suffix(".scores.npy"))
        words = np.load(cache_path(key))[:, :6].astype(np.float32)
        for shifted in (False, True):
            suffix = "_shift" if shifted else ""
            parts["marks"+suffix] = marks(rows, local, strong, info["frames"]/SR, shifted)
            parts["company"+suffix] = company(rows, words, codes, logits, odds, clans, shifted)
    else:
        for suffix in ("", "_shift"):
            parts["marks"+suffix] = np.zeros((0, 16), dtype=np.float32)
            parts["company"+suffix] = np.zeros((0, 20), dtype=np.float32)
    path = cache_file(group, key)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **parts)
    temp.replace(path)
    return dict(group=group, key=key, strong=strong, wide=len(rows), sources=src, output=digest(path))


def main():
    role = role_map()
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    jobs = [(g, k, inventory[k]) for g, by_file in role.items() for k in by_file]
    first = process(jobs[0])
    results = [first]
    with ProcessPoolExecutor(5) as pool:
        for i, result in enumerate(pool.map(process, jobs[1:]), 2):
            results.append(result)
            if i % 50 == 0:
                print(i, "of", len(jobs), flush=True)
    save(OUT / "candidates.json", dict(roles=role, files=results, local=LOCAL, marks=MARKS, sounds=SOUNDS))


if __name__ == "__main__":
    main()
