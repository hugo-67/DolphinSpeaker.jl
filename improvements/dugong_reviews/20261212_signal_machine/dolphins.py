"""The same ear on another species: humpback dolphin whistles, another recorder, another sea.

    python dolphins.py ears/june_b.pt

SoundTrap audio at 384 kHz is reduced to 96 kHz and played at half speed, which
moves the ear's range to 1.1-28 kHz. Nothing is retrained. The annotators typed
each whistle by the shape of its contour, so shape naming can be tested too.
"""
import argparse
from collections import Counter
import csv
import json
import pickle
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

import calls
import data
import describe
import ear
import hear
import voice
from score import match

ROOT = data.ROOT.parents[1] / "SoundTrap - PAM & towed" / "Indo-Pacific humpback dolphins"
SETS = {"Sc1": "22052024 - Sc1/7003.240522135332.Table.1.selections_Sc1.txt",
        "Sc6": "14052024 - Sc6/7003.240514151859.Table.1.selections_Sc6.txt"}
SHAPES = ("concave", "upsweep", "downsweep", "sine", "constant", "convex")
SLOW = 2.0                                                           # half speed


def marks():
    """{(set, file): rows}. `shape` is one of SHAPES, 'whistle' for other whistles, or 'other' for barks, quacks, clicks."""
    out = {}
    for name, table in SETS.items():
        with (ROOT / table).open(encoding="utf-8-sig", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                word = r["Notes"].strip().lower()
                shape = next((s for s in SHAPES if word.startswith(s)), "whistle" if "whistle" in word else "other")
                a = float(r["File Offset (s)"])
                b = a + float(r["End Time (s)"]) - float(r["Begin Time (s)"])
                out.setdefault((name, r["Begin File"]), []).append(
                    dict(start=a, end=b, low=float(r["Low Freq (Hz)"]), high=float(r["High Freq (Hz)"]), shape=shape, word=word))
    return out


def slowed(path):
    """Mono float32 at 96 kHz, to be treated as 48 kHz."""
    parts = []
    with sf.SoundFile(path) as f:
        assert f.samplerate == 384000
        edge = 384000
        block = 60 * 384000
        at = 0
        while at < f.frames:
            lo = max(0, at - edge)
            f.seek(lo)
            x = f.read(min(block + edge + at - lo, f.frames - lo), dtype="float32", always_2d=True)[:, 0]
            y = resample_poly(x, 1, 4)
            a = (at - lo) // 4
            parts.append(y[a:a + min(block, f.frames - at) // 4])
            at += block
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ear")
    args = ap.parse_args()
    net, front = ear.load(hear.ART / args.ear), ear.Front()
    out = hear.ART / "dolphins" / args.ear.split("/")[-1][:-3]
    out.mkdir(parents=True, exist_ok=True)
    rows, seconds = dict(key=[], ev=[], x=[], shape=[]), 0.0
    quiet, total = [], Counter()
    results = {}
    for (name, file), refs in sorted(marks().items()):
        x = slowed(ROOT / SETS[name].split("/")[0] / file)
        seconds += len(x) / 96000
        size = 900 * 96000                                            # quarter-hour pieces
        for a in range(0, len(x), size):
            piece = x[a:a + size + 4 * 96000]
            if len(piece) < 96000:
                continue
            w = ear.whitened(piece)
            ev = calls.group(hear.hear(net, front, w))
            env = describe.ride(w, ev) if ev else []
            for e, v in zip(ev, env):
                t0, t1 = a / 96000 + e["start"] / SLOW, a / 96000 + e["end"] / SLOW
                if t0 >= (a + size) / 96000:
                    continue
                rows["key"].append((name, file))
                rows["ev"].append(dict(e, start=t0, end=t1, low=e["low"] * SLOW, high=e["high"] * SLOW))
                rows["x"].append(describe.features(e, v))
            quiet += [limits_brief(e) for e in calls.group(hear.hear(net, front, voice.scramble(w, ear.SR, period=0.0007, seed=3)))]
        print(name, file, len(refs), "marks;", sum(k == (name, file) for k in rows["key"]), "heard", flush=True)
    rows["x"] = np.array(rows["x"])
    score = np.array([limits_brief(e) for e in rows["ev"]])
    keys = np.array(["/".join(k) for k in rows["key"]])
    span = np.array([(e["start"], e["end"]) for e in rows["ev"]])
    rows["shape"] = np.full(len(keys), "", object)
    hours = seconds / 3600
    quiet = np.sort(quiet)[::-1]
    truth = marks()
    n_whistle = sum(r["shape"] != "other" for v in truth.values() for r in v)
    results["hours"], results["whistles"], results["heard"], results["scrambled"] = round(hours, 2), n_whistle, len(keys), len(quiet)
    for cut_name, cut in (("every event", -np.inf), ("scrambled 10/h", quiet[int(10 * hours)] if len(quiet) > 10 * hours else -np.inf),
                          ("scrambled 1/h", quiet[int(hours)] if len(quiet) > hours else -np.inf)):
        hit, all_ = Counter(), Counter()
        matched = 0
        for (name, file), refs in truth.items():
            ids = np.flatnonzero((keys == f"{name}/{file}") & (score >= cut))
            got = match(np.array([(r["start"], r["end"]) for r in refs]), span[ids], 0.3) if len(ids) else []
            for r in refs:
                all_[r["shape"]] += 1
            for i, j, _ in got:
                hit[refs[i]["shape"]] += 1
                matched += 1
                rows["shape"][ids[j]] = refs[i]["shape"] if cut == -np.inf else rows["shape"][ids[j]]
        w = sum(hit[s] for s in hit if s != "other")
        results[cut_name] = dict(cut=float(cut), events=int((score >= cut).sum()), per_hour=round(float((score >= cut).sum() / hours)),
                                 whistles_matched=w, recall=round(w / n_whistle, 3), by_shape={s: [hit[s], all_[s]] for s in all_})
        print(cut_name, results[cut_name], flush=True)
    with (out / "table.pkl").open("wb") as f:
        pickle.dump(dict(rows, score=score, keys=keys), f)
    (data.HERE / "results" / f"dolphins_{out.name}.json").write_text(json.dumps(results, indent=1))


def limits_brief(e):
    n = e["frame"][-1] - e["frame"][0] + 1
    return float(e["odds"].mean() * min(1, n / 8))


if __name__ == "__main__":
    sys.exit(main())
