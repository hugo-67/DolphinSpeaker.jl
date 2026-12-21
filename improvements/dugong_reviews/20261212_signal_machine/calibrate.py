"""How far can the AI reader be trusted? Calibrated on a recording vetted by a person.

    python calibrate.py draw       # vetted detections of one recording, shuffled with scrambled controls
    python calibrate.py count      # after writing results/blind_calibration/judgements.json

The reader judges the same kind of close-up as in the audits without knowing
which is which. That gives two rates per score band: how often a call the
person confirmed looks "clear" (T), and how often scrambled noise does (F).

Fixed before the key was opened: in each band of the April list the share of
real calls among unannotated detections is (A - F) / (T - F), clipped to 0..1,
where A is the share the reader called clear in the earlier audit. Detections
at an annotation count as calls. Intervals resample every count.

It assumes that a real call elsewhere in the same score band is as easy to see
as one in the vetted recording. `count` prints the signal levels to check that.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json

import numpy as np

import blind
import calls
import data
import decode
import hear
import describe
import name as N
import table as T

REC, FOLDER = "D1_120426/20260414_050000.flac", "heard/june_b2"
VETTED = data.HERE / "results" / "review" / "20260414_050000.Table.1.selections(abel).txt"
OUT = data.HERE / "results" / "blind_calibration"
BANDS = ((0, 1233), (1233, 2467), (2467, 3453))


def ranks():
    t = N.settled(T.load(FOLDER))
    s = np.load(T.ART / FOLDER / "named_by_sound_and_company.npy")
    rank = np.empty(len(s), int)
    rank[np.argsort(-s)] = np.arange(len(s))
    return t, rank


def notes(t):
    """{index of a heard call: the person's note}. Two detections may begin together, so both ends must match."""
    at = {}
    for i in np.flatnonzero(t["rec"] == REC):
        e = t["ev"][i]
        at[round(max(0, e["start"] - 0.01), 4), round(e["end"] + 0.01, 4)] = i
    with VETTED.open(encoding="utf-8-sig", newline="") as f:
        return {at[round(float(r["Begin Time (s)"]), 4), round(float(r["End Time (s)"]), 4)]: r["Notes"].strip()
                for r in csv.DictReader(f, delimiter="\t")}


def draw(seed=5, controls=61):
    t, rank = ranks()
    items = []
    for i, note in notes(t).items():
        e = t["ev"][i]
        items.append(dict(recording=REC, start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"],
                          tag="uncertain" if note == "?" else "confirmed", rank=int(rank[i])))
    null = [(k, e) for k, v in hear.pool(FOLDER, "null").items() for e in calls.group(v)]
    null = sorted(null, key=lambda p: -decode.confidence(p[1]))[:150]
    for j in np.random.default_rng(seed).choice(len(null), controls, replace=False):
        k, e = null[j]
        items.append(dict(recording=k, start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"], tag="scrambled", rank=-1))
    blind.sheets(items, OUT, "sheet", seed + 900)
    print(Counter(i["tag"] for i in items))


def count():
    key = json.loads((OUT / "sheet_key.json").read_text())
    said = json.loads((OUT / "judgements.json").read_text())
    tab = defaultdict(Counter)
    for k in key:
        band = "" if k["tag"] == "scrambled" else next(f" {lo}-{hi}" for lo, hi in BANDS if lo <= k["rank"] < hi)
        tab[k["tag"] + band][said[str(k["number"])]] += 1
    for k in sorted(tab):
        print(f"{k:22s}", dict(tab[k]))
    noise = tab["scrambled"]
    for old in ("blind1", "blind2", "blind3", "blind_june"):              # every scrambled control ever read
        o = json.loads((data.HERE / "results" / old / "judgements.json").read_text())
        for k in json.loads((data.HERE / "results" / old / ("key.json" if old == "blind1" else "sheet_key.json")).read_text()):
            if k["tag"] == "scrambled":
                noise = noise + Counter([o[str(k["number"])]])
    audit = json.loads((data.HERE / "results" / "blind3" / "precision.json").read_text())["judged"]
    frame = json.loads((data.HERE / "results" / "blind3" / "frame.json").read_text())
    nf, cf = sum(noise.values()), noise["call"]
    print(f"scrambled controls read in all audits: {nf}, called clear {cf}")
    rng = np.random.default_rng(0)
    out, total, best, draws = dict(noise_clear=[cf, nf], bands={}, cumulative={}), 0, 0.0, np.zeros(4000)
    for band in frame:
        a, v = Counter(audit[band]), tab[f"confirmed {band}"]
        na, nv = sum(a.values()), sum(v.values())
        share = lambda A, T_, F: np.clip((A - F) / np.maximum(T_ - F, 1e-6), 0, 1)
        p = float(share(a["call"] / na, v["call"] / nv, cf / nf))
        d = share(rng.beta(a["call"] + 0.5, na - a["call"] + 0.5, 4000), rng.beta(v["call"] + 0.5, nv - v["call"] + 0.5, 4000),
                  rng.beta(cf + 0.5, nf - cf + 0.5, 4000))
        f = frame[band]
        marked = f["listed"] - f["unannotated"]
        total += f["listed"]
        best += marked + p * f["unannotated"]
        draws += marked + d * f["unannotated"]
        out["bands"][band] = dict(reader_clear=round(a["call"] / na, 3), clear_when_confirmed=round(v["call"] / nv, 3), confirmed=nv,
                                  real_share=round(p, 3), real_share_90=np.percentile(d, [5, 95]).round(3).tolist())
        out["cumulative"][f"top {total}"] = dict(precision=round(best / total, 3), interval_90=(np.percentile(draws, [5, 95]) / total).round(3).tolist())
        print(band, out["bands"][band], "->", out["cumulative"][f"top {total}"])
    # is a call in the vetted recording as easy to see as one elsewhere?
    t, rank = ranks()
    mine = notes(t)
    col = {n: describe.NAMES.index(n) for n in ("mean_db", "peak_db", "log_dur", "odds_mean")}
    free = t["word"] == ""
    for lo, hi in BANDS:
        here = [i for i in mine if lo <= rank[i] < hi and mine[i] != "?"]
        there = np.flatnonzero(free & (rank >= lo) & (rank < hi) & (t["rec"] != REC))
        print(f"rank {lo}-{hi}", "  ".join(f"{n}: here {np.median(t['x'][here, c]):.1f}, elsewhere {np.median(t['x'][there, c]):.1f}" for n, c in col.items()))
    (OUT / "calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("draw", "count"))
    draw() if ap.parse_args().what == "draw" else count()
