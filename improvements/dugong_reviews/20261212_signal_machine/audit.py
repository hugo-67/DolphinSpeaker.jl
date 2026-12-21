"""Draw a blind audit of an April list, and turn the judgements into precision.

    python audit.py draw heard/june_b results/blind2       # sheets and a sealed key
    python audit.py count results/blind2                   # after writing judgements.json

judgements.json maps panel numbers to "call", "possible", "other" (a clear voice
that does not look like a dugong: flat machine line, speech) or "none".
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

import blind
import calls
import data
import decode
import hear
import name as N
import table as T

BANDS = ((0, 1233), (1233, 2467), (2467, 3453))                       # 10, 20 and 28 calls per hour
TAKE = (30, 45, 65)
CONTROLS = dict(annotated=25, scrambled=35)


def at_mark(rec, e, slack=0.25):
    return any(r["start"] < e["end"] + slack and r["end"] > e["start"] - slack for r in data.annotations().get(rec, []))


def draw(folder, out, seed=2):
    t = N.settled(T.load(folder))
    s = np.load(T.ART / folder / "named_by_sound_and_company.npy")
    order = np.argsort(-s)
    rng = np.random.default_rng(seed)
    items, frame = [], {}

    def add(i, tag):
        e = t["ev"][i]
        items.append(dict(recording=str(t["rec"][i]), start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"], tag=tag))

    for (lo, hi), n in zip(BANDS, TAKE):
        free = [i for i in order[lo:hi] if not at_mark(t["rec"][i], t["ev"][i])]
        frame[f"{lo}-{hi}"] = dict(listed=hi - lo, unannotated=len(free))
        for i in rng.choice(free, n, replace=False):
            add(i, f"{lo}-{hi}")
    for i in rng.choice([i for i in order[:BANDS[-1][1]] if t["word"][i] in data.KINDS], CONTROLS["annotated"], replace=False):
        add(i, "annotated")
    null = [(k, e) for k, v in hear.pool(folder, "null").items() for e in calls.group(v)]
    null = sorted(null, key=lambda p: -decode.confidence(p[1]))[:150]
    for j in rng.choice(len(null), CONTROLS["scrambled"], replace=False):
        k, e = null[j]
        items.append(dict(recording=k, start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"], tag="scrambled"))
    out = data.HERE / out
    blind.sheets(items, out, "sheet", seed + 100)
    (out / "frame.json").write_text(json.dumps(frame, indent=1))
    print(len(items), "panels", frame)


def count(out):
    out = data.HERE / out
    said = json.loads((out / "judgements.json").read_text())
    frame = json.loads((out / "frame.json").read_text())
    tab = defaultdict(Counter)
    for k in json.loads((out / "sheet_key.json").read_text()):
        tab[k["tag"]][said[str(k["number"])]] += 1
    for k, c in sorted(tab.items()):
        print(f"{k:12s} {dict(c)}")
    sure = maybe = total = 0.0
    result = dict(judged={k: dict(c) for k, c in tab.items()}, cumulative={})
    for band, f in frame.items():
        c = tab[band]
        n = sum(c.values())
        marked = f["listed"] - f["unannotated"]
        total += f["listed"]
        sure += marked + f["unannotated"] * c["call"] / n
        maybe += marked + f["unannotated"] * (c["call"] + c["possible"]) / n
        result["cumulative"][f"top {total:.0f}"] = dict(clear=round(sure / total, 3), clear_or_possible=round(maybe / total, 3))
        boots = []
        rng = np.random.default_rng(0)
        for _ in range(2000):                                         # sampling error of the panels judged so far
            x = 0.0
            for b, q in list(frame.items())[:len(result["cumulative"])]:
                k = sum(tab[b].values())
                x += q["listed"] - q["unannotated"] + q["unannotated"] * rng.binomial(k, tab[b]["call"] / k) / k
            boots.append(x / total)
        result["cumulative"][f"top {total:.0f}"]["clear_90_percent"] = np.percentile(boots, [5, 95]).round(3).tolist()
        print(f"top {total:.0f}: {100 * sure / total:.0f}% clear calls, {100 * maybe / total:.0f}% with possible ones")
    (out / "precision.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("draw"); a.add_argument("folder"); a.add_argument("out")
    a = sub.add_parser("count"); a.add_argument("out")
    args = ap.parse_args()
    draw(args.folder, args.out) if args.what == "draw" else count(args.out)
