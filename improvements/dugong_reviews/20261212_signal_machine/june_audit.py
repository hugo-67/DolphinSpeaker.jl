"""Draw the blind audit of the June list at the frozen 24/h cut. Count it with `audit.py count results/blind_june`.

Scrambled controls are the strongest detections in phase-scrambled April audio.
"""
import json

import numpy as np

import audit
import blind
import calls
import data
import decode
import hear
import june
import name as N
import table as T

frozen = json.loads(june.FROZEN.read_text())
t = N.settled(T.load(frozen["june"]))
s = np.load(T.ART / frozen["june"] / "exam.npz")["score"]
truth, _ = june.labels()
order = np.argsort(-s)
ends = [int((s >= frozen["cuts"][k]).sum()) for k in ("10/h", "24/h")]
rng = np.random.default_rng(11)


def at_mark(i):
    e = t["ev"][i]
    return any(a < e["end"] + 0.25 and b > e["start"] - 0.25 for a, b in truth.get(t["rec"][i], ([],))[0])


def item(rec, e, tag):
    return dict(recording=str(rec), start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"], tag=tag)


items, frame = [], {}
for lo, hi, n in ((0, ends[0], 40), (ends[0], ends[1], 70)):
    free = [i for i in order[lo:hi] if not at_mark(i)]
    frame[f"{lo}-{hi}"] = dict(listed=hi - lo, unannotated=len(free))
    items += [item(t["rec"][i], t["ev"][i], f"{lo}-{hi}") for i in rng.choice(free, min(n, len(free)), replace=False)]
items += [item(t["rec"][i], t["ev"][i], "annotated") for i in rng.choice([i for i in order[:ends[1]] if at_mark(i)], 20, replace=False)]
null = sorted(((k, e) for k, v in hear.pool("heard/june_b2", "null").items() for e in calls.group(v)), key=lambda p: -decode.confidence(p[1]))[:150]
items += [item(*null[j], "scrambled") for j in rng.choice(150, 30, replace=False)]
out = data.HERE / "results" / "blind_june"
blind.sheets(items, out, "sheet", 111)
(out / "frame.json").write_text(json.dumps(frame, indent=1))
print(len(items), frame)
