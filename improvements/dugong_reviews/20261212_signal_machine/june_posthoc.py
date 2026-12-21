"""After the fact: the June list without the first ten minutes and the retrieval at the end.

Found by looking at the audit, so this is a suggestion to test on new audio, not a result of the exam.
"""
import json

import numpy as np

import data
import june
import name as N
import table as T

FIRST, LAST = "D1_180626/20260618_080058.flac", "D1_180626/20260622_100000.flac"
handled = lambda r, a: (r == FIRST and a < 600) or (r == LAST and a >= 1500)
f = json.loads(june.FROZEN.read_text())
t = N.settled(T.load(f["june"]))
s = np.load(T.ART / f["june"] / "exam.npz")["score"]
truth, hours = june.labels()
said = json.loads((data.HERE / "results/blind_june/judgements.json").read_text())
key = json.loads((data.HERE / "results/blind_june/sheet_key.json").read_text())
n = sure = maybe = 0.0
cuts = [np.inf, f["cuts"]["10/h"], f["cuts"]["24/h"]]
for band, hi, lo in zip(("0-251", "251-923"), cuts, cuts[1:]):
    ids = [i for i in np.flatnonzero((s >= lo) & (s < hi)) if not handled(t["rec"][i], t["ev"][i]["start"])]
    free = [i for i in ids if not any(a < t["ev"][i]["end"] + 0.25 and b > t["ev"][i]["start"] - 0.25 for a, b in truth.get(t["rec"][i], ([],))[0])]
    p = [said[str(k["number"])] for k in key if k["tag"] == band and not handled(k["recording"], k["start"])]
    n += len(ids)
    sure += len(ids) - len(free) + len(free) * p.count("call") / len(p)
    maybe += len(ids) - len(free) + len(free) * (p.count("call") + p.count("possible")) / len(p)
lost = sum(handled(r, a) for r, v in truth.items() for a in v[0][:, 0])
out = dict(listed=int(n), per_hour=round(n / hours, 1), clear=round(sure / n, 3), clear_or_possible=round(maybe / n, 3), annotated_calls_removed=int(lost))
(data.HERE / "results/june_posthoc.json").write_text(json.dumps(out, indent=1))
print(out)
