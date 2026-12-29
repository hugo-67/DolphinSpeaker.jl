"""How well are marked Irrawaddy whistles heard, and what are they taken for? The start of the training command, see improvements/marine_sound/docs/PLAN.md.

    python scripts/irrawaddy.py          # seconds, reads what more_places.py heard and the Raven tables beside the two recordings

A whistle is a mark whose "Types of sound" begins with W. BP are burst pulses and barks, which the tool does not hear. Heard means a line over at least 30%
of the mark's time, within 300 Hz of its box. The marks have taught nothing so far.
"""
from collections import Counter

from common import *
from compared import like_the_tool, load
from more_places import MORE
from teach import never_heard
import find_calls2 as F2

for trip in ("Irrawaddy20230707", "Irrawaddy20230819"):
    table = next(MORE[trip].glob("*.txt"))
    with table.open(encoding="utf-8-sig", errors="replace") as f:
        marks_ = [r for r in csv.DictReader(f, delimiter="\t") if (r["Types of sound"] or "").strip().upper().startswith("W")]
    for label, names in (("model that never heard the trip", like_the_tool(never_heard("version3", trip))), ("the tool, taught with this trip", N.load(F2.NAMES))):
        got = Counter()
        for file in {r["Begin File"] for r in marks_}:
            h = load(WORK / "more" / f"{trip}__{file.rsplit('.', 1)[0]}.npz")
            calls = F2.whole(names, h, float(names["cuts"][1]))[0]
            for r in marks_:
                if r["Begin File"] == file:
                    a = float(r["File Offset (s)"])
                    b, low, high = a + float(r["End Time (s)"]) - float(r["Begin Time (s)"]), float(r["Low Freq (Hz)"]) - 300, float(r["High Freq (Hz)"]) + 300
                    on = lambda s, e, l, u: min(b, e) - max(a, s) > 0.3 * (b - a) and min(high, u) > max(low, l)
                    if not any(on(*q) for q in zip(h["start"], h["end"], h["low"], h["high"])):
                        got["not heard"] += 1
                        continue
                    types = [c["type"] for c in calls if on(c["start"], c["end"], c["low"], c["high"])]
                    got["dugong" if any(t in F2.DUGONG for t in types) else types[0] if types else "heard, not listed"] += 1
        print(f"{trip}, {label}: {len(marks_)} marked whistles, {dict(got.most_common())}")
