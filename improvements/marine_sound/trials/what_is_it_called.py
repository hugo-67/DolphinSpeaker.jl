"""What does a model call the sounds of each place? For what the checks of the training command do not show. A minute, no recording is needed.

    uv run trials/what_is_it_called.py local/models/names_v4 local/models/names_v3

Every recording is judged by a model that never heard it. The first folder is the model in question, the second one what it is compared with.
"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from marine_sound import HOME, find, gate, name as N, sources, train

count = lambda kinds: ", ".join(f"{k} {n:,}" for k, n in Counter(kinds).most_common()) or "nothing"
clock = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"


def judged(folder, recordings):
    """Every recording with what each heard line is taken for (kind) and the listed calls, by a model that never heard it."""
    models = gate.finish(train.kept(Path(folder)), recordings)
    cut = float(models[0]["cuts"][1])
    return [dict(r, kind=N.who(r["p"], cut, r["species_known"]) if len(r["p"]) else np.zeros(0, "U9"), calls=gate.listed(r, cut)) for r in gate.judged(models, recordings)]


def became(a, b):
    """For each dugong call in list a, what list b has there: the type that overlaps it in time and pitch, dugong calls first, or "nothing"."""
    for c in gate.dugongs(a["calls"]):
        there = [d["type"] for d in b["calls"] if d["start"] < c["end"] and d["end"] > c["start"] and d["low"] <= c["high"] and d["high"] >= c["low"]]
        yield "a dugong call" if any(t in N.KINDS for t in there) else there[0] if there else "nothing"


if __name__ == "__main__":
    recordings = sources.material(*sources.read(HOME / "sources.toml"), find.EAR, lambda t: None)
    new, old = (judged(f, recordings) for f in sys.argv[1:3])
    places = list(dict.fromkeys(r["source"] for r in recordings))
    of = {s: [(a, b) for a, b in zip(new, old) if a["source"] == s] for s in places}

    for s, both in of.items():
        print(f"{s}\n  listed: {count(c['type'] for a, _ in both for c in a['calls'])}\n  before: {count(c['type'] for _, b in both for c in b['calls'])}")
        print(f"  dugong calls of before are now: {count(k for a, b in both for k in became(b, a))}\n  dugong calls of now were: {count(k for a, b in both for k in became(a, b))}")

    print("\nHeard lines that are marked as whistles of an unknown dolphin:")
    for s, both in of.items():
        for a, b in both:
            for i in np.flatnonzero((a["word"] == N.DOLPHIN) & a["use"]):
                print(f"  {s}, {a['name']} {clock(a['h']['start'][i])}, {a['h']['low'][i] / 1000:.1f} to {a['h']['high'][i] / 1000:.1f} kHz: {a['kind'][i]}, before {b['kind'][i]} ("
                      + ", ".join(f"{n} {100 * p:.0f}%" for n, p in zip(a["species_known"], a["p"][i])) + ")")

    print("\nWhere dolphins are listed at the dugong site:")
    for s in (s for s in places if of[s][0][0]["home"]):
        dolphins = lambda r: int(find.other([c["type"] for c in r["calls"]]).sum()) if r["calls"] else 0
        for a, b in sorted(of[s], key=lambda q: -dolphins(q[0]))[:8]:
            print(f"  {a['name']}: {count(c['type'] for c in a['calls'])}")
