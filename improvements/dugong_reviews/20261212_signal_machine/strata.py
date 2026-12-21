"""Who gets found? Isolated, faint and high calls, and every April date, at one list length.

    python strata.py heard/june_b2 28
"""
from collections import defaultdict
import json
import sys

import numpy as np

import data
import evaluate as E
import name as N
import score as S
import table as T


def main():
    folder, rate = sys.argv[1], float(sys.argv[2])
    t = N.settled(T.load(folder))
    through = E.reach(t)
    refs = data.references()
    out = {}
    for label in ("named_by_sound", "named_by_sound_and_company"):
        s = np.load(T.ART / folder / f"{label}.npy")
        cut = np.sort(s)[::-1][int(rate * S.HOURS) - 1]
        _, _, ids = S.hits(N.ranked(t, s), cut)
        got = {(r, i) for r, i, _ in ids} | {k for k, v in through.items() if s[v].max() >= cut}
        tally = defaultdict(lambda: [0, 0])
        for rec, rows in refs.items():
            mid = np.array([(r["start"] + r["end"]) / 2 for r in rows])
            for i, r in enumerate(rows):
                groups = ["all", r["kind"], "April " + str(int(rec[16:18]))]
                groups += ["isolated (none within 10 s)"] * bool((np.abs(mid - mid[i]) < 10).sum() == 1)
                groups += ["faint"] * r["faint"] + ["above 8 kHz"] * ((r["low"] + r["high"]) / 2 >= 8000)
                for g in groups:
                    tally[g][1] += 1
                    tally[g][0] += (rec, i) in got
        out[label] = {k: dict(found=v[0], of=v[1]) for k, v in sorted(tally.items())}
        print(label, "  ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(tally.items())))
    (data.HERE / "results" / f"strata_{folder.replace('/', '_')}_{rate:.0f}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
