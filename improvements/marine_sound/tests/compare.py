"""Do two results folders hold the same?    uv run tests/compare.py RESULTS_A RESULTS_B

Compares the Raven tables, calls.csv, summary.csv and what is kept in heard/. The column with the type may have another name (`Type` in the old dugong tool,
`Label` here). If tables differ, it counts the entries that have no partner in the other folder: same recording, same type, overlapping in time and pitch.
"""
import csv
from pathlib import Path
import sys

import numpy as np


def raven(path):
    """A Raven table without the name of its type column."""
    head, *rows = list(csv.reader(path.open(encoding="utf-8"), delimiter="\t"))
    return [["Label" if c == "Type" else c for c in head], *rows]


def lonely(a, b):
    """Entries of a without a partner in b."""
    of = {}
    for r in b:
        of.setdefault((r["file"], r["type"]), []).append([float(r[k]) for k in ("start_s", "end_s", "low_hz", "high_hz")])
    alone = lambda r: not any(float(r["start_s"]) < e and float(r["end_s"]) > s and float(r["low_hz"]) <= hi and float(r["high_hz"]) >= lo for s, e, lo, hi in of.get((r["file"], r["type"]), ()))
    return [r for r in a if alone(r)]


def compare(a, b):
    same = True
    names = [{str(p.relative_to(d)) for p in d.rglob("*.Table.1.selections.txt") if "best_sounds" not in p.parts} for d in (a, b)]
    both = sorted(names[0] & names[1])
    unlike = [n for n in both if raven(a / n) != raven(b / n)]
    same &= not unlike and names[0] == names[1]
    print(f"Raven tables: {len(names[0])} and {len(names[1])}, {len(both) - len(unlike)} the same" + (f", different: {', '.join(unlike[:5])}" if unlike else ""))
    for name in ("calls.csv", "summary.csv"):
        x, y = ((d / name).read_text() for d in (a, b))
        same &= x == y
        print(f"{name}: {len(x.splitlines()) - 1} rows, " + ("the same" if x == y else "DIFFERENT"))
    x, y = (list(csv.DictReader((d / "calls.csv").open())) for d in (a, b))
    left, right = lonely(x, y), lonely(y, x)
    print(f"entries: {len(x)} and {len(y)}, without a partner {len(left)} and {len(right)} ({100 * (len(left) + len(right)) / max(1, len(x) + len(y)):.1f}%)")
    kept = sorted(p.relative_to(a / "heard") for p in (a / "heard").rglob("*.npz") if (b / "heard" / p.relative_to(a / "heard")).exists())
    lines, equal, off = 0, 0, {}
    for p in kept:
        with np.load(a / "heard" / p) as u, np.load(b / "heard" / p) as v:
            lines += len(u["start"])
            keys = set(u.files) | set(v.files)
            odd = [k for k in keys if k not in u.files or k not in v.files or not np.array_equal(u[k], v[k])]
            equal += not odd
            for k in odd:
                here = k in u.files and k in v.files and u[k].shape == v[k].shape and u[k].dtype.kind in "iuf"
                off[k] = max(off.get(k, 0), float(np.abs(u[k].astype(float) - v[k]).max()) if here else np.inf)
    same &= equal == len(kept)
    print(f"heard: {len(kept)} recordings in both, {lines} lines, {equal} the same to the last digit" + (f". Largest differences: {off}" if off else ""))
    print("THE SAME" if same else "NOT THE SAME")
    return same


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(0 if compare(Path(sys.argv[1]), Path(sys.argv[2])) else 1)
