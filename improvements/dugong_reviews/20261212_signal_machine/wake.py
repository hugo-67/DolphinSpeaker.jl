"""Wake: collect the contours of voices heard on real audio, to season the next dreams.

    python wake.py heard/june_a_on_june libraries/june_a.npz

Keeps lines that scrambled audio almost never produces. No annotation is read.
"""
import argparse
import sys

import numpy as np

import describe
import hear
from scan import ART

KNOTS = 64
CUT = 1.75                                                           # mean log-odds; 0.1 per hour in scrambled April audio


def curve(e):
    """Log-frequency on an even grid, then duration in seconds."""
    f, c = describe.contour(e)
    grid = np.linspace(0, len(c) - 1, KNOTS)
    return np.append(np.interp(grid, np.arange(len(c)), np.log(c)), len(c) * describe.HOP / describe.SR)


def strong(e, cut=CUT):
    n = e["frame"][-1] - e["frame"][0] + 1
    return e["odds"].mean() * min(1, n / 8) >= cut or (e["score"] > 40 and n >= 24)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("heard")
    ap.add_argument("out")
    args = ap.parse_args()
    root = ART / args.heard / "real"
    keys = sorted(str(p.relative_to(root).with_suffix("")) for p in root.glob("*/*.npz") if ".tmp" not in p.name)
    pool = hear.pool(args.heard, "real", keys)
    rows, total = [], 0
    for ev in pool.values():
        total += len(ev)
        rows += [curve(e) for e in ev if strong(e)]
    rows = np.array(rows, np.float32)
    out = ART / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, contours=rows)
    d = rows[:, KNOTS]
    print(f"{len(rows)} of {total} lines from {len(pool)} recordings; duration {np.percentile(d, [10, 50, 90]).round(3)} s, "
          f"centre {np.exp(np.percentile(rows[:, :KNOTS].mean(1), [10, 50, 90])).round(0)} Hz")


if __name__ == "__main__":
    sys.exit(main())
