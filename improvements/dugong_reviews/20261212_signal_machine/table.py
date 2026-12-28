"""One row per heard call: physical description, setting, and what an annotator wrote there."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import pickle
import sys
import time

import numpy as np
import torch

import calls
import data
import describe
import ear
import hear
from scan import ART, log_error

NEAR = ("n2", "n10", "n60", "n600", "alike10", "alike60", "alike600", "gap_before", "gap_after", "beat")


def setting(ev, feats, only=None):
    """Company of each call: how many others, how similar, how regular. Self excluded. only: measure just these calls, among all."""
    n = len(ev)
    only = np.arange(n) if only is None else only
    out = np.zeros((len(only), len(NEAR)), np.float32)
    if not n:
        return out
    t = np.array([(e["start"] + e["end"]) / 2 for e in ev])
    col = {k: i for i, k in enumerate(describe.NAMES)}
    z = np.stack([feats[:, col["log_f"]] / 0.25, feats[:, col["log_dur"]] / 0.6, feats[:, col["shape1"]] / 0.08,
                  feats[:, col["shape2"]] / 0.06], 1)
    for k, i in enumerate(only):
        d = np.abs(t - t[i])
        away = d > 0.06
        for j, w in enumerate((2, 10, 60, 600)):
            out[k, j] = np.log1p((away & (d < w)).sum())
        like = np.exp(-0.5 * ((z - z[i]) ** 2).sum(1)) * away
        for j, w in enumerate((10, 60, 600)):
            out[k, 4 + j] = np.log1p((like * (d < w)).sum())
        before, after = t[(t < t[i] - 0.06)], t[(t > t[i] + 0.06)]
        a = t[i] - before.max() if len(before) else 600.0
        b = after.min() - t[i] if len(after) else 600.0
        out[k, 7], out[k, 8] = np.log(min(a, 600)), np.log(min(b, 600))
        out[k, 9] = abs(np.log(a / b))
    return out


def note(rec, ev):
    """Annotator's word for each call: kind of the row its contour runs through, or ''."""
    rows = data.annotations().get(rec, [])
    out = []
    for e in ev:
        best, word = 0.0, ""
        f, c = describe.contour(e)
        tt = f * describe.HOP / describe.SR
        for r in rows:
            if r["start"] > e["end"] or r["end"] < e["start"]:
                continue
            slack = 0.15 * (r["high"] - r["low"]) + 100
            inside = ((tt >= r["start"] - 0.02) & (tt <= r["end"] + 0.02) & (c >= r["low"] - slack) & (c <= r["high"] + slack)).mean()
            target = r["kind"] in data.KINDS
            if inside >= 0.5 and inside + target > best:
                best, word = inside + target, r["kind"]
        out.append(word)
    return out


def build(folder, keys, workers=4):
    table = dict(rec=[], ev=[], x=[], near=[], word=[], env=[])
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        jobs = {}
        for n, key in enumerate(keys):
            for k in keys[n:n + workers]:
                if k not in jobs:
                    jobs[k] = pool.submit(data.read, k)
            x = jobs[key].result()
            jobs[key] = None
            ev = calls.group(hear.load(ART / folder / "real" / f"{key}.npz"))
            if ev:
                env = describe.ride(ear.whitened(x), ev)
                torch.cuda.empty_cache()
                feats = np.stack([describe.features(e, v) for e, v in zip(ev, env)])
                table["rec"] += [key] * len(ev)
                table["ev"] += ev
                table["env"] += [np.abs(v).astype(np.float16) for v in env]
                table["x"].append(feats)
                table["near"].append(setting(ev, feats))
                table["word"] += note(key, ev)
            if (n + 1) % 25 == 0 or n + 1 == len(keys):
                print(f"[{n + 1}/{len(keys)}] {len(table['ev'])} calls {time.time() - t0:.0f}s", flush=True)
    table["x"] = np.concatenate(table["x"])
    table["near"] = np.concatenate(table["near"])
    table["rec"], table["word"] = np.array(table["rec"]), np.array(table["word"])
    return table


def load(folder):
    with (ART / folder / "table.pkl").open("rb") as f:                # written by this script
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    args = ap.parse_args()
    root = ART / args.folder / "real"
    keys = sorted(str(p.relative_to(root).with_suffix("")) for p in root.glob("*/*.npz") if ".tmp" not in p.name)
    try:
        table = build(args.folder, keys)
    except Exception:
        log_error(f"table {args.folder}")
        raise
    with (ART / args.folder / "table.pkl").open("wb") as f:
        pickle.dump(table, f)


if __name__ == "__main__":
    sys.exit(main())
