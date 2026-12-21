"""Scan recordings for voices and save every event with its full path.

Each recording is scanned twice: as recorded, and with its phase coherence
scrambled. The second scan counts how often the same minutes produce a voice by
accident.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

import data
import voice

ART = data.HERE / "artifacts"
ERROR_LOG = data.HERE.parents[2] / "docs" / "error.log"


def log_error(what):
    """Append the active exception to the repository error log."""
    try:
        with ERROR_LOG.open("a") as f:
            f.write(f"\n[{datetime.datetime.now().astimezone().isoformat()}] pid={os.getpid()} {what}\n{traceback.format_exc()}")
    except OSError:
        pass


def save(path, events):
    n = [len(e["frame"]) for e in events]
    cat = lambda k, t: np.concatenate([e[k] for e in events]).astype(t) if events else np.zeros(0, t)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, score=np.array([e["score"] for e in events], np.float32),
                        offset=np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
                        frame=cat("frame", np.int32), freq=cat("freq", np.float32),
                        rate=cat("rate", np.float32), power=cat("power", np.float32))
    tmp.replace(path)


def load(path, hop_seconds=voice.Config.hop / voice.Config.sr):
    """Events as a list of dicts, in time order."""
    with np.load(path) as z:
        v = {k: z[k] for k in z.files}
    out = []
    for i, s in enumerate(v["score"]):
        a, b = v["offset"][i], v["offset"][i + 1]
        f = v["freq"][a:b]
        out.append(dict(id=i, score=float(s), frame=v["frame"][a:b], freq=f, rate=v["rate"][a:b], power=v["power"][a:b],
                        start=float(v["frame"][a] * hop_seconds), end=float(v["frame"][b - 1] * hop_seconds),
                        low=float(f.min()), high=float(f.max())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="voices")
    ap.add_argument("--floor", type=float, default=8.0)
    ap.add_argument("--only", nargs="*", help="recordings, default all of April")
    ap.add_argument("--real-only", action="store_true")
    args = ap.parse_args()
    inv = data.inventory()
    todo = args.only or [k for k in sorted(inv) if inv[k]["frames"]]
    det = voice.Voice()
    t0 = time.time()
    with ThreadPoolExecutor(3) as pool:
        waiting = [(k, pool.submit(data.read, k)) for k in todo[:3]]
        nxt = 3
        done = 0
        while waiting:
            key, job = waiting.pop(0)
            if nxt < len(todo):
                waiting.append((todo[nxt], pool.submit(data.read, todo[nxt])))
                nxt += 1
            try:
                x = job.result()
                for tag, null in (("real", None), ("null", 1))[:1 if args.real_only else 2]:
                    path = ART / args.out / tag / f"{key}.npz"
                    if not path.exists():
                        save(path, voice.detect(det, x, floor=args.floor, null=null))
            except Exception:
                log_error(f"scan {key}")
                raise
            done += 1
            print(f"[{done}/{len(todo)}] {key} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
