"""Regenerate sign-scrambled controls for the two *grown* April decoders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

from common import (CACHE, HERE, INV, OLD, OPEN, OUT, POOLS, SM, SPEC, SR, arrays,
                    digest, hours, parents, read, save, source_id)
import calls
import data
import decode
import ear
import hear
import voice


def null_files(pool):
    return {k: CACHE / "null" / pool / (k + ".npz") for k in sorted(INV) if INV[k]["frames"]}


def null_events(pool):
    for key, p in null_files(pool).items():
        for e in calls.group(hear.load(p)):
            if key not in OPEN or e["start"] >= SPEC["opening_seconds"]:
                yield key, e


def summarize(pool, sid):
    events = list(null_events(pool))
    keys = [k for k, _ in events]
    s = np.array([decode.confidence(e) for _, e in events])
    track = parents(pool)
    real = np.array([decode.confidence(e) for e in track["ev"]])
    arrays(OUT / "null" / f"{pool}.npz", rec=keys, start=[e["start"] for _, e in events],
           end=[e["end"] for _, e in events], score=s,
           frame=np.concatenate([e["frame"] for _, e in events]), freq=np.concatenate([e["freq"] for _, e in events]),
           offset=np.cumsum([0] + [len(e["freq"]) for _, e in events]))
    from metrics import Geometry, Ledger
    ledger = Ledger(Geometry.from_table(track))
    out = {}
    for rate in [0.1, 0.5, 2, 10]:
        n = int(rate * hours())
        if len(s) < n:
            out[str(rate)] = None
            continue
        cut = np.sort(s)[-n]
        hit = ledger.evaluate(np.flatnonzero(real >= cut))
        out[str(rate)] = dict(cut=cut, surrogate=int((s >= cut).sum()), real=hit.summary())
    save(OUT / "null" / f"{pool}.json", dict(input=sid, scans={k: digest(p) for k, p in null_files(pool).items()},
         eligible=len(events), hours=hours(), thresholds=out, real=len(real), seed=SPEC["surrogate"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", choices=POOLS)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--scan-only", action="store_true")
    a = ap.parse_args()
    manifest = read(OUT / "manifest.json")
    pool = a.pool
    tag = manifest["pool_ear"][pool]
    batch = a.batch or (3 if pool == "june_b2" else 8)
    path = OLD / "ears" / (tag + ".pt")
    assert digest(path) == manifest["ears"][tag]["sha256"]
    cfg = SPEC["surrogate"]
    sid = source_id(OUT / "manifest.json", SM / "voice.py", SM / "hear.py", SM / "decode.py",
                    SM / "ear.py", path) + f"/batch{batch}"
    folder = CACHE / "null" / pool
    stamp = folder / "settings.json"
    if stamp.exists():
        assert read(stamp)["input"] == sid
    save(stamp, dict(input=sid, pool=pool, batch=batch, settings=cfg))
    paths = null_files(pool)
    todo = [k for k, p in paths.items() if not p.exists()]
    if todo:
        net, front = ear.load(path), ear.Front()
        t0 = time.monotonic()
        with ThreadPoolExecutor(3) as readers:
            jobs = {k: readers.submit(data.read, k) for k in todo[:3]}
            for i, k in enumerate(todo):
                if i + 3 < len(todo):
                    nxt = todo[i + 3]
                    jobs[nxt] = readers.submit(data.read, nxt)
                x = jobs.pop(k).result()
                assert len(x) == INV[k]["frames"]
                w = ear.whitened(x)
                s = voice.scramble(w, SR, period=cfg["period_s"], seed=cfg["seed"])
                assert torch.equal(s.abs(), w.abs())
                del w, x
                ev = hear.hear(net, front, s, floor=cfg["floor"], batch=batch)
                hear.save(paths[k], ev, len(s) / SR)
                del s
                torch.cuda.empty_cache()
                print(f"{i+1}/{len(todo)} {k} {len(ev)} lines {(time.monotonic()-t0):.1f}s "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    assert all(p.exists() for p in paths.values()) and len(paths) == 149
    if not a.scan_only:
        summarize(pool, sid)


if __name__ == "__main__":
    main()
