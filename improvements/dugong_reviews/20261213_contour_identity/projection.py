"""Recompute the acoustic-company envelope and 31 measurements on each new grown parent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import soundfile as sf

from common import (AC, CACHE, HERE, INV, OUT, POOLS, SR, arrays, by_file, digest, load,
                    parents, read, save, source_id)
import data
import envelope
import partition as P


def line(i, event, energy):
    t = event["frame"] - event["frame"][0]
    grid = np.arange(t[-1]+1)
    f = np.interp(grid, t, event["freq"])
    observed = np.zeros(len(grid), bool)
    observed[t] = True
    odds = np.full(len(grid), -1.5)
    odds[t] = event["odds"]
    extra = np.log(max(1., event["score"]/max(event["line_score"], 1e-6)))
    assert len(energy) == len(f)
    return P.Line(i, float(event["start"]), f, odds, observed, energy, event["lines"], event["harmonic"], extra)


def measure(item):
    key, token, cases = item
    dest = CACHE / "projection" / (key+".npz")
    try:
        if dest.exists():
            d = load(dest)
            if d["token"].item() == token:
                return d
        ordered = sorted(cases, key=lambda v: v[2]["start"])
        with sf.SoundFile(data.ROOT / key) as audio:
            assert audio.samplerate == SR and audio.channels == 1 and audio.frames == INV[key]["frames"]
            z = [envelope.track(audio, e) for p, i, e in ordered]
        d = dict(token=np.array(token), rows=np.array([(p,i) for p,i,e in ordered], int),
                 energy=np.concatenate(z), offset=np.cumsum([0, *map(len, z)]))
        arrays(dest, **d)
        return d
    except Exception as exc:
        from run import incident
        incident(f"demodulation {key}", exc)
        raise


def energy_rows(pool, t):
    path = OUT / "projection" / (pool+".npz")
    meta = read(path.with_suffix(".json"))
    assert digest(path) == meta["output"] and digest(OUT/"tracks"/(pool+".npz")) == meta["tracks"]
    z = load(path)
    # The projection is calculated before applying any exposure mask.
    idx = {k: i for i,k in enumerate(z["pid"])}
    rows = np.array([idx[k] for k in t["pid"]])
    energy = [z["energy"][z["offset"][i]:z["offset"][i+1]] for i in rows]
    return energy, z["local31"][rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tracks = [OUT / "tracks" / (p+".npz") for p in POOLS]
    token = source_id(*tracks, AC/"envelope.py", AC/"partition.py", HERE/"projection.py")
    tables = [parents(pool, True) for pool in POOLS]
    cases = {}
    for p, t in enumerate(tables):
        for i, (k,e) in enumerate(zip(t["rec"], t["ev"])):
            cases.setdefault(str(k), []).append((p,i,e))
    jobs = [(k, token, v) for k,v in sorted(cases.items())]
    out = [[None]*len(t["ev"]) for t in tables]
    t0 = time.monotonic()
    with ThreadPoolExecutor(a.workers) as workers:
        for j, d in enumerate(workers.map(measure, jobs)):
            for (p,i), lo, hi in zip(d["rows"], d["offset"][:-1], d["offset"][1:], strict=True):
                assert out[p][i] is None
                out[p][i] = d["energy"][lo:hi]
            if (j+1) % 10 == 0:
                print(f"{j+1}/{len(jobs)} {time.monotonic()-t0:.1f}s", flush=True)
    for p, pool in enumerate(POOLS):
        t, rows = tables[p], out[p]
        feats = []
        for i, e in enumerate(t["ev"]):
            u = line(i, e, rows[i])
            feats.append(P.own(u, 0, u.length, 1))
        vals = np.array(feats)
        assert vals.shape == (len(rows), 31) and np.isfinite(vals).all()
        path = OUT / "projection" / (pool+".npz")
        arrays(path, pid=t["pid"], energy=np.concatenate(rows), local31=vals,
               offset=np.cumsum([0,*map(len,rows)]))
        save(path.with_suffix(".json"), dict(input=token, tracks=digest(tracks[p]), output=digest(path),
             count=len(rows), source_files=len(by_file(t["rec"])), columns=["snr_db","level_db","fraction","phase_rad"]))
        print(pool, len(rows), "raw projections", flush=True)


if __name__ == "__main__":
    main()
