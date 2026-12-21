"""Perch 2.0 embeddings of heard calls, for comparison with the physical description.

Two views of each call, both five seconds at 32 kHz with the call in the middle:
`raw` is the recording as it is, `pure` is the voice alone, rebuilt from its
contour and complex envelope (main line and second and third harmonic).

Needs onnxruntime and perch_v2_fp32.onnx (Apache-2.0, huggingface.co/tphakala/Perch-v2-Models).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np
from scipy.signal import resample_poly

import data
import describe
import ear
import table as T

MODEL = T.ART / "models" / "full" / "perch_v2_fp32.onnx"
LENGTH = 160000


def resynth(e, env, tail=0.02):
    """The call without its sea: sum of envelope times carrier on the first three harmonics, at 48 kHz."""
    f, c = describe.contour(e)
    n = len(c) * describe.HOP
    at = np.arange(n) / describe.HOP - 0.5
    freq = np.interp(at, np.arange(len(c)), c)
    phase = 2 * np.pi * np.cumsum(freq) / describe.SR
    out = np.zeros(n, np.float32)
    for k, m in enumerate((1, 2, 3)):
        a = np.interp(at, np.arange(len(c)), np.sqrt(np.maximum(np.abs(env[:, k]) ** 2 - 1.5, 0)))
        out += (a * np.sin(m * phase) * (m * freq < 0.47 * describe.SR)).astype(np.float32)
    ramp = min(n // 2, int(tail * describe.SR / 4))
    if ramp:
        w = np.sin(0.5 * np.pi * np.arange(ramp) / ramp)
        out[:ramp] *= w
        out[-ramp:] *= w[::-1]
    return out


def centred(x, rms=0.05):
    x = resample_poly(x, 2, 3).astype(np.float32)
    if len(x) > LENGTH:
        x = x[(len(x) - LENGTH) // 2:][:LENGTH]
    out = np.zeros(LENGTH, np.float32)
    a = (LENGTH - len(x)) // 2
    out[a:a + len(x)] = x
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    net = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])
    t = T.load(args.folder)
    n = len(t["ev"])
    raw, pure = np.zeros((n, 3072), np.float32), np.zeros((n, 1536), np.float32)
    rng = np.random.default_rng(0)
    t0 = time.time()
    keys = sorted(set(t["rec"]))
    with ThreadPoolExecutor(3) as pool:
        jobs = {}
        for q, key in enumerate(keys):
            for k in keys[q:q + 3]:
                if k not in jobs:
                    jobs[k] = pool.submit(data.read, k)
            x = jobs[key].result()
            jobs[key] = None
            x = x / (np.median(np.abs(x[::50])) / 0.6745 + 1e-9) * 0.01
            ids = np.flatnonzero(t["rec"] == key)
            for a in range(0, len(ids), 8):
                some = ids[a:a + 8]
                wr, wp = [], []
                for i in some:
                    e = t["ev"][i]
                    mid = int((e["start"] + e["end"]) / 2 * ear.SR)
                    lo = mid - 120000
                    seg = x[max(0, lo):lo + 240000]
                    seg = np.pad(seg, (max(0, -lo), max(0, 240000 - len(seg) - max(0, -lo))))
                    wr.append(np.clip(centred(seg), -1, 1))
                    v = resynth(e, t["env"][i].astype(np.float32))
                    v = centred(v)
                    v *= 0.15 / (np.abs(v).max() + 1e-9)
                    wp.append(v + rng.standard_normal(LENGTH).astype(np.float32) * 0.002)
                emb, spatial = net.run(["embedding", "spatial_embedding"], {"inputs": np.stack(wr)})
                raw[some] = np.concatenate((emb, spatial[:, 7:9].mean((1, 2))), 1)
                pure[some] = net.run(["embedding"], {"inputs": np.stack(wp)})[0]
            if (q + 1) % 20 == 0 or q + 1 == len(keys):
                print(f"[{q + 1}/{len(keys)}] {time.time() - t0:.0f}s", flush=True)
    np.savez(T.ART / args.folder / "perch.npz", raw=raw, pure=pure)


if __name__ == "__main__":
    sys.exit(main())
