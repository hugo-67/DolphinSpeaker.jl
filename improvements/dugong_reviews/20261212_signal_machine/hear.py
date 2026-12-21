"""Run a trained ear over recordings and save every voice it hears.

    python hear.py ears/june.pt heard/june              # April, as recorded and phase-scrambled

Scrambled copies keep every snap and swell of the same minutes but hold no
voice. Their event counts calibrate false alarms without labels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np
import torch

import data
import decode
import ear
import voice
from scan import ART, log_error

FIELDS = dict(frame=np.int32, freq=np.float32, odds=np.float32, slope=np.float32)


def save(path, events, seconds):
    n = [len(e["frame"]) for e in events]
    cat = {k: (np.concatenate([e[k] for e in events]).astype(t) if events else np.zeros(0, t)) for k, t in FIELDS.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, score=np.array([e["score"] for e in events], np.float32), seconds=seconds,
                        offset=np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
                        order=np.array([e["order"] for e in events], np.int32).reshape(-1, 5),
                        core=np.array([e["core"] for e in events], np.int32).reshape(-1, 2), **cat)
    tmp.replace(path)


def load(path):
    with np.load(path) as z:
        v = {k: z[k] for k in z.files}
    out = []
    for i, s in enumerate(v["score"]):
        a, b = v["offset"][i], v["offset"][i + 1]
        e = {k: v[k][a:b] for k in FIELDS}
        core = tuple(v["core"][i]) if "core" in v else (0, b - a)
        out.append(dict(e, id=i, score=float(s), order=v["order"][i], core=core, start=float((e["frame"][0] - 0.5) * decode.FRAME),
                        end=float((e["frame"][-1] + 0.5) * decode.FRAME), low=float(e["freq"].min()), high=float(e["freq"].max())))
    return out


def pool(folder, tag="real", keys=None):
    """{recording: events} for a finished scan."""
    root = ART / folder / tag
    keys = keys or [k for k, r in sorted(data.inventory().items()) if r["frames"]]
    return {k: load(root / f"{k}.npz") for k in keys if (root / f"{k}.npz").exists()}


@torch.no_grad()
def hear(net, front, w, floor=3.0, batch=12):
    logit, slope, order = ear.listen(net, front, w, batch=batch)
    return decode.decode(logit.cpu().numpy(), slope.cpu().numpy(), order.cpu().numpy(), floor=floor)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ear")
    ap.add_argument("out")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--folder", help="scan every recording of this deployment instead of April")
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--batch", type=int, default=12, help="lower it to share the GPU")
    args = ap.parse_args()
    if args.folder:
        todo = [f"{args.folder}/{p.name}" for p in sorted((data.ROOT / args.folder).glob("*.flac"))]
    else:
        inv = data.inventory()
        todo = args.only or [k for k in sorted(inv) if inv[k]["frames"]]
    net, front = ear.load(ART / args.ear), ear.Front()
    t0 = time.time()
    with ThreadPoolExecutor(4) as threads:
        waiting = [(k, threads.submit(data.read, k)) for k in todo[:4]]
        following = iter(todo[4:])
        done = 0
        while waiting:
            key, job = waiting.pop(0)
            nxt = next(following, None)
            if nxt:
                waiting.append((nxt, threads.submit(data.read, nxt)))
            try:
                x = job.result()
                if len(x) < ear.SR:
                    continue
                w = ear.whitened(x)
                for tag in ("real",) if args.no_null else ("real", "null"):
                    path = ART / args.out / tag / f"{key}.npz"
                    if not path.exists():
                        sound = w if tag == "real" else voice.scramble(w, ear.SR, period=0.0007, seed=1)
                        save(path, hear(net, front, sound, batch=args.batch), len(x) / ear.SR)
                w = sound = None                                     # whitening the next one needs the room
                torch.cuda.empty_cache()
            except Exception:
                log_error(f"hear {key}")
                raise
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f"[{done}/{len(todo)}] {key} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
