"""Spectrogram crops around heard sounds, for a test of a ViT against the measurements. Reads the repository and the drive, writes only next to itself."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle, time
import numpy as np, torch
from marine_sound import ear, hear, find, name as N, selftest, teach
from marine_sound.sound import B0, DF, FRAME, HOP, SR
from model_card import H, I, OUT
from model_card_examples import paths

T, HALF, EXTRA, SHOW = Path(__file__).parent, 144, 8, (2, 5, 6)          # 288 x 288 points: 1.54 s and 0.56 to 14 kHz. Channels: 21, 11 and 43 ms windows
d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec, where, rng, todo = d["recordings"], paths(), np.random.default_rng(0), {}


def want(i, k, role, **more):
    todo.setdefault((i, k), dict(roles=set())).update(more)
    todo[i, k]["roles"].add(role)


def some(idx, n):
    return rng.permutation(idx)[:n]


trips = {}
for i, r in enumerate(rec):
    calls = np.flatnonzero(np.isin(r["word"], N.KINDS) & r["use"]) if r["home"] else []
    for k in calls: want(i, int(k), "call")
    for k in np.flatnonzero(r["word"] == I): want(i, int(k), "irrawaddy")
    for k in np.flatnonzero(r["word"] == H): trips.setdefault(r["source"], []).append((i, int(k)))
    if not r["home"] and not r["species"]:
        for k in some(np.arange(len(r["word"])), 60): want(i, int(k), "place")
    h = r["h"]
    for a, b, low, high, verdict, weight in r["ratings"]:
        both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
        like = np.where((h["low"] <= high) & (h["high"] >= low), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
        if len(like) and like.max() >= 0.5: want(i, int(like.argmax()), "judged", verdict=float(verdict), weight=float(weight))
for v in trips.values():
    for j in rng.permutation(len(v))[:100]: want(*v[j], "humpback")
for i in {i for i, _ in todo if rec[i]["source"] == "April 2026"}:           # sounds of the site that nobody marked
    for k in some(np.flatnonzero((rec[i]["word"] == "") & rec[i]["use"]), 15): want(i, int(k), "unmarked")

jobs = {}                                                                  # recording: [(middle frame, row)]
rows = []
for (i, k), m in todo.items():
    r, h = rec[i], rec[i]["h"]
    f, y = h["frame"][h["at"][k]:h["at"][k + 1]], h["freq"][h["at"][k]:h["at"][k + 1]]
    mid, p = int(round((h["start"][k] + h["end"][k]) / 2 / FRAME)), d["predictions"][4][0][i]
    rows.append(dict(m, rec=i, line=k, source=r["source"], group=r["group"], home=r["home"], own=teach.own(r["x"][k:k + 1])[0], x=r["x"][k], p4=p["p"][k], mid=mid, col=np.asarray(f) - (mid - HALF), row=np.asarray(y, float) / DF - B0))
    jobs.setdefault(i, []).append(len(rows) - 1)
    if m["roles"] & {"call", "irrawaddy", "humpback"} or ("place" in m["roles"] and rng.random() < 0.3):      # the same place a little earlier or later, where nothing was heard
        for _ in range(40):
            t = (h["start"][k] + h["end"][k]) / 2 + rng.uniform(4, 90) * rng.choice((-1, 1))
            if 2 < t < float(h["seconds"]) - 2 and not ((h["start"] < t + 0.85) & (h["end"] > t - 0.85)).any():
                rows.append(dict(roles={"background"}, of=sorted(m["roles"]), rec=i, line=-1, source=r["source"], group=r["group"], home=r["home"], mid=int(round(t / FRAME)), col=np.zeros(0), row=np.zeros(0)))
                jobs[i].append(len(rows) - 1)
                break
print(len(rows), "crops from", len(jobs), "recordings", flush=True)
out, front, t0 = np.lib.format.open_memmap(T / "crops.npy", "w+", np.uint8, (len(rows), 3, 2 * HALF, 2 * HALF)), ear.Front("cuda"), time.time()


def cut(w, first, js):
    """w: levelled sound, first: its first frame in the recording."""
    n = (2 * HALF + 2 * EXTRA) * HOP
    for a in range(0, len(js), 24):
        part, x = js[a:a + 24], []
        for j in part:
            s = (rows[j]["mid"] - first - HALF - EXTRA) * HOP
            z = w[max(0, s):s + n]
            x.append(torch.nn.functional.pad(z, (max(0, -s), n - len(z) - max(0, -s))))
        with torch.no_grad():
            m = front(torch.stack(x))[:, SHOW, :, EXTRA:EXTRA + 2 * HALF]
        out[part] = ((m + 1) / 6 * 255).clamp(0, 255).byte().cpu().numpy()


def load(i):
    r = rec[i]
    path, channel = where[r["source"], r["name"]]
    if "Humpback" in r["source"]:                                          # huge files of which few seconds are needed
        got = []
        for j in jobs[i]:
            a = max(0.0, (rows[j]["mid"] * FRAME // hear.STEP - 1) * hear.STEP)
            got.append((selftest.sound(path, a, 3 * hear.STEP, channel), int(round(a / FRAME)), [j]))
        return i, got
    got = []
    for at, x, *_ in hear.pieces(path, channel):
        f0 = int(round(at / FRAME))
        got.append((x, f0, [j for j in jobs[i] if f0 <= rows[j]["mid"] < f0 + len(x) // HOP and "done" not in rows[j]]))
        for j in got[-1][2]: rows[j]["done"] = True
    return i, got


order = sorted(jobs, key=lambda i: str(where[rec[i]["source"], rec[i]["name"]][0]))
with ThreadPoolExecutor(3) as pool:
    waiting, n = [], 0
    it = iter(order)
    for i in it:
        waiting.append(pool.submit(load, i))
        if len(waiting) >= 5:
            for x, f0, js in waiting.pop(0).result()[1]:
                if js: cut(ear.whitened(x, "cuda"), f0, js)
            n += 1
            if n % 20 == 0: print(n, "of", len(order), f"{time.time() - t0:.0f} s", flush=True)
    for w in waiting:
        for x, f0, js in w.result()[1]:
            if js: cut(ear.whitened(x, "cuda"), f0, js)
out.flush()
pickle.dump(rows, (T / "rows.pkl").open("wb"))
from collections import Counter
print(Counter(k for r in rows for k in r["roles"]), f"{time.time() - t0:.0f} s", flush=True)
