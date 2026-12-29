"""What does listening a second time with 12 dB more noise bring in?    uv run trials/next_moves/second_listening.py    # three minutes. Needs the drive"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, torch

sys.path.insert(0, str(HOME / "trials"))
from marine_sound import ear, find, hear, name as N
from marine_sound.sound import SR
from model_card import OUT, H, I
from model_card_examples import paths

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
where = paths()
net, front = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE)
torch.manual_seed(0)
pick = [
    ("April 2026", "20260411_020000"),
    ("April 2026", "20260412_150000"),
    ("June 2026", "20260619_020000"),
    ("Langkawi 2025", "20250504_130000"),
    ("Langkawi 2021", "H5_20211024_040000"),
    ("Humpback 2023-02-07", "0207_150754"),
    ("Humpback 2024-05-22", "7003.240522143833"),
    ("Irrawaddy 2023-08-19", "0819_124534"),
]
for s, n in pick:
    r = next(r for r in rec if r["source"] == s and r["name"].endswith(n))
    p, c = where[s, r["name"]]
    h = r["h"]
    new = []
    tot = 0
    for at, x, *_ in hear.pieces(p, c):
        w = ear.whitened(x, ear.DEVICE)
        k = (10**1.2 - 1) ** 0.5
        tot += len(w) / SR / 3600
        # in halves, so that the card has room for the other session
        for a in range(0, len(w), 90 * ear.CHUNK):
            q = w[a : a + 90 * ear.CHUNK]
            ev, _ = hear.voices(net, front, (q + k * torch.randn_like(q)) / (1 + k * k) ** 0.5)
            for e in ev:
                t0, t1 = at + a / SR + e["start"], at + a / SR + e["end"]
                same = (h["start"] < t1) & (h["end"] > t0) & (h["low"] < e["high"] + 300) & (h["high"] > e["low"] - 300)
                if not same.any():
                    new.append((t0, t1, e["low"], e["high"]))
    m = [v for v in r["marks"] if v[4] in (H, I, *N.KINDS)]
    on = lambda L, v: any(min(v[1], b) - max(v[0], a) > 0.3 * (v[1] - v[0]) and lo < v[3] + 300 and hi > v[2] - 300 for a, b, lo, hi in L)
    old = [(a, b, lo, hi) for a, b, lo, hi in zip(h["start"], h["end"], h["low"], h["high"])]
    before = sum(on(old, v) for v in m)
    after = sum(on(old, v) or on(new, v) for v in m)
    print(f"{s:22}{n:20} lines before {len(h['start']) / tot:7.0f}/h, new with noise {len(new) / tot:6.0f}/h   marks heard {before} -> {after} of {len(m)}", flush=True)
