"""Two questions that the example sheets raised.    uv run trials/model_card_details.py    # seconds. Writes local/card/details.json and docs/model_card/steepness.png"""
from collections import Counter
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from marine_sound import name as N
from model_card import H, I, OUT
from model_card_figures import BLUE, ORANGE, save

d = pickle.load((OUT / "predictions.pkl").open("rb"))
cut, out = d["predictions"][4][1][1], {}
marks = [(m, s, b - a, lo / 1000, hi / 1000) for r in d["listed"][4] for m, s, a, b, lo, hi in r[cut]["taken"]]
# which whistles are not heard, if all of them is in the band: by how steep the box is
edges, f = [0, 10, 20, 40, 60, 80, 120, 1000], plt.figure(figsize=(8, 4))
for who, c, k in (((H,), ORANGE, "humpback whistles"), (N.KINDS, BLUE, "dugong calls")):
    z = np.array([((hi - lo) / dt, s != "not heard") for m, s, dt, lo, hi in marks if m in who and lo > 0.6 and hi < 13.5 and dt > 0.03])
    bins = np.digitize(z[:, 0], edges) - 1
    out[f"heard by steepness, {k}"] = {f"{a}-{b} kHz/s": [round(float(z[bins == n, 1].mean()), 3), int((bins == n).sum())] for n, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if (bins == n).sum() >= 10}
    v = [(n, 100 * z[bins == n, 1].mean(), (bins == n).sum()) for n in range(len(edges) - 1) if (bins == n).sum() >= 10]
    plt.plot([a for a, *_ in v], [b for _, b, _ in v], "o-", color=c, ms=8, mec="white", label=f"{k}, wholly between 0.6 and 13.5 kHz")
    for a, b, n in v:
        plt.text(a, b + (3 if (who == (H,)) == (a > 0) else -7), f"{n:,}", ha="center", fontsize=8, color=c)
plt.xticks(range(6), ["<10", "10–20", "20–40", "40–60", "60–80", "80–120"])
plt.ylim(0, 105)
plt.xlabel("height of the mark divided by its length, kHz per second")
plt.title("Heard at all, %")
plt.legend(loc="lower left")
save("steepness")
hidden = Counter()
for m, s, dt, lo, hi in marks:
    if m == H and s == "not heard":
        hidden["reaches above 14 kHz" if hi > 14 else "in the band, 40 kHz/s or steeper" if (hi - lo) / dt >= 40 else "in the band, not so steep"] += 1
out["humpback whistles not heard"] = dict(hidden)
# names at places where nobody saw a dolphin
for src in ("Langkawi 2021", "Langkawi 2025", "Porpoises 2025", "June 2026"):
    calls = [(r["name"], c) for r, g in zip(d["recordings"], d["listed"][4]) if r["source"] == src for c in g[cut]["calls"] if c["type"] == H]
    tone = [c for _, c in calls if 11.3e3 < c["low"] and c["high"] < 12.4e3]
    out[f"called humpback, {src}"] = dict(n=len(calls), between_11_3_and_12_4_kHz=len(tone), pitch=np.round(np.percentile([(c["low"] + c["high"]) / 2 for _, c in calls], [10, 50, 90])).tolist(), recordings=Counter(n for n, _ in calls).most_common(4))
# Irrawaddy whistles taken for dugongs: how many come from how few minutes?
z = Counter((r["name"].split("/")[-1], int(a // 60)) for r, g in zip(d["recordings"], d["listed"][4]) for m, s, a, *_ in g[cut]["taken"] if m == I and s in N.KINDS)
out["Irrawaddy whistles as dugongs, by minute"] = [f"{k} {v}" for k, v in z.most_common(8)]
# where the false dugongs at places without dugongs are
z = Counter(r["name"].split("/")[-1] for r, g in zip(d["recordings"], d["listed"][4]) if not r["home"] and not r["species"] for c in g[cut]["calls"] if c["type"] in N.KINDS)
out["false dugongs, by recording"] = z.most_common(8)
early = [c["start"] < 600 for r, g in zip(d["recordings"], d["listed"][4]) if not r["home"] and not r["species"] for c in g[cut]["calls"] if c["type"] in N.KINDS]
out["false dugongs in the first ten minutes of a file"] = [sum(early), len(early)]
(OUT / "details.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=0))
