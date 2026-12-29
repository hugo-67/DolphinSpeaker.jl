"""Length and pitch of our marked whistles, from the marks and from the traces.    uv run trials/next_moves/whistles.py    # seconds"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
# our marked Irrawaddy whistles against what the paper on Matang says (163 whistles, 3,040 to 17,123 Hz, mean length about 0.37 s)
import pickle, numpy as np

sys.path.insert(0, str(HOME / "trials"))
from marine_sound import export, find
from model_card import OUT, I, H

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
q = lambda v: "  ".join(f"{x:8.2f}" for x in (np.min(v), *np.percentile(v, (5, 25, 50, 75, 95)), np.max(v), np.mean(v)))
print(f"{'':52}     min       5%      25%      50%      75%      95%      max     mean")
allm = []
for s in [k for k in d["hours"] if k.startswith("Irrawaddy")]:
    m = np.array([v[:4] for r in rec if r["source"] == s for v in r["marks"] if v[4] == I])
    allm.append(m)
    L = m[:, 1] - m[:, 0]
    print(s, "marks", len(m))
    for t, v in (("length, s", L), ("lowest, kHz", m[:, 2] / 1000), ("highest, kHz", m[:, 3] / 1000)):
        print(f"   {t:49}{q(v)}")
m = np.concatenate(allm)
print("ALL marks", len(m))
L = m[:, 1] - m[:, 0]
for t, v in (("length, s", L), ("lowest, kHz", m[:, 2] / 1000), ("highest, kHz", m[:, 3] / 1000), ("height of the box, kHz", (m[:, 3] - m[:, 2]) / 1000)):
    print(f"   {t:49}{q(v)}")
print("marks that reach below 3.04 kHz:", int((m[:, 2] < 3040).sum()), "  above 17.12 kHz:", int((m[:, 3] > 17123).sum()))
# by the traces: whole marks that are followed by a line for at least 60% of their time
rows = []
for r in rec:
    if r["species"] != I:
        continue
    h = r["h"]
    ln = find.lines(h)
    for a, b, lo, hi, w in r["marks"]:
        if w != I:
            continue
        k = [i for i in range(len(ln)) if h["end"][i] > a and h["start"][i] < b and r["word"][i] == I]
        if not k:
            continue
        cover = sum(min(b, h["end"][i]) - max(a, h["start"][i]) for i in k) / (b - a)
        if cover < 0.6:
            continue
        k = sorted(k, key=lambda i: h["start"][i])
        own = [k[j] for j in export.one_call.lowest([ln[i] for i in k])]
        x = r["x"][max(own, key=lambda i: len(ln[i][0]))]
        e = export.shape([ln[i] for i in own], x)
        rows.append([float(e[c]) for c in ("length_s", "start_hz", "end_hz", "lowest_hz", "highest_hz", "middle_hz", "bends", "second_harmonic_db")] + [r["source"]])
z = np.array([r[:-1] for r in rows])
print("traced whistles", len(z))
for i, (t, f) in enumerate((("length, s", 1), ("start, kHz", 1e3), ("end, kHz", 1e3), ("lowest, kHz", 1e3), ("highest, kHz", 1e3), ("middle, kHz", 1e3), ("bends", 1), ("second harmonic, dB", 1))):
    print(f"   {t:49}{q(z[:, i] / f)}")
rg = (z[:, 4] - z[:, 3]) / 1000
print(f"   {'range of the pitch, kHz':49}{q(rg)}")
for s in sorted({r[-1] for r in rows}):
    t = np.array([r[-1] == s for r in rows])
    print("  ", s, t.sum(), "middle", np.round(np.percentile(z[t, 5] / 1000, (5, 50, 95)), 2), "length", np.round(np.percentile(z[t, 0], (5, 50, 95)), 2))

for sp in (H, I):
    m = np.array([v[:4] for r in rec for v in r["marks"] if v[4] == sp])
    L = m[:, 1] - m[:, 0]
    f = lambda v: np.round(np.percentile(v, (0, 5, 50, 95, 100)), 2).tolist()
    print(
        sp,
        len(m),
        "trips",
        len({r["source"] for r in rec for v in r["marks"] if v[4] == sp}),
        "length",
        f(L),
        "mean",
        round(L.mean(), 2),
        "lowest kHz",
        f(m[:, 2] / 1000),
        "highest kHz",
        f(m[:, 3] / 1000),
    )
