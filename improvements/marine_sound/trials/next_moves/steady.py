"""Are real calls heard more steadily than wrong ones, if the sound is shifted a little or noise is added?    uv run trials/next_moves/steady.py    # some minutes, after judged.py. Needs the drive"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np, torch, warnings, time

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HOME / "trials"))
from model_card import OUT, auc
from model_card_examples import paths
from marine_sound import ear, find, hear, selftest
from marine_sound.sound import FRAME, HOP, SR, B0, DF, BINS

S = str(PUT)
rows = pickle.load(open(S + "/judged.pkl", "rb"))
d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
where = paths()
net, front = ear.load(find.EAR, ear.DEVICE), ear.Front(ear.DEVICE)
torch.manual_seed(0)
t0 = time.time()
N_ = [("as is", 0, 0.0)] + [("shift", s, 0.0) for s in (512, 1024, 1536, 2048, 2560, 3072, 3584)] + [("noise3", 0, 3.0)] * 8 + [("noise6", 0, 6.0)] * 8
out = []
for r in rows:
    q = rec[r["rec"]]
    h = q["h"]
    j = r["j"]
    f, y = h["frame"][h["at"][j] : h["at"][j + 1]], h["freq"][h["at"][j] : h["at"][j + 1]]
    mid = f.mean() * FRAME
    a = max(0, int(mid // hear.STEP) - 1) * hear.STEP
    p, c = where[q["source"], q["name"]]
    x = selftest.sound(p, a, 3 * hear.STEP, c)
    w = ear.whitened(x, ear.DEVICE)
    lo = int(max(0, (mid - a - 3) * SR) // HOP * HOP)
    w = w[lo : lo + int(6 * SR)]  # six seconds around it, one piece for the network
    batch = []
    for kind, s, db in N_:
        v = torch.roll(w, s) if s else w
        if db:
            k = (10 ** (db / 10) - 1) ** 0.5
            v = (v + k * torch.randn_like(v)) / (1 + k * k) ** 0.5
        batch.append(v)
    n = len(w) // HOP // 16 * 16
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        z = torch.cat([net(front(torch.stack(batch[i : i + 8]))[..., :n].float())[:, 0] for i in range(0, len(batch), 8)]).float()
    res = []
    fr = f - int(round((a + lo / SR) / FRAME))
    b = np.round(y / DF).astype(int) - B0
    for m, (kind, s, db) in enumerate(N_):
        g = fr + s // HOP
        ok = (g >= 0) & (g < n) & (b >= 0) & (b < BINS)
        g2, b2 = torch.as_tensor(g[ok], device=z.device), torch.as_tensor(b[ok], device=z.device)
        v = torch.stack([z[m, (b2 + e).clamp(0, BINS - 1), g2] for e in (-2, -1, 0, 1, 2)]).amax(0) - 1.6
        res.append((float(v.mean()), float((v > 0).float().mean())) if len(v) else (-9, 0))
    out.append(res)
pickle.dump(np.array(out), open(S + "/steady.pkl", "wb"))
print(np.array(out).shape, round(time.time() - t0), "s")

import pickle, numpy as np, sys, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HOME / "trials"))

S = str(PUT)
rows = pickle.load(open(S + "/judged.pkl", "rb"))
z = pickle.load(open(S + "/steady.pkl", "rb"))
v = np.array([r["v"] for r in rows])
s = np.array([r["score"] for r in rows])
g = np.array([r["group"] for r in rows])
ap = np.array([r["src"].startswith("April") for r in rows])


def within(p):
    a, n = [], []
    for k in "ABCD":
        t = ap & (g == k)
        a.append(auc(p[t], p[t], v[t], 1 - v[t]))
        n.append(v[t].sum() * (1 - v[t]).sum())
    return np.average(a, weights=n)


j = ~ap
show = lambda n, p: print(f"{n:52} April {within(p):.3f}  June {auc(p[j], p[j], v[j], 1 - v[j]):.3f}")
show("score of version 4", s)
show("odds along the line, as it is", z[:, 0, 0])
show("odds, mean over 7 shifts", z[:, 1:8, 0].mean(1))
show("odds, worst shift", z[:, 1:8, 0].min(1))
show("spread over shifts (less is better)", -z[:, 1:8, 0].std(1))
show("odds with 3 dB more noise, mean of 8", z[:, 8:16, 0].mean(1))
show("odds with 6 dB more noise, mean of 8", z[:, 16:, 0].mean(1))
show("share heard with 3 dB more noise", z[:, 8:16, 1].mean(1))
show("share heard with 6 dB more noise", z[:, 16:, 1].mean(1))
st = lambda p: (p - p.mean()) / p.std()
for n, q in (("shifts", z[:, 1:8, 0].mean(1)), ("noise 3", z[:, 8:16, 0].mean(1)), ("noise 6", z[:, 16:, 0].mean(1)), ("share noise 6", z[:, 16:, 1].mean(1))):
    for lam in (0.25, 0.5):
        show(f"score and {n}, {lam}", (1 - lam) * st(s) + lam * st(q))
db = np.array([r["db"] for r in rows])
show("loudness", db)
