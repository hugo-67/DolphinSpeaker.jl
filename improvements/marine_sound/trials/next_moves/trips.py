"""How well are the whistles of an Irrawaddy trip told from dugong calls, taught with none, one or two of the other trips? Small models, the sound itself only.    uv run trials/next_moves/trips.py    # two minutes"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np, itertools, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HOME / "trials"))
from threadpoolctl import threadpool_limits
from marine_sound import name as N, teach
from model_card import OUT, auc, H, I

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
row = lambda f: np.concatenate([r["x"][f(r)] for r in rec if f(r).any()]) if any(f(r).any() for r in rec) else np.zeros((0, 51))
call = lambda src: lambda r: np.isin(r["word"], N.KINDS) & r["use"] & (r["source"] == src)
ap, ju = row(call("April 2026")), row(call("June 2026"))
wh = lambda s, sp: row(lambda r: (r["word"] == sp) & (r["source"] == s))
trips = ["Irrawaddy 2023-07-07", "Irrawaddy 2023-08-19", "Irrawaddy 2024-05-24 pinger"]
hb = [wh(s, H) for s in d["hours"] if s.startswith("Humpback")]
hb = [h for h in hb if len(h)]
own = teach.own
with threadpool_limits(6):
    for test in trips:
        z = wh(test, I)
        others = [t for t in trips if t != test]
        for k in (0, 1, 2):
            for sub in itertools.combinations(others, k):
                a = []
                q = []
                for seed in range(3):
                    xs = [teach.up_and_down(h, seed) for h in hb]
                    ws = [np.full(len(x), len(x) ** -0.5) for x in xs]
                    w = np.concatenate(ws)
                    w *= 250 / w.sum()
                    X = [np.concatenate(xs)]
                    W = [w]
                    if sub:
                        xi = [teach.up_and_down(wh(t, I), seed) for t in sub]
                        wi = np.concatenate([np.full(len(x), len(x) ** -0.5) for x in xi])
                        X.append(np.concatenate(xi))
                        W.append(wi * 250 / wi.sum())
                    neg, wn = np.concatenate(X), np.concatenate(W)
                    up, _ = teach.octave_up(ap, np.ones(len(ap)), seed)
                    m = teach.trees(seed).fit(
                        own(np.r_[ap, up, neg]), np.r_[np.ones(len(ap) + len(up)), np.zeros(len(neg))], sample_weight=np.r_[np.full(len(ap), 500 / len(ap)), np.full(len(up), 100 / len(up)), wn]
                    )
                    pc, pi = m.predict_proba(own(ju))[:, 1], m.predict_proba(own(z))[:, 1]
                    a.append(auc(pc, pi))
                    q.append((pi < np.quantile(pc, 0.02)).mean())
                print(f"{test:28} ({len(z):3} whistles) taught with {k} other trips {str([t[10:20] for t in sub]):32} AUC {np.mean(a):.3f}   recognised at 2% loss {100 * np.mean(q):4.0f}%")
