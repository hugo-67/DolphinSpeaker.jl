"""Does learning from April's verdicts beat the score of version 4, on dates that were left out and in June? Small models with today's measurements.    uv run trials/next_moves/verdicts.py    # half a minute, after judged.py"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np, warnings

warnings.filterwarnings("ignore")
from marine_sound import name as N, describe, beside

sys.path.insert(0, str(HOME / "trials"))
from model_card import auc, GROUPS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier

rows = pickle.load(open(str(PUT) + "/judged.pkl", "rb"))
A = [r for r in rows if r["src"].startswith("April")]
J = [r for r in rows if r["src"].startswith("June")]
get = lambda R: (
    np.array([r["x"] for r in R]),
    np.array([r["score"] for r in R]),
    np.array([r["v"] for r in R]),
    np.array([max(r["w"], 1e-9) for r in R]),
    np.array([r["group"] for r in R]),
    np.array([r["rec"] for r in R]),
)
xa, sa, va, wa, ga, ra = get(A)
xj, sj, vj, wj, _, rj = get(J)
F = list(N.FEATURES)
own = [i for i, n in enumerate(F) if n in describe.NAMES or n in beside.NAMES]
comp = [i for i in range(len(F)) if i not in own]
sets = {"score only": None, "own (34)": own, "company (17)": comp, "all 51": list(range(51)), "loudness and clarity": [F.index(n) for n in GROUPS["loudness and clarity"]]}


def data(x, s, cols, with_score):
    z = [x[:, cols]] if cols is not None else []
    if with_score or cols is None:
        z.append(s[:, None])
    return np.concatenate(z, 1)


def fit(kind, x, v, w, seed=0):
    X = np.r_[x, x]
    Y = np.r_[np.ones(len(v)), np.zeros(len(v))]
    W = np.r_[w * v, w * (1 - v)]
    k = W > 0
    if kind == "lin":
        m = make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=100), LogisticRegression(C=0.02, max_iter=3000))
        m.fit(X[k], Y[k], logisticregression__sample_weight=W[k])
    elif kind == "trees":
        m = ExtraTreesClassifier(600, min_samples_leaf=8, max_features=0.3, random_state=seed, n_jobs=8)
        m.fit(X[k], Y[k], sample_weight=W[k])
    return lambda q: m.predict_proba(q)[:, 1]


wt = np.sqrt(wa / wa.mean())  # tame a few heavy ones while learning


def within(p, v, w):
    a, n = [], []
    for g in np.unique(ga):
        t = ga == g
        a.append(auc(p[t], p[t], w[t] * v[t], w[t] * (1 - v[t])))
        n.append((v[t]).sum() * (1 - v[t]).sum())
    return np.average(a, weights=n), np.round(a, 2)


one = np.ones(len(va))
print("score", within(sa, va, one), "weighted", within(sa, va, wa)[0].round(3))
for name in ("own (34)", "all 51", "company (17)"):
    for ws in (False, True):
        r = []
        rj = []
        for seed in range(4):
            p = np.zeros(len(va))
            X = data(xa, sa, sets[name], ws)
            for g in np.unique(ga):
                t = ga == g
                p[t] = fit("trees", X[~t], va[~t], wt[~t], seed)(X[t])
            r.append(within(p, va, one)[0])
            q = fit("trees", X, va, wt, seed)(data(xj, sj, sets[name], ws))
            rj.append(auc(q, q, vj, 1 - vj))
        print(f"{name + (' + score' if ws else ''):24} April, within groups {np.mean(r):.3f}   June {np.mean(rj):.3f} (score alone {auc(sj, sj, vj, 1 - vj):.3f})")
# blend: rank of the score and of the verdict model
for lam in (0.2, 0.4, 0.6):
    r = []
    for seed in range(4):
        p = np.zeros(len(va))
        X = data(xa, sa, sets["all 51"], False)
        for g in np.unique(ga):
            t = ga == g
            z = fit("trees", X[~t], va[~t], wt[~t], seed)(X[t])
            z = np.log(z / (1 - z))
            p[t] = (1 - lam) * (sa[t] - sa[t].mean()) / sa[t].std() + lam * (z - z.mean()) / z.std()
        r.append(within(p, va, one)[0])
    print("blend", lam, round(np.mean(r), 3))
