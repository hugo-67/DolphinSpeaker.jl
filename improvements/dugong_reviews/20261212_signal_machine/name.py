"""Give heard voices a name from the annotations that already exist.

The annotator's marks are positives. Everything else is unlabelled, not
negative. `unlabelled` estimates how likely each unmarked voice is an unmarked
call (Elkan and Noto 2008) and lets it count partly as a positive. No mining:
re-weighting confident "negatives" would punish exactly the unmarked calls.

Every April date group is scored by a model that never saw it.
"""
from numba import njit
import numpy as np
from scipy.stats import norm

import data
import describe
import table as T

GROUPS = "ABCD"


def matrix(t, near=True, drop=()):
    own = [i for i, n in enumerate(describe.NAMES) if n not in drop]
    x = t["x"][:, own]
    return np.concatenate((x, t["near"]), 1) if near else x


def groups(rec):
    inv = data.inventory()
    return np.array([inv[r]["group"] if r in inv else "J" for r in rec])


def settled(t, seconds=180.0):
    """Drop what was heard while the recorder was still being deployed: people talk and handle it."""
    opening = set()
    for folder in {r.split("/")[0] for r in t["rec"]}:
        opening.add(min(r for r in t["rec"] if r.startswith(folder + "/")))
    keep = np.array([not (r in opening and e["start"] < seconds) for r, e in zip(t["rec"], t["ev"])])
    out = {k: ([v for v, q in zip(t[k], keep) if q] if isinstance(t[k], list) else t[k][keep]) for k in t}
    return out


def target(t):
    """1 marked as chirp or trill, 0 unlabelled, -1 marked as something else (left out of fitting)."""
    w = t["word"]
    return np.where(np.isin(w, data.KINDS), 1, np.where(w == "", 0, -1))


def weights(t, y):
    """Each recording counts with the square root of its marks, so one long bout cannot own the model."""
    w = np.ones(len(y))
    for r in np.unique(t["rec"][y == 1]):
        m = (t["rec"] == r) & (y == 1)
        w[m] = 1 / np.sqrt(m.sum())
    if (y == 1).any():
        w[y == 1] *= (y == 1).sum() / w[y == 1].sum()
    return w


def trees(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier      # needed to teach names, not to use them
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=25,
                                          l2_regularization=5.0, max_features=0.4, random_state=seed)


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(QuantileTransformer(output_distribution="normal", n_quantiles=200, subsample=None),
                         LogisticRegression(C=0.05, max_iter=2000))


def fit(x, y, w, bags=6):
    models = []
    for s in range(bags):
        m = trees(s)
        m.fit(x, y, sample_weight=w)
        models.append(m)
    return models


def apply(models, x):
    p = np.mean([m.predict_proba(x)[:, 1] for m in models], 0).clip(1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def unlabelled(x, y, w, fold):
    """Refit with every unmarked voice split into a positive and a negative share.

    A first pass, cross-fitted over `fold`, gives P(marked | sound). Its median
    on marked calls estimates how often a call gets marked.
    """
    first = np.full(len(y), np.nan)
    for f in np.unique(fold):
        a = fold != f
        first[~a] = apply(fit(x[a], y[a], w[a], bags=2), x[~a])
    p = 1 / (1 + np.exp(-first))
    marked = y == 1
    rate = np.median(p[marked])
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[~marked]
    rows = np.concatenate((x[marked], x[~marked], x[~marked]))
    side = np.r_[np.ones(marked.sum() + len(share)), np.zeros(len(share))]
    load = np.r_[w[marked], share, 1 - share]
    use = load > 1e-3
    return fit(rows[use], side[use], load[use])


def held_out(x, t, y=None, learner=None):
    """Log-odds for every call from a model fitted on the other three date groups."""
    y = target(t) if y is None else y
    g = groups(t["rec"])
    w = weights(t, y)
    out = np.full(len(y), np.nan)
    for h in GROUPS:
        tr = (g != h) & (y >= 0)
        if (g == h).any():
            models = learner(x[tr], y[tr], w[tr]) if learner else unlabelled(x[tr], y[tr], w[tr], g[tr])
            out[g == h] = apply(models, x[g == h])
    return out


def ranked(t, score):
    """Pool for score.report."""
    out = {}
    for r in np.unique(t["rec"]):
        i = np.flatnonzero(t["rec"] == r)
        out[r] = (np.array([(t["ev"][j]["start"], t["ev"][j]["end"]) for j in i]), np.asarray(score)[i], i)
    return out


def learn(t):
    """Final naming model from every marked call in `t`, as plain arrays that any library version can read."""
    t = settled(t)
    x, y, g = matrix(t), target(t), groups(t["rec"])
    w = weights(t, y)
    ok = y >= 0
    kind = logistic()
    m = np.isin(t["word"], data.KINDS)
    kind.fit(x[m], t["word"][m] == "trill")
    return dict(pack(unlabelled(x[ok], y[ok], w[ok], g[ok]), kind), marks=int(m.sum()),
                features=np.array([*describe.NAMES, *T.NEAR]))


def pack(models, kind):
    """Tree nodes of all bags end to end, and the chirp/trill rule, without any scikit-learn object."""
    nodes, start, bag = [], [0], []
    for b, m in enumerate(models):
        for stage in m._predictors:
            nodes.append(stage[0].nodes)
            start.append(start[-1] + len(nodes[-1]))
            bag.append(b)
    n = np.concatenate(nodes)
    spread, line = kind[0], kind[1]
    return dict(tree_start=np.array(start), tree_bag=np.array(bag, np.int16), feature=n["feature_idx"].astype(np.int16),
                threshold=n["num_threshold"].astype(np.float64), left=n["left"].astype(np.int32), right=n["right"].astype(np.int32),
                leaf=n["is_leaf"].astype(bool), value=n["value"].astype(np.float64),
                base=np.array([float(np.ravel(m._baseline_prediction)[0]) for m in models]),
                kind_quantiles=spread.quantiles_, kind_levels=spread.references_, kind_weight=line.coef_[0], kind_offset=line.intercept_[0])


@njit(cache=True)
def _walk(x, start, bag, feature, threshold, left, right, leaf, value, out):
    for i in range(len(x)):
        for k in range(len(bag)):
            j = start[k]
            while not leaf[j]:
                j = start[k] + (left[j] if x[i, feature[j]] <= threshold[j] else right[j])
            out[i, bag[k]] += value[j]


def score(model, t):
    """Log-odds that a heard voice is a call, and whether it looks like a trill."""
    x = matrix(t).astype(np.float64)
    if x.shape[1] != len(model["features"]):
        raise ValueError("these calls were described by a different version of describe.py")
    raw = np.tile(model["base"], (len(x), 1))
    _walk(x, *(model[k] for k in ("tree_start", "tree_bag", "feature", "threshold", "left", "right", "leaf", "value")), raw)
    p = (1 / (1 + np.exp(-raw))).mean(1).clip(1e-7, 1 - 1e-7)
    q, r = model["kind_quantiles"], model["kind_levels"]
    z = np.empty(x.shape, np.float32)
    for c, v in enumerate(x.astype(np.float32).T):                    # each measurement to its rank among marked calls
        u = 0.5 * (np.interp(v, q[:, c], r) - np.interp(-v, -q[::-1, c], -r[::-1]))
        u[v + np.float32(1e-7) > q[-1, c]] = 1                        # single precision, as when the rule was learned
        u[v - np.float32(1e-7) < q[0, c]] = 0
        z[:, c] = norm.ppf(u).clip(norm.ppf(1e-7), norm.ppf(1 - 1e-7))
    return np.log(p / (1 - p)), z @ model["kind_weight"] + model["kind_offset"] > 0


def save(path, model):
    np.savez_compressed(path, **model)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
