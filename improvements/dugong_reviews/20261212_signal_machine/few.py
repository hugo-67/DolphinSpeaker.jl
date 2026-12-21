"""How many marks does naming need? Held-out dates, random handfuls of marked calls.

With few marks a tree ensemble has nothing to split on, so this uses shrinkage
discriminant analysis: the direction from the cloud of all heard voices to the
marked handful. `pairs` counts marked chirps and trills given in equal numbers.
"""
import json
import sys
import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import QuantileTransformer

import data
import evaluate as E
import name as N
import score as S
import table as T

warnings.filterwarnings("ignore")


def spread(x):
    """Every voice on a common scale. Uses no marks."""
    return QuantileTransformer(output_distribution="normal", n_quantiles=300).fit_transform(x).clip(-3, 3)


def run(t, k, seed, z, through):
    rng = np.random.default_rng(seed)
    g, out = N.groups(t["rec"]), np.zeros(len(z))
    for h in N.GROUPS:
        others = np.flatnonzero((g != h) & (t["word"] == ""))
        other = z[rng.choice(others, min(4000, len(others)), replace=False)]
        score = np.full((g == h).sum(), -np.inf)
        for kind in data.KINDS:                                       # one direction per call type
            marked = np.flatnonzero((g != h) & (t["word"] == kind))
            some = marked if k is None else rng.choice(marked, k, replace=False)
            x = np.concatenate((z[some], other))
            y = np.r_[np.ones(len(some)), np.zeros(len(other))]
            m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3, priors=(0.9, 0.1)).fit(x, y)
            score = np.maximum(score, m.decision_function(z[g == h]))
        out[g == h] = score
    rep = S.report(N.ranked(t, out), strict=False)
    cut = np.sort(out)[::-1][2999]
    return [rep["2/h"]["total"], rep["10/h"]["total"], rep["50/h"]["total"], sum(E.found(t, out, cut, through).values())]


def main():
    t = N.settled(T.load(sys.argv[1]))
    z = spread(N.matrix(t, False))
    through = E.reach(t)
    out = {}
    for k in (1, 3, 10, 30, 100, None):
        r = np.array([run(t, k, s, z, through) for s in range(1 if k is None else 8)])
        name = "all" if k is None else str(k)
        out[name] = dict(mean=r.mean(0).round(1).tolist(), low=r.min(0).tolist(), high=r.max(0).tolist())
        print(f"{name:>4} chirps and {name} trills: marked calls at 2/10/50 per hour {r.mean(0)[:3].round(0)}  "
              f"range at 10/h {r[:, 1].min()}-{r[:, 1].max()}  found in 3,000: {r.mean(0)[3]:.0f}", flush=True)
    path = data.HERE / "results" / f"few_{sys.argv[1].replace('/', '_')}.json"
    path.write_text(json.dumps(dict(columns=["2/h", "10/h", "50/h", "found in 3000"], marks=out), indent=1))


if __name__ == "__main__":
    main()
