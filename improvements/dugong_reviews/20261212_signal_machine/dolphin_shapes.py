"""Chance control for the dolphin matches, and naming of whistle shapes from few examples.

    python dolphin_shapes.py june_b

Shapes are learned on one encounter and tested on the other, from a few
annotated examples of each shape. `kinds` uses no labels at all: it asks how
well the label-free sorting agrees with the annotators' contour types.
"""
import json
import sys
import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_mutual_info_score, balanced_accuracy_score, confusion_matrix

import atlas
import data
import dolphins as D
import few
import hear
from score import match

warnings.filterwarnings("ignore")


def matches(rows, refs, shift=0.0, length=None):
    """Whistles matched in time and with overlapping frequency, with the detections displaced in time."""
    n = 0
    for (name, file), marks in refs.items():
        ids = np.flatnonzero(rows["keys"] == f"{name}/{file}")
        t = np.array([(rows["ev"][i]["start"], rows["ev"][i]["end"]) for i in ids])
        end = max(t[:, 1].max(), max(r["end"] for r in marks))
        if shift:
            d = t[:, 1] - t[:, 0]
            t[:, 0] = (t[:, 0] + shift * end) % end
            t[:, 1] = t[:, 0] + d
        span = np.array([(r["start"], r["end"]) for r in marks])
        for i, j, _ in match(span, t, 0.3):
            e, r = rows["ev"][ids[j]], marks[i]
            n += r["shape"] != "other" and e["high"] > r["low"] - 300 and e["low"] < r["high"] + 300
    return n


def main():
    with (hear.ART / "dolphins" / sys.argv[1] / "table.pkl").open("rb") as f:   # written by dolphins.py
        rows = __import__("pickle").load(f)
    refs = D.marks()
    total = sum(r["shape"] != "other" for v in refs.values() for r in v)
    real, chance = matches(rows, refs), [matches(rows, refs, s) for s in (0.13, 0.29, 0.41, 0.57, 0.73)]
    print(f"whistles {total}: matched in time and band {real} ({100 * real / total:.1f}%), displaced {np.mean(chance):.0f} ({100 * np.mean(chance) / total:.1f}%)")
    out = dict(whistles=total, matched_time_and_band=real, displaced=chance)
    ok = np.flatnonzero(np.isin(rows["shape"].astype(str), D.SHAPES))
    y = rows["shape"][ok].astype(str)
    place = np.array([k.split("/")[0] for k in rows["keys"][ok]])
    z = few.spread(rows["x"])[ok]
    print("shapes heard", dict(zip(*np.unique(y, return_counts=True))))
    rng = np.random.default_rng(0)
    for k in (3, 10, 30):
        acc = []
        for train, test in (("Sc1", "Sc6"), ("Sc6", "Sc1")):
            for _ in range(10):
                some = np.concatenate([rng.choice(np.flatnonzero((place == train) & (y == s)), min(k, ((place == train) & (y == s)).sum()), replace=False)
                                       for s in D.SHAPES])
                m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3, priors=np.full(6, 1 / 6)).fit(z[some], y[some])
                acc.append(balanced_accuracy_score(y[place == test], m.predict(z[place == test])))
        out[f"shape accuracy from {k} each"] = round(float(np.mean(acc)), 3)
        print(f"{k} examples per shape, other encounter: balanced accuracy {np.mean(acc):.2f} (chance 0.17)")
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3, priors=np.full(6, 1 / 6)).fit(z[place == "Sc1"], y[place == "Sc1"])
    p = m.predict(z[place == "Sc6"])
    c = confusion_matrix(y[place == "Sc6"], p, labels=D.SHAPES)
    out["all Sc1 to Sc6"] = dict(balanced_accuracy=round(float(balanced_accuracy_score(y[place == "Sc6"], p)), 3), labels=D.SHAPES, confusion=c.tolist())
    print("all of Sc1 -> Sc6:", out["all Sc1 to Sc6"]["balanced_accuracy"])
    print(D.SHAPES)
    print(c)
    kind, *_ = atlas.kinds(rows["x"][ok])
    ami = adjusted_mutual_info_score(y, kind)
    null = adjusted_mutual_info_score(y, rng.permutation(kind))
    best = {k: np.unique(y[kind == k], return_counts=True) for k in np.unique(kind)}
    purity = sum(v[1].max() for v in best.values()) / len(y)
    out["label-free kinds"] = dict(kinds=len(best), adjusted_mutual_information=round(float(ami), 3), shuffled=round(float(null), 3),
                                   purity=round(float(purity), 3), largest_class=round(float(np.unique(y, return_counts=True)[1].max() / len(y)), 3))
    print("label-free kinds:", out["label-free kinds"])
    (data.HERE / "results" / f"dolphin_shapes_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
