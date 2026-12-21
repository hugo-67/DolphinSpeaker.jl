"""Identical acoustic classifiers on whole lines and alternative one-partition outputs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from partition import MODES, pool
from evaluate import Scored, reference, measure, top_mask, points, KINDS
from train_overlay import training_labels
from name_words import records
from company import ROLES, SEED
from listen import OUT, CACHE, save, digest

SLOTS = (247, 1233, 1957, 3301, 6166)


def train(data, keys, labels):
    samples, weights = [], []
    for key in keys:
        rows, local, around, ids = data[key]
        w, _ = training_labels(rows, labels[key])
        samples.append(np.column_stack([local, around]))
        weights.append(w)
    x = np.concatenate(samples)
    w = np.concatenate(weights)
    y = w > 0
    w[y] *= (~y).sum() / w.sum()
    w[~y] = 1.
    model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=10, min_samples_leaf=14,
                                           learning_rate=.06, l2_regularization=4, max_features=.7,
                                           early_stopping=False, random_state=SEED)
    model.fit(x, y, sample_weight=w)
    return model


def score(model, data, keys):
    result = []
    for key in keys:
        boxes, local, around, ids = data[key]
        p = np.empty(0)
        if len(boxes):
            p = model.predict_proba(np.column_stack([local, around]))[:, 1]
        result.append(Scored(reference()[key], boxes[:0], boxes[:0], boxes, p))
    return result


def profile(files, writer=None):
    result = {str(n): measure(files, top_mask(files, n), writer, str(n)) for n in SLOTS}
    result["all"] = measure(files, top_mask(files, sum(len(x.boxes) for x in files)), writer, "all")
    result["hindsight"] = points(files, [473, 140], [751, 217])
    return result


def evaluate_policy(mode):
    data = {k: (rows, x, around, ids) for k, rows, x, around, ids in pool(mode)}
    inv, labels = records()
    group = {k: r["group"] for k, r in inv.items()}
    all_files, freeze = [], {}
    dest = CACHE / "parts" / mode
    dest.mkdir(exist_ok=True, parents=True)
    for g, split in ROLES.items():
        train_keys = [k for k in inv if group[k] in split["fit"]]
        cut_keys = [k for k in inv if group[k] == split["calibration"]]
        held_keys = [k for k in inv if group[k] == g]
        assert len(set(train_keys + cut_keys + held_keys)) == len(inv)
        model = train(data, train_keys, labels)
        joblib.dump(model, dest / f"{g}.joblib", compress=3)
        cal = score(model, data, cut_keys)
        truth = Counter(r.kind for f in cal for r in f.recording.targets)
        goal = [int(np.ceil(n*truth[k]/t)) for k, n, t in zip(KINDS, [473, 140], [834, 240])]
        cuts = points(cal, goal)
        freeze[g] = dict(fit=split["fit"], calibration=split["calibration"], cuts=cuts,
                         model_sha256=digest(dest / f"{g}.joblib"))
        save(dest / f"{g}.json", freeze[g])
        held = score(model, data, held_keys)
        all_files.extend(held)
        for item in cal + held:
            key = item.recording.key
            path = dest / g / f"{key}.npz"
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez(path, boxes=item.boxes, probability=item.scores, parent=data[key][-1])
    assert len(all_files) == 150
    with (dest / "matches.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["profile","recording","selection","kind","isolated","joint","index"])
        stats = profile(all_files, writer)
        for name in ("f2", "moderate", "strict"):
            stats[name] = None
            if all(r["cuts"][name] is not None for r in freeze.values()):
                masks = {item.recording.key: item.scores >= freeze[group[item.recording.key]]["cuts"][name]["cutoff"]
                         for item in all_files}
                stats[name] = measure(all_files, masks, writer, name)
    raw = [Scored(item.recording, item.raw, item.reduced, item.boxes, item.boxes[:, 4]) for item in all_files]
    baseline = {str(n): measure(raw, top_mask(raw, n)) for n in SLOTS}
    save(OUT / "partition" / f"{mode}.json", dict(freeze=freeze, named=stats, raw=baseline))
    print(mode, stats["all"]["hits"], [stats[str(n)]["tp"] for n in SLOTS],
          "moderate", stats["hindsight"]["moderate"]["fp"], "strict",
          (stats["hindsight"]["strict"] or {}).get("fp"), flush=True)


def run(mode):
    with threadpool_limits(limits=1):
        evaluate_policy(mode)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as workers:
        list(workers.map(run, MODES))
