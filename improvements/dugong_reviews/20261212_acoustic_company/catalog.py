"""Cluster contours without labels and test how many examples it takes to name them."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

from company import ROLES, SEED
from few_examples import TYPES, TRIALS
from listen import OUT, SR, save
from name_words import records, tsv
from partition import pool

# Duration, pitch, motion, relative amplitudes, phase, modulation and harmonic structure.
PHYSICAL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 24, 25]


def events():
    inv, ann = records()
    samples, info, named = [], [], []
    for key, rows, x, around, ids in pool("conservative"):
        base = len(samples)
        samples.extend(x[:, PHYSICAL])
        for row, parent in zip(rows, ids):
            info.append(dict(recording=key, group=inv[key]["group"], parent=int(parent),
                             start=row[0], end=row[1], low=row[2], high=row[3]))
        for r in ann[key]:
            if r["disposition"] not in TYPES:
                continue
            # Select by time only. One instant is supplied, never the annotation's duration or band.
            mid = (r["start_sample"] + r["stop_sample"])/(2*SR)
            distance = np.maximum(0., np.maximum(rows[:, 0] - mid, mid - rows[:, 1]))
            eligible = np.flatnonzero(distance <= .05)
            index = -1
            if len(eligible):
                best = eligible[np.argmax(rows[eligible, 4] - 20 * distance[eligible])]
                index = base + int(best)
            named.append(dict(recording=key, group=inv[key]["group"], selection=r["selection"],
                              label=r["disposition"], index=index))
    return np.stack(samples), info, named


def draw(indices, count, rng):
    # Seek distinct recordings first. Each center may contribute at most once.
    ids = rng.permutation(list(indices))
    chosen = [rng.choice(indices[key]) for key in ids[:count]]
    if len(chosen) < count:
        rest = np.setdiff1d(np.concatenate(list(indices.values())), chosen)
        chosen.extend(rng.choice(rest, min(len(rest), count-len(chosen)), replace=False))
    return chosen


def experiment():
    raw, info, named = events()
    catalog, expressions = [], {}
    for group, role in ROLES.items():
        train = np.array([r["group"] in role["fit"] for r in info])
        held = [r for r in named if r["group"] == group]
        mu, scale = raw[train].mean(0), raw[train].std(0)
        x = ((raw - mu) / np.maximum(scale, 1e-3)).clip(-4., 4.)
        km = KMeans(48, n_init=5, random_state=SEED).fit(x[train])
        words = km.predict(x)
        for i, r in enumerate(info):
            if r["group"] == group:
                catalog.append(dict(index=i, word=int(words[i]), **r))
        np.savez(OUT / f"catalog_{group}.npz", columns=PHYSICAL, mu=mu, scale=scale,
                 centers=km.cluster_centers_)
        vectors = dict(duration=x[:, :1], pitch_duration=x[:, :2], contour=x,
                       clustered=km.cluster_centers_[words])
        available = {k: {} for k in TYPES}
        for r in named:
            if r["group"] in role["fit"] and r["index"] >= 0:
                available[r["label"]].setdefault(r["recording"], []).append(r["index"])
        idx = np.array([r["index"] for r in held])
        truth = np.array([TYPES.index(r["label"]) for r in held])
        expressions[group] = (vectors, available, idx, truth)
    report = {}
    for count in [1, 5]:
        trials = {}
        for seed in range(TRIALS):
            rng = np.random.default_rng(SEED + seed)
            results = {}
            for group, (vectors, available, ids, truth) in expressions.items():
                chosen = [draw(available[k], count, rng) for k in TYPES]
                for name, z in vectors.items():
                    proto = np.stack([z[ix].mean(0) for ix in chosen])
                    distances = cdist(z[ids], proto)
                    prediction = distances.argmin(1)
                    prediction[ids < 0] = 3
                    matrix = confusion_matrix(truth, prediction, labels=[0,1,2,3])[:3]
                    results[name] = results.get(name, 0) + matrix
            for name, matrix in results.items():
                assert list(matrix.sum(1)) == [834,240,34]
                trials.setdefault(name, []).append(matrix)
        report[count] = {}
        for name, matrices in trials.items():
            m = np.stack(matrices)
            recall = m.diagonal(axis1=1, axis2=2) / m.sum(2)
            macro = recall.mean(1)
            report[count][name] = dict(mean_confusion=m.mean(0).tolist(), recall=recall.mean(0).tolist(),
                                       macro=float(macro.mean()), draw_range=np.quantile(macro, [.1, .9]).tolist())
            print(count, name, round(macro.mean(), 3), recall.mean(0).round(3), flush=True)
    tsv("contour_catalog.tsv", catalog)
    tsv("center_links.tsv", named)
    sample_sizes = {g: {k: len(set(sum(list(v.values()), []))) for k, v in m[1].items()}
                    for g,m in expressions.items()}
    save(OUT / "few_contours.json", dict(classes=TYPES, trials=TRIALS, eligible=sample_sizes, experiments=report))


if __name__ == "__main__":
    experiment()
