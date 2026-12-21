"""Can a few existing example centers name three unseen-date sound categories?"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix

from listen import OUT, cache_path, save
from company import ROLES, SEED, transform
from name_words import indices, code_path, records

TYPES = ("chirp", "trill", "whistle")
TRIALS = 64


def sample(group):
    inv, labels = records()
    rows, y, split, rec = [], [], [], []
    with np.load(OUT / f"dictionary_{group}.npz") as d:
        mu, scale = d["mean"], d["scale"]
        centers, embed = d["centers"], d["embedding"]
    for key, meta in inv.items():
        if meta["group"] not in group + ROLES[group]["fit"] or not labels[key]:
            continue
        words = np.load(cache_path(key), mmap_mode="r")
        with np.load(code_path(group, key)) as data:
            codes = data["codes"]
        for event in labels[key]:
            if event["disposition"] not in TYPES:
                continue
            i, _ = indices(event, len(words))
            # Fixed-size context. No durations, bounds, detector scores or recording IDs enter x.
            times = np.arange(i-5, i+6).clip(0, len(words)-1)
            x = transform(words[times], mu, scale)
            z = codes[times]
            q = centers[z]
            summary = np.r_[x[5,:16], x[4:7,:16].mean(0), x[:,:16].mean(0), x[:,:16].std(0)]
            rows.append(dict(level_pitch=x[5,:2], acoustic=summary,
                             words=np.r_[q[5], q[4:7].mean(0), q.mean(0)],
                             relationships=np.r_[embed[z[5]], embed[z].mean(0)]))
            y.append(TYPES.index(event["disposition"]))
            split.append(meta["group"] == group)
            rec.append(key)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}, np.array(y), np.array(split), np.array(rec)


def draw(y, held, rec, count, rng):
    keep = []
    for label in range(len(TYPES)):
        mask = (y == label) & ~held
        files = rng.permutation(np.unique(rec[mask]))
        selected = [rng.choice(np.flatnonzero(mask & (rec == k))) for k in files[:count]]
        if len(selected) < count:
            rest = np.setdiff1d(np.flatnonzero(mask), selected)
            selected.extend(rng.choice(rest, count - len(selected), replace=False))
        keep.append(selected)
    return np.array(keep)


def main():
    cohorts = {g: sample(g) for g in ROLES}
    results = {}
    for count in [1, 5]:
        outcomes = {}
        for seed in range(TRIALS):
            matrices = {}
            for group, (features, y, held, rec) in cohorts.items():
                ix = draw(y, held, rec, count, np.random.default_rng(SEED + seed))
                for name, x in features.items():
                    proto = x[ix].mean(1)
                    prediction = cdist(x[held], proto).argmin(1)
                    matrix = confusion_matrix(y[held], prediction, labels=[0,1,2])
                    matrices[name] = matrices.get(name, 0) + matrix
            for name, matrix in matrices.items():
                assert list(matrix.sum(1)) == [834, 240, 34]
                outcomes.setdefault(name, []).append(matrix)
        results[count] = {}
        for name, sample_matrices in outcomes.items():
            m = np.stack(sample_matrices)
            recall = m.diagonal(axis1=1, axis2=2) / m.sum(2)
            macro = recall.mean(1)
            results[count][name] = dict(mean_confusion=m.mean(0).tolist(), recall=recall.mean(0).tolist(),
                                        macro=float(macro.mean()), draw_range=np.quantile(macro, [.1, .9]).tolist())
            print(count, name, round(macro.mean(), 3), recall.mean(0).round(3))
    save(OUT / "few_examples.json", dict(labels=TYPES, trials=TRIALS, experiments=results))


if __name__ == "__main__":
    main()
