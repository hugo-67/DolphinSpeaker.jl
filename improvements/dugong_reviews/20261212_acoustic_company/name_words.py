"""Name acoustic words from existing marks. Keep the fit and held audio separate."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from company import N, ROLES, SEED, features
from listen import ARCHIVE, CACHE, OUT, NAMES, TILE, cache_path, read, save

KINDS = ("chirp", "trill", "whistle", "harmonic", "pulse")


def records():
    labels = defaultdict(list)
    for r in read(ARCHIVE / "annotations.json"):
        if r["disposition"] in KINDS:
            labels[r["recording"]].append(r)
    return read(ARCHIVE / "inventory.json")["recordings"], labels


def code_path(group, key):
    return CACHE / group / (key + ".npz")


def indices(r, n):
    first, last = r["start_sample"], r["stop_sample"]
    middle = int((first + last) / (2*TILE))
    interior = np.unique(np.floor(np.linspace(first, last, 7)[1:-1] / TILE).astype(int))
    return min(middle, n-1), interior.clip(0, n-1)


def train(group, inventory, labels):
    rng = np.random.default_rng(SEED)
    positive = np.zeros((N, len(KINDS)))
    counts = np.zeros(N)
    x, y, weight = [], [], []
    for key, rec in inventory.items():
        if rec["group"] not in ROLES[group]["fit"] or not rec["frames"]:
            continue
        words = np.load(cache_path(key), mmap_mode="r")
        with np.load(code_path(group, key)) as data:
            codes = data["codes"]
        counts += np.bincount(codes, minlength=N)
        idx = rng.choice(len(words), size=min(2000, len(words)), replace=False)
        x.append(words[idx])
        y.extend([0]*len(idx))
        weight.extend([1.]*len(idx))
        for r in labels[key]:
            kind = KINDS.index(r["disposition"])
            _, loc = indices(r, len(words))
            np.add.at(positive[:, kind], codes[loc], 1/len(loc))
            if kind < 2:
                x.append(words[loc])
                y.extend([1+kind]*len(loc))
                weight.extend([1/len(loc)]*len(loc))
    # Multinomial smoothing of empirical word frequencies. No absence labels.
    background = (counts + 1) / (counts.sum() + N)
    # Shrink the empirical distribution towards the background of these groups.
    ratio = np.log((positive + 50*background[:, None]) /
                   ((positive.sum(0) + 50)*background[:, None]))
    x = features(np.concatenate(x))
    y, w = np.asarray(y), np.asarray(weight)
    for k in (1, 2):
        w[y == k] *= .12*(y == 0).sum()/w[y == k].sum()
    clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=10, min_samples_leaf=28,
                                         learning_rate=.08, l2_regularization=5, early_stopping=False,
                                         random_state=SEED)
    clf.fit(x, y, sample_weight=w)
    np.savez(OUT / f"names_{group}.npz", counts=counts, positive=positive, ratio=ratio)
    joblib.dump(clf, CACHE / group / "tile_model.joblib", compress=3)
    return ratio, clf


def inspect(group):
    inv, labels = records()
    ratio, model = train(group, inv, labels)
    held = []
    nearest = {}
    with np.load(OUT / f"dictionary_{group}.npz") as f:
        community, odds = f["community"], f["odds"]
    for key, rec in inv.items():
        if rec["group"] in ROLES[group]["fit"] or not rec["frames"]:
            continue
        words = np.load(cache_path(key), mmap_mode="r")
        with np.load(code_path(group, key)) as data:
            codes = data["codes"]
            distance = data["distance"]
        logits = model.decision_function(features(words))
        raw = (logits[:, 1:] - logits[:, :1]).astype(np.float32)
        np.save(code_path(group, key).with_suffix(".scores.npy"), raw)
        if rec["group"] != group:
            continue
        for idx in np.argsort(distance):
            code = int(codes[idx])
            if code not in nearest or distance[idx] < nearest[code][0]:
                nearest[code] = (float(distance[idx]), key, int(idx))
        for r in labels[key]:
            kind = KINDS.index(r["disposition"])
            i, _ = indices(r, len(codes))
            away = (i + np.array([-3000, -1800, -900, -450, 450, 900, 1800, 3000])) % len(codes)
            row = dict(recording=key, selection=r["selection"], label=KINDS[kind],
                       group=group, tile=i, word=int(codes[i]), community=int(community[codes[i]]),
                       local=None)
            systems = {"word": ratio[codes, kind]}
            if kind < 2:
                systems["local"] = raw[:, kind]
            # Compare a real tile's company to the same word queried at eight
            # displaced times. The query identity is fixed throughout this test.
            at = np.r_[i, away]
            offsets = np.r_[-50:-4, 5:51]
            partners = codes[(at[:, None] + offsets[None]) % len(codes)]
            affinity = odds[codes[i], partners].mean(1)
            row["company"] = float(np.mean((affinity[0] > affinity[1:]) + .5*(affinity[0] == affinity[1:])))
            for name, score in systems.items():
                row[name] = float(np.mean((score[i] > score[away]) + .5*(score[i] == score[away])))
            held.append(row)
    atlas = []
    for word, (_, key, idx) in sorted(nearest.items()):
        x = np.load(cache_path(key), mmap_mode="r")[idx]
        atlas.append(dict(group=group, word=word, family=int(community[word]), recording=key, tile=idx,
                          **{k: float(v) for k, v in zip(NAMES, x)},
                          **{k: float(v) for k, v in zip(KINDS, ratio[word])}))
    return held, atlas


def run(group):
    with threadpool_limits(limits=1):
        return inspect(group)


def tsv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    checks, atlas = [], []
    with ProcessPoolExecutor(4) as pool:
        for held, rows in pool.map(run, ROLES):
            checks.extend(held)
            atlas.extend(rows)
    tsv("marked_centers.tsv", checks)
    tsv("atlas.tsv", atlas)
    report = {}
    for kind in KINDS:
        report[kind] = {}
        for group in ["all", *ROLES]:
            part = [r for r in checks if r["label"] == kind and group in ("all", r["group"])]
            if part:
                report[kind][group] = dict(n=len(part), **{k: float(np.mean([r[k] for r in part]))
                                                  for k in ("word", "local", "company") if part[0][k] is not None})
        print(kind, report[kind]["all"], flush=True)
    save(OUT / "naming.json", report)


if __name__ == "__main__":
    main()
