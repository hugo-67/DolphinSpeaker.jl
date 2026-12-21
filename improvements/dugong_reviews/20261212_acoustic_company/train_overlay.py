"""Train matched local and context models on independent overlay recordings."""
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from context import cache_file, role_map
from listen import CACHE, OUT, SR, read, save, digest
from company import ROLES, SEED
from name_words import records

BRANCH = {
    "local": ["local"],
    "alerts": ["local", "marks"],
    "audio": ["local", "company"],
    "both": ["local", "marks", "company"],
    "displaced": ["local", "marks_shift", "company_shift"],
    "audio_displaced": ["local", "marks", "company_shift"]
}
TRAIN = ("local", "alerts", "audio", "both")
POOLS = ("extent", "wide")


def features(item, name):
    return np.column_stack([item[k] for k in BRANCH[name]])


def data(group, key, pool):
    with np.load(cache_file(group, key)) as f:
        n = int(f["strong"]) if pool == "extent" else len(f["boxes"])
        return {key: f[key][:n] for key in f.files if key != "strong"}


def training_labels(boxes, labels):
    weights = np.zeros(len(boxes))
    represented = 0
    for row in labels:
        if row["disposition"] not in ("chirp", "trill"):
            continue
        a, b = row["start_sample"]/SR, row["stop_sample"]/SR
        lo, hi = row["low_hz"], row["high_hz"]
        time = np.minimum(b, boxes[:, 1]) - np.maximum(a, boxes[:, 0])
        band = np.minimum(hi, boxes[:, 3]) - np.maximum(lo, boxes[:, 2])
        eligible = (time >= .3 * (np.maximum(b, boxes[:, 1])-np.minimum(a, boxes[:, 0])))
        eligible &= band >= .1 * (np.maximum(hi, boxes[:, 3])-np.minimum(lo, boxes[:, 2]))
        n = int(eligible.sum())
        if n:
            weights[eligible] += 1/n
            represented += 1
    return weights, represented


def predict(models, item, pool):
    out = {}
    if pool == "extent":
        out["mined"] = item["local"][:, 9].astype(float)
    for name in BRANCH:
        clf = models[name] if name in models else models["both"]
        score = np.empty(0)
        if len(item["local"]):
            score = clf.decision_function(features(item, name)) + .30*item["local"][:, -1]
        out[name] = score
    return out


def score_path(group, pool, key):
    return CACHE / "rank" / group / pool / (key + ".npz")


def run(group):
    with threadpool_limits(limits=1):
        return fit(group)


def fit(group):
    inv, labels = records()
    roles = role_map()[group]
    train = [k for k in roles if roles[k] == "overlay"]
    assert all(inv[k]["group"] == ROLES[group]["calibration"] for k in train)
    assert all(inv[k]["group"] not in ROLES[group]["fit"] for k in roles)
    report = {}
    for pool in POOLS:
        rows = [data(group, k, pool) for k in train]
        inputs = {k: np.concatenate([s[k] for s in rows]) for k in ("local", "marks", "company")}
        parts = [training_labels(s["boxes"], labels[k]) for s, k in zip(rows, train)]
        weights = np.concatenate([v for v, n in parts])
        represented = sum(n for v, n in parts)
        assert np.isclose(weights.sum(), represented)
        y = weights > 0
        weights[y] *= .10 * (~y).sum()/represented
        weights[~y] = 1
        models = {}
        for name in TRAIN:
            clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=5, min_samples_leaf=24,
                                                 learning_rate=.07, l2_regularization=10, early_stopping=False,
                                                 random_state=SEED)
            clf.fit(features(inputs, name), y, sample_weight=weights)
            models[name] = clf
        folder = CACHE / "rank" / group / pool
        folder.mkdir(exist_ok=True, parents=True)
        joblib.dump(models, folder / "models.joblib", compress=3)
        result = dict(fit_files=train, rows=len(y), positive_rows=int(y.sum()), represented=represented,
                      model_sha256=digest(folder / "models.joblib"), outputs={})
        for key, role in roles.items():
            if role == "overlay":
                continue
            item = data(group, key, pool)
            scores = predict(models, item, pool)
            path = score_path(group, pool, key)
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez(path, boxes=item["boxes"], ids=item["ids"], **scores)
            result["outputs"][key] = digest(path)
        report[pool] = result
        print(group, pool, len(y), "proposals", represented, "represented calls", flush=True)
    return group, report


if __name__ == "__main__":
    manifest = read(OUT / "candidates.json")
    assert manifest["roles"] == role_map()
    for r in manifest["files"]:
        assert r["output"] == digest(cache_file(r["group"], r["key"]))
    with ProcessPoolExecutor(4) as workers:
        report = dict(workers.map(run, ROLES))
    save(OUT / "training.json", report)
