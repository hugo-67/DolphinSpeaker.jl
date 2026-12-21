"""Fit acoustic words and their short-lag excess associations without label access."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans
from threadpoolctl import threadpool_limits

from listen import ARCHIVE, CACHE, OUT, cache_path, read, save, digest

N = 256
LAGS = [5, 8, 13, 20, 32, 50]
SHIFT = 900
SEED = 12122026
ROLES = read(ARCHIVE / "splits.json")["rotations"]


def features(x):
    z = x.astype(np.float32)
    z[:, 0] = np.log2(z[:, 0] / 3000)
    z[:, 16:28] = z[:, 16:28].clip(-5, 8)
    z[:, 28:] = (z[:, 28:] - 3).clip(0, 24)
    return z


def transform(x, center, scale):
    z = ((features(x) - center) / scale).clip(-4, 4)
    z[:, 0] *= 1.8
    z[:, 16:28] *= .65
    z[:, 28:] *= .35
    return z


def dictionary(keys, rng):
    draws = []
    for key in keys:
        x = np.load(cache_path(key), mmap_mode="r")
        if not len(x):
            continue
        # Balance time sampling with uncommon tonal and broadband gestures.
        strength = x[:, 2].astype(float)
        pulse = x[:, 5].astype(float)
        p = 1 + 15 * (strength >= 12) + 60 * (strength >= 16) + 10 * (pulse >= 16)
        idx = rng.choice(len(x), size=min(3600, len(x)), replace=False, p=p/p.sum())
        draws.append(x[idx])
    sample = np.concatenate(draws)
    raw = features(sample)
    center = raw.mean(0)
    scale = np.maximum(raw.std(0), .001)
    x = transform(sample, center, scale)
    model = MiniBatchKMeans(N, batch_size=4096, n_init=1, random_state=SEED, max_iter=60,
                            reassignment_ratio=.001)
    model.fit(x)
    return model.cluster_centers_, center, scale


def encode(x, centers, mean, scale):
    y = transform(x, mean, scale)
    d = (y*y).sum(1)[:, None] + (centers*centers).sum(1) - 2 * (y @ centers.T)
    codes = d.argmin(1)
    return codes.astype(np.uint8), d[np.arange(len(y)), codes]


def pairs(code):
    """Use exactly the same initial tiles in real and two displaced counts."""
    near, far = np.zeros((2, N, N))
    v = code.astype(np.int32)
    for lag in LAGS:
        anchor = v[:-lag] * N
        for shift in (0, SHIFT, -SHIFT):
            indices = anchor + np.roll(v, shift)[lag:]
            hist = np.bincount(indices, minlength=N*N).reshape(N, N)
            if not shift:
                near += hist
            else:
                far += hist * .5
    return near + near.T, far + far.T


def associations(near, far):
    # Shrink rare pairs toward no effect. Marginal frequencies can be very skewed.
    odds = np.log((near + 12) / (far + 12))
    excess = np.maximum(near - far, 0) * (near / (near + 24))
    norm = np.sqrt(excess.sum(1) + 20)
    weights = excess / np.outer(norm, norm)
    values, vectors = np.linalg.eigh(weights)
    embedding = vectors[:, -12:] * np.maximum(values[-12:], 0)
    unit = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
    group = KMeans(12, n_init=10, random_state=SEED).fit_predict(unit)
    return odds, group, embedding


def test_pair(code, odds, strong, remove_self):
    # On each trial ask which of two partners belongs closer in time.
    v = code.astype(np.int32)
    total = np.zeros(3)
    for lag in LAGS:
        a, b = v[:-lag], v[lag:]
        c = np.roll(v, SHIFT)[lag:]
        mask = strong[:-lag].copy()
        if remove_self:
            mask &= (b != a) & (c != a)
        delta = odds[a[mask], b[mask]] - odds[a[mask], c[mask]]
        total += [len(delta), (delta > 0).sum(), (delta == 0).sum()]
    return total


def fit(rotation):
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    keys = sorted(inventory)
    train = [k for k in keys if inventory[k]["group"] in ROLES[rotation]["fit"]]
    held = [k for k in keys if inventory[k]["group"] == rotation]
    assert set(train).isdisjoint(held)
    folder = CACHE / rotation
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        centers, mean, scale = dictionary(train, np.random.default_rng(SEED))
        near, far = np.zeros((2, N, N))
        for key in keys:
            x = np.load(cache_path(key), mmap_mode="r")
            codes, distance = encode(x, centers, mean, scale)
            path = folder / (key + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, codes=codes, distance=distance)
            if key in train:
                pair, control = pairs(codes)
                near += pair
                far += control
        odds, groups, embedding = associations(near, far)
    assert near.sum() == far.sum()
    np.savez_compressed(OUT / f"dictionary_{rotation}.npz", centers=centers, mean=mean, scale=scale,
                        near=near, far=far, odds=odds, community=groups, embedding=embedding)
    checks = {}
    for key in held:
        x = np.load(cache_path(key), mmap_mode="r")
        with np.load(folder / (key + ".npz")) as f:
            v = f["codes"]
        salient = (x[:, 2] >= 12) | (x[:, 5] >= 16)
        checks[key] = {label: test_pair(v, odds, mask, distinct).tolist()
                       for label, mask, distinct in (("all", np.ones(len(x), bool), False),
                                                     ("salient", salient, False),
                                                     ("salient_distinct", salient, True))}
    aggregate = {}
    for label in ("all", "salient", "salient_distinct"):
        count, wins, ties = np.sum([s[label] for s in checks.values()], 0)
        aggregate[label] = dict(trials=int(count), fraction=(wins+.5*ties)/count)
    print(rotation, aggregate, flush=True)
    return rotation, dict(fit=ROLES[rotation]["fit"], trials=checks, totals=aggregate)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    exposure = read(OUT / "exposure.json")
    for key, entry in exposure["files"].items():
        assert digest(cache_path(key)) == entry["array"]
    with ProcessPoolExecutor(args.workers) as pool:
        checks = dict(pool.map(fit, ROLES))
    save(OUT / "blind_pairs.json", checks)


if __name__ == "__main__":
    main()
