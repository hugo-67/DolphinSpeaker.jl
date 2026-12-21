"""A protected bank of physical lines, with a sparse secondary route for trills."""
import csv
import numpy as np
from numba import njit

from listen import CACHE, OUT, SR, save
from evaluate import Scored, reference, measure, points, top_mask, score_path, role_map

POLICY = "conservative"
VARIANTS = ("both", "containment", "local")


@njit(cache=True)
def novel(rows, first, order, containment):
    """Time-indexed suppression against all lines and earlier retained backup boxes."""
    starts = np.argsort(rows[:, 0])
    sorted_t = rows[starts, 0]
    active = np.zeros(len(rows), np.bool_)
    active[:first] = True
    longest = (rows[:, 1]-rows[:, 0]).max()
    for i in order:
        a, b, lo, hi = rows[i, :4]
        p = np.searchsorted(sorted_t, a - longest)
        q = np.searchsorted(sorted_t, b)
        duplicate = False
        for k in range(p, q):
            j = starts[k]
            if not active[j]:
                continue
            c, d, r, s = rows[j, :4]
            common = min(b, d)-max(a, c)
            if common < .3*(max(b,d)-min(a,c)):
                if not containment or common < .5*min(b-a, d-c):
                    continue
            if min(hi,s)-max(lo,r) >= .1*(max(hi,s)-min(lo,r)):
                duplicate = True
                break
        active[i] = not duplicate
    return active


def queues(keys, variant):
    primary, backups, source = [], [], {}
    for g, key in keys:
        with np.load(CACHE / "parts" / POLICY / g / (key + ".npz")) as data:
            main, score = data["boxes"], data["probability"]
        with np.load(score_path(g, "wide", key)) as data:
            rows = data["boxes"]
            rank = data["local" if variant == "local" else "both"]
            ids = np.flatnonzero(rows[:, 5] == 1)
        extra = rows[ids]
        both = np.concatenate((main, extra))
        n = len(main)
        order = n + np.argsort(-rank[ids], kind="stable")
        use = novel(both, n, order, variant == "containment")[n:] if len(extra) else np.zeros(0, bool)
        source[key] = (n, ids[use])
        primary.append(Scored(reference()[key], main[:0], main[:0], main, score))
        backups.append(Scored(reference()[key], extra[:0], extra[:0], extra[use], rank[ids[use]]))
    return primary, backups, source


def priority(files, initial, backup):
    scores = np.concatenate([f.scores for f in files])
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), dtype=np.int64)
    rank[order] = np.arange(len(scores))
    # Zero-based indices. The fourth slot after the protected block is a backup.
    if backup:
        slots = initial + 4*rank + 3
    else:
        slots = rank + np.maximum(0, rank-initial)//3
    return np.split(-slots.astype(float)-1, np.cumsum([len(f.scores) for f in files])[:-1])


def combine(keys, variant):
    primary, backups, source = queues(sorted(keys), variant)
    hours = sum(f.recording.frames for f in primary) / SR / 3600
    protected = int(np.floor(20*hours+.5))
    first = priority(primary, protected, False)
    second = priority(backups, protected, True)
    result = []
    for a, b, p, q in zip(primary, backups, first, second, strict=True):
        assert a.recording == b.recording
        rows = np.concatenate((a.boxes, b.boxes))
        result.append(Scored(a.recording, rows[:0], rows[:0], rows, np.r_[p, q]))
    assert len(np.unique(np.concatenate([f.scores for f in result]))) == sum(len(f.scores) for f in result)
    return result, source, hours


def export(name, files, source, mask):
    fields = ["file", "priority", "source", "index", "start", "end", "low", "high"]
    rows = []
    for f in files:
        key = f.recording.key
        n, ids = source[key]
        for j in np.flatnonzero(mask[key]):
            rows.append([key, int(-f.scores[j]), "line" if j < n else "backup",
                         j if j < n else int(ids[j-n]), *f.boxes[j,:4]])
    with (OUT / (name + ".tsv")).open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(sorted(rows, key=lambda r: r[1]))


def run(variant):
    roles = role_map()
    result = dict(calibration={})
    for g, group in roles.items():
        query = [(g, k) for k in group if group[k] == "cut"]
        cal, _, hours = combine(query, variant)
        point = points(cal, [1, 1])["strict"]
        result["calibration"][g] = dict(point=point, hours=hours, rate=point and point["detections"]/hours)
    separate, moved = [], {}
    if all(x["point"] is not None for x in result["calibration"].values()):
        for g, group in roles.items():
            held, _, hours = combine([(g,k) for k in group if group[k] == "held"], variant)
            n = round(result["calibration"][g]["rate"] * hours)
            moved.update(top_mask(held, n))
            separate.extend(held)
    result["transfer"] = measure(separate, moved) if moved else None
    joined = [(g,k) for g, group in roles.items() for k in group if group[k] == "held"]
    files, source, hours = combine(joined, variant)
    for n in (1233, 1957, 3301, 6166, 24305):
        selection = top_mask(files, n)
        result[str(n)] = measure(files, selection)
        result[str(n)]["backup"] = sum(int(mask[source[k][0]:].sum()) for k, mask in selection.items())
        if variant == "both" and n == 6166:
            export("hybrid_50", files, source, selection)
    result["hindsight"] = points(files, [473, 140], [751, 217])
    strict = result["hindsight"]["strict"]
    if strict:
        mask = top_mask(files, strict["detections"])
        result["strict"] = measure(files, mask)
        assert result["strict"]["unmatched"] == strict["fp"]
    save(OUT / "rescue" / f"{variant}.json", result)
    print(variant, result["6166"]["hits"], result["24305"]["hits"], "retrospective",
          strict and strict["fp"], "transfer", result["transfer"] and result["transfer"]["hits"], flush=True)


if __name__ == "__main__":
    for name in VARIANTS:
        run(name)
