"""Offline quotas within independent batches and numerical cutoff transfer."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import numpy as np

from listen import OUT, SR, save, read
from rescue import queues, priority
from evaluate import Scored, top_mask, measure, role_map, ROLES, reference
from parent_audit import assign

MODES = ("both", "local")


def quota(first, second, rate):
    hours = sum(x.recording.frames for x in first) / SR / 3600
    protected = round(20*hours)
    ranked = []
    for x, y, p, q in zip(first, second, priority(first, protected, False),
                          priority(second, protected, True), strict=True):
        assert x.recording.key == y.recording.key
        ranked.append(Scored(x.recording, x.raw, x.reduced, np.vstack([x.boxes, y.boxes]), np.r_[p,q]))
    return top_mask(ranked, round(rate*hours))


def calibration(keys, method, rate):
    first, second, _ = queues(sorted(keys), method)
    use = quota(first, second, rate)
    left, right = [], []
    for x, y in zip(first, second):
        selected = use[x.recording.key]
        left.extend(x.scores[selected[:len(x.scores)]])
        right.extend(y.scores[selected[len(x.scores):]])
    return dict(primary=float(min(left)) if left else None, backup=float(min(right)) if right else None,
                counts=[len(left),len(right)])


def partitions(keys, label):
    sets = defaultdict(list)
    for i, (g, key) in enumerate(keys):
        part = {"pooled": "all", "group": g, "date": Path(key).name[:8], "file": key}[label]
        sets[part].append(i)
    return sets.values()


def check(method):
    roles = role_map()
    keys = sorted((g, k) for g, group in roles.items() for k, r in group.items() if r == "held")
    first, second, sources = queues(keys, method)
    files = [Scored(x.recording, x.raw, x.reduced, np.vstack([x.boxes, y.boxes]), np.r_[x.scores, y.scores])
             for x, y in zip(first, second, strict=True)]
    masks = {}
    for label in ("pooled", "group", "date", "file"):
        selection = {}
        for idx in partitions(keys, label):
            selection.update(quota([first[i] for i in idx], [second[i] for i in idx], 50))
        masks[label] = selection
    cuts = {}
    for rate in (15, 50):
        target = f"threshold_{rate}"
        cuts[target] = {}
        for g in ROLES:
            cut_files = [(g, k) for k in roles[g] if roles[g][k] == "cut"]
            cuts[target][g] = calibration(cut_files, method, rate)
        mask = {}
        for (g, key), a, b in zip(keys, first, second, strict=True):
            p = cuts[target][g]
            mask[key] = np.r_[a.scores >= p["primary"],
                              b.scores >= (p["backup"] if p["backup"] is not None else np.inf)]
        masks[target] = mask
    res = {}
    for label, selection in masks.items():
        value = measure(files, selection)
        if label == "pooled":
            old = read(OUT / "rescue" / f"{method}.json")["6166"]
            assert value["days"] == old["days"]
        res[label] = value
        print(method, label, value["hits"], value["joint"], value["unmatched"], value["selections"], flush=True)
    with (OUT / f"queue_{method}.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["recording", "channel", "index", "start", "end", "low", "high", "score", *masks])
        for f in files:
            key = f.recording.key
            n, idx = sources[key]
            flags = np.column_stack([m[key] for m in masks.values()])
            for j in np.flatnonzero(flags.any(1)):
                writer.writerow([key, "line" if j < n else "backup", j if j < n else int(idx[j-n]),
                                 *f.boxes[j,:4], f.scores[j], *flags[j].astype(int)])
    save(OUT / f"operating_{method}.json", dict(thresholds=cuts, receipts=res))
    verify(method)


def verify(method):
    report = read(OUT / f"operating_{method}.json")
    tables = {mode: defaultdict(list) for mode in report["receipts"]}
    with (OUT / f"queue_{method}.tsv").open() as stream:
        seen = set()
        for row in csv.DictReader(stream, delimiter="\t"):
            identity = (row["recording"], row["channel"], row["index"])
            assert identity not in seen
            seen.add(identity)
            for mode in tables:
                if int(row[mode]):
                    tables[mode][row["recording"]].append([float(row[x]) for x in ("start", "end", "low", "high")])
    for mode, by_file in tables.items():
        value = report["receipts"][mode]
        assert sum(map(len, by_file.values())) == value["selections"]
        for key, iou, joint in (("hits", .30, False), ("joint", .30, True), ("time50", .50, False)):
            counts = Counter()
            for name, rec in reference().items():
                truth = np.array([(x.start, x.end, x.low, x.high) for x in rec.targets])
                ids = assign(truth, np.array(by_file[name]), iou, joint)
                counts.update(rec.targets[i].kind for i in ids)
            assert counts == value[key], (mode, key, counts, value[key])


if __name__ == "__main__":
    for variant in MODES:
        check(variant)
