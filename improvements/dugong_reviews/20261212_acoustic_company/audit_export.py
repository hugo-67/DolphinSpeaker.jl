"""Independent readback, error census and optional subtype naming of the transferred queue."""
from collections import Counter, defaultdict
import csv
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate import reference, intervals, match, ROLES, KINDS, _matching, Scored, top_mask
from partition import pool
from listen import OUT, ARCHIVE, CACHE, read, save, digest
from operate import verify, assign
from name_words import tsv


def classify(policy):
    # This stage never changes the order, intervals or score thresholds.
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    features = {}
    truth = {}
    for key, rows, x, around, ids in pool(policy):
        targets = reference()[key].targets
        pairs = _matching(targets, rows, .3, .1)
        label = np.full(len(rows), -1, int)
        for i, j, _ in pairs:
            label[j] = KINDS.index(targets[i].kind)
        truth[key] = label
        features[key] = x
    types = {}
    for g, split in ROLES.items():
        train = [k for k in features if inv[k]["group"] in split["fit"]]
        x = np.concatenate([features[k] for k in train])
        y = np.concatenate([truth[k] for k in train])
        clf = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=6, l2_regularization=2,
                                             learning_rate=.08, early_stopping=False, random_state=10)
        clf.fit(x[y >= 0], y[y >= 0])
        for k, value in features.items():
            if inv[k]["group"] == g and len(value):
                types[k] = clf.predict(value)
    return types


def matrix(rows):
    return np.array([[float(r[k]) for k in ("start","end","low","high")] for r in rows]).reshape(-1, 4)


def stats(selected, mode):
    classification, assigned, by_channel, right = Counter(), Counter(), Counter(), Counter()
    ledger = []
    for k, rec in reference().items():
        targets = rec.targets
        rows = [r for r in selected[k] if int(r[mode])]
        boxes = matrix(rows)
        assigned.update(r["channel"] for r in rows)
        pairs = match(intervals(targets), boxes[:, :2], .30)
        used = {}
        for i,j,_ in pairs:
            name = targets[i].kind
            estimate = rows[j]["predicted"]
            used[j] = i
            classification[name + "->" + estimate] += 1
            by_channel[rows[j]["channel"] + "_" + name] += 1
            if name == estimate:
                right[name] += 1
        for j, r in enumerate(rows):
            a, b = boxes[j, :2]
            if j in used:
                category = targets[used[j]].kind
            elif not targets:
                category = "unmarked_file"
            elif any((min(b, t.end)-max(a,t.start)) >= .30*(max(b,t.end)-min(a,t.start)) for t in targets):
                category = "unused_eligible"
            elif any(max(t.start-b, a-t.end) <= .25 for t in targets):
                category = "near"
            else:
                category = "distant"
            ledger.append(dict(recording=k, index=r["index"], channel=r["channel"], category=category,
                               selection=targets[used[j]].selection if j in used else "-", predicted=r["predicted"]))
    return dict(confusion=classification, correctly_named=right, selections=assigned, hits_by_source=by_channel,
                categories=Counter(r["category"] for r in ledger)), ledger


def short_queue():
    types = classify("padded")
    expected = read(OUT / "partition/padded.json")
    files, groups, parent = [], {}, {}
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    for k, rec in reference().items():
        g = inv[k]["group"]
        groups[k] = g
        with np.load(CACHE / "parts/padded" / g / (k + ".npz")) as src:
            parent[k] = src["parent"]
            boxes = src["boxes"]
            files.append(Scored(rec, boxes[:0], boxes[:0], boxes, src["probability"]))
    masks = top_mask(files, 1233)
    records = []
    for f in files:
        k = f.recording.key
        cut = expected["freeze"][groups[k]]["cuts"]["f2"]["cutoff"]
        for j in np.flatnonzero(masks[k] | (f.scores >= cut)):
            a, b, low, high = f.boxes[j, :4]
            records.append(dict(recording=k, parent=int(parent[k][j]), start=a, end=b, low=low, high=high,
                                predicted=KINDS[types[k][j]], score=f.scores[j], review_10=int(masks[k][j]),
                                f2=int(f.scores[j] >= cut)))
    tsv("padded_alerts.tsv", sorted(records, key=lambda r: -r["score"]))
    with (OUT / "padded_alerts.tsv").open() as f:
        exported = list(csv.DictReader(f, delimiter="\t"))
    for flag, profile in [("review_10", "1233"), ("f2", "f2")]:
        subset = defaultdict(list)
        for row in exported:
            if int(row[flag]):
                subset[row["recording"]].append(row)
        point = expected["named"][profile]
        assert sum(map(len, subset.values())) == point["selections"]
        hits = Counter()
        for k, rec in reference().items():
            truth = np.array([(x.start, x.end, x.low, x.high) for x in rec.targets])
            hits.update(rec.targets[i].kind for i in assign(truth, matrix(subset[k])))
        assert hits == point["hits"]


def main():
    for method in ("local", "both"):
        verify(method)
    short_queue()
    types = classify("conservative")
    rows = defaultdict(list)
    with (OUT / "queue_local.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            k = row["recording"]
            j = int(row["index"])
            row["predicted"] = KINDS[types[k][j]] if row["channel"] == "line" else "trill"
            rows[k].append(row)
    named = [r for key in rows for r in rows[key] if int(r["threshold_50"])]
    public_fields = ("recording", "start", "end", "low", "high", "channel", "index", "score", "predicted")
    tsv("transferred_alerts.tsv", [{k: r[k] for k in public_fields} for r in named])
    check = read(OUT / "operating_local.json")["receipts"]
    outcomes = {}
    for mode in ("pooled", "threshold_50", "threshold_15"):
        out, ledger = stats(rows, mode)
        for k in KINDS:
            assert out["categories"][k] == check[mode]["hits"][k]
        assert sum(out["selections"].values()) == check[mode]["selections"]
        if mode == "threshold_50":
            tsv("transferred_assignments.tsv", ledger)
        print(mode, out, flush=True)
        outcomes[mode] = out
    # Exclude one date at a time from the already frozen transferred list.
    days = check["threshold_50"]["days"]
    omitted = {}
    for d in days:
        counts = sum((Counter(v) for day, v in days.items() if day != d), Counter())
        truth = Counter(r.kind for rec in reference().values() if rec.path.name[:8] != d for r in rec.targets)
        omitted[d] = dict(hits={k:counts[k] for k in KINDS}, targets=truth,
                          recall={k:counts[k]/truth[k] for k in KINDS},
                          unmatched=counts["selections"]-sum(counts[k] for k in KINDS))
    save(OUT / "audit.json", dict(metrics=outcomes, omitted=omitted,
         alerts=digest(OUT / "transferred_alerts.tsv"), assignments=digest(OUT / "transferred_assignments.tsv"),
         verified_profiles=12, matching_rules=3))


if __name__ == "__main__":
    main()
