"""Audit weak-route contributions and correlated date sensitivity on saved queues."""
from collections import Counter, defaultdict
import csv
import numpy as np

from listen import OUT, read, save
from evaluate import reference, match, intervals, KINDS
from audit_export import matrix
from company import SEED


def assignment(rows):
    boxes = matrix(rows)
    return boxes[:, :2]


def contribution(method):
    groups = defaultdict(list)
    with (OUT / f"queue_{method}.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["threshold_50"]):
                groups[row["recording"]].append(row)
    totals = Counter()
    hits = {}
    for k, rec in reference().items():
        target = intervals(rec.targets)
        lines = [r for r in groups[k] if r["channel"] == "line"]
        before = {i for i, _, _ in match(target, assignment(lines), .30)}
        after = {i for i, _, _ in match(target, assignment(groups[k]), .30)}
        totals.update(lines=len(lines), extra=len(groups[k])-len(lines))
        for label, ids in (("primary", before), ("all", after), ("gained", after-before),
                           ("lost", before-after)):
            totals.update(label+"_"+rec.targets[i].kind for i in ids)
        hits.setdefault(rec.path.name[:8], Counter()).update(rec.targets[i].kind for i in after)
    return dict(counts=totals, by_date=hits)


def resample(profile):
    inv = reference()
    keys = sorted(profile["days"])
    blocks = []
    for day in keys:
        group = Counter(r.kind for rec in inv.values() if rec.path.name.startswith(day) for r in rec.targets)
        d = profile["days"][day]
        blocks.append([group[k] for k in KINDS] + [d.get(k,0) for k in KINDS] + [d["selections"]])
    blocks = np.array(blocks)
    rng = np.random.default_rng(SEED)
    rows = blocks[rng.integers(len(keys), size=(10000, len(keys)))].sum(axis=1)
    valid = (rows[:, :2] > 0).all(1)
    rows = rows[valid]
    recall = rows[:, 2:4]/rows[:, :2]
    precision = rows[:, 2:4].sum(1)/rows[:, 4]
    return dict(valid=int(valid.sum()), replicates=10000,
                recall_quantiles_025_50_975=np.quantile(recall, [.025,.5,.975], axis=0).tolist(),
                agreement_quantiles_025_50_975=np.quantile(precision, [.025,.5,.975]).tolist(),
                fraction_both_over_90=float(np.mean((recall > .90).all(1))))


def main():
    results = {}
    for name in ("local","both"):
        report = read(OUT / f"operating_{name}.json")["receipts"]["threshold_50"]
        diagnostics = contribution(name)
        for k in KINDS:
            assert diagnostics["counts"]["all_"+k] == report["hits"][k]
        results[name] = dict(components=diagnostics, resampling=resample(report))
        print(name, diagnostics["counts"], results[name]["resampling"])
    save(OUT / "sensitivity.json", results)


if __name__ == "__main__":
    main()
