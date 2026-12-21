"""Freeze on reserved files, then score every held file, including zero-output cases."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import csv

import numpy as np
from scipy.special import expit

from listen import ARCHIVE, CACHE, OUT, SR, read, save, digest
from train_overlay import POOLS, BRANCH, ROLES, role_map, score_path
from project import ASSEMBLY
from recount_archive import Saved, acoustic_groups, extents, load_inputs
from corpus import Recording, Label, KINDS
from metrics import Scored, _matching, _curve_row, _blocks, top_mask
from scoring import threshold_curve
from event import intervals, match
from measure import counts, subtype_strata

BUDGETS = (247, 1233, 6166, 24305)
METHODS = [(p, arm) for p in POOLS for arm in BRANCH] + [("extent", "mined")]


@lru_cache
def reference():
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    records = {k: Recording(Path(k), v["frames"], 1, []) for k, v in inv.items()}
    for r in read(ARCHIVE / "annotations.json"):
        rec = records[r["recording"]]
        rec.labels.append(Label(rec.path.name, r["selection"], r["start_sample"]/SR, r["stop_sample"]/SR,
                                r["low_hz"], r["high_hz"], r["disposition"], r["faint"], r["note"]))
    return records


def comparator():
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    path = ASSEMBLY / "INFERENCE_FREEZE.json"
    frozen, sha = read(path)["calibration_inputs"], digest(path)
    totals = {}
    for g, roles in role_map().items():
        found = Counter()
        for key, role in roles.items():
            if role != "cut":
                continue
            meta = inv[key]
            rec = reference()[key]
            item = load_inputs(Saved(ARCHIVE, g, meta["group"], key), "box-only", meta, ASSEMBLY, sha)
            order = np.lexsort((np.arange(len(item.scores)), -item.scores))
            rep = acoustic_groups(item.boxes, order, item.paths, item.tracks)
            boxes = extents(item.boxes, rep, item.paths, item.tracks, rec.frames)
            mask = (rep == np.arange(len(boxes))) & (item.scores >= frozen[g]["box-only"]["f2"])
            pairs = match(intervals(rec.targets), boxes[mask, :2], .30)
            found.update(rec.targets[i].kind for i, j, value in pairs)
        totals[g] = [found[k] for k in KINDS]
    return totals


def load(group, role, pool, arm):
    result = []
    for key, section in role_map()[group].items():
        if section != role:
            continue
        with np.load(score_path(group, pool, key)) as z:
            boxes = z["boxes"]
            scores = expit(z[arm].astype(float))
        result.append(Scored(reference()[key], boxes[:0], boxes[:0], boxes, scores))
    return result


def least(curve, target):
    valid = [r for r in curve if all(x >= y for x, y in zip(r["hits"], target, strict=True))]
    return min(valid, key=lambda r: (r["fp"], r["detections"]), default=None)


def points(files, moderate, strict=None):
    curve = [_curve_row(x) for x in threshold_curve(_blocks(files), .30)]
    if strict is None:
        strict = [int(.90*n)+1 for n in curve[0]["totals"]]
    return dict(f2=max(curve, key=lambda r: (r["f2"], r["cutoff"])),
                moderate=least(curve, moderate), strict=least(curve, strict), ceiling=curve[-1])


def freeze(job):
    pool, arm, targets = job
    results = {g: points(load(g, "cut", pool, arm), targets[g]) for g in ROLES}
    return pool + "/" + arm, results


def measure(files, selection, writer=None, profile=None):
    by_date = defaultdict(Counter)
    types, joint, tight, isolated = Counter(), Counter(), Counter(), Counter()
    for item in files:
        rec = item.recording
        rows = item.boxes[selection[rec.key]]
        date = rec.path.name[:8]
        block = by_date[date]
        block.update(selections=len(rows), frames=rec.frames, reference=len(rec.targets))
        time = match(intervals(rec.targets), rows[:, :2], .30)
        stricter = match(intervals(rec.targets), rows[:, :2], .50)
        both = _matching(rec.targets, rows, .30, .10)
        types.update(rec.targets[i].kind for i, _, _ in time)
        tight.update(rec.targets[i].kind for i, _, _ in stricter)
        joint.update(rec.targets[i].kind for i, _, _ in both)
        block.update(rec.targets[i].kind for i, _, _ in time)
        solo = subtype_strata(rec)["no_other_call_30s"]
        isolated.update(rec.targets[i].kind for i, _, _ in time if i in solo)
        if writer is not None:
            assigned = {i: j for i, j, _ in time}
            compatible = {i for i, j, _ in both}
            ids = np.flatnonzero(selection[rec.key])
            for i, r in enumerate(rec.targets):
                writer.writerow([profile, rec.key, r.selection, r.kind, int(i in solo), int(i in compatible),
                                 int(ids[assigned[i]]) if i in assigned else -1])
    total = sum(by_date.values(), Counter())
    result = counts(total["selections"], total["reference"], types, total["frames"])
    assert total["reference"] == 1074 and np.isclose(result["hours"], 123.31888888889)
    return dict(result, time50=tight, joint=joint, isolated=isolated, days=by_date)


def evaluate(method):
    pool, arm = method
    name = pool + "/" + arm
    calibration = read(OUT / "cutoffs.json")["points"][name]
    files = [item for g in ROLES for item in load(g, "held", pool, arm)]
    assert len(files) == 150
    report = {}
    folder = OUT / "profiles"
    folder.mkdir(exist_ok=True)
    stem = f"{pool}_{arm}"
    ledger = CACHE / (stem + ".tsv")
    with ledger.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["profile", "key", "selection", "kind", "isolated", "joint", "index"])
        for slots in BUDGETS:
            report[str(slots)] = measure(files, top_mask(files, slots), writer, str(slots))
        for target in ("f2", "moderate", "strict"):
            if any(row[target] is None for row in calibration.values()):
                report[target] = None
                continue
            groups = read(ARCHIVE / "inventory.json")["recordings"]
            masks = {x.recording.key: x.scores >= calibration[groups[x.recording.key]["group"]][target]["cutoff"]
                     for x in files}
            report[target] = measure(files, masks, writer, target)
    report["hindsight"] = points(files, [473, 140], [751, 217])
    for target in ("moderate", "strict"):
        p = report["hindsight"][target]
        if p:
            result = measure(files, {x.recording.key: x.scores >= p["cutoff"] for x in files})
            assert p["fp"] == result["unmatched"] and p["hits"] == [result["hits"][k] for k in KINDS]
    save(folder / (stem + ".json"), report)
    print(name, [report[str(n)]["tp"] for n in BUDGETS], "strict",
          (report["hindsight"]["strict"] or {}).get("fp"), flush=True)
    return name, report


def main():
    train = read(OUT / "training.json")
    for g in ROLES:
        for pool in POOLS:
            for key, sha in train[g][pool]["outputs"].items():
                assert digest(score_path(g, pool, key)) == sha
    targets = comparator()
    print("Reserved-file target counts", targets, flush=True)
    with ProcessPoolExecutor(4) as workers:
        cutoffs = dict(workers.map(freeze, [(pool, arm, targets) for pool, arm in METHODS]))
        save(OUT / "cutoffs.json", dict(targets=targets, points=cutoffs,
                                         training=digest(OUT / "training.json")))
        summary = dict(workers.map(evaluate, METHODS))
    for model in summary.values():
        for key in model:
            if model[key]:
                model[key].pop("days", None)
    save(OUT / "results.json", summary)


if __name__ == "__main__":
    main()
