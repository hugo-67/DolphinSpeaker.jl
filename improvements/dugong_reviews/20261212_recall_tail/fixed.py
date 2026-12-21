"""One fixed-count test after the local candidate audit, specified in FIXED_BUDGET.md."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from tail import HERE, REPLAY, SLOTS, hit_ids, nearby, overlap_flags, streams
from project import SR, dump, inputs, read
from metrics import Scored, top_mask
from measure import reference, summarize
from parent_audit import assign


def restrict(item, mask):
    return Scored(item.recording, item.raw, item.reduced, item.boxes[mask], item.scores[mask])


def prefix(items, n):
    masks = top_mask(items.values(), n)
    return {key: restrict(item, masks[key]) for key, item in items.items()}


def size(items):
    return sum(len(item.scores) for item in items.values())


def protect(items, budget, leading):
    initial = top_mask(items.values(), budget)
    core = top_mask(items.values(), leading)
    protected = {key: core[key] | (initial[key] & (item.boxes[:, 5] == 1))
                 for key, item in items.items()}
    n = sum(int(mask.sum()) for mask in protected.values())
    # Retain the better half of the unprotected queue, with stable score ties.
    free = {key: restrict(item, ~protected[key]) for key, item in items.items()}
    half = top_mask(free.values(), (budget - n + 1) // 2)
    for key, mask in protected.items():
        mask[~mask] = half[key]
        assert np.all(initial[key][mask])
    return protected


def export_queue(items, keep, eligible, local_masks, anchors):
    """Save the 50/h extent queue with file-relative IDs for independent review."""
    path = HERE / "selections_50.tsv"
    with path.open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["recording", "extent_id_1based", "route", "start_s", "end_s", "low_hz",
                         "high_hz", "verifier_type", "time_score", "cnn_confidence"])
        for key, item in items.items():
            local_ids = np.flatnonzero(eligible[key])[local_masks[key]]
            seeds = anchors[key].boxes
            for index in np.concatenate([np.flatnonzero(keep[key]), local_ids]):
                start, end, low, high, confidence, kind = item.boxes[index, :6]
                route = "protected" if keep[key][index] else "local"
                if route == "local":
                    # Verify the pair directly, independently of the support sweep.
                    near = np.abs(seeds[:, :2].mean(axis=1) - (start + end) / 2) <= 5
                    gap = np.maximum(seeds[:, 0] - end, start - seeds[:, 1])
                    pairs = seeds[near & (gap >= .35)]
                    assert len(pairs) >= 2 and pairs[:, 0].max() - pairs[:, 1].min() >= .35
                writer.writerow([key, index + 1, route, start, end, low, high,
                                 ("chirp", "trill")[int(kind)], item.scores[index], confidence])


def rerank(items, anchors, weak, keep, shifted, budget):
    local, additions = {}, {}
    retained, eligible = {}, {}
    for key, item in items.items():
        seeds = anchors[key].boxes
        seconds = item.recording.frames / SR
        retained[key] = item.boxes[keep[key]]
        supported = nearby(item.boxes, seeds, seconds, shifted) == 2
        eligible[key] = supported & ~keep[key]
        local[key] = restrict(item, eligible[key])
        additions[key] = restrict(weak[key], nearby(weak[key].boxes, seeds, seconds, shifted) == 2)
    slots = budget - sum(map(len, retained.values()))
    # Both local pools have enough extent candidates to fill all slots on April.
    assert size(local) >= slots
    queues = {}
    for pool in ("extent", "wide"):
        weak_slots = 0 if pool == "extent" else round(slots * size(additions) / (size(local) + size(additions)))
        local_masks = top_mask(local.values(), slots - weak_slots)
        second = prefix(additions, weak_slots)
        queues[pool] = {key: np.concatenate([retained[key], local[key].boxes[local_masks[key]], second[key].boxes])
                        for key in items}
        if budget == 6166 and pool == "extent" and not shifted:
            export_queue(items, keep, eligible, local_masks, anchors)
    return queues


def recount(queues, budget):
    report, ledger = {}, []
    for name, selections in queues.items():
        assert sum(map(len, selections.values())) == budget
        metrics, _ = summarize(selections, iou=.30, joint=False, detail=True)
        joint, _ = summarize(selections, iou=.30, joint=True, detail=False)
        tight, _ = summarize(selections, iou=.50, joint=False, detail=False)
        report[name] = {k: metrics[k] for k in ("selections", "hits", "tp", "unmatched", "by_date")}
        report[name].update(joint=joint["hits"], tight=tight["hits"],
                            isolated=metrics["strata"]["no_other_call_30s"])
    for key, record in reference().items():
        assigned = {name: hit_ids(record, sel[key]) for name, sel in queues.items()}
        refs = np.array([(r.start, r.end, r.low, r.high) for r in record.targets])
        for name, sel in queues.items():
            assert assign(refs, sel[key]) == assigned[name]
        for i, event in enumerate(record.targets):
            pieces = overlap_flags(event, queues["real_wide"][key])[0]
            ledger.append(dict(key=key, selection=event.selection, kind=event.kind,
                               pieces_in_wide=pieces,
                               **{name: int(i in hits) for name, hits in assigned.items()}))
    for name, stats in report.items():
        assert Counter(r["kind"] for r in ledger if r[name]) == stats["hits"]
        gained = [r for r in ledger if r[name] and not r["original"]]
        lost = [r for r in ledger if not r[name] and r["original"]]
        stats["gains"] = Counter(r["kind"] for r in gained)
        stats["losses"] = Counter(r["kind"] for r in lost)
        stats["gain_outside_april_11"] = sum(r[name] - r["original"] for r in ledger
                                              if not Path(r["key"]).name.startswith("20260411"))
        print(name, stats["hits"], stats["joint"], stats["isolated"], stats["gain_outside_april_11"])
    suffix = "" if budget == SLOTS else f"_{budget}"
    with (HERE / f"fixed_events{suffix}.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=ledger[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    return report


def main():
    replay = read(REPLAY)
    inventory, _ = inputs()
    items, seeds, weak = {}, {}, {}
    for key, record in reference().items():
        meta = inventory[key]
        files = streams(record, meta, replay["cohorts"][meta["group"]])
        items[key], seeds[key] = files["time"], files["extent"]
        lower = files["lower"]
        weak[key] = restrict(lower, lower.boxes[:, 4] < .075)
        assert np.all(items[key].boxes[:, 4] >= .075)
    anchors = prefix(seeds, 6166)
    for budget, leading in ((SLOTS, 6166), (1233, 308), (6166, 1542)):
        keep = protect(items, budget, leading)
        queues = {"original": {k: v.boxes for k, v in prefix(items, budget).items()}}
        for label, shifted in (("real", False), ("shift", True)):
            for pool, results in rerank(items, anchors, weak, keep, shifted, budget).items():
                queues[f"{label}_{pool}"] = results
        report = recount(queues, budget)
        expected = {SLOTS: 884, 1233: 348, 6166: 734}
        assert report["original"]["tp"] == expected[budget]
        suffix = "" if budget == SLOTS else f"_{budget}"
        dump(HERE / f"fixed{suffix}.json",
             dict(retained=sum(int(mask.sum()) for mask in keep.values()), results=report))


if __name__ == "__main__":
    main()
