"""Event counting and event-level diagnostics shared by archive and new inference."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import csv

import numpy as np

from project import ART, CFG, KINDS, SR, dump, inputs
from common import april
from event import intervals, iou_matrix, match
from metrics import _matching, _strata
from raven_io import read_table, write_table

IOUS = CFG["evaluation"]["ious"]
BAND = CFG["evaluation"]["band_iou"]


@lru_cache
def reference():
    import audio_compat
    events = []
    previous_log = audio_compat.log_error

    def handle(operation, error, **context):
        events.append(dict(operation=operation, detail=str(error), **context))

    try:
        audio_compat.log_error = handle
        records, _, inventory = april(ART / "reference")
    finally:
        audio_compat.log_error = previous_log
    dump(ART / "reference" / "audio_compatibility.json", events)
    if inventory["recordings"] != inputs()[0]:
        raise ValueError("Current April recordings differ from the input bank")
    return records


def counts(selections, n, hits, frames):
    total = int(sum(hits.values()))
    fp, fn = int(selections-total), int(n-total)
    hours = frames/SR/3600
    return dict(hits={k: int(hits[k]) for k in KINDS}, tp=total, unmatched=fp, fn=fn, n=n,
                selections=selections, hours=hours,
                precision=total/selections if selections else None,
                unmatched_per_hour=fp/hours if hours else None,
                f2=5*total/(5*total+4*fn+fp) if n or selections else None)


def subtype_strata(record):
    truth = record.targets
    old = {name: set(indices) for name, indices in _strata(truth).items()}
    old["no_other_call_30s"], old["no_same_type_30s"], old["overlapping_target"] = set(), set(), set()
    old["overlapping_pulse_or_boat"], old["long_trill_ge_1s"] = set(), set()
    nuisance = [x for x in record.labels if x.kind in {"pulse", "boat"}]
    for i, t in enumerate(truth):
        gap_and_label = [(max(q.start-t.end, t.start-q.end, 0), q)
                         for j, q in enumerate(truth) if j != i]
        if all(gap > 30 for gap, _ in gap_and_label):
            old["no_other_call_30s"].add(i)
        if all(gap > 30 for gap, q in gap_and_label if q.kind == t.kind):
            old["no_same_type_30s"].add(i)
        if any(t.start < q.end and t.end > q.start for _, q in gap_and_label):
            old["overlapping_target"].add(i)
        if any(t.start < q.end and t.end > q.start for q in nuisance):
            old["overlapping_pulse_or_boat"].add(i)
        if t.kind == "trill" and t.end - t.start >= 1:
            old["long_trill_ge_1s"].add(i)
    old["clustered_call_30s"] = set(range(len(truth))) - old["no_other_call_30s"]
    return old


def matches(record, boxes, iou, joint):
    if joint:
        return _matching(record.targets, boxes, iou, BAND)
    return match(intervals(record.targets), boxes[:, :2], iou)


def fragment_counts(truth, boxes, joint_matches, iou):
    counts_out = Counter()
    if not len(truth) or not len(boxes):
        return counts_out
    order = np.argsort(boxes[:, 0], kind="stable")
    rows = boxes[order]
    longest = np.max(rows[:, 1]-rows[:, 0])
    matched = set(j for _, j, _ in joint_matches)
    eligible_ids = set()
    partial_counts = np.zeros(len(boxes), np.int32)
    for q in truth:
        a = np.searchsorted(rows[:, 0], q.start-longest)
        b = np.searchsorted(rows[:, 0], q.end)
        close = rows[a:b]
        if not len(close):
            continue
        candidate_ids = order[a:b]
        band = iou_matrix(np.array([[q.low, q.high]]), close[:, 2:4])[0] >= BAND
        temporal = iou_matrix(np.array([[q.start, q.end]]), close[:, :2])[0]
        overlap = np.maximum(0, np.minimum(q.end, close[:, 1])-np.maximum(q.start, close[:, 0]))
        shorter = np.minimum(q.end-q.start, close[:, 1]-close[:, 0])
        eligible = band & (temporal >= iou)
        partial = band & (overlap >= .50*shorter)
        eligible_ids.update(candidate_ids[eligible])
        partial_counts[candidate_ids[partial]] += 1
        pref = f"{q.kind}_"
        counts_out[pref+"references_with_multiple_joint_boxes"] += int(eligible.sum() > 1)
        counts_out[pref+"references_with_multiple_partial_or_whole_boxes"] += int(partial.sum() > 1)
        counts_out[pref+"references_with_partial_but_no_joint_box"] += int(partial.any() and not eligible.any())
    counts_out["unused_joint_eligible_outputs"] = len(eligible_ids - matched)
    counts_out["outputs_partially_covering_multiple_references"] = int(np.count_nonzero(partial_counts > 1))
    return counts_out


def summarize(selected, iou=.30, joint=False, detail=True):
    records = reference()
    by_date = defaultdict(lambda: [0, 0, Counter(), 0])
    by_file, strata, confusion, frag, pairs_out = {}, defaultdict(Counter), Counter(), Counter(), []
    pooled_hits, pooled_targets = Counter(), Counter()
    pooled_alerts, frames = 0, 0
    for key, boxes in selected.items():
        record = records[key]
        truth = record.targets
        pairs = matches(record, boxes, iou, joint)
        hit_count = Counter(truth[i].kind for i, _, _ in pairs)
        n, exp, date = len(truth), record.frames, record.path.name[:8]
        by_date[date][0] += len(boxes)
        by_date[date][1] += n
        by_date[date][2].update(hit_count)
        by_date[date][3] += exp
        pooled_hits.update(hit_count)
        pooled_targets.update(q.kind for q in truth)
        pooled_alerts += len(boxes)
        frames += exp
        hit_ids = {i for i, _, _ in pairs}
        for i, j, value in pairs:
            subtype = KINDS[int(boxes[j, 5])]
            confusion[truth[i].kind + "->" + subtype] += 1
            if detail:
                pairs_out.append((key, truth[i].selection, truth[i].kind, j, subtype, value))
        if detail:
            by_file[key] = dict(**counts(len(boxes), n, hit_count, exp), frames=exp,
                                targets={k: sum(r.kind == k for r in truth) for k in KINDS})
            for name, members in subtype_strata(record).items():
                for i in members:
                    strata[name][f"{truth[i].kind}_total"] += 1
                    if i in hit_ids:
                        strata[name][f"{truth[i].kind}_hits"] += 1
            if joint:
                frag.update(fragment_counts(truth, boxes, pairs, iou))
    result = counts(pooled_alerts, sum(pooled_targets.values()), pooled_hits, frames)
    result.update(by_date={date: counts(*items) for date, items in sorted(by_date.items())},
                  recall={k: pooled_hits[k]/pooled_targets[k] if pooled_targets[k] else None for k in KINDS},
                  targets={k: int(pooled_targets[k]) for k in KINDS}, subtype_confusion=dict(confusion))
    if detail:
        result.update(by_file=by_file, strata={k: {f"{kind}_{action}": int(v[f"{kind}_{action}"])
                                                  for kind in KINDS for action in ("hits", "total")}
                                             for k, v in sorted(strata.items())}, fragmentation=dict(frag))
    return result, pairs_out


def all_thresholds(selected, detail=True):
    metrics, matches = {}, []
    for iou in IOUS:
        for joint in (False, True):
            k = f'{"joint" if joint else "time"}_{iou:.2f}'
            metrics[k], pairs = summarize(selected, iou, joint, detail=detail)
            matches.extend((k, *args) for args in pairs)
    return metrics, matches


def raven_export(files, masks, saved, subtype=None):
    receipts = {}
    for item in files:
        key = item.recording.key
        name = saved / "raven" / f"{key}.Table.1.selections.txt"
        types = None if subtype is None else subtype[key]
        ids = write_table(name, key, item.boxes, item.scores, masks[key], subtype=types)
        boxes, retrieved, scores = read_table(name)
        if (not np.array_equal(ids, retrieved) or not np.array_equal(scores, item.scores[ids])
                or not np.array_equal(boxes[:, :2], item.boxes[ids, :2])
                or (types is not None and not np.array_equal(boxes[:, 5], types[ids]))):
            raise ValueError(f"Raven round trip changed coordinates, identity or score: {name}")
        receipts[key] = dict(frames=item.recording.frames, selections=len(ids))
    return receipts


def save_matches(path, rows):
    with gzip.open(path, "wt", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(("criterion", "recording", "reference_selection", "reference_type",
                         "selected_index", "predicted_type", "time_iou"))
        writer.writerows(rows)
