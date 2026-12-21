"""April-only diagnostic. Which calls make the last few recall points expensive?"""
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parents[1] / "dugong_paired_source_20261212"
sys.path.insert(0, str(PAIRED))
from encounter_replay import seed_support
from measure import matches, reference, subtype_strata
from project import ARCHIVE, ASSEMBLY, CFG, KINDS, SR, digest, dump, inputs, proposals, read
from recount_archive import archive_extent, Saved, load_inputs, acoustic_groups, extents
from metrics import Scored, top_mask
from event import iou_matrix


STRICT = dict(chirp=751, trill=217)
SLOTS = sum(STRICT.values()) + 23337
REPLAY = PAIRED / "evidence/parent_review/encounter_replay.json"


def streams(record, meta, cohort):
    group, key = meta["group"], record.key
    base, _ = archive_extent(group, group, key)
    support, _ = seed_support(base.boxes, base.scores, cohort["seed_cutoff"], record.frames, False)
    odds_factor = np.where(support, 4., 1.)
    score = base.scores * odds_factor / (1 + base.scores * (odds_factor - 1))
    time = Scored(record, base.raw, base.reduced, base.boxes, score)

    spec = Saved(ARCHIVE, group, group, key)
    reviewed = load_inputs(spec, "raven-20261209-corrected", meta, ASSEMBLY,
                           digest(ASSEMBLY / "INFERENCE_FREEZE.json"))
    ranking = np.lexsort((np.arange(len(reviewed.scores)), -reviewed.scores))
    representatives = acoustic_groups(reviewed.boxes, ranking, reviewed.paths, reviewed.tracks)
    boxes = extents(reviewed.boxes, representatives, reviewed.paths, reviewed.tracks, record.frames)
    ids = np.flatnonzero(representatives == np.arange(len(representatives)))
    other = Scored(record, base.raw, base.reduced, boxes[ids], reviewed.scores[ids])

    path = ARCHIVE / "verifiers/box-only/floor-0.05" / group
    selected = read(path / "calibration.json")["selected"]
    _, reduced, _ = proposals(CFG["split"][group][0], group, key, stages=True)
    lower = reduced[reduced[:, 4] >= .05]
    with np.load(path / "scores" / group / (key + ".npz"), allow_pickle=False) as data:
        np.testing.assert_array_equal(lower[:, 4], data["cnn"])
        lower[:, 5] = data["type_" + selected]
        wide = Scored(record, base.raw, base.reduced, lower, data[selected])
    return dict(extent=base, time=time, reviewed=other, lower=wide)


def overlap_flags(target, rows):
    # A fragment counts as evidence only if the bands agree and half of the
    # shorter interval overlaps. It receives no credit in the actual metrics.
    band = iou_matrix(np.array([[target.low, target.high]]), rows[:, 2:4])[0] >= .10
    overlap = np.minimum(target.end, rows[:, 1]) - np.maximum(target.start, rows[:, 0])
    shorter = np.minimum(target.end - target.start, rows[:, 1] - rows[:, 0])
    time = iou_matrix(np.array([[target.start, target.end]]), rows[:, :2])[0] >= .30
    return int((band & (overlap >= .5 * shorter)).sum()), bool(time.any()), bool((time & band).any())


def hit_ids(record, rows, joint=False):
    return {i for i, _, _ in matches(record, rows, .30, joint)}


def nearby(boxes, seeds, duration, shifted):
    """Support from one or two separated automatic seeds. No labels used."""
    mid = boxes[:, :2].mean(axis=1)
    first_end = np.full(len(boxes), np.inf)
    support_count = np.zeros(len(boxes), dtype=np.int8)
    centers = seeds[:, :2].mean(axis=1)
    if shifted and len(seeds):
        centers = (centers + .37 * duration) % duration
    half = (seeds[:, 1] - seeds[:, 0]) * .5
    start, end = centers - half, centers + half
    for i in np.argsort(end):
        gap = np.maximum(boxes[:, 0] - end[i], start[i] - boxes[:, 1])
        relevant = (np.abs(mid - centers[i]) <= 5) & (gap >= .35)
        support_count[relevant & (first_end + .35 <= start[i])] = 2
        new = relevant & (support_count == 0)
        first_end[new] = end[i]
        support_count[new] = 1
    return support_count


def rescue_coverage(files, selected, ledger):
    """Extra proposal burden and opportunity if every eligible local box were kept."""
    reference_rows = {(row["key"], row["selection"]): row for row in ledger}
    cost = Counter()
    for key, streams_by_name in files.items():
        base = streams_by_name["extent"]
        record = base.recording
        anchors = base.boxes[selected[6166]["extent"][key]]
        retained = selected[SLOTS]["time"][key]
        current = base.boxes[retained]
        outside = base.boxes[~retained]
        lower = streams_by_name["lower"].boxes
        new = lower[lower[:, 4] < .075]
        for name, shifted in (("real", False), ("shift", True)):
            duration = record.frames / SR
            context = nearby(outside, anchors, duration, shifted)
            weak = nearby(new, anchors, duration, shifted)
            for n in (1, 2):
                local = outside[context >= n]
                extended = np.concatenate([local, new[weak >= n]])
                for pool, extra in (("extent", local), ("wide", extended)):
                    label = f"{name}_{n}_{pool}"
                    cost[label] += len(extra)
                    combined = np.concatenate([current, extra])
                    ids = hit_ids(record, combined)
                    joint = hit_ids(record, combined, joint=True)
                    for i, target in enumerate(record.targets):
                        row = reference_rows[key, target.selection]
                        row[label] = i in ids
                        row[label + "_joint"] = i in joint
    return cost


def event_ledger(files, selected, replay):
    ledger = []
    for key, items in files.items():
        rec = items["time"].recording
        if not rec.targets:
            continue
        isolated = set(subtype_strata(rec)["no_other_call_30s"])
        hits = {}
        for rate, by_method in selected.items():
            for method, masks in by_method.items():
                rows = items[method].boxes[masks[key]]
                hits[f"{method}_{rate}"] = hit_ids(rec, rows)
                hits[f"{method}_{rate}_joint"] = hit_ids(rec, rows, joint=True)
        current = items["time"]
        shortlist = current.boxes[selected[SLOTS]["time"][key]]
        cutoff = replay["retrospective"]["time"]["high"]["cutoff"]
        hits["strict_hindsight"] = hit_ids(rec, current.boxes[current.scores >= cutoff])
        for i, target in enumerate(rec.targets):
            partial, eligible, joint = overlap_flags(target, shortlist)
            _, full, full_joint = overlap_flags(target, current.boxes)
            _, lower, lower_joint = overlap_flags(target, items["lower"].boxes)
            row = dict(key=key, selection=target.selection, kind=target.kind, start=target.start,
                       seconds=round(target.end-target.start, 6), faint=bool(target.faint),
                       isolated=i in isolated, mid_hz=round((target.low+target.high)/2, 2),
                       supported_pieces=partial, eligible=eligible, joint=joint,
                       extent_pool=full, extent_joint=full_joint, lower_pool=lower, lower_joint=lower_joint)
            row.update({label: i in indices for label, indices in hits.items()})
            ledger.append(row)
    return ledger


def summarize(rows):
    fields = [k for k, value in rows[0].items() if isinstance(value, bool)]
    return dict(events=len(rows), any_piece=sum(r["supported_pieces"] > 0 for r in rows),
                two_pieces=sum(r["supported_pieces"] >= 2 for r in rows),
                long=sum(r["seconds"] >= 1 for r in rows),
                by_date=Counter(Path(r["key"]).name[:8] for r in rows),
                **{key: sum(r[key] for r in rows) for key in fields})


def main():
    replay = read(REPLAY)
    inventory, _ = inputs()
    files = {key: streams(rec, inventory[key], replay["cohorts"][inventory[key]["group"]])
             for key, rec in reference().items()}
    queues = {name: [items[name] for items in files.values()] for name in next(iter(files.values()))}
    assert sum(len(x.boxes) for x in queues["lower"]) == 2201620
    selected = {n: {name: top_mask(items, n) for name, items in queues.items()}
                for n in (1233, 6166, SLOTS)}
    ledger = event_ledger(files, selected, replay)
    assert len(ledger) == 1074
    for method, expected in dict(time=(348, 734), extent=(330, 702), reviewed=(311, 726), lower=(162, 471)).items():
        assert tuple(sum(r[f"{method}_{n}"] for r in ledger) for n in (1233, 6166)) == expected
    costs = rescue_coverage(files, selected, ledger)
    summary = dict(extra_selections=costs, initial_slots=SLOTS)
    for kind in KINDS:
        cohort = [r for r in ledger if r["kind"] == kind]
        missed = [r for r in cohort if not r[f"time_{SLOTS}"]]
        later = [r for r in missed if r["strict_hindsight"]]
        summary[kind] = dict(all=summarize(cohort), missed=summarize(missed), later=summarize(later))
        assert summary[kind]["all"]["strict_hindsight"] == replay["retrospective"]["time"]["high"]["hits"][KINDS.index(kind)]
    dump(HERE / "counts.json", summary)
    with (HERE / "events.tsv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=ledger[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)


if __name__ == "__main__":
    main()
