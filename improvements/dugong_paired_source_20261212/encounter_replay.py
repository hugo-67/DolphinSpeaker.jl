"""Test a single soft encounter prior on frozen extent scores with disjoint calibration."""
from collections import Counter

import numpy as np

from evaluate_april import exact_point
from measure import reference, summarize
from project import ART, CFG, SR, dump, inputs, read
from recount_archive import archive_extent
from metrics import Scored, _blocks, _curve_row, budget, calibrate
from scoring import threshold_curve

OUT = ART / "parent_review"
METHODS = ("unchanged", "time", "geometry", "shifted_geometry")


def seed_support(boxes, scores, cutoff, frames, shift):
    centers = boxes[:, :2].mean(axis=1)
    duration = boxes[:, 1] - boxes[:, 0]
    frequency = boxes[:, 2:4].mean(axis=1)
    present = np.zeros(len(scores), dtype=bool)
    support = np.zeros(len(scores))
    for seed in np.flatnonzero(scores >= cutoff):
        t = centers[seed]
        if shift:
            t = (t + .37 * frames / SR) % (frames / SR)
        half = duration[seed] / 2
        gap = np.maximum(boxes[:, 0] - (t + half), (t - half) - boxes[:, 1])
        keep = (np.abs(centers - t) <= 30) & (gap >= .35)
        keep[seed] = False
        present |= keep
        df = np.log2(frequency[keep] / frequency[seed]) / .5
        dt = np.log2(duration[keep] / duration[seed])
        support[keep] = np.maximum(support[keep], np.exp(-.5 * (df ** 2 + dt ** 2)))
    return present, support


def variants(files, cutoff):
    result = {k: [] for k in METHODS}
    sizes = Counter()
    for item in files:
        s = item.scores.astype(np.float64)
        assert np.all(np.isfinite(s)) and np.all((s >= 0) & (s <= 1))
        rec = item.recording
        present, compat = seed_support(item.boxes, s, cutoff, rec.frames, False)
        _, shifted = seed_support(item.boxes, s, cutoff, rec.frames, True)
        result["unchanged"].append(item)
        for name, weights in (("time", present), ("geometry", compat), ("shifted_geometry", shifted)):
            multiplier = np.exp(np.log(4.0) * weights)
            score = s * multiplier / (1 + s * (multiplier - 1))
            result[name].append(Scored(rec, item.raw, item.reduced, item.boxes, score))
        sizes.update(dict(candidates=len(s), seeds=int((s >= cutoff).sum()),
                          frames=rec.frames, real_support=int(present.sum()),
                          shifted_support=int((shifted > 0).sum())))
    return result, sizes


def recount(files, masks):
    selected = {item.recording.key: item.boxes[masks[item.recording.key]] for item in files}
    metrics, _ = summarize(selected, iou=.30, joint=False, detail=True)
    joint, _ = summarize(selected, iou=.30, joint=True, detail=False)
    return {k: metrics[k] for k in ("hits", "tp", "unmatched", "f2", "selections", "hours",
                                     "recall", "unmatched_per_hour", "by_date")} | {
        "joint_hits": joint["hits"], "isolated_30s": metrics["strata"]["no_other_call_30s"]}


def run():
    records = reference()
    inventory, _ = inputs()
    truth_counts = read(ART / "archive/calibration_targets.json")["targets"]
    report = dict(calibration={}, cohorts={}, held={}, retrospective={})
    held = {m: [] for m in METHODS}
    for rotation, (_, cal_group) in CFG["split"].items():
        cohorts = {}
        for group in (cal_group, rotation):
            cohorts[group] = [archive_extent(group, rotation, key)[0] for key in sorted(records)
                              if inventory[key]["group"] == group]
        cal_files = cohorts[cal_group]
        scores = np.concatenate([x.scores for x in cal_files])
        slots = round(sum(x.recording.frames for x in cal_files) / SR / 3600 * 10)
        cutoff = float(np.partition(scores, len(scores) - slots)[-slots])
        cal, cal_sizes = variants(cal_files, cutoff)
        test, test_sizes = variants(cohorts[rotation], cutoff)
        report["cohorts"][rotation] = dict(seed_cutoff=cutoff, cal=cal_sizes, held=test_sizes)
        fixed = {}
        for name in METHODS:
            outcome = calibrate(cal[name])
            moderate = exact_point(outcome["curve"], truth_counts[rotation])
            totals = outcome["curve"][0]["totals"]
            high = exact_point(outcome["curve"], [int(.9 * t) + 1 for t in totals])
            fixed[name] = dict(f2=outcome["operating_points"]["f2"], moderate=moderate, high=high)
            held[name].extend(test[name])
        report["calibration"][rotation] = dict(calibration_group=cal_group,
                                              moderate_targets=truth_counts[rotation], methods=fixed)
    for name, files in held.items():
        profiles = {}
        for rate in (2, 10, 50):
            profiles[f"review_{rate}"] = recount(files, budget(files, rate))
        for profile in ("f2", "moderate", "high"):
            masks = {}
            for item in files:
                rotation = inventory[item.recording.key]["group"]
                row = report["calibration"][rotation]["methods"][name][profile]
                if row is not None:
                    masks[item.recording.key] = item.scores >= row["cutoff"]
            profiles[profile] = recount(files, masks) if len(masks) == len(files) else None
        curve = [_curve_row(x) for x in threshold_curve(_blocks(files), .30)]
        report["retrospective"][name] = {target: exact_point(curve, counts)
                                         for target, counts in (("moderate", [473, 140]), ("high", [751, 217]))}
        report["held"][name] = profiles
    base = report["held"]["unchanged"]
    assert [base[f"review_{r}"]["tp"] for r in (2, 10, 50)] == [83, 330, 702]
    assert report["retrospective"]["unchanged"]["high"]["fp"] == 233380
    dump(OUT / "encounter_replay.json", report)


if __name__ == "__main__":
    run()
