"""Retrospective lower bound on unmatched alerts with a perfect local selector."""
from collections import Counter

import numpy as np

from encounter_replay import OUT, seed_support
from measure import reference
from project import dump, inputs, read
from recount_archive import archive_extent
from event import iou_matrix


def frontier(initial, best, negatives):
    # Give all score ties to the caller. Each reference can use its own best
    # candidate, even if another reference has already taken that candidate.
    counts = initial.copy()
    options = [(counts["chirp"], counts["trill"], 0)]
    for score, kind in sorted(best, reverse=True):
        counts[kind] += 1
        cost = len(negatives) - int(np.searchsorted(negatives, score, side="right"))
        options.append((counts["chirp"], counts["trill"], cost))
    return options


def rotation_options(group, cohort):
    """Grant free matches inside support and a separate oracle cutoff outside."""
    records = reference()
    inventory, _ = inputs()
    free = Counter()
    best_outside, best_bounded = [], []
    impossible = Counter()
    ineligible = []
    total = supported = 0
    for key, rec in records.items():
        if inventory[key]["group"] != group:
            continue
        item, _ = archive_extent(group, group, key)
        scores, boxes = item.scores.astype(np.float64), item.boxes
        inside, _ = seed_support(boxes, scores, cohort["seed_cutoff"], rec.frames, False)
        upper = np.where(inside, 4 * scores / (1 + 3 * scores), scores)
        total += len(scores)
        supported += int(inside.sum())
        eligible = np.zeros(len(scores), dtype=bool)
        for target in rec.targets:
            truth = np.array([[target.start, target.end]])
            compatible = iou_matrix(truth, boxes[:, :2])[0] >= .30
            if not compatible.any():
                impossible[target.kind] += 1
                continue
            eligible |= compatible
            best_bounded.append((float(upper[compatible].max()), target.kind))
            if np.any(compatible & inside):
                free[target.kind] += 1
            else:
                best_outside.append((float(scores[compatible].max()), target.kind))
        ineligible.append(scores[~inside & ~eligible])
    assert (total, supported) == (cohort["held"]["candidates"], cohort["held"]["real_support"])
    # An outside alert with no compatible truth is necessarily unmatched.
    negatives = np.sort(np.concatenate(ineligible))
    return dict(free=free, impossible=impossible, ceiling=Counter(kind for _, kind in best_bounded),
                unlimited=frontier(free, best_outside, negatives),
                fourfold=frontier(Counter(), best_bounded, negatives))


def relaxed_minimum(groups, mode):
    # Each cell is the least compulsory burden for one combination of counts.
    costs = np.full((835, 241), np.inf)
    costs[0, 0] = 0
    for group in groups:
        updated = np.full_like(costs, np.inf)
        for chirps, trills, unmatched in group[mode]:
            dest = updated[chirps:, trills:]
            source = costs[:dest.shape[0], :dest.shape[1]]
            np.minimum(dest, source + unmatched, out=dest)
        costs = updated
    bounds = {}
    for name, chirps, trills in (("moderate", 473, 140), ("strict", 751, 217)):
        bounds[name] = {}
        for key, region in (("chirp", costs[chirps:]), ("trill", costs[:, trills:]),
                            ("both", costs[chirps:, trills:])):
            value = region.min()
            bounds[name][key] = int(value) if np.isfinite(value) else None
    return bounds


def main():
    replay = read(OUT / "encounter_replay.json")
    groups = {g: rotation_options(g, cohort) for g, cohort in replay["cohorts"].items()}
    assert sum((v["ceiling"] + v["impossible"] for v in groups.values()), Counter()) == dict(chirp=834, trill=240)
    bounds = {mode: relaxed_minimum(groups.values(), mode) for mode in ("unlimited", "fourfold")}
    for profile, target in (("moderate", "moderate"), ("high", "strict")):
        lower = bounds["fourfold"][target]["both"]
        assert bounds["unlimited"][target]["both"] <= lower
        for points in replay["retrospective"].values():
            assert lower <= points[profile]["fp"]
    free = sum((v["free"] for v in groups.values()), Counter())
    print(free, bounds)
    dump(OUT / "context_bound.json", dict(free=free, unmatched_lower_bound=bounds, rotations=groups))


if __name__ == "__main__":
    main()
