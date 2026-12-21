"""Offline score normalization by the surrounding recording's competing proposals."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from evaluate import Scored, reference, score_path, role_map, measure, top_mask, _blocks, threshold_curve
from listen import SR, OUT, save

SLOTS = (247, 1233, 1957, 3301, 6166, 24305)
MODES = ("pooled", "partial", "file")
ORIGINAL = ("local", "alerts", "audio", "both")


@njit(cache=True)
def outside_rate(mid, scores, hours):
    order = np.argsort(mid)
    times, values = mid[order], scores[order]
    rate = np.empty(len(mid))
    denominator = np.empty(len(mid))
    ranked = np.sort(scores)
    for pos, i in enumerate(order):
        t = times[pos]
        a = np.searchsorted(times, t-30)
        b = np.searchsorted(times, t+30, side="right")
        count = len(ranked) - np.searchsorted(ranked, scores[i])
        for k in range(a, b):
            count -= values[k] >= scores[i]
        rate[i] = count
        denominator[i] = hours - (min(hours*3600, t+30)-max(0., t-30)) / 3600
    return rate, denominator


def normalize(files):
    ranked = np.sort(np.concatenate([f.scores for f in files]))
    hours = sum(f.recording.frames for f in files) / SR / 3600
    variants = {m: [] for m in MODES}
    for item in files:
        scores = item.scores
        overall = (len(ranked)-np.searchsorted(ranked, scores)) / hours
        count, duration = outside_rate(item.boxes[:, :2].mean(1), scores, item.recording.frames/SR/3600)
        local = (count + .5 + overall/12) / (duration + 1/12)
        for tag, rates in zip(MODES, (overall, np.sqrt(overall*local), local)):
            value = -np.log(rates) + 1e-12 * scores
            variants[tag].append(Scored(item.recording, item.raw, item.reduced, item.boxes, value))
    return variants


def source(pool, arm):
    result = []
    for g, roles in role_map().items():
        for key, role in roles.items():
            if role != "held":
                continue
            with np.load(score_path(g, pool, key)) as data:
                boxes = data["boxes"]
                logits = np.mean([data[k] for k in ORIGINAL], axis=0) if arm == "mean" else data[arm]
            result.append(Scored(reference()[key], boxes[:0], boxes[:0], boxes, logits))
    return result


def curve_by_date(files):
    # Reuse each date's exact matching transitions in all leave-one-date-out curves.
    days = sorted(set(f.recording.path.name[:8] for f in files))
    dates = {}
    for d in days:
        subset = [f for f in files if f.recording.path.name[:8] == d]
        dates[d] = dict(scores=np.sort(np.concatenate([f.scores for f in subset])),
                        curve=threshold_curve(_blocks(subset), .30))
    cuts = np.unique([r["cutoff"] for v in dates.values() for r in v["curve"]])[::-1]
    by_day = []
    for part in dates.values():
        curve = part["curve"]
        pos = np.searchsorted([-r["cutoff"] for r in curve], -cuts, side="right")
        hits = np.array([[0, 0]] + [r["hits"] for r in curve])[pos]
        shown = len(part["scores"]) - np.searchsorted(part["scores"], cuts)
        by_day.append(np.column_stack([hits, shown]))
    data = np.stack(by_day)
    totals = np.array([v["curve"][0]["totals"] for v in dates.values()])
    def point(mask):
        rows = data[mask].sum(axis=0)
        population = totals[mask].sum(axis=0)
        enough = (rows[:, :2] > .90*population).all(axis=1)
        valid = np.flatnonzero(enough)
        if not len(valid):
            return None
        unmatched = rows[:, 2] - rows[:, :2].sum(1)
        best = valid[np.argmin(unmatched[valid])]
        return dict(cutoff=float(cuts[best]), hits=rows[best, :2].tolist(), targets=population.tolist(),
                    unmatched=int(unmatched[best]), selections=int(rows[best, 2]))
    full = np.ones(len(days), dtype=bool)
    return point(full), {day: point(np.arange(len(days)) != i) for i, day in enumerate(days)}


def run(job):
    pool, arm = job
    results = {}
    for tag, files in normalize(source(pool, arm)).items():
        if tag == "pooled" and arm != "mean":
            # Raw scores are exact at ties and match the initial replay.
            files = source(pool, arm)
        report = {str(n): measure(files, top_mask(files, n)) for n in SLOTS}
        strict, outside = curve_by_date(files)
        if strict:
            keep = {f.recording.key: f.scores >= strict["cutoff"] for f in files}
            outcome = measure(files, keep)
            assert outcome["unmatched"] == strict["unmatched"]
            assert [outcome["hits"][k] for k in ("chirp","trill")] == strict["hits"]
            report["strict"] = outcome
        report.update(hindsight=strict, omitted=outside)
        results[tag] = report
        print(pool, arm, tag, [report[str(n)]["tp"] for n in SLOTS],
              report["24305"]["hits"], strict and strict["unmatched"], flush=True)
    save(OUT / "background" / f"{pool}_{arm}.json", results)


if __name__ == "__main__":
    jobs = [(p, a) for p in ("extent", "wide") for a in ("both", "local", "mean")]
    with ProcessPoolExecutor(3) as workers:
        list(workers.map(run, jobs))
