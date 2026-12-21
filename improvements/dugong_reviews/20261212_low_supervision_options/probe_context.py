"""Measure the accessible April search space around automatically placed anchors."""
from collections import Counter
from pathlib import Path

from archive import SR, gap, input_digests, load_queue, load_reference, time_matches, write_json, write_tsv


def union_seconds(centers, radius, duration):
    total = 0.0
    previous_end = 0.0
    for t in sorted(centers):
        start, end = max(0.0, t - radius), min(duration, t + radius)
        total += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def count_recording(refs, alerts, duration, radius):
    centers = [a.center for a in alerts]
    shifted = [(t + 0.37 * duration) % duration for t in centers]
    pairs = time_matches(refs, alerts)
    counts = Counter(seconds=duration, anchors=len(alerts), matches=len(pairs))
    for name, times in (("actual", centers), ("shift", shifted)):
        counts[name + "_seconds"] = union_seconds(times, radius, duration)
    for kind in ("chirp", "trill"):
        for metric in ("total", "actual", "shift", "separate_anchor", "any_ref", "same_ref"):
            counts[f"{kind}_{metric}"] = 0
    for ref in refs:
        key = ref.kind + "_"
        counts[key + "total"] += 1
        for name, times in (("actual", centers), ("shift", shifted)):
            counts[key + name] += any(abs(ref.center - t) <= radius for t in times)
        neighbors = [r for r in refs if gap(r, ref) >= 0.35 and abs(ref.center - r.center) <= radius]
        counts[key + "any_ref"] += bool(neighbors)
        counts[key + "same_ref"] += any(r.kind == ref.kind for r in neighbors)
        counts[key + "separate_anchor"] += any(
            gap(a, ref) >= 0.35 and abs(ref.center - a.center) <= radius for a in alerts)
    return counts


def run():
    inventory, refs = load_reference()
    all_rows = []
    output = {"inputs": input_digests(), "queue_digests": {}, "groups": {}}
    dominant = "D1_080426/20260411_020000.flac"
    for budget in (2, 10):
        queues, digest = load_queue(inventory, budget)
        output["queue_digests"][budget] = digest
        for radius in (10, 30):
            groups = {}
            for recording, metadata in sorted(inventory.items()):
                counts = count_recording(refs[recording], queues[recording], metadata["frames"] / SR, radius)
                all_rows.append(dict(budget=budget, radius=radius, recording=recording, **counts))
                names = ["all", Path(recording).name[:8]]
                if recording != dominant:
                    names.append("excluding_dominant_recording")
                for name in names:
                    groups.setdefault(name, Counter()).update(counts)
            assert groups["all"]["matches"] == {2: 107, 10: 384}[budget]
            output["groups"][f"{budget}_per_h_{radius}_s"] = groups
    write_tsv("context_by_recording.tsv", all_rows)
    write_json("context.json", output)


if __name__ == "__main__":
    run()
