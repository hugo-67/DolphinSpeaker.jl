"""Independent recount from original annotations, raw held logits and saved calibration cuts."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit


HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ARCHIVE = HERE.parent / "dugong_contour_verifier_20261203/artifacts"
QUEUES = ARCHIVE / "nuisance_rank_20261210/predictions"
SR = 48_000
ARMS = ("ordinary", "paired")
KINDS = ("chirp", "trill")
PROFILES = ("f2", "moderate", "high_fallback", "review_2", "review_10", "review_50")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def table(root, key):
    with (root / "raven" / (key + ".Table.1.selections.txt")).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    values = [(int(row["Begin Sample"]) / SR, int(row["End Sample"]) / SR,
               float(row["Low Freq (Hz)"]), float(row["High Freq (Hz)"])) for row in rows]
    return np.array(values, dtype=float).reshape(-1, 4), np.array([int(row["Candidate ID"])-1 for row in rows], dtype=int)


def assign(ref, boxes, threshold=.30, band=False):
    """Find eligible edges, then maximize cardinality with IoU as tie breaker."""
    if len(ref) == 0 or len(boxes) == 0:
        return set()
    edges = []
    for i, (start, end, low, high) in enumerate(ref):
        near = np.flatnonzero((boxes[:, 1] > start) & (boxes[:, 0] < end))
        x = boxes[near]
        overlap = np.minimum(x[:, 1], end) - np.maximum(x[:, 0], start)
        value = overlap / (np.maximum(x[:, 1], end) - np.minimum(x[:, 0], start))
        eligible = value >= threshold
        if band:
            hz = np.minimum(x[:, 3], high) - np.maximum(x[:, 2], low)
            eligible &= hz >= .1 * (np.maximum(x[:, 3], high) - np.minimum(x[:, 2], low))
        edges.extend((i, int(j), v) for j, v in zip(near[eligible], value[eligible]))
    if not edges:
        return set()
    index = {j: col for col, j in enumerate(sorted({edge[1] for edge in edges}))}
    weights = np.zeros((len(ref), len(index)))
    for i, j, value in edges:
        weights[i, index[j]] = len(ref) + 1 + value
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {int(i) for i, j in zip(rows, cols) if weights[i, j] > 0}


def near_seeds(boxes, seeds, duration, shifted=False):
    flags = np.zeros(len(boxes), dtype=bool)
    for s in seeds:
        mid = (s[0] + s[1]) / 2
        t = (mid + .37 * duration) % duration if shifted else mid
        half = (s[1] - s[0]) / 2
        gap = np.maximum(boxes[:, 0] - t - half, t - half - boxes[:, 1])
        flags |= (gap >= .35) & (np.abs(boxes[:, :2].mean(axis=1) - t) <= 30)
    return flags


def check_training(inventory, plan):
    trials = read(ART / "diagnostics/held_interventions.json")["trials"]
    tr_fields = ("rotation", "selection", "donor", "recipient", "start", "treatment", "target_box", "gain")
    matched = trials["ordinary"]
    assert len(matched) == 384 and all(
        all(a[k] == b[k] for k in tr_fields) for a, b in zip(matched, trials["paired"], strict=True))
    output = {}
    for g, split in plan.items():
        folder = ART / "fit" / g
        fin, data, recipe = [read(folder / f"{stem}.json") for stem in ("finished", "data", "recipe")]
        fit = set(split["fit"])
        assert g not in fit and split["calibration"] not in fit and g != split["calibration"]
        assert fit == set(data["groups"]) == set(recipe["training_groups"])
        assert (g, split["calibration"]) == (recipe["held_group"], recipe["calibration_group"])
        for key in data["donor_recordings"] + data["natural_recordings"]:
            assert inventory[key]["group"] in fit
        for method in data["recipients"].values():
            for group, info in method.items():
                assert group in fit and all(inventory[key]["group"] == group for key in info["files"])
        for arm in ARMS:
            assert digest(folder / (arm + ".pt")) == fin["checkpoint_sha256"][arm]
        draw = [x for x in matched if x["rotation"] == g]
        assert len(draw) == 96
        assert {x["donor"] for x in draw}.isdisjoint({x["recipient"] for x in draw})
        assert all(inventory[x[k]]["group"] == g for x in draw for k in ("donor", "recipient"))
        interventions = sum(v for k, v in fin["observations"].items() if k.startswith("treatment:"))
        assert (fin["steps"], interventions) == (1800, 21600)
        output[g] = dict(steps=fin["steps"], training_groups=sorted(fit), held_interventions=len(draw),
                         training_interventions=interventions, weights=fin["checkpoint_sha256"])
    medians = {arm: {k: float(np.median([r[k] for r in rows]))
                     for k in ("relative_target_l2", "sham_leakage", "opposite_leakage", "pulse_overlap_relative_target_l2")}
               for arm, rows in trials.items()}
    return output, medians


def audit():
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    split = read(ARCHIVE / "splits.json")["rotations"]
    ann = defaultdict(list)
    for row in read(ARCHIVE / "annotations.json"):
        if row["disposition"] in KINDS:
            ann[row["recording"]].append(row)
    train, medians = check_training(inventory, split)
    expected = read(ART / "evaluation/results.json")
    cuts = {g: read(ART / f"evaluation/calibration/{g}.json") for g in split}
    freeze = read(ART / "evaluation/calibration/FREEZE.json")
    assert all(freeze[g] == digest(ART / f"evaluation/calibration/{g}.json") for g in split)
    child_oracle = read(ART / "evaluation/encounter_errors.json")
    tally, opp, burden = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    total_boxes = 0
    for key, meta in sorted(inventory.items()):
        group = meta["group"]
        path = ART / "natural" / group / group / (key + ".npz")
        receipt = read(path.with_suffix(".json"))
        assert (receipt["role"], receipt["fits"], receipt["frames"], receipt["checkpoint_sha256"]) == (
            "held", split[group]["fit"], meta["frames"], train[group]["weights"])
        assert receipt["output_sha256"] == digest(path)
        with np.load(path, allow_pickle=False) as f:
            boxes = f["boxes"][:, :4]
            scores = {arm: expit(f[arm].max(axis=1).astype(float)) for arm in ARMS}
        total_boxes += len(boxes)
        kinds = [r["disposition"] for r in ann[key]]
        ref = np.array([(r["start_sample"]/SR, r["stop_sample"]/SR, r["low_hz"], r["high_hz"])
                        for r in ann[key]], dtype=float).reshape(-1, 4)
        extent, _ = table(QUEUES / "archive_extent/saved_f2", key)
        seed, _ = table(QUEUES / "selected_geometry/review_10", key)
        f2_boxes = dict(extent=extent)
        for arm in ARMS:
            for prof in PROFILES:
                if prof.startswith("review"):
                    exported, ids = table(ART / "evaluation/profiles" / arm / prof, key)
                    sub = boxes[ids]
                    np.testing.assert_allclose(sub, exported, atol=1e-5, rtol=1e-8)
                else:
                    cutoff = cuts[group]["arms"][arm][prof]["cutoff"]
                    ids = np.flatnonzero(scores[arm] >= cutoff)
                    sub = boxes[ids]
                    if prof == "f2":
                        _, exported_ids = table(ART / "evaluation/profiles" / arm / prof, key)
                        assert np.array_equal(ids, sorted(exported_ids))
                        f2_boxes[arm] = sub
                for threshold, joint in ((.30, False), (.50, False), (.30, True), (.50, True)):
                    ids_matched = assign(ref, sub, threshold, joint)
                    counter = tally[arm, prof, f"{'joint' if joint else 'time'}_{threshold:.2f}"]
                    counter.update(kinds[i] for i in ids_matched)
                    counter.update(selections=len(sub), unmatched=len(sub)-len(ids_matched))
        near = near_seeds(ref, seed, meta["frames"]/SR)
        shift = near_seeds(ref, seed, meta["frames"]/SR, True)
        oracle = assign(ref, boxes, band=True)
        for name, selections in f2_boxes.items():
            hits = assign(ref, selections)
            in_region = near_seeds(selections, seed, meta["frames"]/SR)
            in_boxes = selections[in_region]
            # Rematch inside the subset. Any duplicate alert still consumes a slot.
            inside_hits = assign(ref, in_boxes)
            burden[name].update(selections=len(selections), near_selections=len(in_boxes),
                                near_hits_rematched=len(inside_hits), near_unmatched=len(in_boxes)-len(inside_hits))
            for i, r in enumerate(ref):
                if i in hits:
                    continue
                others = np.delete(ref[:, :2], i, axis=0)
                clustered = np.any(np.maximum(others[:, 0]-r[1], r[0]-others[:, 1]) <= 30)
                stat = opp[name, kinds[i], "clustered" if clustered else "isolated"]
                stat.update(missed=1, near=int(near[i]), near_and_joint=int(near[i] and i in oracle),
                            shifted_and_joint=int(shift[i] and i in oracle))
                if Path(key).name[:8] != "20260411":
                    stat["near_and_joint_outside_april11"] += int(near[i] and i in oracle)
    assert total_boxes == expected["common_pool_candidates"] == 839159
    for (arm, profile, criterion), counts in tally.items():
        archived = expected["methods"][arm]["profiles"][profile][criterion]
        assert counts["selections"] == archived["selections"] and counts["unmatched"] == archived["unmatched"]
        assert all(counts[k] == archived["hits"][k] for k in KINDS), (arm, profile, criterion, counts, archived["hits"])
    for (arm, kind, scope), stat in opp.items():
        if arm in ARMS:
            comparison = child_oracle["strata"][arm][f"{kind}/{scope}_30s"]
            assert stat["missed"] == comparison["missed"]
            assert stat["near_and_joint"] == comparison["missed_near_seed_and_joint_oracle"]
    out = dict(held_boxes=total_boxes, entries=len(inventory),
               hours=sum(r["frames"] for r in inventory.values()) / SR / 3600,
               training=train, intervention_medians=medians,
               counts={"/".join(k): v for k, v in tally.items()},
               opportunities={"/".join(k): v for k,v in opp.items()}, near_seed_burden=burden)
    path = ART / "parent_review/independent_recount.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    audit()
