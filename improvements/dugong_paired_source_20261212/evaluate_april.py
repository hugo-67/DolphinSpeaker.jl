"""Freeze thresholds on calibration dates and evaluate the held April common pool."""
import argparse
from collections import Counter
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

from project import ART, ARCHIVE, CFG, GROUPS, HERE, SR, atomic_npz, candidate_path, digest, dump, inputs, proposals, read, verify_or_write
from measure import all_thresholds, reference, raven_export, save_matches
from metrics import Scored, _blocks, _curve_row, budget, calibrate
from event import iou_matrix
from raven_io import ordered, read_table
from scoring import threshold_curve

NEW = ("ordinary", "paired")
METHODS = (*NEW, "cnn", "archive_box")
TRANSFER = ("f2", "moderate", "moderate_fallback", "high", "high_fallback")
SCORE_ROOT = ART / "natural"
EVAL = ART / "evaluation"
TAG = "box-only"


def code_hashes():
    return {x: digest(HERE/x) for x in ("evaluate_april.py", "measure.py", "protocol.json")}


def ver_root(rotation):
    return ARCHIVE/"verifiers"/TAG/"floor-0.075"/rotation


def role_files(rotation, group, raw=False):
    generator, cal = CFG["split"][rotation]
    assert group in (rotation, cal)
    data, lineage = {k: [] for k in METHODS}, {}
    inventory, _ = inputs()
    records = reference()
    for key, ident in inventory.items():
        if ident["group"] != group:
            continue
        score_path = SCORE_ROOT / rotation / group / f"{key}.npz"
        source = read(score_path.with_suffix(".json"))
        proposed = candidate_path(generator, group, key)
        if (source["output_sha256"] != digest(score_path) or source["proposal_sha256"] != digest(proposed)
                or source["group"] != group or source["rotation"] != rotation or source["frames"] != ident["frames"]
                or source["checkpoint_sha256"] != read(ART/"fit"/rotation/"finished.json")["checkpoint_sha256"]):
            raise ValueError(f"Natural score provenance mismatch: {score_path}")
        archived = ver_root(rotation)/"scores"/group/f"{key}.npz"
        selection = read(ver_root(rotation)/"calibration.json")
        lineage[key] = dict(natural=source["output_sha256"], proposal=source["proposal_sha256"],
                            archive_box=digest(archived))
        with np.load(score_path, allow_pickle=False) as rows, np.load(archived, allow_pickle=False) as old:
            boxes = rows["boxes"]
            if raw:
                raw_rows, reduced, exact = proposals(generator, group, key, stages=True)
                if not np.array_equal(exact, boxes):
                    raise ValueError(f"Proposal identity drift: {key}")
            else:
                raw_rows = reduced = boxes[:0]
            for arm in METHODS:
                adopted = boxes.copy()
                claimed = selection["selected"]
                if arm == "cnn":
                    score = boxes[:, 4]
                    if not np.array_equal(score, old["cnn"]):
                        raise ValueError(f"Archived CNN scores differ from candidate identity: {key}")
                elif arm == "archive_box":
                    score = old[claimed]
                    adopted[:, 5] = old[f"type_{claimed}"]
                else:
                    logits = rows[arm]
                    score = expit(logits.max(axis=1).astype(np.float64))
                    adopted[:, 5] = logits.argmax(axis=1)
                data[arm].append(Scored(records[key], raw_rows, reduced, adopted, score))
    return data, lineage


def exact_point(curve, needed):
    valid = [x for x in curve if all(a >= b for a, b in zip(x["hits"], needed, strict=True))]
    return min(valid, key=lambda x: (x["fp"], x["detections"], -x["cutoff"]), default=None)


def fallback_point(curve, needed):
    return max(curve, key=lambda x: (min(a/max(1,b) for a,b in zip(x["hits"], needed, strict=True)),
                                     -x["fp"], -x["detections"], x["cutoff"]))


def calibration():
    out = EVAL/"calibration"
    archived = read(ART/"archive"/"calibration_targets.json")
    freeze = {}
    for rotation in GROUPS:
        cal = CFG["split"][rotation][1]
        arms, sources = role_files(rotation, cal)
        archive_targets = archived["targets"][rotation]
        doc = dict(group=cal, rotation=rotation, reference_hits=archive_targets, sources=sources,
                   code=code_hashes(), archive_target_sha256=digest(ART/"archive"/"calibration_targets.json"),
                   arms={})
        distribution = {}
        for name, files in arms.items():
            outcome = calibrate(files)
            curve = outcome["curve"]
            high_targets = [int(.9*n)+1 for n in curve[0]["totals"]]
            f2 = outcome["operating_points"]["f2"]
            moderate = exact_point(curve, archive_targets)
            high = exact_point(curve, high_targets)
            doc["arms"][name] = dict(f2=f2, moderate=moderate,
                                     moderate_fallback=moderate or fallback_point(curve, archive_targets),
                                     high=high, high_fallback=high or fallback_point(curve, high_targets))
            ordered_scores = np.sort(np.concatenate([x.scores for x in files]))
            dist, idx, counts = np.unique(ordered_scores, return_index=True, return_counts=True)
            distribution[f"{name}_score"] = dist
            distribution[f"{name}_quantile"] = (idx+.5*counts)/len(ordered_scores)
            print(f"calibration {rotation}/{cal} {name} f2 hits={f2['hits']} unmatched={f2['fp']}; "
                  f"moderate feasible={bool(moderate)} high feasible={bool(high)}", flush=True)
        dist_path = out/f"{rotation}_rank.npz"
        atomic_npz(dist_path, **distribution)
        doc["rank_sha256"] = digest(dist_path)
        cuts_path = out/f"{rotation}.json"
        verify_or_write(cuts_path, doc)
        freeze[rotation] = digest(cuts_path)
    verify_or_write(out/"FREEZE.json", freeze)


def rankmap(x, values, quantile):
    y = np.interp(x, values, quantile)
    # Use the fractional probability range beyond observed extrema to retain tail order.
    lo, hi = x < values[0], x > values[-1]
    if lo.any() and values[0] > 0:
        y[lo] = quantile[0]*np.clip(x[lo]/values[0], 0, 1)
    if hi.any() and values[-1] < 1:
        y[hi] = quantile[-1]+(1-quantile[-1])*np.clip((x[hi]-values[-1])/(1-values[-1]), 0, 1)
    return y


def candidate_y(recording, boxes, iou=.30):
    valid = np.zeros(len(boxes), bool)
    if not len(boxes):
        return valid
    order = np.argsort(boxes[:, 0], kind="stable")
    rows = boxes[order]
    max_duration = np.max(rows[:, 1]-rows[:, 0])
    for t in recording.targets:
        lo = np.searchsorted(rows[:, 0], t.start-max_duration)
        hi = np.searchsorted(rows[:, 0], t.end)
        close = rows[lo:hi]
        time = iou_matrix(np.array([[t.start,t.end]]), close[:, :2])[0]
        band = iou_matrix(np.array([[t.low,t.high]]), close[:, 2:4])[0]
        valid[order[lo:hi]] |= (time >= iou) & (band >= .10)
    return valid


def context_errors(pools, rows, key):
    seed_root = ARCHIVE/"nuisance_rank_20261210"/"predictions"/"selected_geometry"/"review_10"/"raven"
    selected_time = {name: {} for name in rows}
    from event import intervals, match
    for name, by_key in rows.items():
        for file, selected in by_key.items():
            selected_time[name][file] = {i for i, _, _ in match(intervals(reference()[file].targets),
                                                              selected[:, :2], .30)}
    results = []
    from measure import subtype_strata
    from metrics import _matching
    for item in pools:
        rec = item.recording
        file = rec.key
        seed, _, _ = read_table(seed_root/f"{file}.Table.1.selections.txt")
        times = (seed[:, 0]+seed[:, 1])/2
        labels = rec.targets
        local = subtype_strata(rec)
        oracle = {i for i,_,_ in _matching(labels, item.boxes, .30, .1)}
        for i, r in enumerate(labels):
            other = ((seed[:, 1] <= r.start-.35) | (seed[:, 0] >= r.end+.35))
            near = np.abs(times-(r.start+r.end)/2) <= 30
            results.append(dict(recording=file, selection=r.selection, type=r.kind,
                                stratum="isolated_30s" if i in local["no_other_call_30s"] else "clustered_30s",
                                actual_event_overlap=i in local["overlapping_target"],
                                pulse_or_boat_overlap=i in local["overlapping_pulse_or_boat"],
                                near_distinct_automatic_seed=bool(np.any(other & near)), joint_oracle=i in oracle,
                                found={a: i in v[file] for a, v in selected_time.items()}))
    categories = {}
    for name in rows:
        sub = {}
        for kind in ("chirp", "trill"):
            for stratum in ("isolated_30s", "clustered_30s"):
                group = [x for x in results if x["type"] == kind and x["stratum"] == stratum]
                missed = [x for x in group if not x["found"][name]]
                sub[f"{kind}/{stratum}"] = dict(total=len(group), missed=len(missed),
                    missed_near_seed=sum(x["near_distinct_automatic_seed"] for x in missed),
                    missed_near_seed_and_joint_oracle=sum(x["near_distinct_automatic_seed"] and x["joint_oracle"] for x in missed),
                    missed_without_joint_oracle=sum(not x["joint_oracle"] for x in missed))
        categories[name] = sub
    dump(EVAL/"encounter_errors.json", dict(profile=key, strata=categories, cases=results))


def decisions(report):
    gates = CFG["evaluation"]
    o, p = (report[arm]["profiles"] for arm in NEW)
    or10, pr10 = (x["review_10"]["time_0.30"] for x in (o,p))
    delta_10 = pr10["tp"]-or10["tp"]
    delta_50 = p["review_50"]["time_0.30"]["tp"]-o["review_50"]["time_0.30"]["tp"]
    delta_j10 = p["review_10"]["joint_0.30"]["tp"]-o["review_10"]["joint_0.30"]["tp"]
    day_deltas = {d: value["tp"] - or10["by_date"][d]["tp"] for d, value in pr10["by_date"].items()}
    type_deltas = {k: pr10["hits"][k]-or10["hits"][k] for k in pr10["hits"]}
    advance = gates["advance"]
    queue_gate = (delta_10 >= advance["review_10_min_gain"] and delta_50 >= advance["review_50_min_gain"]
                  and sum(n > 0 for n in day_deltas.values()) >= advance["min_positive_dates"]
                  and delta_j10 >= advance["min_joint_review_10_gain"]
                  and min(type_deltas.values()) >= -advance["max_review_10_subtype_loss"])
    moderate, ambitious = {}, {}
    for model in NEW:
        profiles = report[model]["profiles"]
        for profile in TRANSFER:
            if profiles[profile] is None:
                continue
            observed = profiles[profile]["time_0.30"]
            counts = list(observed["hits"].values())
            moderate[f"{model}/{profile}"] = (all(x>=y for x,y in zip(counts, gates["moderate_hits"]))
                                           and observed["unmatched"] <= gates["moderate_max_unmatched"])
            ambitious[f"{model}/{profile}"] = (all(x>=y for x,y in zip(counts, gates["high_hits"]))
                                             and observed["unmatched"] < gates["high_unmatched_lt"])
    ordinary_at_target = [value["time_0.30"]["unmatched"] for profile, value in o.items()
                          if profile in TRANSFER and value is not None
                          and all(x>=y for x,y in zip(value["time_0.30"]["hits"].values(), gates["moderate_hits"]))]
    moderate_gate = any(value and tag.startswith("paired/") and (
                        not ordinary_at_target or p[tag.split("/")[1]]["time_0.30"]["unmatched"] < min(ordinary_at_target))
                        for tag, value in moderate.items())
    return dict(advance_continuous=queue_gate or moderate_gate, queue_gate=queue_gate, moderate_gate=moderate_gate,
                review_10_gain=delta_10, joint_review_10_gain=delta_j10, review_50_gain=delta_50,
                day_review_10_gains=day_deltas, subtype_review_10_gains=type_deltas,
                leave_one_date_out_review_10_gains={d:delta_10-n for d,n in day_deltas.items()},
                moderate_pass=moderate, ambitious_pass=ambitious)


def held():
    freeze = read(EVAL/"calibration"/"FREEZE.json")
    raw_files = {a: [] for a in METHODS}
    rank_files = {a: [] for a in METHODS}
    thresholds = {a: {p: {} for p in TRANSFER} for a in METHODS}
    audit, report = {}, {}
    before = time.monotonic()
    for rotation in GROUPS:
        calpath = EVAL/"calibration"/f"{rotation}.json"
        doc = read(calpath)
        dist_path = EVAL/"calibration"/f"{rotation}_rank.npz"
        if (freeze[rotation] != digest(calpath) or doc["rank_sha256"] != digest(dist_path)
                or doc["code"] != code_hashes()):
            raise ValueError(f"Calibration receipt drift {rotation}")
        arms, audit[rotation] = role_files(rotation, rotation, raw=(rotation in GROUPS))
        with np.load(dist_path, allow_pickle=False) as distribution:
            for arm, files in arms.items():
                raw_files[arm].extend(files)
                for item in files:
                    ranking = rankmap(item.scores, distribution[f"{arm}_score"], distribution[f"{arm}_quantile"])
                    rank_files[arm].append(Scored(item.recording, item.raw, item.reduced, item.boxes, ranking))
                for profile, cut in doc["arms"][arm].items():
                    thresholds[arm][profile][rotation] = cut["cutoff"] if cut else None

    inv, _ = inputs()
    common = raw_files["cnn"]
    generator_boxes = {item.recording.key: item.boxes for item in common}
    stages = {}
    for name in ("raw", "reduced", "boxes"):
        rows = {x.recording.key: getattr(x,name) for x in common}
        stages[name], _ = all_thresholds(rows)
    dump(EVAL/"oracle.json", stages)
    y = np.concatenate([candidate_y(x.recording, x.boxes) for x in common])
    n = len(y)
    assert n == 839159 and len(common) == 150
    encounter_rows = {}
    for arm in METHODS:
        raw, ranked = raw_files[arm], rank_files[arm]
        assert [x.recording.key for x in ranked] == [x.recording.key for x in common]
        values = np.concatenate([x.scores for x in ranked])
        results, availability = {}, {}
        by_method = EVAL/"profiles"/arm
        for profile in (*TRANSFER, "review_2", "review_10", "review_50"):
            if profile.startswith("review_"):
                order = ranked
                masks = budget(ranked, int(profile.rsplit("_",1)[1]))
            else:
                order = raw
                cuts = thresholds[arm][profile]
                availability[profile] = [r for r in GROUPS if cuts[r] is not None]
                if len(availability[profile]) != len(GROUPS):
                    results[profile] = None
                    continue
                masks = {x.recording.key: x.scores >= cuts[inv[x.recording.key]["group"]] for x in raw}
            selected = {x.recording.key: x.boxes[ordered(x.boxes,masks[x.recording.key])] for x in order}
            metrics, ledger = all_thresholds(selected)
            results[profile] = metrics
            at = by_method/profile
            at.mkdir(parents=True, exist_ok=True)
            if arm in NEW:
                # Raven stores the source CNN subtype alongside the separator's estimate.
                export_items = [Scored(x.recording, x.raw, x.reduced, generator_boxes[x.recording.key],
                                       x.scores) for x in order]
                estimated_types = {x.recording.key: x.boxes[:, 5] for x in order}
                dump(at/"raven_receipt.json", raven_export(export_items, masks, at, subtype=estimated_types))
                save_matches(at/"matches.tsv.gz", ledger)
                if profile == "f2":
                    encounter_rows[arm] = selected
            result = metrics["time_0.30"]
            print(f"held {arm}/{profile}: {result['hits']}, {result['unmatched']} unmatched, "
                  f"F2 {result['f2']:.4f}", flush=True)
        cap = {}
        for iou in (.30, .50):
            curve = [_curve_row(x) for x in threshold_curve(_blocks(ranked), iou)]
            cap[str(iou)] = dict(moderate=exact_point(curve, CFG["evaluation"]["moderate_hits"]),
                                  high=exact_point(curve, CFG["evaluation"]["high_hits"]))
        report[arm] = dict(profiles=results, availability=availability,
                           candidate_ap_joint=float(average_precision_score(y, values)),
                           retrospective=cap)
    context_errors(common, encounter_rows, "calibration_f2")
    results = dict(exposure_hours=sum(i["frames"] for i in inv.values())/SR/3600,
                   recordings=len(inv), common_pool_candidates=n, joint_eligible_candidates=int(y.sum()),
                   decision=decisions(report), methods=report, sources=audit,
                   calibration_freeze_sha256=digest(EVAL/"calibration"/"FREEZE.json"),
                   duration_seconds=time.monotonic()-before)
    dump(EVAL/"results.json", results)
    print(results["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibration", "held", "both"))
    stage = parser.parse_args().stage
    if stage != "held":
        calibration()
    if stage != "calibration":
        held()
