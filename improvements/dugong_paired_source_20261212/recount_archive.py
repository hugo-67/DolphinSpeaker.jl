"""Independently recount the frozen extent and geometry queues and high-recall point."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from project import ART, ARCHIVE, ASSEMBLY, CFG, GROUPS, HERE, VERIFIER, digest, dump, inputs, read
sys.path.insert(0, str(VERIFIER / "assembly_20261210"))
from assemble import acoustic_groups, extents
from cache import Saved
from replay import load_inputs, matched_recall
from metrics import Scored, _blocks, _curve_row
from measure import all_thresholds, reference
from raven_io import read_table
from scoring import threshold_curve

RANK = ARCHIVE / "nuisance_rank_20261210"
BASE = {"extent": ASSEMBLY / "predictions" / "box-only" / "extent",
        "geometry": RANK / "predictions" / "selected_geometry"}


def queue(directory):
    rows, hashes = {}, {}
    for key in reference():
        path = directory / "raven" / f"{key}.Table.1.selections.txt"
        rows[key], _, _ = read_table(path)
        hashes[key] = digest(path)
    return rows, hashes


def archive_extent(group, rotation, identity):
    spec = Saved(ARCHIVE, rotation, group, identity)
    adoc = read(ASSEMBLY/"INFERENCE_FREEZE.json")
    item = load_inputs(spec, "box-only", inputs()[0][identity], ASSEMBLY,
                       digest(ASSEMBLY/"INFERENCE_FREEZE.json"))
    ranking = np.lexsort((np.arange(len(item.scores)), -item.scores))
    representative = acoustic_groups(item.boxes, ranking, item.paths, item.tracks)
    record = reference()[identity]
    rows = extents(item.boxes, representative, item.paths, item.tracks, record.frames)
    ids = np.flatnonzero(representative == np.arange(len(representative)))
    return Scored(record, rows[:0], rows[:0], rows[ids], item.scores[ids]), item.source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queues-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    out = ART / "archive"
    reports, receipts = {}, {}
    expected = {("extent", "saved_f2"): (613, 2688), ("extent", "review_10"): (330, 903),
                ("extent", "review_50"): (702, 5464), ("geometry", "review_2"): (107, 140),
                ("geometry", "review_10"): (384, 849), ("geometry", "review_50"): (664, 5502)}
    for name, folder in BASE.items():
        reports[name], receipts[name] = {}, {}
        for profile_path in sorted(folder.iterdir()):
            if (profile_path/"raven").is_dir():
                profile = profile_path.name
                rows, receipts[name][profile] = queue(profile_path)
                metrics, _ = all_thresholds(rows)
                reports[name][profile] = metrics
                time03 = metrics["time_0.30"]
                if (name, profile) in expected:
                    assert (time03["tp"], time03["unmatched"]) == expected[name, profile], (name, profile, time03)
                print(name, profile, time03["hits"], time03["unmatched"], flush=True)
    dump(out/"queues.json", dict(metrics=reports, source_table_sha256=receipts))
    if args.queues_only:
        return
    inventory, _ = inputs()
    calibration_targets, calibration_receipts = {}, {}
    all_extent, source_hashes, reconstructed = [], {}, {}
    for rotation, (generator, cal) in CFG["split"].items():
        reference_path = RANK / "calibration" / rotation / "cuts.json"
        archive_cut = read(reference_path)["profiles"]["archive_extent"]["saved_f2"]
        cal_files = []
        for key, entry in inventory.items():
            g = entry["group"]
            if g not in (rotation, cal):
                continue
            item, receipt = archive_extent(g, rotation, key)
            source_hashes[f"{rotation}/{g}/{key}"] = receipt
            if g == rotation:
                all_extent.append(item)
            else:
                cal_files.append(item)
        cal_selected = {x.recording.key: x.boxes[x.scores >= archive_cut] for x in cal_files}
        cal, _ = all_thresholds(cal_selected, detail=False)
        observed = [cal["time_0.30"]["hits"][k] for k in ("chirp", "trill")]
        assert observed == read(reference_path)["reference_hits_at_saved_f2"]
        calibration_targets[rotation] = observed
        calibration_receipts[rotation] = dict(points=cal, archived_cut=archive_cut, source_sha256=digest(reference_path))
        reconstructed.update({x.recording.key: x.boxes[x.scores >= archive_cut] for x in all_extent
                              if inventory[x.recording.key]["group"] == rotation})
        print(f"extent calibration {rotation}: {observed}, {time.monotonic()-start:.1f}s", flush=True)
    assert len(all_extent) == len(reference())
    dump(out/"calibration_targets.json", dict(targets=calibration_targets, receipts=calibration_receipts,
                                            extent_sources=source_hashes))
    saved, _ = all_thresholds(reconstructed, detail=False)
    assert (saved["time_0.30"]["tp"], saved["time_0.30"]["unmatched"]) == (613, 2688)
    curve = [_curve_row(x) for x in threshold_curve(_blocks(all_extent), .30)]
    retrospective = matched_recall(curve, CFG["evaluation"]["high_hits"])
    assert (retrospective["hits"], retrospective["fp"]) == ([751, 217], 233380)
    dump(out/"extent_recount.json", dict(saved_f2=saved, retrospective_high=retrospective,
                                        duration_seconds=time.monotonic()-start))
    print("extent high:", retrospective, flush=True)


if __name__ == "__main__":
    main()
