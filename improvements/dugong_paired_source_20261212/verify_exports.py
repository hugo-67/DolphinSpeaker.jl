"""Check Raven subtype provenance and compare regenerated exports with the handoff."""
from collections import Counter
from contextlib import ExitStack
import csv
from itertools import repeat
import json

import numpy as np

from parent_audit import ARCHIVE, ARMS, ART, KINDS, PROFILES, digest, read


CURRENT = ART / "evaluation"
ORIGINAL = ART / "worker_handoff/evaluation"


def compare_evaluation():
    for name in ("oracle.json", "encounter_errors.json"):
        assert digest(CURRENT / name) == digest(ORIGINAL / name), name
    before, after = [read(root / "results.json") for root in (ORIGINAL, CURRENT)]
    for data, root in ((before, ORIGINAL), (after, CURRENT)):
        data.pop("duration_seconds")
        assert data.pop("calibration_freeze_sha256") == digest(root / "calibration/FREEZE.json")
    assert before == after
    for rotation in "ABCD":
        path = f"calibration/{rotation}.json"
        before, after = [read(root / path) for root in (ORIGINAL, CURRENT)]
        for data, source in ((before, ORIGINAL.parent), (after, ART.parent)):
            assert data["code"].pop("evaluate_april.py") == digest(source / "evaluate_april.py")
        assert before == after, rotation


def verify_table(path, cnn, predicted, compare):
    rows = corrections = 0
    with ExitStack() as files:
        current = csv.reader(files.enter_context((CURRENT / path).open(newline="")), delimiter="\t")
        header = next(current)
        original = repeat(None)
        if compare:
            original = csv.reader(files.enter_context((ORIGINAL / path).open(newline="")), delimiter="\t")
            assert header == next(original), path
        generator = header.index("Estimated CNN Type")
        estimate = header.index("Estimated Type")
        identity = header.index("Candidate ID")
        for row, old in zip(current, original, strict=compare):
            index = int(row[identity]) - 1
            assert 0 <= index < len(cnn), (path, index)
            assert row[generator] == KINDS[cnn[index]], (path, index)
            assert row[estimate] == KINDS[predicted[index]], (path, index)
            if old is not None:
                corrections += old[generator] != row[generator]
                old[generator] = row[generator]
                assert row == old, (path, index)
            rows += 1
    return Counter(tables=1, rows=rows, corrected_cnn_types=corrections)


def main():
    compare = ORIGINAL.exists()
    if compare:
        compare_evaluation()
    records = read(ARCHIVE / "inventory.json")["recordings"]
    counts = {}
    for key, record in records.items():
        group = record["group"]
        with np.load(ART / "natural" / group / group / (key + ".npz"), allow_pickle=False) as scores:
            cnn = scores["boxes"][:, 5].astype(int)
            for arm in ARMS:
                predicted = scores[arm].argmax(axis=1)
                for profile in (*PROFILES, "moderate_fallback"):
                    name = f"{arm}/{profile}"
                    path = f"profiles/{name}/raven/{key}.Table.1.selections.txt"
                    counts.setdefault(name, Counter()).update(verify_table(path, cnn, predicted, compare))
    totals = sum(counts.values(), Counter())
    record = dict(compared_with_handoff=compare, totals=totals, profiles=counts,
                  results_sha256=digest(CURRENT / "results.json"))
    out = ART / "parent_review/export_verification.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(totals)


if __name__ == "__main__":
    main()
