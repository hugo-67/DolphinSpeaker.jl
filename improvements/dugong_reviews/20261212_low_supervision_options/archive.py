"""Shared inputs for two descriptive probes of the April archive."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
IMPROVEMENTS = HERE.parents[1]
ARTIFACTS = IMPROVEMENTS / "dugong_contour_verifier_20261203" / "artifacts"
QUEUES = ARTIFACTS / "nuisance_rank_20261210" / "predictions" / "selected_geometry"
RESULTS = HERE / "results"
sys.path.insert(0, str(IMPROVEMENTS / "tonal_ridge_20261128"))
from event import match

SR = 48_000
TYPES = ("chirp", "trill")


@dataclass(frozen=True)
class Box:
    key: str
    kind: str
    start: float
    end: float
    low: float
    high: float
    rank_score: float = 0.0

    @property
    def center(self):
        return (self.start + self.end) / 2


def load_reference():
    inventory = json.loads((ARTIFACTS / "inventory.json").read_text())["recordings"]
    annotations = json.loads((ARTIFACTS / "annotations.json").read_text())
    targets = defaultdict(list)
    for row in annotations:
        if row["disposition"] in TYPES:
            targets[row["recording"]].append(Box(
                row["selection"], row["disposition"], row["start_sample"] / SR,
                row["stop_sample"] / SR, row["low_hz"], row["high_hz"]))
    assert Counter(b.kind for group in targets.values() for b in group) == {"chirp": 834, "trill": 240}
    assert len(inventory) == 150 and {r.split("/")[0] for r in inventory} == {"D1_080426", "D1_120426"}
    return inventory, targets


def load_queue(inventory, budget):
    queues = {}
    table_hash = sha256()
    for recording in sorted(inventory):
        path = QUEUES / f"review_{budget}" / "raven" / (recording + ".Table.1.selections.txt")
        table_hash.update(recording.encode() + b"\0" + sha256(path.read_bytes()).digest())
        with path.open() as stream:
            queues[recording] = [
                Box(row["Candidate ID"], row["Estimated Type"], int(row["Begin Sample"]) / SR,
                    int(row["End Sample"]) / SR, float(row["Low Freq (Hz)"]),
                    float(row["High Freq (Hz)"]), float(row["Rank Score"]))
                for row in csv.DictReader(stream, delimiter="\t")]
    assert sum(map(len, queues.values())) == {2: 247, 10: 1233, 50: 6166}[budget]
    return queues, table_hash.hexdigest()


def time_matches(targets, alerts):
    def intervals(boxes):
        return np.asarray([(box.start, box.end) for box in boxes]).reshape(-1, 2)
    return match(intervals(targets), intervals(alerts), 0.30)


def gap(a, b):
    return max(a.start - b.end, b.start - a.end, 0.0)


def band_iou(a, b):
    overlap = max(0.0, min(a.high, b.high) - max(a.low, b.low))
    return overlap / (max(a.high, b.high) - min(a.low, b.low))


def write_tsv(filename, rows):
    with (RESULTS / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(filename, data):
    (RESULTS / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def input_digests():
    return {name: sha256((ARTIFACTS / name).read_bytes()).hexdigest()
            for name in ("annotations.json", "inventory.json")}
