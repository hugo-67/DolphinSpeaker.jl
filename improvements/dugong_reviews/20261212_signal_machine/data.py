"""April corpus access: audio, Raven references, saved alert queues.

Everything here reads frozen inputs from earlier campaigns. Nothing is written.
"""
from collections import defaultdict
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
IMPROVEMENTS = HERE.parents[1]
VERIFIER = IMPROVEMENTS / "dugong_contour_verifier_20261203"
ALERTS = HERE.parent / "20261212_low_supervision_options" / "results" / "harmonics_by_box.tsv"


def _root():
    """The recordings. The same disk comes up as anas or anas2, and a dead mount still looks present."""
    places = [os.environ.get("DUGONG_AUDIO")] + [f"/media/spin/{m}/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong"
                                                 for m in ("anas2", "anas")]
    for p in filter(None, places):
        try:
            if next(os.scandir(p), None):
                return Path(p)
        except OSError:
            continue
    raise FileNotFoundError(f"recordings not found at any of {places}")


def __getattr__(name):
    """`data.ROOT`, looked up on first use. Finding calls in other recordings does not need this disk."""
    if name == "ROOT":
        globals()["ROOT"] = _root()
        return globals()["ROOT"]
    raise AttributeError(name)


SR = 48000
KINDS = ("chirp", "trill")


@lru_cache
def inventory():
    """{recording: dict(group, frames, ...)} for the 150 April entries."""
    return json.loads((VERIFIER / "artifacts" / "inventory.json").read_text())["recordings"]


@lru_cache
def annotations():
    """All Raven rows, every disposition, grouped by recording."""
    rows = defaultdict(list)
    for r in json.loads((VERIFIER / "artifacts" / "annotations.json").read_text()):
        rows[r["recording"]].append(dict(
            kind=r["disposition"], start=r["start_sample"] / SR, end=r["stop_sample"] / SR,
            low=r["low_hz"], high=r["high_hz"], faint=r["faint"], note=r["note"],
            selection=r["selection"], recording=r["recording"], group=r["group"]))
    return rows


def references():
    return {k: [r for r in v if r["kind"] in KINDS] for k, v in annotations().items()}


@lru_cache
def alerts():
    """The 1,233 morphology-geometry alerts at 10/h, with their association to a reference."""
    out = []
    with ALERTS.open(newline="") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["association"] == "reference":
                continue
            out.append(dict(recording=r["recording"], group=r["group"], association=r["association"],
                            start=float(r["start"]), end=float(r["end"]), low=float(r["low_hz"]),
                            high=float(r["high_hz"]), kind=r["box_type"], ref_type=r["ref_type"]))
    return out


def read(recording, start=0.0, duration=None):
    """Mono float32 on the source clock, zero-padded outside the file."""
    with sf.SoundFile(__getattr__("ROOT") / recording) as f:
        n = f.frames if duration is None else int(round(duration * f.samplerate))
        a = int(round(start * f.samplerate))
        out = np.zeros(n, np.float32)
        lo, hi = max(0, a), min(f.frames, a + n)
        if hi > lo:
            f.seek(lo)
            x = f.read(hi - lo, dtype="float32", always_2d=True)[:, 0]
            out[lo - a:lo - a + len(x)] = x
        return out
