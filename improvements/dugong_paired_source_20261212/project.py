"""April-only input paths, archive lineage, and artifact utilities."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
VERIFIER = HERE.parent / "dugong_contour_verifier_20261203"
ARCHIVE = VERIFIER / "artifacts"
ASSEMBLY = ARCHIVE / "assembly_20261210"
sys.path.insert(0, str(VERIFIER))
from common import ROOT, SR, atomic_npz, digest, dump, pcm_fingerprint, verify_or_write

ART = HERE / "artifacts"
CFG = json.loads((HERE / "protocol.json").read_text())
GROUPS = tuple(CFG["split"])
KINDS = ("chirp", "trill")
FLOOR = CFG["bank"]["admission"]
FFT = CFG["stft"]["fft"]
HOP = CFG["stft"]["hop"]
FRAMES = CFG["stft"]["crop_frames"]
SAMPLES = FRAMES * HOP


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache
def inputs():
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    split = read(ARCHIVE / "splits.json")["rotations"]
    assert {g: [s["fit"], s["calibration"]] for g, s in split.items()} == CFG["split"]
    assert len(inventory) == 150 and sum(i["frames"] == 0 for i in inventory.values()) == 1
    assert len({r["pcm_md5"] for r in inventory.values()}) == 150
    assert {Path(k).parts[0] for k in inventory} == {"D1_080426", "D1_120426"}
    labels = defaultdict(list)
    for row in read(ARCHIVE / "annotations.json"):
        assert row["group"] == inventory[row["recording"]]["group"]
        labels[row["recording"]].append(row)
    return inventory, labels


def audio(key, root=ROOT):
    identity = inputs()[0][key]
    stream = sf.SoundFile(root / key)
    actual = (stream.frames, stream.samplerate, stream.channels)
    expected = (identity["frames"], SR, 1)
    if actual != expected or (stream.frames and pcm_fingerprint(root / key) != identity["pcm_md5"]):
        stream.close()
        raise ValueError(f"Recording identity drift for {key}: {actual} vs {expected}")
    return stream


def segment(stream, start, length):
    """Read on the source clock, padding only beyond this recording."""
    left, right = max(0, start), min(stream.frames, start + length)
    result = np.zeros(length, np.float32)
    if right > left:
        stream.seek(left)
        data = stream.read(right - left, dtype="float32")
        if len(data) != right - left:
            raise IOError("Incomplete audio decode")
        result[left-start:right-start] = data
    return result


def candidate_path(generator, group, key):
    return ARCHIVE / "generators" / generator / "proposals" / group / f"{key}.npz"


def proposals(generator, group, key, stages=False):
    identity = inputs()[0][key]
    path = candidate_path(generator, group, key)
    receipt = read(path.parents[1] / "lineage.json")
    if (set(generator) != set(receipt["generator_groups"]) or group == "" or group in generator
            or group != receipt["audio_group"] or identity["group"] != group
            or read(path.with_suffix(".input.json")) != identity):
        raise ValueError(f"Proposal lineage drift for {generator}/{group}/{key}")
    with np.load(path, allow_pickle=False) as values:
        reduced = values["reduced"]
        admitted = reduced[reduced[:, 4] >= FLOOR]
        if stages:
            return values["raw"], reduced, admitted
        return admitted


def interval(row):
    return row["start_sample"], row["stop_sample"]


def box(row):
    return (*interval(row), row["low_hz"], row["high_hz"])


def is_target(row):
    return row["disposition"] in KINDS


def stable_seed(*domain):
    import hashlib
    token = ("|".join(map(str, (CFG["seed"], *domain)))).encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def artifact_hashes():
    paths = [ARCHIVE / p for p in ("inventory.json", "annotations.json", "splits.json")]
    return {p.name: digest(p) for p in paths}
