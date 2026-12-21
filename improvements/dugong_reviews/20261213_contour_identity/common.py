"""Shared paths and deterministic local I/O. No imports of another project's evaluator."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from frozen_sources import recover

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SM = recover()
AC = HERE.parent / "20261212_acoustic_company"
VER = HERE.parents[1] / "dugong_contour_verifier_20261203"
OLD = SM / "artifacts"
OUT, CACHE = HERE / "results", HERE / "artifacts"
for d in (OUT, CACHE):
    d.mkdir(exist_ok=True)
# SM modules import siblings by bare name. Do not put the older detector's
# evaluate.py or our own module names ahead of it.
sys.path[1:1] = [str(SM), str(AC)]
SR, HOP = 48000, 256
DT = HOP / SR
KINDS = ("chirp", "trill")


def read(path):
    return json.loads(Path(path).read_text())


SPEC = read(HERE / "spec.json")
POOLS = (SPEC["primary"], SPEC["repeat"])
ROLES = SPEC["held_fit_cal"]
INV = read(VER / "artifacts/inventory.json")["recordings"]
OPEN = {min(r for r in INV if r.startswith(d + "/")) for d in {r.split("/")[0] for r in INV}}


def day(key):
    return int(key.split("/")[-1][6:8])


def hours(group=None, full=False):
    return sum(max(0, m["frames"] / SR - (SPEC["opening_seconds"] if k in OPEN and not full else 0))
               for k, m in INV.items() if group is None or m["group"] == group) / 3600


def encode(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def save(path, obj, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=indent, default=encode, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def arrays(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert all(np.asarray(x).dtype != object for x in kw.values())
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def tsv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    # Fixed mtime and no temporary name in the gzip header.
    import io
    with tmp.open("wb") as raw:
        dst = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(dst, newline="") as stream:
            w = csv.writer(stream, delimiter="\t", lineterminator="\n")
            w.writerow(cols)
            w.writerows(rows)
    tmp.replace(path)


def digest(p):
    with Path(p).open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hashes(paths, root=HERE):
    return {str(Path(p).relative_to(root)): digest(p) for p in sorted(paths)}


def source_id(*paths):
    return sha("".join(digest(p) for p in (HERE / "spec.json", HERE / "PROTOCOL.md", *paths)).encode())


def by_file(rec):
    return {str(r): np.flatnonzero(rec == r) for r in np.unique(rec)}


def parent_id(pool, rec, e):
    return f"{pool}/{rec}#" + "+".join(str(int(m["id"])) for m in [e, *e.get("others", [])])


def crop(t, keep):
    ix = np.flatnonzero(keep)
    return {k: [v[i] for i in ix] if isinstance(v, list) else v[ix] for k, v in t.items()}


def parents(pool, full=False):
    import table
    t = table.load("heard/" + pool)
    t["pid"] = np.array([parent_id(pool, r, e) for r, e in zip(t["rec"], t["ev"])])
    if full:
        return t
    mask = np.array([r not in OPEN or e["start"] >= SPEC["opening_seconds"] for r, e in zip(t["rec"], t["ev"])])
    return crop(t, mask)
