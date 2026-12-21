"""Recover the exact signal-machine API used during the experiment, without changing that checkout.

Only the Python sources come from Git. Large files remain in the original, read-only input
directories. Keep the relative layout expected by data.py. Resolve everything under our cache.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL = HERE.parent / "20261212_signal_machine"
REL = ORIGINAL.relative_to(REPO)
REV = "ea90fa9bc42e22f9bb5defff3043ed8604bc9b9a"
PIN = HERE / "sources.json"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _link(dest, src):
    if not dest.is_symlink():
        try:
            dest.symlink_to(src, target_is_directory=True)
        except FileExistsError:
            if not dest.is_symlink():
                raise
    if dest.resolve() != src.resolve():
        raise RuntimeError(f"Wrong cached input path for {dest}")


def recover():
    expected = json.loads(PIN.read_text())
    base = HERE / "artifacts" / "runtime" / REV[:12]
    sm = base / REL
    sm.mkdir(parents=True, exist_ok=True)
    for name, checksum in expected.items():
        if not name.endswith(".py") or Path(name).name != name:
            raise ValueError(name)
        dest = sm / name
        if dest.is_file() and file_hash(dest) == checksum:
            continue
        live = ORIGINAL / name
        if live.is_file() and file_hash(live) == checksum:
            buf = live.read_bytes()
        else:
            buf = subprocess.check_output(["git", "show", f"{REV}:{REL / name}"], cwd=REPO)
        if sha256(buf).hexdigest() != checksum:
            raise RuntimeError(f"No exact replay source for {name}")
        with NamedTemporaryFile(dir=sm, delete=False, suffix=".part") as f:
            f.write(buf)
        os.replace(f.name, dest)
    if {p.name for p in sm.glob("*.py")} != set(expected):
        raise RuntimeError("Unrecognized Python module in source cache")
    for name in ("artifacts", "results"):
        _link(sm / name, ORIGINAL / name)
    for name in ("dugong_contour_verifier_20261203", "tonal_ridge_20261128"):
        _link(base / "improvements" / name, REPO / "improvements" / name)
    _link(
        sm.parent / "20261212_low_supervision_options", ORIGINAL.parent / "20261212_low_supervision_options"
    )
    return sm


def original_key(path, runtime):
    p = Path(path)
    return ORIGINAL / p.relative_to(runtime) if p.is_relative_to(runtime) else p


def checked_file(key, runtime):
    original = REPO / key
    if original.parent == ORIGINAL and original.suffix == ".py":
        return runtime / original.name
    return original
