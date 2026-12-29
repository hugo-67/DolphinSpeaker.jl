"""Teach a new naming model, test it, and store it only if it is as good as the one in use: the command `marine-sound train`.

What it makes is in local/models/NAME: names.npz, which --names of the other commands takes, the models for the tests (without_GROUP.npz), checks.tsv, listed.tsv
and the sources file that it was taught with. A model that passes is also put into weights/ under the next number, and from then on it is the one in use.
"""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

from . import HOME, LOCAL, WEIGHTS, computer, find, gate, name as N, sources, teach
from .sound import BINS

MODELS, SPREAD = LOCAL / ("models" if BINS == 288 else f"models_{BINS}"), HOME / "spread.tsv"
VERSION_3 = HOME / "trials" / "version3.toml"                        # version 3 was made before models kept their sources file


def keep(folder, models):
    """The final model as names.npz, the others as without_GROUP.npz."""
    folder.mkdir(parents=True, exist_ok=True)
    for m in models[::-1]:                                           # the final one last: if it is there, all are
        path = folder / (f"without_{m['without']}.npz" if m["without"] else "names.npz")
        np.savez_compressed(path.with_suffix(".tmp.npz"), **m)
        path.with_suffix(".tmp.npz").replace(path)


def kept(folder):
    return [N.load(p) for p in (folder / "names.npz", *sorted(folder.glob("without_*.npz")))]


def in_use(names_file, ear_file, progress):
    """The model in use, and those that never heard one group each. If the latter are not on this computer, they are taught again, which gives the same ones."""
    folder = MODELS / Path(names_file).stem
    if not (folder / "names.npz").exists():
        print(f"\nThe models that test {folder.name} are not here, so they are taught again.")
        folder.mkdir(parents=True, exist_ok=True)
        text = str(find.kept(names_file).get("sources", "")) or VERSION_3.read_text(encoding="utf-8")
        (folder / "sources.toml").write_text(text, encoding="utf-8")
        keep(folder, teach.with_tests(sources.material(*sources.read(folder / "sources.toml"), ear_file, lambda t: None), say=progress)[0])
    return kept(folder)


def table(rows, path=None):
    """Rows as text with aligned columns, or as a tab-separated file."""
    head = list(dict.fromkeys(k for r in rows for k in r))
    cells = [head, *([str(r.get(k, "")) for k in head] for r in rows)]
    if path:
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerows(cells)
    wide = [max(len(c[i]) for c in cells) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w) if i == 0 or i == len(head) - 1 else c.rjust(w) for i, (c, w) in enumerate(zip(line, wide))).rstrip() for line in cells)


def store(file):
    """Put a model into weights/ under the next number. Nothing that is there is ever replaced."""
    target = WEIGHTS / f"names_v{find.version(find.newest()) + 1}.npz"
    with target.open("xb") as f:
        f.write(file.read_bytes())
    with (WEIGHTS / "SHA256SUMS").open("a", newline="\n") as f:
        f.write(f"{sha256(target.read_bytes()).hexdigest()}  {target.name}\n")
    return target


def train(sources_file, name=None, storing=True, ear_file=find.EAR):
    started, out = time.time(), MODELS / (name or datetime.now().strftime("%Y-%m-%d_%H%M"))
    if out.exists():
        sys.exit(f"{out} is there already. Choose another --name")
    progress = lambda n, of: print(f"  {n} of {of} models taught, {(time.time() - started) / 60:.0f} minutes since the start", flush=True)
    text = Path(sources_file).read_text(encoding="utf-8") if Path(sources_file).is_file() else sys.exit(f"there is no file {sources_file}")
    s, words = sources.read(sources_file)
    print("Reading the sources, and listening to what is new:", flush=True)
    say = lambda t: print(t, flush=True)                             # at once, also into a file
    recordings, tests = sources.material(s, words, ear_file, say), sources.selftests(s, ear_file, say)
    old = in_use(find.NAMES, ear_file, progress)
    print(f"\nTeaching on {computer.cores()} cores: a model with everything, and one without each group, for the tests.", flush=True)
    models = gate.finish(teach.with_tests(recordings, say=progress)[0], recordings)
    print("\nTesting: each place, trip and date by a model that never heard it.", flush=True)
    (new, listed, whistles), (before, *_) = gate.card(models, recordings, tests), gate.card(gate.finish(old, recordings), recordings, tests)
    with SPREAD.open(encoding="utf-8") as f:
        rows = gate.compare(new, before, {r["check"]: float(r["spread"]) for r in csv.DictReader(f, delimiter="\t")}, set(old[0]["species"]))
    models[0] |= dict(sources=np.array(text), compared=np.array(json.dumps(gate.compared(models, recordings, tests, new))))
    keep(out, models)
    (out / "sources.toml").write_text(text, encoding="utf-8")
    print("\nWhat it lists at the default setting:\n\n" + table(listed, out / "listed.tsv") + ("\n\nWhat it takes marked whistles for:\n\n" + table(whistles, out / "whistles.tsv") if whistles else ""))
    print("\n" + table([dict(r, passed="yes" if r["passed"] else "NO") for r in rows], out / "checks.tsv"))
    bad = [r["check"] for r in rows if not r["passed"]]
    print(f"\n{(time.time() - started) / 60:.0f} minutes. The model and its tests are in {out}")
    if bad:
        print(f"NOT STORED. It is worse than {find.NAMES.name}, or could not be tested, in {len(bad)} of {len(rows)} checks:\n  " + "\n  ".join(bad) + f"\nTo use it all the same: marine-sound run RECORDINGS RESULTS --names '{out / 'names.npz'}'")
    elif storing:
        target = store(out / "names.npz")
        out.rename(MODELS / target.stem)
        print(f"STORED as {target}. The other commands use it from now on. Its tests are now in {MODELS / target.stem}")
    else:
        print("It passes all checks. It is not stored, because of --trial.")
    return not bad
