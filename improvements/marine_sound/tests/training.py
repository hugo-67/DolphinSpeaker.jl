"""Does the training command do what it says? In a small world drawn by the computer: a place with chirps and trills, trips to two kinds of dolphins, and a quiet
place. No private data is needed. It works in a temporary folder and stores nothing in weights/. Two or three minutes.    uv run tests/training.py
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import soundfile as sf

from marine_sound import find, gate, name as N, sources, teach, train
from marine_sound.example import tone

SR, SECONDS = 48000, 240
HEAD = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tBegin File\tFile Offset (s)\t{column}\n"
glide = lambda rng, low, high, octaves, seconds: rng.uniform(low, high) * 2 ** (octaves * np.linspace(0, 1, int(seconds * SR)) ** rng.uniform(0.7, 1.5))


def recording(path, rng, make, n, table=None, column="Notes", missed=0.2):
    """Noise with n sounds. make(rng): (text in the mark, pitch over time). A few sounds stay without a mark."""
    x, rows = rng.standard_normal(SR * SECONDS), []
    for k, at in enumerate(np.sort(rng.uniform(1, SECONDS - 3, n))):
        text, pitch = make(rng)
        x[int(at * SR):int(at * SR) + len(pitch)] += tone(pitch, rng.uniform(0.5, 0.9))
        if rng.random() > missed:
            rows.append(f"{k}\tSpectrogram 1\t1\t{at:.4f}\t{at + len(pitch) / SR:.4f}\t{pitch.min() - 200:.0f}\t{pitch.max() + 200:.0f}\t{path.name}\t{at:.4f}\t{text}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, (0.02 * x).astype(np.float32), SR, subtype="PCM_16")
    if table:
        table.write_text(HEAD.format(column=column) + "".join(rows))


chirp = lambda rng: ("Chirp", glide(rng, 3800, 4600, -0.5, rng.uniform(0.09, 0.15))) if rng.random() < 0.7 else ("Trill with 2 harmonics", glide(rng, 2700, 3400, 0.35, rng.uniform(0.8, 1.6)))
high = lambda rng: ("upsweep. harmonics 1", glide(rng, 7500, 9500, 0.45, rng.uniform(0.3, 0.7)))
low = lambda rng: ("W constant", glide(rng, 5200, 6200, 0.04, rng.uniform(0.35, 0.8)))
grunt = lambda rng: ("", glide(rng, 800, 1500, -0.4, rng.uniform(0.1, 0.3)))


def world(d):
    """Recordings, Raven tables, ratings and the sources file."""
    rng, text = np.random.default_rng(5), "[words]\nchirp = [\"chirp\"]\ntrill = [\"trill\"]\ndolphin = [\"sweep\", \"constant\"]\n"
    source = lambda name, unmarked, more: f"[[source]]\nname = \"{name}\"\nrecordings = \"{(d / name).as_posix()}\"\nunmarked = \"{unmarked}\"\n{more}\n"
    marks = lambda name: f"marks = \"{(d / name).as_posix()}/*.txt\"\n"
    for name, files in (("site", 4), ("exam", 1)):
        for k in range(files):
            recording(d / name / f"{name}{k}.wav", rng, chirp, 45, d / name / f"{name}{k}.Table.1.selections.txt")
    (d / "ratings.tsv").write_text("recording\tstart_s\tend_s\tlow_hz\thigh_hz\tverdict\tweight\n" + "".join(f"exam0\t{t}\t{t + 0.1}\t3000\t4000\t{v}\t1\n" for t, v in ((5, 1.0), (50, 0.0))))
    text += source("site", "unknown", "species = \"dugong\"\n" + marks("site") + "lines_per_hour = [400, 640, 700]\ngroups = { A = \"site0*\", B = \"site1*\", C = \"site2*\", D = \"site3*\" }\n")
    text += source("exam", "unknown", "species = \"dugong\"\nexam = true\n" + marks("exam") + f"ratings = {{ file = \"{(d / 'ratings.tsv').as_posix()}\", marked = 0.95 }}\n")
    for name, make, n, column, more in (("high 1", high, 150, "Notes", "species = \"humpback dolphin\"\ngroup = \"1\"\n"), ("high 2", high, 150, "Label", "species = \"humpback dolphin\"\ngroup = \"2\"\n"),
                                        ("low 1", low, 120, "Types of sound", "species = \"Irrawaddy dolphin\"\ngroup = \"1\"\n"), ("low 2", low, 120, "Note", "species = \"Irrawaddy dolphin\"\ngroup = \"2\"\n"), ("quiet", grunt, 40, "Notes", "group = \"1\"\n")):
        recording(d / name / "a.wav", rng, make, n, d / name / "a.Table.1.selections.txt" if name != "quiet" else None, column)
        text += source(name, "not dugong", more + (marks(name) if name != "quiet" else ""))
    (d / "sources.toml").write_text(text)
    return d / "sources.toml"


bad = 0


def rule(what, fine):
    global bad
    bad += not fine
    print("ok  " if fine else "BAD ", what, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        toml, weights = world(d), d / "weights"
        shutil.copytree(find.WEIGHTS, weights, ignore=lambda _, names: [n for n in names if n.startswith("names_v") and n != "names_v3.npz"])
        find.NAMES = weights / "names_v3.npz"                            # later models bring their own sources, the real recordings. Version 3 can be taught again with this world
        sources.TRAINING, train.MODELS, train.WEIGHTS, find.WEIGHTS, gate.CHECKS, train.VERSION_3, train.SPREAD = d / "training", d / "models", weights, weights, d / "checks", toml, d / "spread.tsv"
        train.SPREAD.write_text("check\tspread\n")
        was = {p.name: p.read_bytes() for p in weights.iterdir()}
        said = io.StringIO()
        with redirect_stdout(said):
            passed = train.train(toml, "first")
        said = said.getvalue()
        rule("a model that is as good as the one in use passes", passed)
        new = weights / f"names_v{find.version(find.NAMES) + 1}.npz"
        rule("it is stored under the next number, and nothing else has changed", new.exists() and all((weights / n).read_bytes() == b for n, b in was.items() if n != "SHA256SUMS") and (weights / "SHA256SUMS").read_text().endswith(f"{new.name}\n"))
        rule("its tests are kept", (d / "models" / new.stem / "names.npz").exists() and len(list((d / "models" / new.stem).glob("without_*.npz"))) == 6)
        model = N.load(new)
        rule(f"it knows {', '.join(model['species'][1:])}", list(model["species"]) == ["neither", "dugong", "Irrawaddy dolphin", "humpback dolphin"])
        with redirect_stdout(io.StringIO()):
            s, words = sources.read(toml)
            recordings = sources.material(s, words, find.EAR)
        right = {r["source"]: [N.who(N.chances(model, r["x"]), float(model["cuts"][1]), model["species"])[r["word"] != ""], r["word"][r["word"] != ""]] for r in recordings}
        for name, want in (("exam", "dugong"), ("high 1", "humpback dolphin"), ("low 1", "Irrawaddy dolphin")):
            kind, word = right[name]
            rule(f"{name}: {100 * (kind == want).mean():.0f}% of {len(kind)} marked sounds are taken for {want}", (kind == want).mean() > 0.9 and len(kind) > 25)
        with redirect_stdout(io.StringIO()) as again:
            sources.selftests(s, find.EAR), sources.material(s, words, find.EAR)
        shutil.rmtree(d / "training" / "quiet")
        with redirect_stdout(io.StringIO()):
            anew = sources.material(s, words, find.EAR)
        rule("a recording that is heard anew is still known to the models", [r["id"] for r in anew] == [r["id"] for r in recordings] and set(model["heard"]) == {r["id"] for r in recordings if not r["exam"]})
        rule("nothing is heard twice", "sounds heard" not in again.getvalue().replace("sounds heard, of them", "").replace("sounds heard\n", "") and "adding known" not in again.getvalue())
        folder, cards = d / "models" / new.stem, iter([({"found, %": (50.0, "more", 1, ""), "mistakes per hour": (3.0, "less", 0.1, "")}, [{}], []), ({"found, %": (90.0, "more", 1, ""), "mistakes per hour": (3.0, "less", 0.1, "")}, [{}], [])])
        teach.with_tests, gate.card = lambda *a, **k: [train.kept(folder)], lambda *a: next(cards)               # the same models, but the checks say that they find less
        with redirect_stdout(io.StringIO()) as said:
            passed = train.train(toml, "second")
        rule("a model that is worse does not pass, and it says in which checks", not passed and "NOT STORED" in said.getvalue() and "found, %" in said.getvalue().split("NOT STORED")[1] and "mistakes" not in said.getvalue().split("NOT STORED")[1])
        rule("and it is not stored, but can be tried", not (weights / f"names_v{find.version(new) + 1}.npz").exists() and (d / "models" / "second" / "names.npz").exists())
    sys.exit(f"{bad} rules broken" if bad else 0)
