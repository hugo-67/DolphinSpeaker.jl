"""Make every file of this folder that is not in git: artifacts/, data/, figures/, examples/, listen.html and vetting/.

    /home/spin/miniconda3/bin/python scripts/rebuild.py          # about four hours with the GPU. Finished parts are kept

Most of that time goes into 138 recordings from other places, 200 GB to read. Start it through the tool's job.py.

Needs the drive with the recordings, and these files of earlier folders that are not in git either. Each is made by the
commands in its own folder's REPRODUCE.md or DEVELOPMENT.md:

    dugong_contour_verifier_20261203/artifacts/{inventory,annotations}.json and artifacts/evaluation/
    20261212_signal_machine/artifacts/heard/{april_b,june_b2,april_b_on_june}/
    20261213_contour_identity/results/rank/{april_b,june_b2}/predictions.npz

An existing listening test is never drawn again, so your verdicts are safe. The verdicts themselves cannot be made again:
without vetting/june_reel.Table.1.selections_ABEL.txt everything that rests on them is left out.
Version 3's results for all three deployments and for Perlis-Kedah are read from the drive. If they are not there, they are made here, in
artifacts/version3/runs/, which takes another half hour.
"""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")


def only_empty(log):
    """The tool ends with an error if it had to skip a recording. An empty one is no reason to stop here, one that was lost for another reason is."""
    skipped = [q for q in log.read_text().splitlines() if ": FAILED" in q]
    return bool(skipped) and all("no readable sound" in q for q in skipped)


def together(*commands):
    """Run at the same time, stop if one fails. Output goes to artifacts/logs/."""
    logs = HERE / "artifacts" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in commands:
        log = logs / ("_".join(c).replace(".py", "").replace("/", "")[-80:] + ".txt")
        jobs.append((c, log, subprocess.Popen([sys.executable, *(["-c", c[1]] if c[0] == "-c" else [str(HERE / "scripts" / c[0]), *c[1:]])], cwd=HERE / "scripts", env=ENV, stdout=log.open("w"), stderr=subprocess.STDOUT)))
    failed = [(c, log) for c, log, j in jobs if j.wait() and not (c[0] == str(TOOL) and only_empty(log))]
    if failed:
        sys.exit("\n".join(f"failed: {' '.join(c)}, see {log}" for c, log in failed))
    print("done:", ", ".join(" ".join(c) for c in commands), flush=True)


SCRIPTS, TOOL = HERE / "scripts", HERE.parent / "20261212_signal_machine" / "find_calls2.py"
sys.path.insert(0, str(SCRIPTS))
for d in ("data", "examples", "figures", "vetting"):
    (HERE / d).mkdir(exist_ok=True)
together(("other_places.py", "heard", "LGK2021", "LGK2025"), ("other_places.py", "heard", "LGK2023", "PerlisKedah2022", "Sc1", "Sc6"),
         ("-c", "import common; common.april('april_b')"), ("-c", "import common; common.april('june_b2')"))
together(*[("beside_site.py", "hear", f"{i}/3") for i in range(3)])
together(("beside_site.py", "join"))
together(*[("more_places.py", "heard", f"{i}/2") for i in range(2)])
added = lambda what, n: [str(i) for i in range(n) if not (HERE / "artifacts" / "added" / what / f"{i}.npz").exists()]
split = lambda script, todo, k: [(script, "hear", *todo[i::k]) for i in range(k) if todo[i::k]]
together(("other_places.py", "scores"), *split("how_loud.py", added("june", 14), 3))
together(("teach.py", "run"), *split("among_dolphins.py", added("among_dolphins", 22), 2))
together(*split("high_runs.py", added("high_runs", 3), 3) or [("-c", "pass")])
for month in ("april", "june"):                                       # whole recordings at once, two of them fill the GPU
    todo = [str(n) for n in range(10) if not (HERE / "artifacts" / "added" / "scrambled" / f"{month}_{n}.npz").exists()]
    if todo:
        together(*[("scrambled.py", "hear", month, *todo[i::2]) for i in range(2) if todo[i::2]])
if not (HERE / "vetting" / "june_reel.Table.1.selections.txt").exists():
    together(("vetting.py", "draw"))
answered = (HERE / "vetting" / "june_reel.Table.1.selections_ABEL.txt").exists()
together(("check_june.py",), ("ratings.py",), ("repeats.py",), ("teach.py", "report"), ("other_places.py", "report"), ("how_loud.py", "report"), ("scrambled.py", "report"), ("among_dolphins.py", "report"), ("high_runs.py", "report"), ("more_places.py", "report"), ("examples.py",))
together(("learners.py",))
together(("learners.py", "dolphins"), ("rates.py",))
import versions                                                       # noqa: E402

here, drc = HERE / "artifacts" / "version3" / "runs", versions.recordings()
kept = lambda name, *places: next((p for p in places if (p / name / "calls.csv").exists()), None)
missing = [d for d in ("D1_080426", "D1_120426", "D1_180626") if not kept("D1_180626", versions.RUNS[3]) and not kept(d, here)]
runs = [(str(TOOL), "run", str(drc / d), str(here / d)) for d in missing]
if not kept("", versions.PERLIS, here / "perlis"):
    runs.append((str(TOOL), "run", str(drc.parent / "June 2022 - Perlis-Kedah"), str(here / "perlis")))
for i in range(0, len(runs), 2):                                      # whole recordings, so no more than two at once
    together(*runs[i:i + 2])
perlis = kept("", versions.PERLIS, here / "perlis")
todo = [str(n) for n in range(14) if not (perlis / "how_loud" / f"{n}.npz").exists()]
if todo:
    together(*[("how_loud.py", "hear", str(drc.parent / "June 2022 - Perlis-Kedah"), str(perlis), *todo[i::3]) for i in range(3) if todo[i::3]])
together(("how_loud.py", "report", str(perlis), str(HERE / "data" / "how_loud_perlis.tsv")))
from answers import NAMES                                              # noqa: E402  every deployment and trip on the drive

todo = [n for n in NAMES if not (HERE / "artifacts" / "answers" / f"{n}.npz").exists()]
if todo:
    together(*[("answers.py", "hear", *todo[i::3]) for i in range(3) if todo[i::3]])
together(("answers.py", "report"), ("own_ear.py", "hear"))
together(("own_ear.py", "report"), ("copies.py",))
if answered:
    if not (HERE / "vetting" / "june_second_look.flac").exists():
        together(("vetting.py", "again"))
    together(("june_verdicts.py",), ("fixes.py",), ("scorecard.py",), ("versions.py", "make", "2"), ("versions.py", "make", "3"))
    together(("versions.py", "accept", "3"))
    together(("known_calls.py",), ("compared.py", "hear"))
together(("figures.py", *(("progress", "ratings", "verdicts", "loud", "diary", "sounds") if answered else ("progress", "ratings", "loud", "sounds"))))
if answered:
    together(("compared.py",))                                        # needs the first results, which `diary` counts
