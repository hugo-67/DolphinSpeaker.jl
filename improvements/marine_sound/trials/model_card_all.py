"""Make everything of the model card again: all numbers, figures and sounds, in the right order.

    uv run trials/model_card_all.py                      # 15 to 25 minutes, with the drive connected
    uv run trials/model_card_all.py figures front        # only these steps, from the numbers that are there
    uv run trials/model_card_all.py --list               # the steps and what they make

In the end it looks whether every picture and sound that docs/MODEL_CARD_v4.md shows is there and was made just now. The text of the card is written by hand: if a
number changes, change it there, too. A step that fails does not stop the ones that do not need it, and is told in the end.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from marine_sound import HOME, LOCAL, sources

HERE, CARD, OLD = HOME / "trials", HOME / "docs/MODEL_CARD_v4.md", HOME.parent / "dugong_reviews"
# name: (script, steps that have to be done before, what it makes)
STEPS = {"predictions": ("model_card.py", (), "what versions 1 to 4 make of recordings that they never heard"),
         "numbers": ("model_card_numbers.py", ("predictions",), "all metrics"),
         "figures": ("model_card_figures.py", ("numbers",), "ROC, precision and recall, confusion, calibration, by pitch, loudness, by place, scores, importance, progress, data"),
         "company": ("model_card_company.py", ("predictions",), "numbers only: does it go by the sound or by its company?"),
         "details": ("model_card_details.py", ("predictions",), "steepness, and tones that are no dolphins"),
         "front": ("model_card_front.py", ("predictions",), "what the network sees"),
         "dreams": ("model_card_dreams.py", (), "the artificial calls"),
         "sweeps": ("model_card_sweeps.py", ("predictions",), "steepness and loudness of artificial sweeps"),
         "pitch": ("model_card_pitch.py", ("predictions",), "where the upper limit comes from"),
         "loud": ("model_card_loud.py", ("predictions",), "whistles that are too loud. The longest step, seven minutes"),
         "examples": ("model_card_examples.py", ("predictions",), "sheets of pictures, and sounds")}


def missing():
    """What is needed and not there."""
    need = {"the test models of version 3": LOCAL / "models/names_v3/names.npz", "the test models of version 4": LOCAL / "models/names_v4/names.npz", "known calls that were added": LOCAL / "checks",
            "the test models of version 2": OLD / "20261227_progress_review/artifacts/taught/names_version2_A.npz", "the shapes for the artificial calls": OLD / "20261212_signal_machine/artifacts/libraries/april_b.npz"}
    out = [f"{what}: {path}" for what, path in need.items() if not path.exists()]
    return out + [f"the recordings of {s['name']}: {s['folder']}" for s in sources.read(HOME / "sources.toml")[0] if not s["folder"].is_dir()]


def shown():
    """The files that the card shows or links to."""
    return sorted({CARD.parent / p for p in re.findall(r"\]\((model_card/[^)#]+)\)", CARD.read_text(encoding="utf-8"))}) if CARD.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="STEP", help=", ".join(STEPS))
    ap.add_argument("--list", action="store_true", help="show the steps and do nothing")
    args = ap.parse_args()
    if args.list:
        return print("\n".join(f"{k:12} {what}" for k, (_, _, what) in STEPS.items()))
    if odd := set(args.steps) - set(STEPS):
        sys.exit(f"there is no step {', '.join(sorted(odd))}. The steps: {', '.join(STEPS)}")
    if gone := missing():
        sys.exit("Not there:\n  " + "\n  ".join(gone) + "\nIs the drive connected? local/ and the artifacts of the old folder are private and not in git.")
    begin, bad = time.time(), []
    for name, (script, before, _) in STEPS.items():
        if args.steps and name not in args.steps:
            continue
        if stop := [b for b in before if b in bad]:
            print(f"== {name}: left out, because {', '.join(stop)} failed", flush=True)
            bad.append(name)
            continue
        print(f"== {name}", flush=True)
        t = time.time()
        env = dict(os.environ, **({"OMP_NUM_THREADS": "2"} if name == "company" else {}))                 # it teaches many small models side by side
        done = subprocess.run([sys.executable, HERE / script], cwd=HOME, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (LOCAL / "card").mkdir(parents=True, exist_ok=True)
        (LOCAL / "card" / f"{name}.log").write_text(done.stdout, encoding="utf-8")
        if done.returncode:
            bad.append(name)
            print("\n".join(done.stdout.splitlines()[-15:]))
        print(f"   {'FAILED' if done.returncode else 'done'}, {time.time() - t:.0f} s. What it printed: local/card/{name}.log", flush=True)
    files = shown()
    lost, stale = [p for p in files if not p.exists()], [p for p in files if p.exists() and p.stat().st_mtime < begin]
    print(f"\n{(time.time() - begin) / 60:.0f} minutes. " + (f"The card shows {len(files)} files, {len(files) - len(lost) - len(stale)} of them made now." if files else f"{CARD} is not here, so nobody checked whether all of its files are."))
    if lost:
        print("Not there: " + ", ".join(str(p.relative_to(CARD.parent)) for p in lost))
    if stale and not args.steps:
        print("Older than this run: " + ", ".join(str(p.relative_to(CARD.parent)) for p in stale))
    if bad or lost or stale and not args.steps:
        sys.exit("NOT COMPLETE" + (f". Failed: {', '.join(bad)}" if bad else ""))
    print("Complete.")


if __name__ == "__main__":
    main()
