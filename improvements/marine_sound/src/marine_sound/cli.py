"""Find dugong calls and dolphin whistles in recordings.

    uv run marine-sound check                              # does it work on this computer? about a minute
    uv run marine-sound run RECORDINGS RESULTS             # one Raven table per recording, plus calls.csv and summary.csv
    uv run marine-sound run RECORDINGS RESULTS --setting clean
    uv run marine-sound run RECORDINGS RESULTS --export    # and the trace of every listed call, as the command export does
    uv run marine-sound report RECORDINGS RESULTS          # one page: were there dugongs, would they have been heard, what else is there
    uv run marine-sound best RECORDINGS RESULTS            # the most dugong-like sounds in one file, for a quick look at a new place
    uv run marine-sound export RESULTS                     # the trace of every listed call as a table, and measurements of its shape
    uv run marine-sound train                              # teach it with more places, trips or species, see sources.toml

RECORDINGS is a folder (searched with its subfolders) or one .wav or .flac file.
What was heard is kept in RESULTS/heard, so another setting takes seconds, and an
interrupted run goes on where it stopped.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")             # before torch: what Apple's chips cannot do is done by the processor

from . import HOME, WEIGHTS, best, ear, example, export, find, report, train


def check():
    """Calls drawn by the computer, with a known answer. No recording is needed."""
    for line in (WEIGHTS / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        if sha256((WEIGHTS / name).read_bytes()).hexdigest() != want:
            sys.exit(f"weights/{name} is damaged. Fetch it again, for example with: git checkout -- weights/{name}")
    print("device: " + (f"cuda ({ear.torch.cuda.get_device_name()})" if ear.DEVICE == "cuda" else "mps (Apple graphics, not tested yet)" if ear.DEVICE == "mps" else "cpu (slow but works)" if ear.torch.cuda.is_available() else "cpu (no NVIDIA GPU found, this will be slow but works)"))
    with tempfile.TemporaryDirectory() as d:
        truth = example.write(Path(d) / "drawn.wav")
        got, failed = find.find(Path(d) / "drawn.wav", Path(d) / "out")
    if failed:
        sys.exit("The example could not be read. See the message above.")
    hit = sum(any(abs(a - float(g[1])) < 0.06 and abs(b - float(g[2])) < 0.06 and kind == g[5] for g in got) for a, b, kind in truth)
    print(f"{hit} of the {len(truth)} drawn calls were found, {len(got)} in all.")
    if hit >= 0.9 * len(truth) and len(got) <= 1.2 * len(truth):
        print("OK. Everything works.")
    else:
        sys.exit("NOT OK. The result differs from the expected one. Were the packages installed by uv, with the versions in uv.lock?")


def main():
    ap = argparse.ArgumentParser(prog="marine-sound", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    ch = sub.add_parser("check", help="test the installation on calls drawn by the computer")
    a = sub.add_parser("run", help="find calls in a folder or a file")
    r = sub.add_parser("report", help="write one page about the deployment: were there dugongs, would they have been heard, what else is there")
    b = sub.add_parser("best", help="put the most dugong-like sounds of the results into one file, best first")
    e = sub.add_parser("export", help="write the trace of every listed call into a table (time and pitch), and measurements of its shape into another")
    t = sub.add_parser("train", help="teach a new naming model from the places and trips in sources.toml, test it, and store it if it is as good as the one in use")
    t.add_argument("--sources", default=HOME / "sources.toml", metavar="FILE", help="another file with sources. Default: sources.toml in the folder of the tool")
    t.add_argument("--name", help="name of the folder in local/models. Default: date and time")
    t.add_argument("--trial", action="store_true", help="teach and test only, do not store the model even if it passes")
    for p in (a, r, b):
        p.add_argument("recordings")
        p.add_argument("results")
        p.add_argument("--channel", type=int, default=1)
        p.add_argument("--label-column", default="Label", metavar="NAME", help="name of the column of the Raven tables that holds chirp, trill or dolphin. Default: Label")
    e.add_argument("results")
    e.add_argument("--channel", type=int, default=1)
    for p in (a, r, t):
        p.add_argument("--ear", default=find.EAR, metavar="FILE", help="another hearing model")
    for p in (a, r):
        p.add_argument("--minutes", type=float, help="minutes of sound to work on at once. Without it the tool looks at the free memory: an hour, or as much as there is room for")
    for p in (a, r, e):
        p.add_argument("--names", default=find.NAMES, metavar="FILE", help="another naming model")
    for p in (ch, a, r, t):
        p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="auto: an NVIDIA card if there is one, else the processor. mps: Apple graphics, not tested yet")
    a.add_argument("--setting", choices=find.SETTINGS, default="balanced", help="clean: few mistakes. complete: few misses. Default: balanced")
    a.add_argument("--chance", type=float, help="list everything with at least this chance in percent, instead of a named setting")
    e.add_argument("--setting", choices=find.SETTINGS, help="the setting of the run. Without it the tool finds out by itself")
    e.add_argument("--chance", type=float, help="the same as for the run, if that was made with --chance")
    a.add_argument("--again", action="store_true", help="listen again even if RESULTS already holds this recording")
    a.add_argument("--export", action="store_true", help="also write the trace of every listed call and measurements of its shape, as the command export does")
    b.add_argument("--without", nargs="*", default=(), metavar="NAME", help="leave out recordings with this in their name, for example the one in which people put the recorder into the water")
    args = ap.parse_args()
    if "device" in args:
        ear.use(args.device)
    if "label_column" in args:
        find.columns(args.label_column)                               # stops at a name that cannot be used
    if args.what == "check":
        check()
    elif args.what == "report":
        report.write(args.recordings, args.results, args.channel, args.ear, args.names, args.minutes, args.label_column)
    elif args.what == "train":
        return 0 if train.train(args.sources, args.name, not args.trial, args.ear) else 1
    elif args.what == "export":
        export.write(args.results, args.setting, args.chance, args.names, args.channel)
    elif args.what == "best":
        best.write(args.recordings, args.results, args.channel, args.without, args.label_column)
    else:
        _, failed = find.find(args.recordings, args.results, args.setting, args.chance, args.ear, args.names, args.channel, args.minutes, args.again, args.label_column)
        if args.export:
            export.write(args.results, args.setting, args.chance, args.names, args.channel)
        return 1 if failed else 0
    return 0
