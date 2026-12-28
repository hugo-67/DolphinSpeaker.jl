"""Find dugong calls in recordings, versions 2 and 3. See USAGE.md.

    python find_calls2.py check                            # does it work on this computer? about a minute
    python find_calls2.py run RECORDINGS RESULTS           # one Raven table per recording, plus calls.csv and summary.csv
    python find_calls2.py run RECORDINGS RESULTS --setting clean
    python find_calls2.py report RECORDINGS RESULTS        # one page: were there dugongs, would they have been heard, what else is there
    python find_calls2.py best RECORDINGS RESULTS          # the most dugong-like sounds in one file, for a quick look at a new place
    python find_calls2.py test RECORDINGS RESULTS          # optional: 59 random sounds for you to judge by ear
    python find_calls2.py count RESULTS                    # and the share of real calls by your answers

RECORDINGS is a folder (searched with its subfolders) or one .wav or .flac file.
What was heard is kept in RESULTS/heard, so another setting takes seconds, and an
interrupted run goes on where it stopped.

What differs from find_calls.py: one call is one entry (one_call.py), almost level
machine tones are left out, dolphins are listed as dolphins and sounds that could be
either as "dolphin or dugong?", the naming step also learned from places without
dugongs what is not a dugong, and every dugong call has a chance in percent. Version 3
knows voices of people and grunts of fish by what sounds beside a line (beside.py).
Version 2 is still there: --names weights/names_v2.npz
"""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")             # before torch: what Apple's chips cannot do is done by the processor

import numpy as np

import around
import beside
import ear
import find_calls as F
import name as N
import one_call
import table as T
from scan import log_error

NAMES = F.WEIGHTS / "names_v3.npz"
SETTINGS = ("clean", "balanced", "complete")
COLUMNS = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Begin File", "Type", "Chance (%)", "Notes"]
CALLS = ["file", "start_s", "end_s", "low_hz", "high_hz", "type", "chance", "score", "lines"]
SUMMARY = ["file", "hours", "chirps", "trills", "calls_per_hour", "real_calls_expected", "seconds_of_calling", "dolphins", "dolphin_or_dugong", "minutes_with_people_or_fish", "check"]
DUGONG, DOLPHIN, EITHER = ("chirp", "trill"), "dolphin", "dolphin or dugong?"      # types. Only the first two count as dugong calls
FEW, COMPANY = 10, 0.2                                               # calls, share
CROWDED = 3                                                          # minutes with people or fish from which a recording gets a remark
SURE = 0.8                                                           # chance of a dolphin from which a level tone is a whistle. Nine in ten level whistles have more, a drifting hum had 0.66 at most


def chance(names, score):
    """Chance in percent that a sound with this score is a call: mean of the curves fitted to Abel's ratings of April and of June."""
    a = names["chance"]
    return 100 * (1 / (1 + np.exp(-(a[:, :1] + a[:, 1:] * np.atleast_1d(score))))).mean(0)


def cut_for(names, percent):
    """The score at which the chance reaches this many percent."""
    grid = np.linspace(-16.2, 16.2, 6481)
    return float(grid[min(np.searchsorted(chance(names, grid), percent), len(grid) - 1)])


def alone(t):
    """The same sounds without any company."""
    k = len(T.NEAR)
    near = t["near"].copy()
    near[:, :7], near[:, 7:9], near[:, 9], near[:, k:k + len(around.NAMES)] = 0, np.log(600), 0, around.alone(t["x"])
    near[:, k + len(around.NAMES) + len(beside.NAMES):] = beside.PLAIN
    return dict(t, near=near)


def described(names, h):
    """Every heard line of a recording, with the measurements this naming model was taught with."""
    side = [h["beside"], beside.company(h["beside"][:, 0], h["start"], h["end"])] if wants(names) else []
    near = np.concatenate((h["near"], around.surroundings(h["x"], h["start"], h["end"]), *side), 1)
    return dict(x=h["x"], near=near[:, :len(names["features"]) - h["x"].shape[1]])


def wants(names):
    """Does this naming model know what sounds beside a line? Version 2 did not."""
    return beside.NAMES[0] in names["features"]


def calls(h, lines, kind, score, trill, dolphin):
    """Heard lines put together to calls. kind: what each line is taken for (name.who). A call is named after its most dugong-like line.

    h: start, end, low and high of each line. lines: (frame, freq) of each. dolphin: chance that it is one.
    """
    level = one_call.flat(h["low"], h["high"], h["start"], h["end"]) & ~((kind == N.DOLPHIN) & (dolphin >= SURE))          # machines. Some whistles are level, too
    rows, out = np.flatnonzero((kind != N.OTHER) & ~level), []
    for g in one_call.join([lines[i] for i in rows], h["start"][rows], h["end"][rows], trill[rows] & (kind[rows] != N.DOLPHIN)):
        g = rows[g]
        of = next(k for k in (N.DUGONG, N.EITHER, N.DOLPHIN) if (kind[g] == k).any())
        best = max(g[kind[g] == of], key=lambda i: score[i])
        own = g[one_call.lowest([lines[i] for i in g])]
        out.append(dict(start=float(h["start"][g].min()), end=float(h["end"][g].max()), low=float(h["low"][own].min()), high=float(h["high"][own].max()),
                        type={N.DOLPHIN: DOLPHIN, N.EITHER: EITHER}.get(of) or DUGONG[int(trill[best])], score=float(score[best]), best=int(best), lines=[int(i) for i in g]))
    return sorted(out, key=lambda c: c["start"])


def whole(names, h, cut):
    """Calls of one recording from the voices heard in it, and the share of the dugong lines that would be listed without company."""
    if not len(h["start"]):
        return [], 1.0
    t = described(names, h)
    p = N.chances(names, t)
    kind, (score, trill) = N.who(p, cut), N.score(names, t, p)
    found = calls(h, [(h["frame"][a:b], h["freq"][a:b].astype(float)) for a, b in zip(h["at"][:-1], h["at"][1:])], kind, score, trill, p[:, -1])
    for c in found:
        c["chance"] = float(chance(names, c["score"])[0]) if c["type"] in DUGONG else None           # nobody has rated the others
    rows = np.array([i for c in found if c["type"] in DUGONG for i in c["lines"] if kind[i] == N.DUGONG], int)
    if not len(rows):
        return found, 1.0
    lonely = N.who(N.chances(names, alone({k: v[rows] for k, v in t.items()})), cut) == N.DUGONG
    return found, float(lonely.mean())


def remarks(h, found, lonely):
    """What to know before trusting the list of a recording: the minutes in which people talk or fish sing in chorus, and remarks. found, lonely: from `whole`."""
    dugong = sum(c["type"] in DUGONG for c in found)
    crowd = beside.crowds(h["beside"][:, 0], h["start"], h["end"]) if "beside" in h else []
    high = dugong > sum(c["type"] == DOLPHIN for c in found) and around.dolphins(h["x"], h["start"], h["end"], one_call.flat(h["low"], h["high"], h["start"], h["end"]))
    return crowd, ["one repeating sound?"] * (dugong >= FEW and lonely < COMPANY) + ["dolphins?"] * bool(high) + ["people or fish?"] * (len(crowd) >= CROWDED)


def covered(calls):
    """Seconds with at least one call."""
    total, reach = 0.0, -np.inf
    for c in calls:
        total += max(0.0, c["end"] - max(c["start"], reach))
        reach = max(reach, c["end"])
    return total


def in_percent(c):
    return "" if c["chance"] is None else f"{c['chance']:.0f}"


def columns(label):
    """Head of a Raven table with the type under this name. If that is Notes, there is no empty Notes column."""
    if label != "Notes" and label in COLUMNS and label != "Type" or not label.strip() or set(label) & set("\t\r\n"):
        sys.exit(f"--label-column {label!r}: choose a name that no other column has")
    return [label if c == "Type" else c for c in COLUMNS if label != "Notes" or c != "Notes"]


def write_table(path, file, channel, calls, label="Type"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(columns(label))
        for n, c in enumerate(calls, 1):
            w.writerow([n, "Spectrogram 1", channel, f"{max(0, c['start'] - 0.01):.4f}", f"{c['end'] + 0.01:.4f}", f"{max(0, c['low'] - 150):.0f}", f"{c['high'] + 150:.0f}",
                        file, c["type"], in_percent(c), *[""] * (label != "Notes")])


def recordings(source):
    """Files to work on and the folder their names are relative to."""
    source = Path(source)
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    if not files:
        sys.exit(f"no .wav or .flac recordings in {source}")
    return files, source.parent if source.is_file() else source


def find(source, out, setting="balanced", percent=None, ear_file=F.EAR, names_file=NAMES, channel=1, minutes=60, batch=4, again=False, label="Type"):
    columns(label)
    files, base = recordings(source)
    out, names, tag = Path(out), N.load(names_file), sha256(Path(ear_file).read_bytes()).hexdigest()[:12]
    cut = float(names["cuts"][SETTINGS.index(setting)]) if percent is None else cut_for(names, percent)
    net = front = None
    every, summary, failed, odd, high, t0 = [], [], [], [], [], time.time()
    for n, p in enumerate(files, 1):
        rel = p.relative_to(base)
        kept = out / "heard" / rel.with_suffix(f".ch{channel}.npz")
        try:
            h = None
            if kept.exists() and not again:
                with np.load(kept, allow_pickle=False) as f:
                    h = {k: f[k] for k in f.files}
                if str(h["ear"]) != tag or "freq" not in h or wants(names) and "beside" not in h:              # another ear, or kept by an earlier version
                    h = None
            if h is None:
                if net is None:
                    net, front = ear.load(ear_file), ear.Front()
                h = dict(F.listen(net, front, p, channel, minutes, batch, lines=True), ear=tag)
                kept.parent.mkdir(parents=True, exist_ok=True)
                tmp = kept.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **h)
                tmp.replace(kept)
        except Exception as e:                                        # one bad file must not stop a long run
            if "no readable sound" not in str(e):                    # an empty recording is no fault of the program
                log_error(f"find_calls2 {p}")
            failed.append((rel, e))
            summary.append([str(rel), "0.000", 0, 0, "", "0.0", "0.0", 0, 0, 0, "could not be read"])
            print(f"[{n}/{len(files)}] {rel}: FAILED, {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
            continue
        found, lonely = whole(names, h, cut)
        write_table(out / rel.with_suffix(".Table.1.selections.txt"), p.name, channel, found, label)
        every += [[str(rel), f"{c['start']:.3f}", f"{c['end']:.3f}", f"{c['low']:.0f}", f"{c['high']:.0f}", c["type"], in_percent(c), f"{c['score']:.2f}", len(c["lines"])] for c in found]
        dugong, hours = [c for c in found if c["type"] in DUGONG], float(h["seconds"]) / 3600
        n_of = {k: sum(c["type"] == k for c in found) for k in (*DUGONG, DOLPHIN, EITHER)}
        crowd, remark = remarks(h, found, lonely)
        summary.append([str(rel), f"{hours:.3f}", n_of["chirp"], n_of["trill"], f"{len(dugong) / hours:.1f}" if hours else "", f"{sum(c['chance'] for c in dugong) / 100:.1f}", f"{covered(dugong):.1f}",
                        n_of[DOLPHIN], n_of[EITHER], len(crowd), ", ".join(remark)])
        if "dolphins?" in remark:
            high.append(rel)
        if "one repeating sound?" in remark:
            odd.append((rel, sorted(dugong, key=lambda c: -c["score"])[:3], len(dugong)))
        print(f"[{n}/{len(files)}] {rel}: {n_of['chirp']} chirps, {n_of['trill']} trills" + f", {n_of[DOLPHIN]} dolphins" * (n_of[DOLPHIN] > 0) + f", {n_of[EITHER]} dolphin or dugong?" * (n_of[EITHER] > 0) + f" ({time.time() - t0:.0f} s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, head, rows in (("calls.csv", CALLS, every), ("summary.csv", SUMMARY, summary)):
        with (out / name).open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    hours = sum(float(r[1]) for r in summary)
    dugong = sum(r[2] + r[3] for r in summary)
    print(f"\n{dugong} dugong calls listed in {hours:.1f} hours of {len(summary) - len(failed)} recordings ({dugong / max(hours, 1e-9):.1f} per hour), about {sum(float(r[5]) for r in summary):.0f} of them real if this deployment is like the average of April and June 2026. Results in {out}")
    for i, what, unit in ((7, "Dolphins", "sounds"), (8, "Could be a dolphin or a dugong, please look at them", "sounds"), (9, "People talking or fish in chorus", "minutes")):
        most = sorted((r for r in summary if r[i]), key=lambda r: -r[i])
        if most:
            print(f"{what}: {sum(r[i] for r in most)} {unit} in {len(most)} recording(s), most in " + ", ".join(f"{r[0]} ({r[i]})" for r in most[:5]))
    if high:
        print("\nMany calls above 7 kHz within ten minutes, listed as dugongs. Dolphins whistle at this pitch, too, so please look at them: " + ", ".join(map(str, high)))
    if odd:
        print("\nPlease listen before you trust these recordings. Almost everything listed there was believed only because similar sounds are near it, as with people talking, boats, fish or other animals:")
        for rel, best, k in odd:
            print(f"  {rel}: {k} listed. For example at " + ", ".join(f"{int(c['start'] // 60)}:{c['start'] % 60:04.1f}" for c in best) + " (minutes:seconds)")
    if failed:
        print(f"{len(failed)} recording(s) could not be read: " + ", ".join(str(f) for f, _ in failed))
    return every, failed


def check():
    """Calls drawn by the computer, with a known answer. No recording is needed."""
    import tempfile
    import example
    for line in (F.WEIGHTS / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        if sha256((F.WEIGHTS / name).read_bytes()).hexdigest() != want:
            sys.exit(f"weights/{name} is damaged. Fetch it again, for example with: git checkout -- weights/{name}")
    print("device: " + (f"cuda ({ear.torch.cuda.get_device_name()})" if ear.DEVICE == "cuda" else "mps (Apple graphics, not tested yet)" if ear.DEVICE == "mps" else "cpu (slow but works)" if ear.torch.cuda.is_available() else "cpu (no NVIDIA GPU found, this will be slow but works)"))
    with tempfile.TemporaryDirectory() as d:
        truth = example.write(Path(d) / "drawn.wav")
        got, failed = find(Path(d) / "drawn.wav", Path(d) / "out")
    if failed:
        sys.exit("The example could not be read. See the message above.")
    hit = sum(any(abs(a - float(g[1])) < 0.06 and abs(b - float(g[2])) < 0.06 and kind == g[5] for g in got) for a, b, kind in truth)
    print(f"{hit} of the {len(truth)} drawn calls were found, {len(got)} in all.")
    if hit >= 0.9 * len(truth) and len(got) <= 1.2 * len(truth):
        print("OK. Everything works.")
    else:
        sys.exit("NOT OK. The result differs from the expected one. Check the package versions in requirements.txt.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    check_ = sub.add_parser("check", help="test the installation on calls drawn by the computer")
    a = sub.add_parser("run", help="find calls in a folder or a file")
    a.add_argument("recordings")
    a.add_argument("results")
    a.add_argument("--setting", choices=SETTINGS, default="balanced", help="clean: few mistakes. complete: few misses. Default: balanced")
    a.add_argument("--chance", type=float, help="list everything with at least this chance in percent, instead of a named setting")
    a.add_argument("--channel", type=int, default=1)
    a.add_argument("--minutes", type=float, default=60, help="sound handled at once. Lower it if memory runs out")
    a.add_argument("--batch", type=int, default=4, help="lower it to 1 if GPU memory runs out")
    a.add_argument("--again", action="store_true", help="listen again even if RESULTS already holds this recording")
    a.add_argument("--ear", default=F.EAR, help="another ear from train.py")
    a.add_argument("--names", default=NAMES, help="another naming model")
    r = sub.add_parser("report", help="write one page about the deployment: were there dugongs, would they have been heard, what else is there")
    r.add_argument("recordings")
    r.add_argument("results")
    r.add_argument("--channel", type=int, default=1)
    r.add_argument("--minutes", type=float, default=60, help="sound handled at once if the recordings have not been listened to yet. Lower it if memory runs out")
    r.add_argument("--batch", type=int, default=4, help="lower it to 1 if GPU memory runs out")
    r.add_argument("--ear", default=F.EAR, help="another ear from train.py")
    r.add_argument("--names", default=NAMES, help="another naming model")
    for what, text in (("best", "put the most dugong-like sounds of the results into one file, best first"), ("test", "draw 59 random sounds from the results for you to judge by ear")):
        b = sub.add_parser(what, help=text)
        b.add_argument("recordings")
        b.add_argument("results")
        b.add_argument("--channel", type=int, default=1)
        if what == "best":
            named = b
            b.add_argument("--without", nargs="*", default=(), metavar="NAME", help="leave out recordings with this in their name, for example the one in which people put the recorder into the water")
    c = sub.add_parser("count", help="how many of the listed calls are real, by your answers")
    c.add_argument("results")
    c.add_argument("table", nargs="?", help="your table, if you saved it under another name")
    for p in (check_, a, r):
        p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="auto: an NVIDIA card if there is one, else the processor. mps: Apple graphics, not tested yet")
    for p in (a, r, named):
        p.add_argument("--label-column", default="Type", metavar="NAME", help="name of the column of the Raven tables that holds chirp, trill or dolphin, for example Label or Notes. Default: Type")
    args = ap.parse_args()
    if args.what in ("check", "run", "report"):
        ear.use(args.device)
    if "label_column" in args:
        columns(args.label_column)                                    # stops at a name that cannot be used
    if args.what == "check":
        return check()
    if args.what == "report":
        import report
        report.write(args.recordings, args.results, args.channel, args.ear, args.names, args.batch, args.minutes, args.label_column)
        return 0
    if args.what in ("best", "test", "count"):
        import rate
        if args.what == "count":
            rate.count(args.results, args.table)
        elif args.what == "best":
            rate.best(args.recordings, args.results, args.channel, args.without, args.label_column)
        else:
            rate.draw(args.recordings, args.results, args.channel)
        return 0
    _, failed = find(args.recordings, args.results, args.setting, args.chance, args.ear, args.names, args.channel, args.minutes, args.batch, args.again, args.label_column)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
