"""From recordings to tables: listen, name what was heard, put lines together to calls, and write them down."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys
import time
from zipfile import BadZipFile

import numpy as np

from . import WEIGHTS, around, beside, describe, hear, log_error, name as N, near, one_call
from .sound import BINS

version = lambda p: int(p.stem.removeprefix("names_v"))
newest = lambda: max(WEIGHTS.glob("names_v*.npz"), key=version)      # the naming model with the highest number is the one in use
EAR, NAMES = WEIGHTS / "ear_april.pt", newest()
SETTINGS = ("clean", "balanced", "complete")
COLUMNS = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Begin File", "Label", "Chance (%)", "Notes"]
CALLS = ["file", "start_s", "end_s", "low_hz", "high_hz", "type", "chance", "score", "lines"]
SUMMARY = ["file", "hours", "chirps", "trills", "calls_per_hour", "real_calls_expected", "seconds_of_calling"]                       # then the columns of `others`, and these two
LAST = ["minutes_with_people_or_fish", "check"]
DUGONG = N.KINDS                                                     # types that count as dugong calls. The others are those of name.who
FEW, COMPANY = 10, 0.2                                               # calls, share
CROWDED = 3                                                          # minutes with people or fish from which a recording gets a remark
SURE = 0.8                                                           # chance of a dolphin from which a level tone is a whistle. Nine in ten level whistles have more, a drifting hum had 0.66 at most

either = lambda kind: np.char.endswith(np.asarray(kind, str), N.OR_DUGONG)                               # could be a dugong or another animal
other = lambda kind: ~np.isin(kind, (N.NEITHER, N.DUGONG, *DUGONG)) & ~either(kind)                      # surely another animal, as a rule a dolphin


def chance(names, score):
    """Chance in percent that a sound with this score is a call: mean of the curves fitted to the owner's ratings of April and of June."""
    a = names["chance"]
    return 100 * (1 / (1 + np.exp(-(a[:, :1] + a[:, 1:] * np.atleast_1d(score))))).mean(0)


def cut_for(names, percent):
    """The score at which the chance reaches this many percent."""
    grid = np.linspace(-16.2, 16.2, 6481)
    return float(grid[min(np.searchsorted(chance(names, grid), percent), len(grid) - 1)])


def described(h):
    """Every heard line of a recording as one row of numbers (name.FEATURES)."""
    return np.concatenate((h["x"], h["near"], around.surroundings(h["x"], h["start"], h["end"]), h["beside"], beside.company(h["beside"][:, 0], h["start"], h["end"])), 1)


def alone(x):
    """The same rows as if each sound had been heard without any company."""
    x = x.copy()
    a, b, c = np.cumsum([len(describe.NAMES), len(near.NAMES), len(around.NAMES)])
    x[:, a:b], x[:, b:c], x[:, c + len(beside.NAMES):] = near.ALONE, around.alone(x), beside.PLAIN
    return x


def calls(h, lines, kind, score, trill, p, species):
    """Heard lines put together to calls. A call is named after its most dugong-like line, and if that is no dugong, after all its lines together.

    h: start, end, low and high of each line. lines: (frame, freq) of each. kind: what each is taken for (name.who). p: its chances, one column for each of `species`.
    """
    whistle, doubt = other(kind), either(kind)
    level = one_call.flat(h["low"], h["high"], h["start"], h["end"]) & ~(whistle & (p[:, 2:].sum(1) >= SURE))          # machines. Some whistles are level, too
    rows, out = np.flatnonzero((kind != N.NEITHER) & ~level), []
    for g in one_call.join([lines[i] for i in rows], h["start"][rows], h["end"][rows], trill[rows] & ~whistle[rows]):
        g = rows[g]
        like = np.where(kind[g] == N.DUGONG, 2, doubt[g])
        best = max(g[like == like.max()], key=lambda i: score[i])
        own = g[one_call.lowest([lines[i] for i in g])]
        out.append(dict(start=float(h["start"][g].min()), end=float(h["end"][g].max()), low=float(h["low"][own].min()), high=float(h["high"][own].max()),
                        type=DUGONG[int(trill[best])] if like.max() == 2 else str(kind[best] if like.max() else N.animal(p[g].mean(0)[None], species)[0]), score=float(score[best]), best=int(best), lines=[int(i) for i in g]))
    return sorted(out, key=lambda c: c["start"])


lines = lambda h: [(h["frame"][a:b], h["freq"][a:b].astype(float)) for a, b in zip(h["at"][:-1], h["at"][1:])]            # (frame, pitch) of every line heard in a recording


def whole(names, h, cut):
    """Calls of one recording from the voices heard in it, and the share of the dugong lines that would be listed without company."""
    if not len(h["start"]):
        return [], 1.0
    x = described(h)
    p = N.chances(names, x)
    kind, (score, trill) = N.who(p, cut, names["species"]), N.score(names, x, p)
    found = calls(h, lines(h), kind, score, trill, p, names["species"])
    for c in found:
        c["chance"] = float(chance(names, c["score"])[0]) if c["type"] in DUGONG else None           # nobody has rated the others
    rows = np.array([i for c in found if c["type"] in DUGONG for i in c["lines"] if kind[i] == N.DUGONG], int)
    if not len(rows):
        return found, 1.0
    lonely = N.who(N.chances(names, alone(x[rows])), cut, names["species"]) == N.DUGONG
    return found, float(lonely.mean())


def remarks(h, found, lonely):
    """What to know before trusting the list of a recording: the minutes in which people talk or fish sing in chorus, and remarks. found, lonely: from `whole`."""
    dugong = sum(c["type"] in DUGONG for c in found)
    crowd = beside.crowds(h["beside"][:, 0], h["start"], h["end"])
    high = dugong > sum(other([c["type"] for c in found])) and around.dolphins(h["x"], h["start"], h["end"], one_call.flat(h["low"], h["high"], h["start"], h["end"]))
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


def in_calls(rel, c):
    """A call as a row of calls.csv."""
    return [str(rel), f"{c['start']:.3f}", f"{c['end']:.3f}", f"{c['low']:.0f}", f"{c['high']:.0f}", c["type"], in_percent(c), f"{c['score']:.2f}", len(c["lines"])]


def columns(label):
    """Head of a Raven table with the type under this name. If that is Notes, there is no empty Notes column."""
    if label not in ("Label", "Notes") and label in COLUMNS or not label.strip() or set(label) & set("\t\r\n"):
        sys.exit(f"--label-column {label!r}: choose a name that no other column has")
    return [label if c == "Label" else c for c in COLUMNS if label != "Notes" or c != "Notes"]


def write_table(path, file, channel, calls, label="Label"):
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


def kept(path):
    """What was heard in a recording, from the file in which it is kept."""
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def tag(ear_file):
    """A short name for a hearing model, by its content, and for how high it listened if that is not as usual."""
    return sha256(Path(ear_file).read_bytes()).hexdigest()[:12] + f"-{BINS}" * (BINS != 288)


def place(p, base, out, channel=1):
    """Where it is kept what was heard in a recording."""
    return Path(out) / "heard" / p.relative_to(base).with_suffix(f".ch{channel}.npz")


def usable(path, tag):
    """Is this file there, whole, and from this ear? Early versions of the dugong tool did not keep what sounds beside a line."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return str(f["ear"]) == tag and "beside" in f.files
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def others(species):
    """Columns of summary.csv for the animals that are no dugongs, and the types that each of them counts: {"dolphins": ..., "humpback_dolphins": ..., "dolphin_or_dugong": ...}"""
    kin = {}
    for n in map(str, species[2:]):
        kin.setdefault(N.family(n), []).append(n)
    return {**{f"{n.replace(' ', '_')}s": what for f, own in kin.items() for n, what in ((f, {f, *own}), *((n, {n}) for n in own if len(own) > 1))}, **{f"{f}_or_dugong": {f + N.OR_DUGONG} for f in kin}}


def listened(files, base, out, ear_file=EAR, channel=1, minutes=None, again=False):
    """(recording, what is heard in it, or the error that came instead), in this order. It is kept in OUT/heard, and what is there already is not heard again."""
    ear, at = tag(ear_file), {p: place(p, base, out, channel) for p in files}
    new = dict.fromkeys(p for p in files if again or not usable(at[p], ear))
    heard = hear.recordings(list(new), ear_file, channel, minutes)
    for p in files:
        h = next(heard) if p in new else kept(at[p])
        if isinstance(h, Exception):
            if "no readable sound" not in str(h):                    # an empty recording is no fault of the program
                log_error(f"listen {p}", h)
        elif p in new:
            at[p].parent.mkdir(parents=True, exist_ok=True)
            tmp = at[p].with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **h, ear=ear)
            tmp.replace(at[p])
        yield p, h


def find(source, out, setting="balanced", percent=None, ear_file=EAR, names_file=NAMES, channel=1, minutes=None, again=False, label="Label"):
    columns(label)
    (files, base), out, names, t0 = recordings(source), Path(out), N.load(names_file), time.time()
    cut, more = float(names["cuts"][SETTINGS.index(setting)]) if percent is None else cut_for(names, percent), others(names["species"])
    every, summary, failed, odd, high = [], [], [], [], []
    for n, (p, h) in enumerate(listened(files, base, out, ear_file, channel, minutes, again), 1):
        rel = p.relative_to(base)
        if isinstance(h, Exception):                                  # one bad file must not stop a long run
            failed.append((rel, h))
            summary.append([str(rel), "0.000", 0, 0, "", "0.0", "0.0", *[0] * len(more), 0, "could not be read"])
            print(f"[{n}/{len(files)}] {rel}: FAILED, {type(h).__name__}: {str(h).splitlines()[0] if str(h) else ''}", flush=True)
            continue
        found, lonely = whole(names, h, cut)
        write_table(out / rel.with_suffix(".Table.1.selections.txt"), p.name, channel, found, label)
        every += [in_calls(rel, c) for c in found]
        dugong, hours, n_of = [c for c in found if c["type"] in DUGONG], float(h["seconds"]) / 3600, Counter(c["type"] for c in found)
        crowd, remark = remarks(h, found, lonely)
        summary.append([str(rel), f"{hours:.3f}", n_of["chirp"], n_of["trill"], f"{len(dugong) / hours:.1f}" if hours else "", f"{sum(c['chance'] for c in dugong) / 100:.1f}", f"{covered(dugong):.1f}",
                        *(sum(n_of[t] for t in types) for types in more.values()), len(crowd), ", ".join(remark)])
        if "dolphins?" in remark:
            high.append(rel)
        if "one repeating sound?" in remark:
            odd.append((rel, sorted(dugong, key=lambda c: -c["score"])[:3], len(dugong)))
        print(f"[{n}/{len(files)}] {rel}: {n_of['chirp']} chirps, {n_of['trill']} trills" + "".join(f", {k} {t}" + "s" * (not t.endswith("?")) for t, k in sorted(n_of.items()) if t not in DUGONG) + f" ({time.time() - t0:.0f} s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, head, rows in (("calls.csv", CALLS, every), ("summary.csv", [*SUMMARY, *more, *LAST], summary)):
        with (out / name).open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    hours = sum(float(r[1]) for r in summary)
    dugong = sum(r[2] + r[3] for r in summary)
    print(f"\n{dugong} dugong calls listed in {hours:.1f} hours of {len(summary) - len(failed)} recordings ({dugong / max(hours, 1e-9):.1f} per hour), about {sum(float(r[5]) for r in summary):.0f} of them real if this deployment is like the average of April and June 2026. Results in {out}")
    said = [(k.replace("_or_dugong", "").join(("Could be a ", " or a dugong, please look at them")) if k.endswith("_or_dugong") else k[0].upper() + k[1:].replace("_", " "), "sounds") for k in more]
    for i, (what, unit) in enumerate([*said, ("People talking or fish in chorus", "minutes")], len(SUMMARY)):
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
