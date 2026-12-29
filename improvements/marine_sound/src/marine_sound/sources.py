"""What the tool is taught with: a file that describes each place and trip, what is heard there, and the marks in Raven tables.

The file sources.toml explains its own entries. What is heard in the recordings is kept in local/training/NAME, so the recordings are needed only once.
"""
from collections import Counter
import csv
from fnmatch import fnmatch
from functools import lru_cache
from glob import glob
from hashlib import sha256
from pathlib import Path
import re
import sys
import tomllib

import numpy as np

from . import HOME, LOCAL, describe, find, name as N, selftest
from .teach import OUT
from .sound import BINS, FRAME

TRAINING = LOCAL / ("training" if BINS == 288 else f"training_{BINS}")
IGNORE = "ignore"                                                    # word for marks of no sound
COLUMNS = ("Label", "Types of sound", "Notes", "Note")               # where the text of a mark stands, the first one that has any
UNKNOWN, NO_DUGONG = "unknown", "not dugong"
ENTRIES = dict(name=str, recordings=str, files=(str, list), without=(str, list), species=str, unmarked=str, group=str, groups=dict, marks=(str, list), column=str, ratings=dict, handled=dict, exam=bool, channel=int, lines_per_hour=list)
many = lambda v: [v] if isinstance(v, str) else list(v or [])
fits = lambda rel, patterns: any(fnmatch(rel.name.lower(), p.lower()) or fnmatch(rel.as_posix().lower(), p.lower()) for p in patterns)
stem = lambda name: re.sub(r"\.(wav|flac)$", "", name.replace("\\", "/").rpartition("/")[2].lower())      # tables may come from Windows


def read(path):
    """The sources, each as a dict with all entries, and the words: (list, {class: parts of texts}). Stops at anything that cannot be meant."""
    path = Path(path)
    try:
        t = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(f"{path} cannot be read: {e}")
    stop = lambda why: sys.exit(f"{path}: {why}")
    if odd := set(t) - {"drive", "without", "words", "source"}:
        stop(f"unknown entry {', '.join(sorted(odd))}")
    out = []
    for s in t.get("source", []):
        name = s.get("name", "")
        if not isinstance(name, str) or not name.strip(" .") or set(name) & set('/\\:*?"<>|') or name in [o["name"] for o in out]:
            stop(f"every [[source]] needs a name of its own that can be the name of a folder, not {name!r}")
        for k, v in s.items():
            if k not in ENTRIES or not isinstance(v, ENTRIES[k]):
                stop(f"{name}: {f'unknown entry {k}' if k not in ENTRIES else f'{k} = {v!r} is not of the right kind'}")
        s = dict(dict(species="", files=["*"], channel=1, exam=False, groups={}, marks=[], ratings={}, handled={}), **s)
        s["home"] = s["species"] == N.DUGONG
        if "recordings" not in s:
            stop(f"{name}: recordings is missing")
        if s.get("unmarked") not in (UNKNOWN, NO_DUGONG) or s["home"] != (s["unmarked"] == UNKNOWN):
            stop(f"{name}: say in `unmarked` what a sound without a mark may be. Where dugongs live and are marked it is \"{UNKNOWN}\", with species = \"{N.DUGONG}\". Elsewhere it is \"{NO_DUGONG}\". "
                 "A place where nobody knows whether dugongs live must not be in this file")
        if not s["exam"] and not s["groups"] and not s.get("group"):
            stop(f"{name}: group is missing. Trips on the same days get the same one, because they are held out together in the tests")
        s["folder"] = Path(t.get("drive", HOME)) / s["recordings"]
        s["files"], s["without"] = many(s["files"]), many(s.get("without")) + many(t.get("without"))
        out.append(s)
    if not any(s["home"] and not s["exam"] for s in out):
        stop(f"there has to be a source with species = \"{N.DUGONG}\", unmarked = \"{UNKNOWN}\" and marks")
    cuts = [s for s in out if "lines_per_hour" in s]
    if len(cuts) != 1 or not cuts[0]["home"] or cuts[0]["exam"] or len(cuts[0]["lines_per_hour"]) != len(find.SETTINGS):
        stop(f"one place with dugongs that is no exam has to say in `lines_per_hour` how many heard lines per hour the settings {', '.join(find.SETTINGS)} list there")
    if not any(not s["home"] and not s["species"] for s in out):
        stop("there has to be a place without dugongs where nobody followed an animal. The report about a deployment compares with it")
    words = {k: many(v) for k, v in t.get("words", {}).items()}
    if {N.DUGONG, N.NEITHER} & set(words):
        stop("[words]: dugong calls are either chirp or trill")
    return out, words


def group(s, rel):
    """The group in which this recording is held out."""
    if s["exam"]:
        return ""
    of = [g for g, patterns in s["groups"].items() if fits(rel, many(patterns))] or [s["group"]] * ("group" in s)
    if len(of) != 1:
        sys.exit(f"{s['name']}: the recording {rel} belongs to {len(of)} groups")
    return of[0]


mine = lambda s, rel: fits(rel, s["files"]) and not fits(rel, s["without"])                               # does this recording belong to the source?
there = lambda s: [p for p in find.recordings(s["folder"])[0] if mine(s, p.relative_to(s["folder"]))] if s["folder"].is_dir() else []


def listen(s, ear_file, say=print):
    """{recording: file in which it is kept what was heard}, by its path in the folder without its ending. What is not there yet is heard now."""
    out, tag, ending = TRAINING / s["name"], find.tag(ear_file), f".ch{s['channel']}.npz"
    if s["folder"].is_dir():
        kept = {p: find.place(p, s["folder"], out, s["channel"]) for p in there(s)}
        new = [p for p, at in kept.items() if not find.usable(at, tag)]
        for n, (p, h) in enumerate(find.listened(new, s["folder"], out, ear_file, s["channel"]), 1):
            if isinstance(h, Exception) and "no readable sound" not in str(h):
                sys.exit(f"{s['name']}: {p.name} could not be heard ({h}). Repair it, or leave it out on purpose with `without`")
            say(f"  {s['name']}: [{n}/{len(new)}] {p.name}: " + ("no sound in it" if isinstance(h, Exception) else f"{len(h['start'])} sounds heard"))
        kept = {p.relative_to(s["folder"]).with_suffix(""): at for p, at in kept.items() if at.exists()}
    else:
        kept = {p.relative_to(out / "heard").with_name(p.name.removesuffix(ending)): p for p in sorted((out / "heard").rglob("*" + ending))}
        kept = {k: v for k, v in kept.items() if mine(s, k.with_name(k.name + ".wav")) or mine(s, k.with_name(k.name + ".flac"))}
        if odd := [k for k, v in kept.items() if not find.usable(v, tag)]:
            sys.exit(f"{s['name']}: {len(odd)} recordings were heard by another hearing model and have to be heard again, but {s['folder']} is not there. Is the drive connected?")
    if not kept:
        sys.exit(f"{s['name']}: no recordings in {s['folder']}, and nothing that was heard before in {out}. Is the drive connected?")
    return kept


def selftests(sources, ear_file, say=print):
    """{source: its self-test}: June's dugong calls added to its recordings, for every source without dugongs and for the exam. Made once, for that the recordings have to be there."""
    out = {}
    for s in (s for s in sources if s["exam"] or not s["home"]):
        folder, tag = TRAINING / s["name"], find.tag(ear_file)
        at = {p: k for p in there(s) if find.usable(k := find.place(p, s["folder"], folder, s["channel"]), tag)}
        if at:
            z = selftest.kept(folder, list(at), s["folder"], lru_cache(4)(lambda p, at=at: find.kept(at[p])), ear_file, s["channel"], lambda t: say(f"  {s['name']}: {t}"))
        else:
            z = find.kept(folder / "selftest.npz") if (folder / "selftest.npz").exists() else None
        if z is None:
            say(f"  {s['name']}: no self-test. " + ("Its recordings are too short" if at else f"{s['folder']} is not there. Is the drive connected?"))
        else:
            out[s["name"]] = z
    return out


def understood(text, words, species, known):
    """What a text in a mark means: chirp, trill, an animal, "leave out" or "ignore". The first line of [words] that fits counts."""
    text = " ".join(text.lower().split())
    if not text:
        return IGNORE
    means = next((k for k in known if k.lower() == text), None) or next((k for k, parts in words.items() if any(p.lower() in text for p in parts)), OUT)
    if means in N.KINDS and species != N.DUGONG:                     # there are none at this place
        return OUT
    return species if means == N.family(species) else means          # a whistle on a trip is one of the dolphin that was followed


def marks(s, words, names, say=print):
    """{recording: [(start, end, low, high, what it means)]} from the Raven tables of a source, which may be of any kind. names: its recordings."""
    out, said, by_stem, lost, known = {}, {}, {}, Counter(), [*N.KINDS, *{s["species"]} - {""}, N.DOLPHIN]
    for k in names:
        by_stem.setdefault(k.name.lower(), []).append(k)
    tables = [Path(p) for pattern in many(s["marks"]) for p in sorted(glob(str(HOME / pattern)))]
    if s["marks"] and not tables:
        sys.exit(f"{s['name']}: no Raven table fits marks = {s['marks']!r}")
    for table in tables:
        rows = list(csv.DictReader(table.read_text(encoding="utf-8-sig", errors="replace").splitlines(), delimiter="\t"))
        if not rows or "Begin Time (s)" not in rows[0]:
            sys.exit(f"{s['name']}: {table} is no Raven table")
        column = s.get("column") or next((c for c in COLUMNS if any((r.get(c) or "").strip() for r in rows)), None)
        if column not in rows[0]:
            sys.exit(f"{s['name']}: {table.name} has no column {column or ', '.join(COLUMNS)} with texts. Its columns: {', '.join(rows[0])}")
        for r in rows:
            text, begin, end = (r[column] or "").strip(), float(r["Begin Time (s)"]), float(r["End Time (s)"])
            means = understood(text, words, s["species"], known)
            said.setdefault(means, Counter())[text] += 1
            at = by_stem.get(stem(r.get("Begin File") or table.name.split(".Table")[0]), [])
            if len(at) > 1:
                sys.exit(f"{s['name']}: {table.name} is about {at[0].name}, but there are {len(at)} recordings of this name")
            start = float(r.get("File Offset (s)") or begin)
            row = (start, start + end - begin, float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]), means)
            if not at:
                lost[r.get("Begin File") or table.name] += 1
            elif end > begin and means != IGNORE and row not in out.setdefault(at[0], []):               # Raven may list a mark once for each view
                out[at[0]].append(row)
    for means, texts in said.items():
        say(f"  {s['name']}: {means}: " + ", ".join(f"{t or '(no text)'} {n}" for t, n in texts.most_common(8)) + (f" and {len(texts) - 8} other texts" if len(texts) > 8 else ""))
    if lost:
        say(f"  {s['name']}: {sum(lost.values())} marks are in recordings that are not part of this source: {', '.join(list(lost)[:5])}")
    return out


def marked(h, rows):
    """What each heard line is marked as, or "": the mark that holds most of it, at least half. rows: the marks of this recording. A mark that teaches something comes first."""
    out = []
    for a, b in zip(h["at"][:-1], h["at"][1:]):
        f, c = describe.contour(dict(frame=h["frame"][a:b], freq=h["freq"][a:b]))
        t, best, word = f * FRAME, 0.0, ""
        for start, end, low, high, means in rows:
            if start <= t[-1] + FRAME and end >= t[0] - FRAME:
                slack = 0.15 * (high - low) + 100
                inside = ((t >= start - 0.02) & (t <= end + 0.02) & (c >= low - slack) & (c <= high + slack)).mean()
                if inside >= 0.5 and inside + (means != OUT) > best:
                    best, word = inside + (means != OUT), means
        out.append(word)
    return np.array(out, "U40")


def rated(s):
    """{recording: [(start, end, low, high, verdict, weight)]}: heard sounds that somebody has judged. verdict: 1 a call, 0 none. weight: how many listed sounds the judged one stands for."""
    out = {}
    if s["ratings"]:
        with (HOME / s["ratings"]["file"]).open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                out.setdefault(r["recording"], []).append(tuple(float(r[k]) for k in ("start_s", "end_s", "low_hz", "high_hz", "verdict", "weight")))
    return out


def material(sources, words, ear_file, say=print):
    """Every recording of the sources: what was heard in it (h), one row of numbers for each sound (x, name.FEATURES), what each is marked as (word), and its marks.

    id: a fingerprint of the recording, from the names of the source and the file and its length. So a model knows whether it was taught with it. use: which sounds count. While people handled the recorder none does, but they are company for the others, as when the tool runs.
    """
    out, missing = [], [s["name"] for s in sources if not s["folder"].is_dir()]
    if missing:
        say(f"The recordings of these places are not there, so what was heard before is used: {', '.join(missing)}")
    for s in sources:
        kept = listen(s, ear_file, say)
        by, count, hours = marks(s, words, list(kept), say), Counter(), 0.0
        handled, ratings = {k.lower(): v for k, v in s["handled"].items()}, rated(s)
        if odd := set(handled) - {k.name.lower() for k in kept}:
            sys.exit(f"{s['name']}: `handled` names recordings that are not there: {', '.join(odd)}")
        for rel, p in kept.items():
            h = find.kept(p)
            lo, hi = handled.get(rel.name.lower(), (0, 0))
            rows = by.get(rel, [])
            r = dict(id=sha256(f"{s['name']}/{rel.as_posix()} {float(h['seconds']):.0f}".lower().encode()).hexdigest()[:12], source=s["name"], group=group(s, rel.with_name(rel.name + ".wav")), home=s["home"], exam=s["exam"], species="" if s["home"] else s["species"], name=rel.as_posix(), h=h, marks=rows, ratings=ratings.get(rel.as_posix(), []),
                     x=find.described(h) if len(h["start"]) else np.zeros((0, len(N.FEATURES)), np.float32), word=marked(h, rows), use=~((h["start"] >= lo) & (h["start"] < hi)), seconds=float(h["seconds"]), marked_are=s["ratings"].get("marked"), lines_per_hour=s.get("lines_per_hour"))
            count.update(r["word"][r["use"]])
            hours += r["seconds"] / 3600
            out.append(r)
        n = sum(count.values())
        say(f"{s['name']}: {len(kept)} recordings, {hours:.1f} hours, {n:,} sounds heard" + (", of them marked as " + ", ".join(f"{k} {v:,}" for k, v in count.most_common() if k) if n > count[""] else "") + (". Only for the exam, teaches nothing" if s["exam"] else ""))
    return out
