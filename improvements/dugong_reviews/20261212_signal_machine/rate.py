"""Sounds from any results folder in one file, to listen to.

    python find_calls2.py best RECORDINGS RESULTS          # the most dugong-like sounds, best first, for a quick look at a new place
    python find_calls2.py test RECORDINGS RESULTS          # optional: 59 random sounds that give the share of real calls
    python find_calls2.py count RESULTS [TABLE]            # after their Notes column has been filled in

The test writes RESULTS/listening_test/. 52 sounds are drawn from the listed calls, more from the doubtful end, and 7 are moments where nothing was heard. They come
in random order in one sound file, each with three seconds before and after it. The key stays closed until all are judged.
"""
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import soundfile as sf

SR = 48000
THIRDS = (("best third", 14), ("middle third", 18), ("weakest third", 20))
BLANKS, AROUND, GAP = 7, 3.0, 0.6
BEST, PER_RECORDING = 59, 6
COLUMNS = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Begin File"]
FOLDER, REEL, TABLE, KEY = "listening_test", "reel.flac", "reel.Table.1.selections.txt", "key_open_only_after_listening.json"


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return [dict(r, start=float(r["Begin Time (s)"]), Notes=(r["Notes"] or "").strip()) for r in csv.DictReader(f, delimiter="\t")]


def verdict(note):
    """1 a call, 0 not a call, 0.5 any kind of doubt, None not filled in. Any other remark (noise, boat, dolphin) means not a call."""
    t = note.strip().lower()
    if not t:
        return None
    if re.match(r"(no|not|none|n|x|-)(\b|$)", t):
        return 0.0
    if "?" in t or re.search("unsure|uncertain|maybe|possib", t):
        return 0.5
    return 1.0 if re.search("chirp|trill|call|yes|dugong", t) or t == "y" else 0.0


def understood(notes):
    return {t: {1.0: "call", 0.5: "unsure", 0.0: "not a call"}[verdict(t)] for t in sorted(set(notes)) if t}


def answers(asked, table):
    """{number in the key: note}, matched by time because Raven renumbers when a row is added, and the rows the listener added."""
    asked, notes, added = rows(asked), {}, []
    for r in rows(table):
        near = min(asked, key=lambda q: abs(q["start"] - r["start"]))
        if abs(near["start"] - r["start"]) < 0.002:
            notes[int(near["Selection"])] = r["Notes"]
        else:
            added.append(r)
    return notes, added


def cut(path, a, b, channel=1):
    """Sound at 48 kHz between a and b seconds without the rumble below 300 Hz, and the time it starts at."""
    with sf.SoundFile(path) as f:
        i = max(0, round(a * f.samplerate))
        f.seek(min(i, f.frames))
        x = f.read(round((b - i / f.samplerate) * f.samplerate), dtype="float32", always_2d=True)[:, channel - 1]
        if f.samplerate != SR:
            g = np.gcd(f.samplerate, SR)
            x = resample_poly(x, SR // g, f.samplerate // g)
        x = sosfiltfilt(butter(4, 300, "high", fs=SR, output="sos"), x) if len(x) > 100 else x
        return x, i / f.samplerate


def listed(results, types=("chirp", "trill")):
    """Calls of a results folder, best first. Dolphins are not dugong calls."""
    with (results / "calls.csv").open() as f:
        return sorted((r for r in csv.DictReader(f) if r["type"] in types), key=lambda r: -float(r["score"]))


def sound_of(c, kind):
    return dict(kind=kind, recording=c["file"], start=float(c["start_s"]), end=float(c["end_s"]), low=float(c["low_hz"]), high=float(c["high_hz"]), type=c["type"], score=float(c["score"]), chance=float(c["chance"]) if c["chance"] else None)


def splice(items, base, name, channel):
    """The sounds one after the other, each with AROUND seconds before and after it, and their rows for a Raven table. Numbers them."""
    sound, table, at = [], [], 0.0
    for n, q in enumerate(items, 1):
        x, t0 = cut(base / q["recording"], q["start"] - AROUND, q["end"] + AROUND, channel)
        x = np.tanh(x * 0.2 / (np.percentile(np.abs(x), 99) + 1e-9) / 0.8) * 0.8
        a = at + q["start"] - t0
        table.append([n, "Spectrogram 1", 1, f"{a - 0.02:.4f}", f"{a + q['end'] - q['start'] + 0.02:.4f}", f"{max(0, q['low'] - 200):.0f}", f"{q['high'] + 200:.0f}", name])
        q["number"] = n
        sound += [x.astype(np.float32), np.zeros(int(GAP * SR), np.float32)]
        at += (len(x) + int(GAP * SR)) / SR
    return np.concatenate(sound), table


def write_table(path, head, table):
    with path.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(head)
        w.writerows(table)


def best(recordings, results, channel=1, without=(), label="Type"):
    """The sounds most like a dugong, best first, at most a few per recording so that one chorus cannot fill the file. Also those that could be a dolphin.

    without: parts of file names to leave out, for example of the recording in which people put the recorder into the water.
    """
    if label in (*COLUMNS, "Chance (%)", "Recording", "Time there (s)"):
        sys.exit(f"--label-column {label!r}: choose a name that no other column has")
    source, results, taken, items = Path(recordings), Path(results), {}, []
    for c in listed(results, ("chirp", "trill", "dolphin or dugong?")):
        if taken.get(c["file"], 0) < PER_RECORDING and len(items) < BEST and not any(w in c["file"] for w in without):
            taken[c["file"]] = taken.get(c["file"], 0) + 1
            items.append(sound_of(c, "best"))
    if not items:
        sys.exit(f"nothing is listed in {results}")
    out = results / "best_sounds"
    out.mkdir(parents=True, exist_ok=True)
    sound, table = splice(items, source.parent if source.is_file() else source, "best_sounds.flac", channel)
    sf.write(out / "best_sounds.flac", sound, SR, subtype="PCM_16")
    write_table(out / "best_sounds.Table.1.selections.txt", [*COLUMNS, label, "Chance (%)", "Recording", "Time there (s)", *["Notes"] * (label != "Notes")],
                [[*r, q["type"], "" if q["chance"] is None else f"{q['chance']:.0f}", q["recording"], f"{q['start']:.1f}", *[""] * (label != "Notes")] for r, q in zip(table, items)])
    print(f"{len(items)} sounds from {len(taken)} recordings, {len(sound) / SR / 60:.1f} minutes, best first: {out / 'best_sounds.flac'}")


def draw(recordings, results, channel=1, seed=20261227):
    source, results = Path(recordings), Path(results)
    base, out = source.parent if source.is_file() else source, results / FOLDER
    for p in out.glob("*.txt") if out.exists() else ():
        if any(r["Notes"] for r in rows(p)):
            sys.exit(f"{p} already holds answers. Drawing again would replace the key they belong to. Move the folder {out} away first.")
    calls = listed(results)
    if len(calls) < 6:
        sys.exit(f"{len(calls)} calls are listed in {results}. That is too few to draw from. Look at each one in Raven instead.")
    rng, items, size = np.random.default_rng(seed), [], {}
    for (name, n), part in zip(THIRDS, np.array_split(np.arange(len(calls)), 3)):
        size[name] = len(part)
        items += [sound_of(calls[i], name) for i in rng.choice(part, min(n, len(part)), replace=False)]
    busy = sorted({c["file"] for c in calls})
    for _ in range(1000):
        if sum(q["kind"] == "nothing heard" for q in items) == BLANKS:
            break
        r = busy[rng.integers(len(busy))]
        with np.load((results / "heard" / r).with_suffix(f".ch{channel}.npz")) as h:
            t = float(rng.uniform(5, max(6.0, float(h["seconds"]) - 10)))
            if not ((h["start"] < t + 3) & (h["end"] > t - 3)).any():
                items.append(dict(kind="nothing heard", recording=r, start=t, end=t + 0.12, low=2800.0, high=4400.0, type="", score=None, chance=None))
    rng.shuffle(items)
    sound, table = splice(items, base, REEL, channel)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / REEL, sound, SR, subtype="PCM_16")
    write_table(out / TABLE, [*COLUMNS, "Notes"], [[*r, ""] for r in table])
    (out / KEY).write_text(json.dumps(dict(sizes=size, items=items), indent=1))
    print(f"{len(items)} sounds, {len(sound) / SR / 60:.1f} minutes, in {out}\nOpen {REEL} and its table in Raven. Write chirp, trill, no or ? in the Notes column and save the table.\n"
          f"Then run: python find_calls2.py count \"{results}\"")


def share(size, said, draws=5000):
    """Weighted share of real calls: estimate, 90% range, with every doubt as no, with every doubt as yes."""
    total = sum(size[k] for k in said)
    mean = lambda f: sum(size[k] * f(v) for k, v in said.items()) / total
    rng = np.random.default_rng(0)
    b = [mean(lambda v: rng.choice(v, len(v)).mean()) for _ in range(draws)]
    return mean(np.mean), *np.percentile(b, [5, 95]), mean(lambda v: (v == 1).mean()), mean(lambda v: (v > 0).mean())


def count(results, table=None):
    out = Path(results) / FOLDER
    key = json.loads((out / KEY).read_text())
    notes, added = answers(out / TABLE, table or out / TABLE)
    empty = [q["number"] for q in key["items"] if verdict(notes.get(q["number"], "")) is None]
    if empty:
        sys.exit(f"no answer yet for: {empty}")
    print("understood as:", understood(notes.values()))
    said = {k: np.array([verdict(notes[q["number"]]) for q in key["items"] if q["kind"] == k]) for k in (*key["sizes"], "nothing heard")}
    blank = said.pop("nothing heard")
    p, lo, hi, least, most = share(key["sizes"], said)
    print(f"\nAbout {p:.0%} of the {sum(key['sizes'].values())} listed calls are real (90% range {lo:.0%} to {hi:.0%}).")
    print(f"If every doubtful sound is no call: {least:.0%}. If every one is a call: {most:.0%}.")
    for k, v in said.items():
        print(f"  {k}: {(v == 1).sum()} calls, {(v == 0.5).sum()} doubtful, {(v == 0).sum()} not")
    print(f"  calls you heard in the {len(blank)} moments where the detector heard nothing: {(blank == 1).sum()}")
    if added:
        print(f"  rows you added: {len(added)}")
    return p, lo, hi
