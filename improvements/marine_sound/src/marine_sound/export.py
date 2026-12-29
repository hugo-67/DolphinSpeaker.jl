"""The traces of the listed calls as plain tables: the pitch at every moment, and measurements of the shape. Nothing is listened to again, and the recordings are not needed.

RESULTS/heard holds the trace of every line that was heard, but not which of them were listed and which belong to one call. That is worked out again here, and it
has to give calls.csv row by row. If it does not, the run was made with other settings, and nothing is written.
"""
import csv
from pathlib import Path
import sys

import numpy as np

from . import find, name as N, one_call
from .describe import contour
from .sound import FRAME

TRACES = ["call", "file", "type", "line", "harmonic", "time_s", "pitch_hz"]
SHAPES = ["call", "file", "selection", "type", "chance", "score", "start_s", "end_s", "length_s", "start_hz", "end_hz", "lowest_hz", "highest_hz", "middle_hz", "highest_at", "bends", "steepest_rise_khz_s", "steepest_fall_khz_s",
          "loudness_db", "second_harmonic_db", "lines"]
BEND = 100                                                           # Hz by which the pitch has to turn back for a bend. One step of the trace is 47 Hz
SPAN = 5                                                             # steps over which steepness is taken, 27 ms


def bends(pitch):
    """How often the pitch turns from rising to falling or back."""
    n, way, low, high = 0, 0, pitch[0], pitch[0]
    for p in pitch[1:]:
        low, high = min(low, p), max(high, p)
        turned = -1 if high - p >= BEND and way >= 0 else 1 if p - low >= BEND and way <= 0 else 0
        if turned:
            n, way, low, high = n + (way != 0), turned, p, p
    return n


def shape(lines, x):
    """Measurements of one call from its lines without harmonics, each (frame, freq) in the order of time. x: the measurements that the tool made of the longest one."""
    whole = [contour(dict(frame=f, freq=y)) for f, y in lines]       # without gaps
    frame, first = np.unique(np.concatenate([f for f, _ in whole]), return_index=True)
    pitch = np.concatenate([y for _, y in whole])[first]
    rates = np.concatenate([(y[k:] - y[:-k]) / (k * FRAME) / 1000 if (k := min(SPAN, len(y) - 1)) else np.zeros(1) for _, y in whole])
    get = lambda n: x[N.FEATURES.index(n)]
    return dict(length_s=f"{(frame[-1] - frame[0] + 1) * FRAME:.3f}", start_hz=f"{pitch[0]:.0f}", end_hz=f"{pitch[-1]:.0f}", lowest_hz=f"{pitch.min():.0f}", highest_hz=f"{pitch.max():.0f}", middle_hz=f"{np.median(pitch):.0f}",
                highest_at=f"{pitch.argmax() / max(len(pitch) - 1, 1):.2f}", bends=bends(pitch), steepest_rise_khz_s=f"{max(rates.max(), 0):.1f}", steepest_fall_khz_s=f"{max(-rates.min(), 0):.1f}",
                loudness_db=f"{get('mean_db'):.1f}", second_harmonic_db=f"{get('h2_db'):.1f}")


def rows(results):
    """calls.csv by recording, and the recordings that were heard, in their order."""
    for name in ("calls.csv", "summary.csv"):
        if not (results / name).exists():
            sys.exit(f"there is no {name} in {results}. Use marine-sound run first.")
    out = {}
    with (results / "summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["check"] != "could not be read":
                out[r["file"]] = []
    with (results / "calls.csv").open(newline="") as f:
        for r in list(csv.reader(f))[1:]:
            out[r[0]].append(r)
    return out


def again(results, listed, names, cut, channel):
    """The calls of every recording from what was heard: [(file, what was heard, calls)]. None if they are not those of calls.csv."""
    out = []
    for file, want in listed.items():
        path = results / "heard" / Path(file).with_suffix(f".ch{channel}.npz")
        if not path.exists():
            sys.exit(f"{path} is not there. It holds the traces. Was the run made with another --channel? Otherwise use marine-sound run again.")
        h = find.kept(path)
        calls, _ = find.whole(names, h, cut)
        if [[str(v) for v in find.in_calls(file, c)] for c in calls] != want:
            return None
        out.append((file, h, calls))
    return out


def write(results, setting=None, percent=None, names_file=find.NAMES, channel=1):
    results, names = Path(results), N.load(names_file)
    listed = rows(results)
    tries = [find.cut_for(names, percent)] if percent is not None else [float(names["cuts"][find.SETTINGS.index(s)]) for s in ([setting] if setting else ("balanced", "clean", "complete"))]
    done = next((v for cut in tries if (v := again(results, listed, names, cut, channel)) is not None), None)
    if done is None:
        sys.exit(f"{results / 'calls.csv'} was not made with {Path(names_file).name}" + (f" and --chance {percent:g}" if percent is not None else f" and --setting {setting}" if setting else " at one of the named settings") +
                 ". Give the same --names, --setting or --chance as for the run, or use marine-sound run again (what was heard is kept, so it takes seconds).")
    calls = points = 0
    with (results / "traces.csv").open("w", newline="") as f, (results / "shapes.csv").open("w", newline="") as g:
        traces, shapes = csv.writer(f, lineterminator="\n"), csv.DictWriter(g, SHAPES, lineterminator="\n")
        traces.writerow(TRACES)
        shapes.writeheader()
        for file, h, found in done:
            every, x = find.lines(h), find.described(h) if found else None
            for n, c in enumerate(found, 1):
                calls += 1
                of = sorted(c["lines"], key=lambda i: every[i][0][0])
                own = [of[i] for i in one_call.lowest([every[i] for i in of])]
                for k, i in enumerate(of, 1):
                    traces.writerows([calls, file, c["type"], k, int(i not in own), f"{t * FRAME:.4f}", f"{y:.0f}"] for t, y in zip(*every[i]))
                    points += len(every[i][0])
                shapes.writerow(dict(call=calls, file=file, selection=n, type=c["type"], chance=find.in_percent(c), score=f"{c['score']:.2f}", start_s=f"{c['start']:.3f}", end_s=f"{c['end']:.3f}", lines=len(of),
                                     **shape([every[i] for i in own], x[max(own, key=lambda i: len(every[i][0]))])))
    print(f"{calls:,} calls of {len(done)} recordings, {points:,} points: {results / 'traces.csv'} and {results / 'shapes.csv'}")
