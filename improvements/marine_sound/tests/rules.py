"""The counting rules, as decided by the owner on 27 December 2026, what is called a dugong, a dolphin or either, when the tool writes "dolphins?", what sounds beside a line,
what the report about a deployment answers, how the training command understands sources and marks, and when a new model passes.    uv run tests/rules.py"""
from datetime import datetime
from pathlib import Path
import csv
from contextlib import redirect_stdout
import io
import tempfile

import numpy as np
import torch

from marine_sound import HOME, around, beside, describe, example, export, find, gate, name as N, one_call as O, report, selftest, sources, teach
from marine_sound.sound import FRAME, SR, instantaneous_level


def line(start, seconds, pitch):
    """A line from `start` with this pitch in Hz: a number, or a function of time from 0 to 1."""
    f = np.arange(round(start / FRAME), round((start + seconds) / FRAME))
    u = np.linspace(0, 1, len(f))
    return f, np.broadcast_to(np.asarray(pitch(u) if callable(pitch) else pitch, float), len(f)).copy()


def calls(lines, trill):
    start, end = (np.array([(f[i] + s) * FRAME for f, _ in lines]) for i, s in ((0, -0.5), (-1, 0.5)))
    return sorted(sorted(g) for g in O.join(lines, start, end, np.array(trill)))


wander = lambda k=1.0: lambda u: k * 3000 * 2 ** (0.3 * u + 0.05 * np.sin(9 * u))
arch = lambda k=1.0: lambda u: k * 4000 * 2 ** (-1.2 * (u - 0.4) ** 2)
RULES = [
    ("a harmonic at twice the pitch belongs to its call", [line(1, 1.5, wander()), line(1.2, 0.9, lambda u: 2 * wander()(0.2 / 1.5 + u * 0.6))], [1, 1], 1),
    ("so does the harmonic of a chirp", [line(1, 0.12, arch()), line(1, 0.12, arch(2))], [0, 0], 1),
    ("a line at 1.67 times the pitch is another animal", [line(1, 1.5, wander()), line(1, 1.5, wander(1.67))], [1, 1], 2),
    ("and so is one at 1.5 times", [line(1, 1.5, wander()), line(1, 1.5, wander(1.5))], [1, 1], 2),
    ("two trills crossing in time at unrelated pitches stay apart", [line(1, 2, 3000), line(1.5, 1, 4300)], [1, 1], 2),
    ("a trill goes on after a pause of 0.4 s", [line(1, 1, 3000), line(2.4, 1, 3050)], [1, 1], 1),
    ("not after 0.7 s", [line(1, 1, 3000), line(2.7, 1, 3050)], [1, 1], 2),
    ("nor at another pitch", [line(1, 1, 3000), line(2.4, 1, 4000)], [1, 1], 2),
    ("a run of chirps is not one call", [line(1 + 0.35 * k, 0.12, arch()) for k in range(4)], [0] * 4, 4),
    ("a line cut by a click is one call", [line(1, 0.5, 3000), line(1.51, 0.5, 3020)], [1, 1], 1),
    ("three pieces make one call", [line(1, 1, 3000), line(2.3, 1, 3050), line(3.5, 0.5, 3000)], [1, 1, 1], 1),
]


def two_steps():
    """The second step, taught with made-up sounds: a humpback dolphin has 0 in the first measurement, an Irrawaddy dolphin 4."""
    rng, some = np.random.default_rng(0), lambda n, at: np.concatenate((np.full((n, 1), at), np.zeros((n, len(N.FEATURES) - 1))), 1) + rng.normal(size=(n, len(N.FEATURES)))
    sure = [(some(150, 0), np.full(150, "humpback dolphin")), (some(150, 4), np.full(150, "Irrawaddy dolphin")), (some(60, 9), np.full(60, "minke whale")), (some(60, 2), np.full(60, "dolphin"))]
    names, x = ["Irrawaddy dolphin", "humpback dolphin", "minke whale"], np.concatenate((some(40, 0), some(40, 4)))
    step = teach.apart(sure, names)
    yield "the second step tells apart only species of the same family", list(step["which"]) == names[:2]
    yield "one species of a kind needs no second step", teach.apart(sure, names[1:]) == {}
    # a first step of one leaf for each family, always as sure
    leaf = dict(tree_start=np.arange(5), tree_bag=np.arange(4, dtype=np.int16), feature=np.zeros(4, np.int16), threshold=np.zeros(4), left=np.zeros(4, np.int32), right=np.zeros(4, np.int32), leaf=np.ones(4, bool), value=np.log([0.2, 0.3, 0.4, 0.1]), base=np.zeros(4), classes=4)
    first = dict(leaf, families=np.array(["neither", "dugong", "dolphin", "whale"]), species=np.array(["neither", "dugong", *names]))
    p = N.chances(dict(first, **step), x)
    yield "it changes nothing about dugongs or other families", np.allclose(p[:, [0, 1, 4]], [0.2, 0.3, 0.1]) and np.allclose(p[:, 2] + p[:, 3], 0.4)
    yield "it names the species", (p[:40, 3] > p[:40, 2]).mean() > 0.9 and (p[40:, 2] > p[40:, 3]).mean() > 0.9


TONES = [("a level hum at 3 kHz", 3000, 3060, 0.5, True), ("a slowly drifting hum at 7.7 kHz", 7600, 7850, 3.0, True), ("a trill", 2600, 3300, 1.5, False),
         ("a short level chirp", 3000, 3090, 0.1, False), ("a gently rising call at 7.7 kHz", 7600, 7850, 0.4, False)]

CUT = -2.1                                                            # listed from a chance of 11%
ONE, TWO = ("neither", "dugong", "dolphin"), ("neither", "dugong", "Irrawaddy dolphin", "humpback dolphin")
MORE = (*TWO, "minke whale")
# what each model knows, its chances for them, what the sound is taken for
WHO = [("clearly a dugong", ONE, (0.10, 0.85, 0.05), "dugong"), ("a faint sound that is a dugong if anything", ONE, (0.85, 0.13, 0.02), "dugong"), ("clearly a dolphin", ONE, (0.02, 0.03, 0.95), "dolphin"),
       ("a dolphin only three times as likely as a dugong", ONE, (0.10, 0.22, 0.68), "dolphin or dugong?"), ("a dugong only a little more likely than a dolphin", ONE, (0.10, 0.50, 0.40), "dolphin or dugong?"),
       ("most likely neither, a dolphin if anything", ONE, (0.86, 0.02, 0.12), "neither"), ("either of the two, but most likely neither", ONE, (0.70, 0.13, 0.17), "neither"),
       ("surely one of the two, but which", ONE, (0.05, 0.45, 0.50), "dolphin or dugong?"), ("a snap", ONE, (0.97, 0.02, 0.01), "neither"),
       ("clearly a humpback dolphin", TWO, (0.02, 0.03, 0.05, 0.90), "humpback dolphin"), ("a dolphin, but which", TWO, (0.02, 0.03, 0.35, 0.60), "dolphin"),
       ("one of two dolphins or a dugong", TWO, (0.10, 0.30, 0.30, 0.30), "dolphin or dugong?"), ("a dugong, although two dolphins are possible", TWO, (0.20, 0.60, 0.10, 0.10), "dugong"),
       ("a whale among two dolphins", MORE, (0.02, 0.02, 0.03, 0.03, 0.90), "minke whale"), ("a dolphin, but which, or a whale", MORE, (0.05, 0.02, 0.35, 0.40, 0.18), "dolphin")]
TWICE = lambda pitch, pause=0.4: [line(1, 0.6, pitch), line(1.6 + pause, 0.6, pitch)]
# lines, what each is taken for, whether they look like trills, the types listed. DOUBT: "dolphin or dugong?"
NAMED = [("a chirp whose harmonic looks like a dolphin is one chirp", [line(1, 0.12, arch()), line(1, 0.12, arch(2))], "DUGONG DOLPHIN", 0, ["chirp"]),
         ("a chirp next to a whistle at another pitch: both are listed", [line(1, 0.12, arch()), line(1, 0.4, wander(3))], "DUGONG DOLPHIN", 0, ["chirp", "dolphin"]),
         ("a whistle with a doubtful harmonic is doubtful", [line(1, 0.4, wander(2)), line(1, 0.4, wander(4))], "DOLPHIN DOUBT", 0, ["dolphin or dugong?"]),
         ("a trill goes on after a pause", TWICE(lambda u: 3000 * 2 ** (0.2 * np.sin(np.pi * u))), "DUGONG DUGONG", 1, ["trill"]), ("two whistles with the same pause stay two", TWICE(9000), "DOLPHIN DOLPHIN", 1, ["dolphin", "dolphin"]),
         ("a level hum is no dugong", [line(1, 1.5, 3000)], "DUGONG", 1, []), ("nor a doubtful sound", [line(1, 1.5, 3000)], "DOUBT", 1, []), ("but dolphins whistle at one pitch", [line(1, 1.5, 9000)], "DOLPHIN", 1, ["dolphin"]),
         ("what is neither is not listed", [line(1, 0.12, arch())], "NEITHER", 0, []),
         ("a whistle whose harmonic looks like another species is one of the two", [line(1, 0.4, wander(2)), line(1, 0.4, wander(4))], "HUMPBACK IRRAWADDY", 0, ["dolphin"]),
         ("two lines that look like a humpback dolphin are one", [line(1, 0.4, wander(2)), line(1, 0.4, wander(4))], "HUMPBACK HUMPBACK", 0, ["humpback dolphin"]),
         ("a chirp next to a whistle of a humpback dolphin", [line(1, 0.12, arch()), line(1, 0.4, wander(3))], "DUGONG HUMPBACK", 0, ["chirp", "humpback dolphin"])]
KIND = dict(DUGONG="dugong", DOLPHIN="dolphin", DOUBT="dolphin or dugong?", NEITHER="neither", HUMPBACK="humpback dolphin", IRRAWADDY="Irrawaddy dolphin")


def named(lines, kind, trill, sure=0.95):
    n, kind = len(lines), [KIND[k] for k in kind.split()]
    species = TWO if any(k in TWO[2:] for k in kind) else ONE
    p = np.array([[sure if s == k else (1 - sure) / (len(species) - 1) for s in species] for k in kind])
    h = dict(start=np.array([(f[0] - 0.5) * FRAME for f, _ in lines]), end=np.array([(f[-1] + 0.5) * FRAME for f, _ in lines]), low=np.array([y.min() for _, y in lines]), high=np.array([y.max() for _, y in lines]))
    return sorted(c["type"] for c in find.calls(h, lines, np.array(kind), np.zeros(n), np.full(n, bool(trill)), p, species))


def heard(*groups):
    """Sounds as the tool describes them. Each group: how many, from and to which second, pitch in Hz, seconds each."""
    rng, rows = np.random.default_rng(0), []
    for n, a, b, pitch, seconds in groups:
        for t in rng.uniform(a, b, n):
            rows.append((t, t + seconds, pitch * 2 ** rng.normal(0, 0.1)))
    start, end, pitch = np.array(rows).T
    x = np.zeros((len(rows), len(describe.NAMES)), np.float32)
    x[:, around.PITCH] = np.log2(pitch)
    return x, start, end


GROUPS = [("a dense group of high sounds", [(250, 0, 900, 10000, 0.3)], True), ("high sounds among a few low ones", [(70, 0, 500, 9000, 0.2), (15, 0, 900, 4000, 0.1)], True),
          ("a busy dugong with its harmonics", [(300, 0, 1200, 4000, 0.1), (120, 0, 1200, 8000, 0.1)], False), ("a quiet night with a few high sounds", [(10, 0, 3000, 9000, 0.2), (8, 0, 3000, 4000, 0.2)], False)]



def drawn(parts, seconds=0.4, pitch=3000, noise=1.0):
    """What the tool measures beside a line at 3 kHz that glides a little. parts: loudness of each line and how it relates to the first, as a ratio of the pitch."""
    rng = np.random.default_rng(0)
    t = np.arange(int(3 * SR)) / SR
    glide = pitch * 2 ** (0.1 * np.sin(5 * t))
    on = (t > 1) & (t < 1 + seconds)
    x = noise * rng.normal(size=len(t)) + sum(a * on * np.sin(2 * np.pi * np.cumsum(k * glide) / SR) for k, a in parts)
    f = np.arange(round(1 / FRAME) + 1, round((1 + seconds) / FRAME))
    w = torch.as_tensor(x, dtype=torch.float32)
    return beside.measure(w, instantaneous_level(w, SR), [dict(frame=f, freq=np.interp(f * FRAME, t, glide))])[0]


# comb: contrast of lines 90 to 660 Hz beside this one. Marked calls have about 1 dB, 95% of them less than 2.5
BESIDE = [("a single line", [(1, 0.5)], False), ("a line with a harmonic at twice its pitch", [(1, 0.5), (2, 0.3)], False), ("two animals at 3 and 3.9 kHz", [(1, 0.5), (1.3, 0.5)], False),
          ("a voice: every harmonic of 200 Hz", [(k / 15, 0.3) for k in range(5, 26)], True), ("a grunt: every harmonic of 330 Hz", [(k / 9, 0.3) for k in range(3, 16)], True)]

# a minute with this many sounds, and this mean comb
CROWDS = [("12 sounds with stacks of lines in one minute", 12, 2.5, True), ("12 single lines in one minute, a busy dugong", 12, 1.3, False), ("5 sounds with stacks of lines", 5, 3.0, False)]
WHEN = [("H5_20250504_030000", datetime(2025, 5, 4, 3)), ("8338.240214201545", datetime(2024, 2, 14, 20, 15, 45)), ("20260408_090547", datetime(2026, 4, 8, 9, 5, 47)), ("Sc1_0603_124444", None)]


def recordings(*groups, hours=1.0):
    """Rows as from report.gather: (how many recordings, strict entries in each or the hours at which they come, dolphin-like sounds in each, minutes with people or fish in each)."""
    calls = lambda strict: [dict(crowd=False, start=3600 * h) for h in (strict if isinstance(strict, list) else [0] * strict)]
    return [dict(hours=hours, strict=calls(strict), whistles=[0] * dolphins, crowd=list(range(crowd))) for many, strict, dolphins, crowd in groups for _ in range(many)]


# the worst place without dugongs has 0.26 strict entries per hour
ANSWERS = [("ten busy recordings among 99", recordings((10, 20, 0, 0), (89, 0, 0, 0)), "yes"), ("nothing in 39 hours", recordings((39, 0, 0, 0)), "no"), ("as few as at a place without dugongs", recordings((8, 1, 0, 0), (30, 0, 0, 0)), "no"),
           ("one busy recording", recordings((1, 7, 0, 0), (38, 0, 0, 0)), "perhaps"), ("busy recordings, but all full of dolphins", recordings((20, 30, 500, 0)), "open"),
           ("busy recordings with a dolphin now and then", recordings((5, 60, 12, 0), (30, 0, 0, 0)), "yes"), ("busy recordings with nearly as many dolphin-like sounds", recordings((5, 70, 50, 0), (30, 0, 0, 0)), "no"), ("nothing in ten hours", recordings((10, 0, 0, 0)), "short"), ("two single sounds in three hours", recordings((2, 1, 0, 0), (1, 0, 0, 0)), "open"),
           ("a sound in every hour", recordings((30, 1, 0, 0)), "perhaps"), ("nothing in two hours", recordings((2, 0, 0, 0)), "open"),
           # an hour counts, however long the recordings are
           ("a recording of 24 hours with three busy hours", recordings((1, [2, 2.1, 2.2, 9, 9.1, 9.3, 17, 17.1, 17.2], 0, 0), hours=24), "yes"), ("a recording of 24 hours with a sound now and then", recordings((1, [2, 6, 11, 17, 21], 0, 0), hours=24), "no"),
           ("recordings of five minutes, three busy hours", recordings((3, 1, 0, 0), (9, 0, 0, 0), (3, 1, 0, 0), (9, 0, 0, 0), (3, 1, 0, 0), (250, 0, 0, 0), hours=1 / 12), "yes"), ("recordings of five minutes, a sound now and then", recordings(*[(1, 1, 0, 0), (59, 0, 0, 0)] * 5, hours=1 / 12), "no"),
           # among many hours a few are busy by chance
           ("two months with 20 busy hours", recordings((20, 5, 0, 0), (1380, 0, 0, 0)), "perhaps"), ("two months with 100 busy hours", recordings((100, 5, 0, 0), (1300, 0, 0, 0)), "yes")]
# text in a mark, the animal of the source, what it means
TEXTS = [("Faint Chirp", "dugong", "chirp"), ("Trill with two harmonics", "dugong", "trill"), ("Trill shaped like a chirp", "dugong", "chirp"), ("Faint Chirp?", "dugong", "leave out"), ("Possible Whistle", "dugong", "leave out"),
         ("Harmonics", "dugong", "leave out"), ("Boat", "dugong", "ignore"), ("", "dugong", "ignore"), ("Whistle with three harmonics", "dugong", "dolphin"), ("Upsweep. Harmonics 2", "humpback dolphin", "humpback dolphin"),
         ("W constant  Har 1", "Irrawaddy dolphin", "Irrawaddy dolphin"), ("BP. Bark", "Irrawaddy dolphin", "leave out"), ("whistle - downsweep", "", "dolphin"), ("irrawaddy dolphin", "Irrawaddy dolphin", "Irrawaddy dolphin"),
         ("dolphin", "Irrawaddy dolphin", "Irrawaddy dolphin"), ("dolphin or dugong?", "Irrawaddy dolphin", "leave out"), ("Chirp", "humpback dolphin", "leave out")]
SITE = """[[source]]
name = "site"
recordings = "a"
species = "dugong"
unmarked = "unknown"
group = "1"
lines_per_hour = [1, 2, 3]
"""
PLACE = """[[source]]
name = "place"
recordings = "b"
unmarked = "not dugong"
group = "1"
"""
TRIP = PLACE.replace("place", "trip").replace("unmarked", 'species = "minke whale"\nunmarked')
# what is wrong with a sources file, and a part of what the command says about it
SOURCES = [("a site, a place and a trip", SITE + PLACE + TRIP, None), ("no dugong site", PLACE + TRIP, "there has to be a source"), ("no quiet place", SITE + TRIP, "there has to be a place without dugongs"),
           ("no numbers for the settings", SITE.replace("lines_per_hour = [1, 2, 3]", "") + PLACE, "lines_per_hour"), ("numbers for the settings twice", SITE + SITE.replace("site", "site 2") + PLACE, "lines_per_hour"), ("a place where nobody knows whether dugongs live", SITE + TRIP.replace("not dugong", "unknown"), "must not be in this file"),
           ("nothing said about sounds without a mark", SITE + TRIP.replace('unmarked = "not dugong"', ""), "say in `unmarked`"), ("two sources with one name", SITE + SITE, "a name of its own"), ("a spelling mistake", SITE + TRIP.replace("group", "groop"), "unknown entry groop"),
           ("a trip without a group", SITE + TRIP.replace('group = "1"', ""), "group is missing"), ("no recordings", SITE + TRIP.replace('recordings = "b"', ""), "recordings is missing"), ("a number for a name", SITE + TRIP.replace('"trip"', "7"), "a name of its own"),
           ("marks that only say dugong", "[words]\ndugong = [\"dugong\"]\n" + SITE + PLACE + TRIP, "either chirp or trill"), ("text that is no TOML", "[[source]", "cannot be read")]
# in use, new, which is better, how much one sound changes the check, by how much it changes by chance, does the new model pass?
CHANGES = [("the same", 90, 90, "more", 1, 0.5, True), ("a little fewer calls found", 90, 88, "more", 1, 0.5, True), ("many fewer", 90, 85, "more", 1, 0.5, False), ("many more", 90, 99, "more", 1, 0.5, True),
           ("many more mistakes", 50, 70, "less", 0.1, 2, False), ("many fewer mistakes", 50, 20, "less", 0.1, 2, True), ("one sound where there was none by chance", 0, 1, "less", 1, 0, True), ("five sounds there", 0, 5, "less", 1, 0, False)]


def refused(text):
    """What the training command says about this sources file, or None if it takes it."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "s.toml").write_text(text)
        try:
            sources.read(Path(d) / "s.toml")
        except SystemExit as e:
            return str(e)


# what is measured, (pitch over time in kHz, pieces of it that were heard), and what has to come out. A step of the trace is 5.33 ms
SHAPES = [("an arch", lambda t: 3 + 1.2 * np.sin(np.pi * t / t[-1]), 0.15, dict(bends=1, highest_at=(0.4, 0.6), start_hz=(2950, 3200), highest_hz=(4100, 4210))),
          ("a sweep of 20 kHz per second up", lambda t: 3 + 20 * t, 0.1, dict(bends=0, steepest_rise_khz_s=(18, 22), steepest_fall_khz_s=(0, 1), highest_at=(0.95, 1))),
          ("a level tone that jumps by one row", lambda t: 3 + 0.047 * (np.arange(len(t)) // 7 % 2), 0.5, dict(bends=0)),
          ("a trill of four waves", lambda t: 3 + 0.3 * np.sin(8 * np.pi * t / t[-1]), 1.0, dict(bends=8, middle_hz=(2950, 3050))),
          ("a call of two steps", lambda t: 3 + 0 * t, 0.011, dict(bends=0, length_s=(0.009, 0.012)))]


def exported():
    """Drawn calls, the whole way: (what is right, is it?)"""
    out = []
    with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
        d = Path(d)
        truth = example.write(d / "drawn.wav")
        read = lambda name: list(csv.DictReader((d / "out" / name).open()))
        for setting in ("clean", "balanced"):
            find.find(d / "drawn.wav", d / "out", setting)
            export.write(d / "out")
            listed, shapes, traces = read("calls.csv"), read("shapes.csv"), read("traces.csv")
            out.append((f"export finds the setting {setting} by itself, one shape for each of {len(listed)} calls", [(r["start_s"], r["type"]) for r in listed] == [(r["start_s"], r["type"]) for r in shapes]))
        inside = all(float(c["start_s"]) - 0.006 <= float(r["time_s"]) <= float(c["end_s"]) + 0.006 for r in traces for c in [listed[int(r["call"]) - 1]])
        out.append(("every point of a trace is in its call", inside and {int(r["call"]) for r in traces} == set(range(1, len(listed) + 1))))
        out.append(("the measured lengths are those that were drawn, up to 70 ms more", sum(any(abs(float(r["start_s"]) - a) < 0.06 and -0.01 < float(r["length_s"]) - (b - a) < 0.07 for r in shapes) for a, b, _ in truth) >= 0.9 * len(truth)))
        try:
            export.write(d / "out", names_file=HOME / "weights" / "names_v3.npz")
            stopped = False
        except SystemExit:
            stopped = True
        out.append(("another model than that of the run is refused", stopped))
    return out


if __name__ == "__main__":
    bad = 0
    for what, lines, trill, want in RULES:
        got = len(calls(lines, trill))
        bad += got != want
        print("ok  " if got == want else "BAD ", what, f"({got})")
    for what, low, high, seconds, want in TONES:
        got = bool(O.flat(np.array([low]), np.array([high]), np.array([0.0]), np.array([seconds]))[0])
        bad += got != want
        print("ok  " if got == want else "BAD ", what, "is left out" if got else "is kept")
    for what, species, p, want in WHO:
        got = N.who(np.array([p]), CUT, species)[0]
        bad += got != want
        print("ok  " if got == want else "BAD ", f"{what}: {got}")
    for species, want in ((ONE, ["dolphins", "dolphin_or_dugong"]), (TWO, ["dolphins", "Irrawaddy_dolphins", "humpback_dolphins", "dolphin_or_dugong"])):
        got = list(find.others(species))
        bad += got != want
        print("ok  " if got == want else "BAD ", "columns of summary.csv:", ", ".join(got))
    for text, got in two_steps():
        bad += not got
        print("ok  " if got else "BAD ", text)
    for what, lines, kind, trill, want in NAMED:
        got = named(lines, kind, trill)
        bad += got != want
        print("ok  " if got == want else "BAD ", what, got)
    hum = named([line(1, 1.5, 7700)], "DOLPHIN", 1, 0.6)
    bad += hum != []
    print("ok  " if hum == [] else "BAD ", "a level hum that could be a dolphin is a machine unless that is quite sure", hum)
    for what, sounds, want in GROUPS:
        got = around.dolphins(*heard(*sounds), np.zeros(sum(q[0] for q in sounds), bool))
        bad += got != want
        print("ok  " if got == want else "BAD ", what, "could be dolphins" if got else "gives no remark")
    x, start, end = heard((250, 0, 900, 10000, 0.3))
    hum = around.dolphins(x, start, end, np.ones(len(x), bool))
    bad += hum
    print("BAD " if hum else "ok  ", "level hums at 10 kHz give no remark")
    for what, parts, want in BESIDE:
        comb = drawn(parts)[0]
        bad += (comb > 3) != want
        print("ok  " if (comb > 3) == want else "BAD ", what, f"has {'' if comb > 3 else 'no '}stack of lines beside it ({comb:.1f} dB)")
    alone, one = around.surroundings(*heard((1, 5, 6, 4000, 0.1))), around.alone(heard((1, 5, 6, 4000, 0.1))[0])
    bad += not np.allclose(alone, one)
    print("ok  " if np.allclose(alone, one) else "BAD ", "a sound without company has only its own pitch around it")
    for what, many, comb, want in CROWDS:
        t = np.linspace(61, 119, many)
        got = beside.crowds(np.full(many, comb), t, t + 0.1) == [1]
        bad += got != want
        print("ok  " if got == want else "BAD ", what, "are people or fish" if got else "give no remark")
    for name, want in WHEN:
        got = report.when(name)
        bad += got != want
        print("ok  " if got == want else "BAD ", f"{name} was recorded: {got}")
    for what, rows, want in ANSWERS:
        got = report.answer(rows, 0.26)
        bad += got != want
        print("ok  " if got == want else "BAD ", f"dugongs? {what}: {got}")
    rows, site = [dict(r, path=None, file="a.wav", when=None, default=[], remarks=[], types={}, dolphins=0, either=0) for r in recordings((39, 0, 0, 0))], report.known({})
    for listed, want in ((95.0, "No sign of dugongs."), (40.0, "No sign of dugongs, but the tool hears badly here.")):
        page = report.compose("test", rows, {k: dict.fromkeys(("chirp", "trill", "all"), [listed] * 5) for k in ("strict", "default", "unheard")}, 0, 2.0, site, [], 1, "names.npz")
        bad += f"<b>{want}</b>" not in page
        print("ok  " if f"<b>{want}</b>" in page else "BAD ", f"an empty list where {listed:.0f}% of added calls are listed: {want}")
    with tempfile.TemporaryDirectory() as d:
        for what, rows, want in (("no table", None, True), ("a table of a run that failed everywhere", ["a.wav,0.000,0,could not be read"], True), ("a table with one good recording", ["a.wav,0.000,0,could not be read", "b.wav,0.900,0,"], False)):
            table = Path(d) / "summary.csv"
            if rows:
                table.write_text("\n".join(["file,hours,chirps,check", *rows]) + "\n")
            got = report.nothing_read(table)
            bad += got != want
            print("ok  " if got == want else "BAD ", f"{what}: the report {'listens and makes the tables' if got else 'leaves the tables alone'}")
    for name, want in (("Label", find.COLUMNS), ("Type", [*find.COLUMNS[:8], "Type", "Chance (%)", "Notes"]), ("Notes", [*find.COLUMNS[:8], "Notes", "Chance (%)"]), ("Begin File", None), ("", None)):
        try:
            got = find.columns(name)
        except SystemExit:
            got = None
        bad += got != want
        print("ok  " if got == want else "BAD ", f"the type in a column called {name!r}: {'refused' if got is None else ', '.join(got[8:])}")
    seconds = [3000, 0, 40, 3000, 600]
    pieces = selftest.spread(seconds)
    fine = len(pieces) == 6600 // selftest.SECONDS and all(0 <= a and a + n <= seconds[i] for i, a, n in pieces) and {i for i, *_ in pieces} == {0, 3, 4}
    bad += not fine
    print("ok  " if fine else "BAD ", f"the self-test takes {len(pieces)} pieces from 1.8 hours, none from empty or very short recordings")
    minute = selftest.spread([60.0] * 500)
    fine = len(minute) == 120 and all(a == 0 and n == 60 for _, a, n in minute)
    bad += not fine
    print("ok  " if fine else "BAD ", f"files of a minute give {len(minute)} pieces, as much sound as 24 of five minutes")
    words = sources.read(HOME / "sources.toml")[1]
    for text, species, want in TEXTS:
        got = sources.understood(text, words, species, [*N.KINDS, *{species} - {""}, N.DOLPHIN])
        bad += got != want
        print("ok  " if got == want else "BAD ", f"a mark with {text!r}" + (f", {species}: " if species else ": ") + got)
    for what, text, want in SOURCES:
        got = refused(text)
        fine = got is None if want is None else got is not None and want in got
        bad += not fine
        print("ok  " if fine else "BAD ", f"sources with {what}: {'taken' if got is None else 'refused'}")
    for what, old, new, better, unit, spread, want in CHANGES:
        got = gate.compare({"x": (new, better, unit, "")}, {"x": (old, better, unit, "")}, {"x": spread}, ())[0]["passed"]
        bad += got != want
        print("ok  " if got == want else "BAD ", f"{what}, {old} and {new}: {'passes' if got else 'does not pass'}")
    mixed = "marked minke whale whistles listed as another dolphin, %"
    for known, share, want in (((), 3.0, True), ((), 8.0, False), (("minke whale",), 3.0, False)):
        got = gate.compare({mixed: (share, "less", 0.1, "")}, {mixed: (0.0, "less", 0.1, "")}, {}, known)[0]["passed"]
        bad += got != want
        print("ok  " if got == want else "BAD ", f"{share:.0f}% of a species {'that is known already' if known else 'that is new'} get another name: {'passes' if got else 'does not pass'}")
    for what, pitch, seconds, want in SHAPES:
        t = np.arange(round(seconds / FRAME)) * FRAME
        got = export.shape([(np.arange(len(t)), 1000 * pitch(t))], np.zeros(len(N.FEATURES)))
        fine = all(w[0] <= float(got[k]) <= w[1] if isinstance(w, tuple) else got[k] == w for k, w in want.items())
        bad += not fine
        print("ok  " if fine else "BAD ", f"the shape of {what}: {got['bends']} bends, {got['start_hz']} to {got['end_hz']} Hz, up to {got['highest_hz']}")
    for what, fine in exported():
        bad += not fine
        print("ok  " if fine else "BAD ", what)
    raise SystemExit(f"{bad} rules broken" if bad else 0)
