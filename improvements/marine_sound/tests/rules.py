"""The counting rules, as decided by Abel on 27 December 2026, what is called a dugong, a dolphin or either, when the tool writes "dolphins?", what sounds beside a line,
and what the report about a deployment answers.    uv run tests/rules.py"""
from datetime import datetime
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from marine_sound import around, beside, describe, find, name as N, one_call as O, report, selftest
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
TONES = [("a level hum at 3 kHz", 3000, 3060, 0.5, True), ("a slowly drifting hum at 7.7 kHz", 7600, 7850, 3.0, True), ("a trill", 2600, 3300, 1.5, False),
         ("a short level chirp", 3000, 3090, 0.1, False), ("a gently rising call at 7.7 kHz", 7600, 7850, 0.4, False)]

CUT = -2.1                                                            # listed from a chance of 11%
# chances of: neither, dugong, dolphin
WHO = [("clearly a dugong", (0.10, 0.85, 0.05), "DUGONG"), ("a faint sound that is a dugong if anything", (0.85, 0.13, 0.02), "DUGONG"), ("clearly a dolphin", (0.02, 0.03, 0.95), "DOLPHIN"),
       ("a dolphin only three times as likely as a dugong", (0.10, 0.22, 0.68), "EITHER"), ("a dugong only a little more likely than a dolphin", (0.10, 0.50, 0.40), "EITHER"),
       ("most likely neither, a dolphin if anything", (0.86, 0.02, 0.12), "OTHER"), ("either of the two, but most likely neither", (0.70, 0.13, 0.17), "OTHER"), ("surely one of the two, but which", (0.05, 0.45, 0.50), "EITHER"), ("a snap", (0.97, 0.02, 0.01), "OTHER")]
TWICE = lambda pitch, pause=0.4: [line(1, 0.6, pitch), line(1.6 + pause, 0.6, pitch)]
# lines, what each is taken for, whether they look like trills, the types listed
NAMED = [("a chirp whose harmonic looks like a dolphin is one chirp", [line(1, 0.12, arch()), line(1, 0.12, arch(2))], "DUGONG DOLPHIN", 0, ["chirp"]),
         ("a chirp next to a whistle at another pitch: both are listed", [line(1, 0.12, arch()), line(1, 0.4, wander(3))], "DUGONG DOLPHIN", 0, ["chirp", "dolphin"]),
         ("a whistle with a doubtful harmonic is doubtful", [line(1, 0.4, wander(2)), line(1, 0.4, wander(4))], "DOLPHIN EITHER", 0, ["dolphin or dugong?"]),
         ("a trill goes on after a pause", TWICE(lambda u: 3000 * 2 ** (0.2 * np.sin(np.pi * u))), "DUGONG DUGONG", 1, ["trill"]), ("two whistles with the same pause stay two", TWICE(9000), "DOLPHIN DOLPHIN", 1, ["dolphin", "dolphin"]),
         ("a level hum is no dugong", [line(1, 1.5, 3000)], "DUGONG", 1, []), ("nor a doubtful sound", [line(1, 1.5, 3000)], "EITHER", 1, []), ("but dolphins whistle at one pitch", [line(1, 1.5, 9000)], "DOLPHIN", 1, ["dolphin"]),
         ("what is neither is not listed", [line(1, 0.12, arch())], "OTHER", 0, [])]


def named(lines, kind, trill, sure=0.95):
    n = len(lines)
    h = dict(start=np.array([(f[0] - 0.5) * FRAME for f, _ in lines]), end=np.array([(f[-1] + 0.5) * FRAME for f, _ in lines]), low=np.array([y.min() for _, y in lines]), high=np.array([y.max() for _, y in lines]))
    return sorted(c["type"] for c in find.calls(h, lines, np.array([getattr(N, k) for k in kind.split()]), np.zeros(n), np.full(n, bool(trill)), np.full(n, sure)))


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
    for what, p, want in WHO:
        got = N.who(np.array([p]), CUT)[0]
        bad += got != getattr(N, want)
        print("ok  " if got == getattr(N, want) else "BAD ", f"{what}: {want.lower()}")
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
    rows, site = [dict(r, path=None, file="a.wav", when=None, default=[], remarks=[], dolphins=0, either=0) for r in recordings((39, 0, 0, 0))], json.loads(report.COMPARED.read_text())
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
    raise SystemExit(f"{bad} rules broken" if bad else 0)
