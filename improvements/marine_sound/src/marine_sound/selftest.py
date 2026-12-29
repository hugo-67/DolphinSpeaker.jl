"""Would the tool have heard dugongs here, and what does it make of noise alone? A deployment tests itself, nobody has to listen.

The calls that were marked in June 2026 (weights/known_calls.npz: their pitch and loudness over time, no sound) are drawn again and added
to two hours of sound, 24 pieces of five minutes spread evenly over all recordings. They come in the sequences in which they were made, as loud above the
background as then, and fainter. Each sequence is judged as if only it had been added. The same pieces are also heard with every tone
destroyed: what is still listed there, noise alone can do.

Used by report.py, and by gate.py for every place and trip that a model is tested on. What was heard is kept in RESULTS/selftest.npz, so another naming
model or setting takes seconds.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import WEIGHTS, around, beside, computer, describe, ear, hear, name as N, near, one_call
from .sound import BINS, HOP, LOOK, SR, scramble

OWN = len(describe.NAMES)
KNOWN = WEIGHTS / "known_calls.npz"
PIECES, SECONDS, SHORTEST = 24, 300, 55                              # pieces, how long each is, and how short a file may be. June's longest sequence takes 48 s
FAINTER = (0, -3, -6, -9, -12)                                       # dB against June
PAUSE = (5.0, 9.0)                                                   # seconds between two sequences


def redraw(pitch, loud):
    """A call without its background. pitch, loud: once per frame. Peak 1."""
    n = len(pitch)
    a = np.convolve(np.pad(np.asarray(loud, float)[:n], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    u = np.arange((n - 1) * HOP + 1) / HOP
    s = np.interp(u, np.arange(len(a)), a) * np.cos(2 * np.pi * np.cumsum(np.interp(u, np.arange(n), pitch)) / SR)
    r = min(240, len(s) // 4)
    s[:r] *= np.linspace(0, 1, r)
    s[-r:] *= np.linspace(1, 0, r)
    return (s / a.max()).astype(np.float32)


def put(add, at, s, db, pitch):
    """Add one call at this level: signal-to-noise ratio of one 21 ms look at its loudest point. Returns where it is: start, end, and its pitch over time."""
    a = int(at * SR)
    add[a:a + len(s)] += s * np.sqrt(10 ** (db / 10) / LOOK)
    return at, at + len(s) / SR, np.arange(len(pitch)) * HOP / SR + at, pitch


def along(ev, call):
    """Heard sounds that follow an added call."""
    a, b, t, c = call
    out = []
    for i, e in enumerate(ev):
        lo, hi = max(a, e["start"]), min(b, e["end"])
        if hi - lo >= 0.3 * (b - a):
            q = np.linspace(lo, hi, 15)
            if np.median(np.abs(np.log2(np.interp(q, np.asarray(e["frame"]) * HOP / SR, e["freq"]) / np.interp(q, t, c)))) < 0.12:
                out.append(i)
    return out


def sound(path, a, n, channel=1, pool=None):
    """n seconds from second a at 48 kHz."""
    with sf.SoundFile(path) as f:
        first, sr, total = round(a * f.samplerate), f.samplerate, f.frames
    return hear.read(path, first, min(round(n * sr), total - first), channel, pool)


def known():
    """June's marked calls in the sequences in which they were made: [[(kind, seconds from the first, level in dB, pitch, sound)]]."""
    with np.load(KNOWN) as z:
        k = {n: z[n] for n in z.files}
    out = [[] for _ in range(k["sequence"].max() + 1)]
    for i, (a, b) in enumerate(zip(k["at"][:-1], k["at"][1:])):
        out[k["sequence"][i]].append((str(k["kind"][i]), float(k["start"][i]), float(k["db"][i]), k["pitch"][a:b], redraw(k["pitch"][a:b], k["loud"][a:b])))
    return out


def spread(seconds):
    """Pieces spread evenly over recordings of these lengths: [(recording, first second, length)]. Two hours in all, so short files give more pieces."""
    seconds = np.where(np.asarray(seconds) >= SHORTEST, seconds, 0)
    reach, one = np.cumsum(seconds), min(SECONDS, float(np.median(seconds[seconds > 0]))) if seconds.any() else SECONDS
    n = int(min(PIECES * SECONDS // one, max(1, seconds.sum() // one)))
    out = []
    for at in (np.arange(n) + 0.5) / n * reach[-1] if reach[-1] else ():
        i = int(np.searchsorted(reach, at, "right"))
        long = min(SECONDS, seconds[i])
        out.append((i, float(np.clip(at - (reach[i] - seconds[i]) - long / 2, 0, seconds[i] - long)), float(long)))
    return out


def among(h, ev, x):
    """All measurements of these sounds as if they had been heard in this recording. h: what was heard in it. x: from `hear.voices`."""
    start, end = (np.r_[h[k], [e[k] for e in ev]] for k in ("start", "end"))
    every, side, new = np.concatenate((h["x"], x[:, :OWN])), np.r_[h["beside"][:, 0], x[:, OWN]], np.arange(len(h["start"]), len(start))
    return np.concatenate((x[:, :OWN], near.setting([dict(start=a, end=b) for a, b in zip(start, end)], every, new), around.surroundings(every, start, end, new),
                           x[:, OWN:], beside.company(side, start, end, new)), 1).astype(np.float32)


def mixed(files, pieces, channel=1, pool=None):
    """Each piece with some of June's calls to add: recording, first second, length, sound, what to add once it is whitened, and what that is: [(dB, [(kind, call)])]."""
    rng, sequences, turn = np.random.default_rng(20261228), known(), 0
    todo = [(i, db) for i in range(len(sequences)) for db in FAINTER]
    rng.shuffle(todo)
    for i, first, long in pieces:
        x = sound(files[i], first, long, channel, pool)
        add, added, at = np.zeros(len(x), np.float32), [], 3.0
        while True:
            which, db = todo[turn % len(todo)]
            q = sequences[which]
            if at + max(c[1] + len(c[4]) / SR for c in q) > len(x) / SR - 3:
                break
            added.append((db, [(c[0], put(add, at + c[1], c[4], c[2] + db, c[3])) for c in q]))
            at = max(c[1][1] for c in added[-1][1]) + rng.uniform(*PAUSE)
            turn += 1
        yield files[i], first, long, x, add, added


NOTHING = dict(start=np.zeros(0), end=np.zeros(0), x=np.zeros((0, OWN), np.float32), beside=np.zeros((0, len(beside.NAMES)), np.float32))
level = lambda ev: one_call.flat(*(np.array([e[k] for e in ev]) for k in ("low", "high", "start", "end")))


def run(files, heard, ear_file, channel=1, say=print):
    """Hear everything. files: recordings. heard: a function that gives what was heard in each of them.

    Gives plain arrays. One row for each added call: kind, fainter (dB), piece. One row for each heard line: measurements, level tone or not, and the
    added call it belongs to, or -1 if it was heard after the tones had been destroyed.
    """
    hearing, pieces = hear.Hearing(ear_file), spread([float(heard(p)["seconds"]) for p in files])
    kind, fainter, of, rows, flat, call, noise = [], [], [], [], [], [], 0.0
    with ThreadPoolExecutor(computer.cores()) as pool:
        for n, (path, first, long, s, add, added) in enumerate(computer.ahead(mixed(files, pieces, channel, pool))):
            h = heard(path)
            ev, x = hearing(lambda device: ear.whitened(s, device) + torch.as_tensor(add, device=device), len(s))
            for db, q in added:
                on = [along(ev, c) for _, c in q]
                use = sorted({j for v in on for j in v})
                lines = [dict(ev[j], start=ev[j]["start"] + first, end=ev[j]["end"] + first) for j in use]
                m = dict(zip(use, zip(among(h, lines, x[use]), level(lines)))) if use else {}
                for (k, _), v in zip(q, on):
                    rows += [m[j][0] for j in v]
                    flat += [m[j][1] for j in v]
                    call += [len(kind)] * len(v)
                    kind.append(k)
                    fainter.append(db)
                    of.append(n)
            ev, x = hearing(lambda device: scramble(ear.whitened(s, device), SR, period=0.0007, seed=n), len(s))
            if ev:
                rows += list(among(NOTHING, ev, x))
                flat += list(level(ev))
                call += [-1] * len(ev)
            noise += long / 3600
            say(f"[{n + 1}/{len(pieces)}] {path.name}")
    return dict(kind=np.array(kind), fainter=np.array(fainter), piece=np.array(of), call=np.array(call, int), flat=np.array(flat, bool), noise_hours=noise,
                rows=np.array(rows, np.float32).reshape(len(rows), len(N.FEATURES)))


def kept(results, files, base, heard, ear_file, channel=1, say=print):
    """The self-test of these recordings from RESULTS/selftest.npz. If it is not there, or was made with other recordings or another hearing model, it is made now. None if all are shorter than a minute."""
    path, made_with, names = Path(results) / "selftest.npz", sha256(Path(ear_file).read_bytes() + KNOWN.read_bytes()).hexdigest()[:12] + f"-{BINS}" * (BINS != 288), [str(p.relative_to(base)) for p in files]
    z = dict(np.load(path)) if path.exists() else {}
    if str(z.get("made_with")) != made_with or list(z["recordings"]) != names:
        if not spread([float(heard(p)["seconds"]) for p in files]):
            return None
        say("adding known dugong calls to pieces of the recordings, and destroying the tones in them:")
        z = dict(run(files, heard, ear_file, channel, say), made_with=made_with, recordings=np.array(names))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **z)
    return z


def judge(kept, names, cut):
    """What this naming model lists at this cut: for each added call 'dugong', 'either', 'dolphin', 'heard' or 'missed', and the number of dugong lines in noise alone."""
    rows, call = kept["rows"], kept["call"]
    kind = np.where(kept["flat"], N.NEITHER, N.who(N.chances(names, rows), cut, names["species"])) if len(rows) else np.zeros(0, "U1")
    out = np.full(len(kept["kind"]), "missed", "U7")
    out[call[call >= 0]] = "heard"
    for those, name in ((kind != N.NEITHER, "dolphin"), (np.char.endswith(kind, N.OR_DUGONG), "either"), (kind == N.DUGONG, "dugong")):          # the best of its lines counts
        out[call[(call >= 0) & those]] = name
    return out, int(((call < 0) & (kind == N.DUGONG)).sum())
