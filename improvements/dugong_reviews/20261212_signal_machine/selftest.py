"""Would the tool have heard dugongs here, and what does it make of noise alone? A deployment tests itself, nobody has to listen.

The calls that were marked in June 2026 (weights/known_calls.npz: their pitch and loudness over time, no sound) are drawn again and added
to two hours of sound, 24 pieces of five minutes spread evenly over all recordings. They come in the sequences in which they were made, as loud above the
background as then, and fainter. Each sequence is judged as if only it had been added. The same pieces are also heard with every tone
destroyed: what is still listed there, noise alone can do.

Used by report.py. What was heard is kept in RESULTS/selftest.npz, so another naming model or setting takes seconds.
"""
import numpy as np
import soundfile as sf
import torch

import around
import beside
import calls
import describe
import dream
import ear
import find_calls as F
import hear
import name as N
import one_call
import table as T
import voice

SR, HOP, OWN = ear.SR, ear.HOP, len(describe.NAMES)
KNOWN = F.WEIGHTS / "known_calls.npz"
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
    add[a:a + len(s)] += s * np.sqrt(10 ** (db / 10) / dream.LOOK)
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


def sound(path, a, n, channel=1):
    """n seconds from second a at 48 kHz."""
    with sf.SoundFile(path) as f:
        f.seek(round(a * f.samplerate))
        v = f.read(round(n * f.samplerate), dtype="float32", always_2d=True)[:, channel - 1]
        g = int(np.gcd(f.samplerate, SR))
        return v if f.samplerate == SR else F.resample_poly(v, SR // g, f.samplerate // g).astype(np.float32)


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


def listen(net, front, w, batch=4):
    """Heard sounds with their own measurements, and what sounds beside them at the end."""
    ev = calls.group(hear.hear(net, front, w, batch=batch))
    own = np.stack([describe.features(e, v) for e, v in zip(ev, describe.ride(w, ev))]) if ev else np.zeros((0, OWN), np.float32)
    return ev, np.concatenate((own, beside.measure(w, ev)), 1)


def among(h, ev, x):
    """All measurements of these sounds as if they had been heard in this recording. h: what was heard in it. x: from `listen`."""
    start, end = (np.r_[h[k], [e[k] for e in ev]] for k in ("start", "end"))
    every, side, new = np.concatenate((h["x"], x[:, :OWN])), np.r_[h["beside"][:, 0], x[:, OWN]], np.arange(len(h["start"]), len(start))
    return np.concatenate((x[:, :OWN], T.setting([dict(start=a, end=b) for a, b in zip(start, end)], every, new), around.surroundings(every, start, end, new),
                           x[:, OWN:], beside.company(side, start, end, new)), 1).astype(np.float32)


def mixed(files, pieces, channel=1):
    """Each piece with some of June's calls to add: recording, first second, length, whitened sound, what to add, and what that is: [(dB, [(kind, call)])]."""
    rng, sequences, turn = np.random.default_rng(20261228), known(), 0
    todo = [(i, db) for i in range(len(sequences)) for db in FAINTER]
    rng.shuffle(todo)
    for i, first, long in pieces:
        w = ear.whitened(sound(files[i], first, long, channel))
        add, added, at = np.zeros(len(w), np.float32), [], 3.0
        while True:
            which, db = todo[turn % len(todo)]
            q = sequences[which]
            if at + max(c[1] + len(c[4]) / SR for c in q) > len(w) / SR - 3:
                break
            added.append((db, [(c[0], put(add, at + c[1], c[4], c[2] + db, c[3])) for c in q]))
            at = max(c[1][1] for c in added[-1][1]) + rng.uniform(*PAUSE)
            turn += 1
        yield files[i], first, long, w, torch.as_tensor(add, device=w.device), added


NOTHING = dict(start=np.zeros(0), end=np.zeros(0), x=np.zeros((0, OWN), np.float32), beside=np.zeros((0, len(beside.NAMES)), np.float32))
level = lambda ev: one_call.flat(*(np.array([e[k] for e in ev]) for k in ("low", "high", "start", "end")))


def run(files, heard, ear_file=F.EAR, channel=1, batch=4, say=print):
    """Hear everything. files: recordings. heard: a function that gives what was heard in each of them.

    Gives plain arrays. One row for each added call: kind, fainter (dB), piece. One row for each heard line: measurements, level tone or not, and the
    added call it belongs to, or -1 if it was heard after the tones had been destroyed.
    """
    net, front, pieces = ear.load(ear_file), ear.Front(), spread([float(heard(p)["seconds"]) for p in files])
    kind, fainter, of, rows, flat, call, noise = [], [], [], [], [], [], 0.0
    for n, (path, first, long, w, add, added) in enumerate(mixed(files, pieces, channel)):
        h = heard(path)
        ev, x = listen(net, front, w + add, batch)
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
        ev, x = listen(net, front, voice.scramble(w, SR, period=0.0007, seed=n), batch)
        if ev:
            rows += list(among(NOTHING, ev, x))
            flat += list(level(ev))
            call += [-1] * len(ev)
        noise += long / 3600
        del w, add
        torch.cuda.empty_cache()
        say(f"[{n + 1}/{len(pieces)}] {path.name}")
    return dict(kind=np.array(kind), fainter=np.array(fainter), piece=np.array(of), call=np.array(call, int), flat=np.array(flat, bool), noise_hours=noise,
                rows=np.array(rows, np.float32).reshape(len(rows), OWN + len(T.NEAR) + len(around.NAMES) + len(beside.NAMES) + len(beside.COMPANY)))


def judge(kept, names, cut):
    """What this naming model lists at this cut: for each added call 'dugong', 'either', 'dolphin', 'heard' or 'missed', and the number of dugong lines in noise alone."""
    rows, call = kept["rows"], kept["call"]
    p = N.chances(names, dict(x=rows[:, :OWN], near=rows[:, OWN:len(names["features"])])) if len(rows) else np.zeros((0, 3))
    kind = np.where(kept["flat"], N.OTHER, N.who(p, cut)) if len(rows) else np.zeros(0, int)
    out = np.full(len(kept["kind"]), "missed", "U7")
    out[call[call >= 0]] = "heard"
    for what, name in ((N.DOLPHIN, "dolphin"), (N.EITHER, "either"), (N.DUGONG, "dugong")):          # the best of its lines counts
        out[call[(call >= 0) & (kind == what)]] = name
    return out, int(((call < 0) & (kind == N.DUGONG)).sum())
