"""The electronic lighter: an independent check of the sound match, and a help when that is weak.

Before (and often after) a session somebody presses an arc lighter near all rigs. While pressed it makes a steady tone with
overtones: f0, 2 f0, 3 f0, 4 f0; 2 f0 is the strongest. f0 was 16.1 kHz with one lighter and 17.6 kHz with the next, so
every pitch between 14 and 24 kHz is searched.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import fftconvolve, firwin, upfirdn

SEARCH_S = 240                                  # searched at the start and at the end of a GoPro recorder's recording
WINDOW_S, HOP_S = 0.020, 0.010                  # of the spectrum
PITCH = (14000.0, 24000.0)                      # Hz, f0
AVERAGE = 60                                    # spectra: the tone is averaged over 0.6 s
MIN_SCORE, MOST = 13.0, 15                      # a candidate at all; candidates per stretch
LOUD = 40.0                                     # a press for sure: one rig alone, or two rigs together
TONE_RATE = 4000                                # values per second of the tone, shifted to 0 Hz
SKIP = 6                                        # of them are left out at both ends of a press
BLOCK = 2000                                    # spectra at a time, to save memory


@dataclass
class Press:
    """One candidate press of the lighter as heard by one recorder."""
    part: str                                   # "start" or "end" of the recording
    score: float
    f0: float                                   # Hz
    t0: float                                   # start and end of the tone, s
    t1: float
    tone: np.ndarray                            # the tone itself, shifted from 2 f0 to 0 Hz

    @property
    def seconds(self):
        return self.t1 - self.t0

    def on_clock(self, start, drift):
        """The same press with its times on the common clock."""
        k = 1 + drift * 1e-6
        return replace(self, t0=start + k * self.t0, t1=start + k * self.t1)


# ---- finding presses in one recorder

def pitch_scores(x, rate):
    """For one hydrophone and every 10 ms: the score of the best pitch, and that pitch."""
    size, hop = int(round(WINDOW_S * rate)), int(round(HOP_S * rate))
    n, bin_hz = 1 + (len(x) - size) // hop, rate / size
    bins = int(min(96000.0, rate / 2) / bin_hz)
    window = np.hanning(size).astype(np.float32)
    db = np.empty((n, bins), np.float32)
    for a in range(0, n, BLOCK):
        b = min(n, a + BLOCK)
        s = rfft(sliding_window_view(x[a * hop:(b - 1) * hop + size], size)[::hop] * window, axis=1)[:, :bins]
        db[a:b] = 10 * np.log10(s.real ** 2 + s.imag ** 2 + 1e-20)

    # every frequency's own background, a running median: constant hum disappears
    blocks = max(1, -(-n // 400))
    ground = np.array([np.median(db[i * 400:(i + 1) * 400], 0) for i in range(blocks)])
    ground = median_filter(ground, size=(min(blocks | 1, 5), 1), mode="nearest")
    # what the neighbours 150..600 Hz away do at that moment: clicks and splashes disappear
    wide, near = int(round(600 / bin_hz)), int(round(150 / bin_hz))
    i = np.arange(bins)
    for a in range(0, n, BLOCK):
        d = db[a:a + BLOCK]
        d -= ground[np.minimum(np.arange(a, a + len(d)) // 400, blocks - 1)]
        s = np.cumsum(np.pad(d, ((0, 0), (wide + 1, wide)), mode="edge"), 1)
        around = (s[:, i + 2 * wide + 1] - s[:, i]) - (s[:, i + wide + near + 1] - s[:, i + wide - near])
        db[a:a + BLOCK] = np.clip(d - around / (2 * (wide - near)), -6, 25)
    db = uniform_filter1d(db, AVERAGE, axis=0)

    # add up the four overtones of every pitch
    f0 = np.arange(PITCH[0], PITCH[1], bin_hz / 4)
    score, pitch = np.empty(n, np.float32), np.empty(n)
    for a in range(0, n, BLOCK):
        d = db[a:a + BLOCK]
        total = np.zeros((len(d), len(f0)), np.float32)
        for k in (1, 2, 3, 4):
            j = np.round(k * f0 / bin_hz).astype(int)
            ok = j < bins - 2
            j = j[ok]
            total[:, ok] += np.maximum(np.maximum(d[:, j], d[:, j - 1] * 0.9), d[:, np.minimum(j + 1, bins - 1)] * 0.9)
        best = total.argmax(1)
        score[a:a + len(d)], pitch[a:a + len(d)] = total.max(1), f0[best]
    return score, pitch


def candidates(scores):
    """The best moments of all hydrophones: [(score, f0, first, last, hydrophone)] with times in s."""
    score = np.stack([s for s, _ in scores])
    which = score.argmax(0)
    every = np.arange(score.shape[1])
    score, pitch = score[which, every], np.stack([p for _, p in scores])[which, every]
    time = every * HOP_S + WINDOW_S / 2
    left, out = score.copy(), []
    while len(out) < MOST:
        i = int(np.argmax(left))
        if left[i] < MIN_SCORE:
            break
        a = b = i
        limit = max(MIN_SCORE, score[i]) * 0.5
        while a > 0 and score[a - 1] > limit and abs(pitch[a - 1] - pitch[i]) < 120:
            a -= 1
        while b < len(score) - 1 and score[b + 1] > limit and abs(pitch[b + 1] - pitch[i]) < 120:
            b += 1
        out.append((float(score[i]), float(pitch[i]), float(time[a]), float(time[b]), int(which[i])))
        left[max(0, a - 60):b + 61] = -1e9
    return out


def press(x, rate, candidate, part, offset):
    """The candidate with exact edges and its tone, or None when it is too short. x: samples x hydrophones."""
    score, f0, t0, t1, best = candidate
    a, b, _ = edges(x, rate, 2 * f0, t0, t1)
    if b - a < 0.05:
        return None
    from_s = max(0.0, a - 0.05)
    z = shifted(x[int(from_s * rate):int((b + 0.05) * rate), best], rate, 2 * f0)
    k = int((a - from_s) * TONE_RATE)
    return Press(part, score, f0, offset + a, offset + b, z[k + SKIP:k + int((b - a) * TONE_RATE) - SKIP])


# ---- tools

def shifted(x, rate, freq):
    """x shifted down by `freq` Hz and reduced to TONE_RATE values per second; in blocks and two steps, to save memory."""
    every = rate // TONE_RATE
    first = {125: 25, 48: 8}.get(every, 1)
    second = every // first
    n = 2 ** 20 // first * first
    turn = np.exp(-2j * np.pi * ((freq / rate * np.arange(min(n, len(x)))) % 1.0)).astype(np.complex64)
    z = np.empty(len(x), np.complex64)
    for a in range(0, len(x), n):
        m = min(n, len(x) - a)
        z[a:a + m] = x[a:a + m] * (turn[:m] * np.complex64(np.exp(-2j * np.pi * ((freq / rate * a) % 1.0))))
    if first > 1:
        z = upfirdn(firwin(first * 8 + 1, 6000, fs=rate).astype(np.float32), z, 1, first)[4:4 - (-len(x) // first)]
    h = firwin(second * 20 + 1, TONE_RATE * 0.4, fs=rate / first).astype(np.float32)
    return upfirdn(h, z, 1, second)[10:10 - (-len(x) // (first * second))]


def edges(x, rate, freq, t0, t1):
    """(start, end, dB over the background) of a tone near t0..t1, from all hydrophones together: one alone fades in and
    out because of echoes."""
    a = max(0, int((t0 - 1.0) * rate))
    y = x[a:int((t1 + 1.0) * rate)].astype(np.float64)
    n, every = np.arange(len(y)), rate // 2000
    turn = np.exp(-2j * np.pi * freq * n / rate)
    t = a / rate + np.arange(len(n[::every])) * every / rate
    inside = (t > t0 - 0.3) & (t < t1 + 0.3)
    outside = ~inside if (~inside).any() else np.ones_like(inside)
    slow = fast = 0
    for channel in y.T:
        def power(ms):
            h = np.hanning(int(rate * ms / 1000) | 1)
            p = np.abs(fftconvolve(channel * turn, h / h.sum(), "same"))[::every] ** 2
            return p / (np.median(p[outside]) or 1e-30)
        slow, fast = slow + power(60), fast + power(12)
    slow, fast = (10 * np.log10(np.maximum(p / y.shape[1], 1e-12)) for p in (slow, fast))
    i = int(np.argmax(np.where(inside, slow, -99)))
    top = fast[max(0, i - 60):i + 60].max()
    on = fast > max(top / 2, top - 14)
    first = last = i
    while first > 0 and on[max(0, first - 200):first].any():                    # gaps up to 0.1 s belong to it
        first -= 1
    while last < len(on) - 1 and on[last + 1:last + 201].any():
        last += 1
    k = np.flatnonzero(on[first:last + 1]) + first
    return (t[k[0]], t[k[-1]], slow[i]) if len(k) else (t[i], t[i], 0.0)


def _tone_match(channel, rate, p):
    """How well the tone of a press fits at every place of a sound, in phase (0..1). Allows for a small pitch difference."""
    y, n = shifted(channel - channel.mean(), rate, 2 * p.f0), len(p.tone)
    size = np.sqrt(np.maximum(fftconvolve(np.abs(y) ** 2, np.ones(n), "valid"), 1e-30) * np.sum(np.abs(p.tone) ** 2))
    t, best = np.arange(n) / TONE_RATE, 0
    for df in np.arange(-2.4, 2.41, 0.4):
        tone = p.tone * np.exp(2j * np.pi * df * t)
        best = np.maximum(best, np.abs(fftconvolve(y, np.conj(tone[::-1]), "valid")) / size)
    return best


def _tone_matches(x, rate, p):
    """The same for every hydrophone, side by side."""
    with ThreadPoolExecutor(x.shape[1]) as pool:
        return list(pool.map(lambda channel: _tone_match(channel, rate, p), x.T))


# ---- two GoPro recorders

def pairs(mine, theirs, offset=None):
    """Presses that both recorders heard with the same pitch and length: [(their time - my time, joint score, my press,
    their press)], best first. With `offset`, only those within 50 ms of it."""
    out = []
    for a in mine:
        for b in theirs:
            d0, d1 = b.t0 - a.t0, b.t1 - a.t1
            if a.part != b.part or abs(a.f0 - b.f0) > 60 or abs(d0 - d1) > 0.04:
                continue
            d = (d0 + d1) / 2
            if offset is None or abs(d - offset) <= 0.05:
                out.append((d, a.score + b.score, a, b))
    return sorted(out, key=lambda q: -q[1])


def confirming(mine, theirs, offset):
    return [p for p in pairs(mine, theirs, offset) if p[1] >= LOUD]


def alone(mine, theirs):
    """The offset from the lighter only: the best pair, if it is loud and far ahead of any pair that says something else."""
    p = pairs(mine, theirs)
    if not p or p[0][1] < 100:
        return None
    others = [q[1] for q in p if abs(q[0] - p[0][0]) > 0.05]
    return p[0] if not others or p[0][1] > 1.5 * max(others) else None


# ---- the old device: hears the lighter faintly, often beside electrical hum

@dataclass
class Heard:
    error: float                                # found minus expected time, s
    strength: float                             # against the best of all other moments
    exact: bool                                 # timed by its edges; else only to about 0.1 s


def heard_at(sound, p, expect):
    """Is the press in this recording at the expected time (s)? None when that lies outside, or the press is too short."""
    if len(p.tone) < 300 or not 0 <= expect <= sound.seconds - p.seconds:
        return None
    a = max(0.0, expect - 25)
    x = sound.seconds_read(a, a + 50 + p.seconds)
    best = None
    for q in _tone_matches(x, sound.rate, p):
        s = np.arange(len(q)) / TONE_RATE - (expect + SKIP / TONE_RATE - a)
        near, far = np.abs(s) <= 0.15, np.abs(s) > 2.0
        if near.any() and far.any():
            i = np.flatnonzero(near)[np.argmax(q[near])]
            strength = float(q[i] / q[far].max())
            if best is None or strength > best.strength:
                best = Heard(float(s[i]), strength, False)
    if best:
        t0, t1, db = edges(x - x.mean(0), sound.rate, 2 * p.f0, expect - a, expect - a + p.seconds)
        d0, d1 = t0 - (expect - a), t1 - (expect - a + p.seconds)
        if db >= 20 and abs(d0 - d1) < 0.03 and abs(d0) < 0.15:
            best = Heard((d0 + d1) / 2, best.strength, True)
    return best


def place_in(sound, p):
    """Where is this press in the first 5 minutes of a recording, without any hint? (start of the recording on the clock
    of the press, strength, exact), or None when no place stands out."""
    if len(p.tone) < 300:
        return None
    x, best = sound.seconds_read(0, 300), (0.0, 0.0)
    if len(x) < (p.seconds + 1) * sound.rate:
        return None
    for q in _tone_matches(x, sound.rate, p):
        i = int(np.argmax(q))
        others = q.copy()
        others[max(0, i - TONE_RATE):i + TONE_RATE] = 0
        best = max(best, (float(q[i] / max(others.max(), 1e-9)), i / TONE_RATE))
    strength, at = best
    if strength < 2:                            # hum next to the tone never gets there
        return None
    t0, t1, db = edges(x - x.mean(0), sound.rate, 2 * p.f0, at, at + p.seconds)
    if db >= 20 and abs(t1 - t0 - p.seconds) < 0.03:
        return (p.t0 - t0 + p.t1 - t1) / 2, strength, True
    return p.t0 + SKIP / TONE_RATE - at, strength, False
