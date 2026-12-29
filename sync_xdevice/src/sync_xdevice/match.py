"""Where does one recording start on another one's clock? Only the loudness curves are used.

rough_start   the whole recording is slid along the whole reference: every possible start is tried
link          near that, every 20 s window looks for its own best place within +-20 s; then the windows vote
accepted      is the vote clear enough?
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d

from .curves import RATE

COARSE = 5                      # rough_start works on every 5 values together (200 per second)
PIECE_S = 120                   # and on pieces of this length,
OVERLAP_S = 20                  # of which at least this much must lie inside the reference
SAME_S = 0.020                  # windows that agree: sound from different places arrives some ms earlier or later
OTHER_S = 0.060                 # a window this far away gives another answer


class Curves:
    """The curves of one recording, ready for comparing: slow changes removed, bands on the same scale, extremes limited
    so that one bang cannot decide."""

    def __init__(self, loudness):
        e = loudness.astype(np.float64)
        e -= uniform_filter1d(e, 2 * RATE + 1, axis=1, mode="reflect")
        self.fine = np.clip(e / (1.4826 * np.median(np.abs(e), 1, keepdims=True) + 1e-9), -3, 10)
        n = self.fine.shape[1] // COARSE * COARSE
        self.coarse = self.fine[:, :n].reshape(len(e), -1, COARSE).mean(2)
        self.values = self.fine.shape[1]
        self.seconds = self.values / RATE
        self._references = {}

    def coarse_reference(self, margin, longest):
        """The coarse curves with silence around them, as a Reference; made once, all recordings are compared with it."""
        key = margin, longest
        if key not in self._references:
            self._references[key] = Reference(np.pad(self.coarse, ((0, 0), (margin, margin))), longest)
        return self._references[key]


class Reference:
    """A long stretch in which many pieces are looked for. The FFT of the stretch is made only once."""

    def __init__(self, r, longest):
        self.r, self.size = r, next_fast_len(longest + r.shape[1])
        self.fft = rfft(r, self.size, axis=1)
        self.sums = np.cumsum(np.pad(r, ((0, 0), (1, 0))), 1)
        self.squares = np.cumsum(np.pad(r * r, ((0, 0), (1, 0))), 1)

    def match(self, o):
        """How well `o` fits at every position: a correlation between -1 and 1. All 0 when `o` is digital silence."""
        n, m = o.shape[1], self.r.shape[1]
        o = o - o.mean(1, keepdims=True)
        if not np.sum(o * o) > 1e-9:
            return np.zeros(m - n + 1)
        product = irfft((self.fft * np.conj(rfft(o, self.size, axis=1))).sum(0), self.size)[:m - n + 1]
        s = self.sums[:, n:] - self.sums[:, :-n]
        energy = (self.squares[:, n:] - self.squares[:, :-n] - s * s / n).sum(0)
        return product / np.sqrt(np.maximum(energy, 1e-9) * np.sum(o * o))


def rough_start(recording, reference):
    """(start in s, clearness) of a recording on the reference's clock, without any hint."""
    o, r, rate = recording.coarse, reference.coarse, RATE // COARSE
    n, length = PIECE_S * rate, o.shape[1]
    margin = max(n // 2, min(n, length) - OVERLAP_S * rate)
    padded = reference.coarse_reference(margin, min(n, length))
    total = np.zeros(length + r.shape[1])                               # one place for every possible start
    count = np.zeros_like(total)
    for a in range(0, max(1, length - n // 2), n):
        q = np.nan_to_num(padded.match(o[:, a:a + n]))
        q /= np.std(q) or 1.0
        place = np.arange(len(q)) - margin - a + length
        ok = (place >= 0) & (place < len(total))
        total[place[ok]] += q[ok]
        count[place[ok]] += 1
    z = total / np.sqrt(np.maximum(count, 1))
    i = int(np.argmax(z))
    return (i - length) / rate, float(z[i])


@dataclass
class Link:
    start: float                # median of the windows that agree, s
    added: float                # best place of all windows added up, s
    drift: float                # ppm; NaN with fewer than 6 votes
    votes: int                  # windows within 20 ms of `added`
    windows: int
    rival: int                  # the largest group that agrees on another place
    ratio: float                # best place against the next best one
    times: np.ndarray = field(repr=False)           # of the agreeing windows, in the recording (s)
    lags: np.ndarray = field(repr=False)            # and where they put its start (s)

    def start_at_first_sample(self, drift):
        """The windows give the start as seen from the middle of the recording; the drift does the rest."""
        return self.start - drift * 1e-6 * float(np.median(self.times)) if len(self.times) else self.start

    def __str__(self):
        return f"sound {self.votes}/{self.windows} windows, rival {self.rival}, peak {self.ratio:.1f}x"


def _peak(q, i):
    """Position of the maximum at i between the values, by a parabola."""
    if i in (0, len(q) - 1):
        return float(i)
    bend = q[i - 1] - 2 * q[i] + q[i + 1]
    return i + (0.5 * (q[i - 1] - q[i + 1]) / bend if bend else 0.0)


def _next_best(q, i):
    other = q.copy()
    other[max(0, i - 150):i + 150] = -1
    return other.max()


def link(recording, references, guess, reach=20.0, window=20.0, step=20.0):
    """references = [(curves, their start on the common clock)]. Every window is looked for in every reference, on its own.
    None when nothing overlaps."""
    o, n, far = recording.fine, int(window * RATE), int(reach * RATE)
    lags, times, added = [], [], np.zeros(2 * far + 1)
    for reference, shift in references:
        r, g = reference.fine, int(round((guess - shift) * RATE))
        for a in range(RATE if o.shape[1] > n + 2 * RATE else 0, o.shape[1] - n + 1, int(step * RATE)):
            lo = a + g - far
            hi = lo + n + 2 * far
            before, after = max(0, -lo), max(0, hi - r.shape[1])
            if hi - lo - before - after < n + far:                      # too little of the reference there
                continue
            stretch = np.pad(r[:, max(0, lo):min(hi, r.shape[1])], ((0, 0), (before, after)))
            q = Reference(stretch, n).match(o[:, a:a + n])
            if not q.any():                                             # silence has no vote
                continue
            added += q / (np.std(q) or 1.0)
            lags.append((lo + _peak(q, int(np.argmax(q))) - a) / RATE + shift)
            times.append((a + n / 2) / RATE)
    if not lags:
        return None
    lags, times = np.array(lags), np.array(times)
    i = int(np.argmax(added))
    top = (_peak(added, i) - far) / RATE + guess
    agree = np.abs(lags - top) <= SAME_S
    others = lags[np.abs(lags - top) > OTHER_S]
    votes = int(agree.sum())
    return Link(start=float(np.median(lags[agree])) if votes else top, added=top,
                drift=float(np.polyfit(times[agree], lags[agree], 1)[0] * 1e6) if votes >= 6 else np.nan,
                votes=votes, windows=len(lags),
                rival=max((int(np.sum(np.abs(others - v) <= SAME_S)) for v in others), default=0),
                ratio=float(added[i] / _next_best(added, i)), times=times[agree], lags=lags[agree])


def accepted(k):
    """A clear majority over any other answer, and all windows added up point to the same place."""
    return bool(k and k.votes >= 3 and k.votes >= 3 * k.rival and abs(k.added - k.start) < 0.015 and k.ratio >= 1.3)


def accepted_near_hint(k):
    """For short files that were only searched within +-2 s of a hint: 0 of 448 wrong places passed this."""
    return bool(k and k.votes >= 4 and k.votes >= 2 * k.rival and k.ratio >= 1.5)
