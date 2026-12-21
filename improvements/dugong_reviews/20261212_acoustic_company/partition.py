"""Segment each line once. The equal-count control keeps only its number of segments."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from lines import DT, load_lines
from listen import OUT, ARCHIVE, SR, digest, read

MODES = ("whole", "padded", "valley", "equal", "conservative")
EDGE = .016
MINIMUM = .064


@dataclass
class Line:
    parent: int
    t0: float
    f: np.ndarray
    odds: np.ndarray
    observed: np.ndarray
    energy: np.ndarray
    lines: int
    harmonic: int
    extra: float

    @property
    def length(self):
        return len(self.f)


def signals():
    info = read(OUT / "envelopes.json")
    assert info["input"] == digest(OUT / "lines.npz")
    assert info["output"] == digest(OUT / "envelopes.npz")
    with np.load(OUT / "envelopes.npz") as z:
        envelope, offsets = z["data"], z["offset"]
    for key, events in load_lines().items():
        rows = []
        for event in events:
            i = event["index"]
            t = event["frame"] - event["frame"][0]
            grid = np.arange(t[-1]+1)
            f = np.interp(grid, t, event["freq"])
            observed = np.zeros(len(grid), bool)
            observed[t] = True
            odds = np.full(len(grid), -1.5)
            odds[t] = event["odds"]
            energy = envelope[offsets[i]:offsets[i+1]]
            extra = np.log(max(1., event["score"]/max(event["line_score"], 1e-6)))
            assert len(energy) == len(f)
            rows.append(Line(i, float(event["start"]), f, odds, observed, energy,
                             event["lines"], event["harmonic"], extra))
        yield key, rows


def valleys(line, conservative):
    if line.length * DT < .23:
        return np.empty(0, int)
    snr, level = line.energy[:, :2].T
    evidence = .6*snr.clip(-6, 25) + .4*(level - np.median(level)).clip(-20, 20)
    smooth = gaussian_filter1d(evidence + 1.2 * line.odds, .018/DT)
    candidates, stats = find_peaks(-smooth, prominence=6., distance=.135/DT, width=.025/DT, wlen=.50/DT)
    use = (candidates*DT >= .08) & ((line.length-candidates)*DT >= .08)
    cuts = candidates[use]
    strengths = stats["prominences"][use]
    if conservative:
        while np.diff(np.r_[0, cuts, line.length]).max() < .4 * line.length:
            weakest = strengths.argmin()
            cuts, strengths = np.delete(cuts, weakest), np.delete(strengths, weakest)
    return cuts


def spans(line, mode):
    if mode in ("whole", "padded"):
        return [(0, line.length)]
    cuts = valleys(line, mode == "conservative")
    if mode == "equal":
        cuts = np.rint(np.linspace(0, line.length, len(cuts)+2)[1:-1]).astype(int)
    return list(zip([0, *cuts], [*cuts, line.length]))


def box(line, a, b, mode, duration):
    low, high = np.min(line.f[a:b]), np.max(line.f[a:b])
    width = max(150., .08*np.median(line.f[a:b]))
    start, end = line.t0 + a*DT, line.t0 + b*DT
    if mode != "whole":
        pad = max(EDGE, .5*(MINIMUM-(end-start)))
        start -= pad if a == 0 else 0.
        end += pad if b == line.length else 0.
    # The fifth entry is a provenance score for the parent. The classifier
    # supplies its own independent score and type after inference.
    score = line.odds[line.observed].mean() * min(1, line.length/8)
    return [max(0., start), min(duration, end), max(0., low-width), high+width,
            score, 0., .5*(start+end), 0.]


def own(line, a, b, pieces):
    f, o = line.f[a:b], line.odds[a:b]
    snr, level, fraction, phase = line.energy[a:b].T
    n = len(f)
    log_f = np.log2(f)
    pos = np.linspace(-1, 1, n)
    coeff = np.zeros(5)
    if n >= 3:
        degree = min(4, n//3)
        coeff[:degree+1] = np.polynomial.legendre.legfit(pos, log_f, degree)
    else:
        coeff[0] = log_f.mean()
    residual = log_f - np.polynomial.legendre.legval(pos, coeff)
    slope = np.diff(log_f) / DT if n > 1 else np.zeros(1)
    third = max(1, n // 3)
    envelope = 10**(.1*(level-level.max()))
    steady = abs(np.exp(1j*np.diff(phase)).mean()) if n > 1 else 0
    return [np.log(n*DT), log_f.mean(), np.ptp(log_f), *coeff[1:], residual.std(),
            abs(slope).mean(), slope[:third].mean(), slope[-third:].mean(), slope.std(),
            snr.mean(), snr.max(), snr.std(), level.std(), fraction.mean(), steady,
            envelope.mean(), np.average(pos, weights=envelope), o.mean(), o.max(), o.std(),
            line.observed[a:b].mean(), line.lines, line.harmonic, line.extra, np.log(line.length*DT),
            pieces, a/line.length, b/line.length]


def neighbors(rows, descriptors, parent):
    n = len(rows)
    center = rows[:, :2].mean(1)
    result = np.zeros((n, 9))
    for i in range(n):
        dt = center - center[i]
        gap = np.maximum(rows[i, 0]-rows[:, 1], rows[:, 0]-rows[i, 1])
        other = (parent != parent[i]) & (gap >= .35)
        similarity = np.exp(-.5 * (((descriptors[:, 1]-descriptors[i, 1])/.4)**2 +
                                    ((descriptors[:, 0]-descriptors[i, 0])/.9)**2))
        for j, width in enumerate((5, 30, 180)):
            use = other & (np.abs(dt) <= width)
            result[i, 3*j:3*j+3] = [np.log1p(use.sum()), np.log1p(similarity[use].sum()),
                                    rows[use, 4].max(initial=-1.)]
    return result


def pool(mode):
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    for key, events in signals():
        boxes, features, ids = [], [], []
        for line in events:
            segments = spans(line, mode)
            for a, b in segments:
                boxes.append(box(line, a, b, mode, inv[key]["frames"]/SR))
                features.append(own(line, a, b, len(segments)))
                ids.append(line.parent)
        rows = np.array(boxes).reshape(-1, 8)
        local = np.array(features).reshape(-1, 31)
        parent = np.array(ids, dtype=int)
        yield key, rows, local, neighbors(rows, local, parent), parent
