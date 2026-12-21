"""Find voices in noise: smooth, phase-coherent tones, scored in nats of evidence.

No training and no labels. A stretch of sound is explained either as noise alone
or as noise plus one oscillator whose frequency moves smoothly. The score is the
log-likelihood ratio of the two explanations minus a cost for every bend.

1. Whiten over frequency with a 20 s median spectrum (removes steady sound).
2. Weight over time by the inverse of the instantaneous noise power, measured
   as a median across sub-bands. A snap fills all sub-bands, a tone fills one,
   so snaps lose weight and tones do not.
3. Correlate with short windows of constant chirp rate. Matching the rate keeps
   a sweep inside one bin.
4. Link the windows by dynamic programming over (frequency, chirp rate). The
   present rate predicts the next frequency. Rates are whole bins per hop, so
   the prediction lands on the grid. Paths start and stop anywhere.

`scramble` destroys phase coherence while leaving every energy fluctuation in
place. Scores on scrambled audio give the false-alarm rate of the same minutes.
"""
from dataclasses import dataclass
import math

from numba import njit
import numpy as np
import torch
import torch.nn.functional as F

LN2 = math.log(2)


@dataclass(frozen=True)
class Config:
    sr: int = 48000
    win: int = 1024                  # coherent Hann window, 21 ms
    hop: int = 384                   # 8 ms
    low: float = 1200.0
    high: float = 14000.0
    rates: int = 5                   # chirp rates each side of zero
    stride: int = 2                  # bins per hop between neighbouring rates (11.7 kHz/s)
    snr: tuple = (2.0, 8.0, 32.0)    # power SNRs mixed in the alternative
    bend: float = 2.5                # nats per change of rate
    slack: float = 2.0               # nats per one-bin deviation from the prediction
    drain: float = 0.0               # extra nats per hop
    drop: float = 5.0                # a path ends once it has lost this much from its best score
    level: int = 41                  # bins (about 1.9 kHz) for the local level
    side: int = 12                   # bins in each sideband, beyond a gap of two
    outlier: float = 1e-3            # share of noise looks that are bursts of any loudness
    highpass: float = 500.0
    seconds: float = 20.0            # strip length
    share: float = 6.0               # overlap of neighbouring strips
    floor: float = 8.0


def whiten(x, sr, nfft=2048, block=20.0, highpass=0.0):
    """Divide by a slowly varying median spectrum. White noise leaves with unit variance."""
    hop = nfft // 2
    w = torch.hann_window(nfft, device=x.device).sqrt()
    z = torch.stft(x, nfft, hop, window=w, return_complex=True, center=True)
    n = max(1, round(z.shape[1] * hop / sr / block))
    med = torch.stack([torch.view_as_real(q).square().sum(-1).median(dim=1).values for q in torch.tensor_split(z, n, dim=1)], 1)
    gain = F.interpolate(med[None], size=z.shape[1], mode="linear", align_corners=False)[0]
    gain = gain.div_(LN2 * w.square().sum()).add_(1e-20).rsqrt_()
    gain[:math.ceil(highpass * nfft / sr)] = 0
    return torch.istft(z.mul_(gain), nfft, hop, window=w, length=len(x), center=True)


def instantaneous_level(x, sr, win=96, hop=24, low=1500.0, high=20000.0):
    """Noise power against time from the median across sub-bands, at the audio rate."""
    w = torch.hann_window(win, device=x.device)
    f = torch.arange(win // 2 + 1, device=x.device) * sr / win
    band = (f >= low) & (f <= high)
    pad = F.pad(x[None], (win // 2, win // 2), mode="reflect")[0]
    frames, some = len(x) // hop + 1, 400000                         # 200 s at a time
    g = []
    for i in range(0, frames, some):
        z = torch.stft(pad[i * hop:(min(i + some, frames) - 1) * hop + win], win, hop, window=w, return_complex=True, center=False)
        g.append(torch.view_as_real(z[band]).square().sum(-1).median(dim=0).values)
    g = torch.cat(g) / LN2 / w.square().sum()
    return F.interpolate(g[None, None].clamp_min(0.25), size=len(x), mode="linear", align_corners=False)[0, 0]


def scramble(x, sr, period=0.0015, seed=0):
    """Random sign flips about every `period` seconds. |x| is untouched, coherence is gone."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    flips = torch.rand(len(x), device=x.device, generator=g) < 1 / (period * sr)
    return x * (1 - 2 * (flips.cumsum(0) % 2).to(x.dtype))


class Voice:
    def __init__(self, cfg=Config(), device="cuda"):
        self.cfg, self.device = cfg, device
        c = cfg
        self.df = c.sr / c.win
        self.steps = np.arange(-c.rates, c.rates + 1) * c.stride     # bins per hop
        self.rates = self.steps * self.df * c.sr / c.hop             # Hz/s
        window = np.hanning(c.win + 1)[:-1]
        t = (np.arange(c.win) - c.win / 2) / c.sr
        self.window = torch.as_tensor(window, dtype=torch.float32, device=device)
        self.chirps = torch.as_tensor(np.exp(-1j * np.pi * self.rates[:, None] * t ** 2) * window,
                                      dtype=torch.complex64, device=device)
        self.b0, self.b1 = round(c.low / self.df), round(c.high / self.df) + 1
        # Neighbouring windows share samples. Count each independent look once.
        total = 0.0
        for lag in range(-(c.win // c.hop), c.win // c.hop + 1):
            k = abs(lag) * c.hop
            if k < c.win:
                total += (window[k:] @ window[:c.win - k] / (window @ window)) ** 2
        self.temper = 1 / total
        k = torch.arange(self.b1 - self.b0, device=device)
        s = torch.as_tensor(self.steps, device=device)
        self.from_same = self._source(k, s)
        self.from_below = self._source(k, s - c.stride // 2)         # rate r-1 moves into r
        self.from_above = self._source(k, s + c.stride // 2)

    @staticmethod
    def _source(k, step):
        src = k[None] - step[:, None]
        outside = (src < 0) | (src >= len(k))
        return torch.where(outside, len(k), src)                     # last column holds -inf

    def prepare(self, x, null=None, inject=None):
        c = self.cfg
        x = whiten(x, c.sr, highpass=c.highpass)
        if null is not None:
            x = scramble(x, c.sr, seed=null)
        if inject is not None:                                       # known signal in units of the noise
            x = x + inject
        g = instantaneous_level(x, c.sr)
        half = c.win // 2
        frames = F.pad(x / g, (half, half)).unfold(0, c.win, c.hop)
        norm = F.conv1d(F.pad(1 / g, (half, half))[None, None], self.window.square()[None, None], stride=c.hop)[0, 0]
        return frames, norm

    def power(self, frames, norm):
        """[time, rate, freq] with unit mean in noise."""
        c = self.cfg
        out = []
        for a in range(0, len(frames), 8192):
            m = c.side + 2                                           # margin that only serves the level
            z = torch.fft.fft(frames[a:a + 8192, None] * self.chirps, dim=-1)[..., self.b0 - m:self.b1 + m]
            p = torch.view_as_real(z).square().sum(-1) / norm[a:a + 8192, None, None]
            out.append(p[..., m:-m] / self.local_level(p[:, c.rates], m)[:, None])
        return torch.cat(out)

    def local_level(self, base, m):
        """Band-limited bursts survive the broadband weight. A tone has quiet sidebands, a burst does not."""
        c = self.cfg
        K, w = base.shape[1] - 2 * m, c.side
        h = c.level // 2 - m
        wide = F.pad(base[:, None], (h, h), mode="reflect")[:, 0].unfold(1, c.level, 1).median(-1).values
        run = base.unfold(1, w, 1).median(-1).values                 # run[j] covers bins j-m .. j-m+w-1
        side = torch.maximum(run[:, :K], run[:, m + 3:m + 3 + K])    # k-m .. k-3 and k+3 .. k+m
        return torch.maximum(wide / LN2, side / LN2 / 1.35).clamp_min(0.8)

    def evidence(self, p):
        """Log Bayes factor of one look: a tone of unknown strength against noise with rare bursts."""
        c = self.cfg
        tone = torch.stack([p * (s / (1 + s)) - math.log1p(s) for s in c.snr]).logsumexp(0) - math.log(len(c.snr))
        loud = (4.0, 16.0, 64.0, 256.0, 1024.0)
        burst = torch.stack([p * (1 - 1 / l) - math.log(l) for l in loud]).logsumexp(0) - math.log(len(loud))
        noise = torch.logaddexp(torch.full_like(p, math.log1p(-c.outlier)), burst + math.log(c.outlier))
        return self.temper * (tone - noise) - c.drain

    def track(self, p):
        """Best path into every cell. p is [strip, time, rate, freq] in noise units."""
        c = self.cfg
        B, T, R, K = p.shape
        dev = p.device
        low = -1e4
        score = torch.zeros(B, R, K, device=dev)
        peak = torch.zeros(B, R, K + 1, device=dev)
        top = torch.empty(B, T, K, device=dev)
        arg = torch.empty(B, T, K, dtype=torch.uint8, device=dev)
        back = torch.empty(B, T, R, K, dtype=torch.uint8, device=dev)
        rr = torch.arange(R, device=dev)[:, None]
        below, above = (rr - 1).clamp_min(0), (rr + 1).clamp_max(R - 1)
        edge_b = torch.zeros(R, 1, device=dev); edge_b[0] = low
        edge_a = torch.zeros(R, 1, device=dev); edge_a[-1] = low
        for t in range(T):
            ev = self.evidence(p[:, t].float())
            wide = F.pad(score, (1, 1), value=low)
            three = torch.stack((wide[..., 1:-1], wide[..., :-2] - c.slack, wide[..., 2:] - c.slack))
            q, jig = three.max(0)                                    # 0 stay, 1 from k-1, 2 from k+1
            q = F.pad(q, (0, 1), value=low)
            jig = F.pad(jig, (0, 1))
            cand = torch.stack((q[:, rr, self.from_same],
                                q[:, below, self.from_below] - c.bend + edge_b,
                                q[:, above, self.from_above] - c.bend + edge_a))
            value, which = cand.max(0)
            j = torch.stack((jig[:, rr, self.from_same], jig[:, below, self.from_below],
                             jig[:, above, self.from_above])).gather(0, which[None])[0]
            best = torch.stack((peak[:, rr, self.from_same], peak[:, below, self.from_below],
                                peak[:, above, self.from_above])).gather(0, which[None])[0]
            fresh = (value <= 0) | (value + ev < best - c.drop)
            score = torch.where(fresh, ev, ev + value).clamp_min(0)
            peak = F.pad(torch.where(fresh, score, torch.maximum(best, score)), (0, 1))
            back[:, t] = torch.where(fresh, 255, which * 3 + j).to(torch.uint8)
            m = score.max(1)
            top[:, t], arg[:, t] = m.values, m.indices.to(torch.uint8)
        return top, arg, back


@njit(cache=True)
def _extract(top, arg, back, steps, half, floor, guard, cap):
    """Best-first paths. A path that runs into an earlier one keeps only what it adds."""
    T, K = top.shape
    ends_t, ends_k, vals = [], [], []
    for t in range(T):
        for k in range(K):
            v = top[t, k]
            if v < floor:
                continue
            # an end is a cell no later or neighbouring cell improves on within a short reach
            ok = True
            for tt in range(max(0, t - 2), min(T, t + 3)):
                for kk in range(max(0, k - 2), min(K, k + 3)):
                    if top[tt, kk] > v or (top[tt, kk] == v and (tt, kk) < (t, k)):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                ends_t.append(t); ends_k.append(k); vals.append(v)
    n = len(vals)
    out = []
    if n == 0:
        return out
    order = np.argsort(-np.array(vals))
    used = np.zeros((T, K), np.bool_)
    R = back.shape[1]
    buf = np.empty((T, 3), np.int32)
    for i in order[:cap]:
        t, k = ends_t[i], ends_k[i]
        if used[t, k]:
            continue
        r = int(arg[t, k])
        total = vals[i]
        m = 0
        joined = -1.0
        while True:
            if used[t, k]:
                joined = top[t, k]
                break
            buf[m, 0], buf[m, 1], buf[m, 2] = t, r, k
            m += 1
            code = back[t, r, k]
            if code == 255 or t == 0:
                break
            which, jig = code // 3, code % 3
            if which == 0:
                src = r; move = steps[r]
            elif which == 1:
                src = r - 1; move = steps[r] - half
            else:
                src = r + 1; move = steps[r] + half
            k = k - move
            if jig == 1:
                k -= 1
            elif jig == 2:
                k += 1
            r = src
            t -= 1
        score = total - joined if joined >= 0 else total
        for a in range(m):
            t, _, k = buf[a]
            for kk in range(max(0, k - guard), min(K, k + guard + 1)):
                used[t, kk] = True
        if score >= floor and m >= 2:
            out.append((float(score), buf[:m][::-1].copy()))
    return out


@torch.no_grad()
def detect(voice, x, floor=None, null=None, inject=None, cap=1000000):
    """Events of one mono waveform. `null` is a seed for the phase-scrambled control."""
    c = voice.cfg
    floor = c.floor if floor is None else floor
    if len(x) < c.win:
        return []
    x = torch.as_tensor(np.ascontiguousarray(x), device=voice.device, dtype=torch.float32)
    frames, norm = voice.prepare(x, null, inject)
    total = len(frames)
    size, share = int(c.seconds * c.sr / c.hop), int(c.share * c.sr / c.hop)
    starts = list(range(0, max(1, total - share), size - share))
    events = []
    for a in range(0, len(starts), 300):
        group = starts[a:a + 300]
        p = torch.zeros(len(group), size, len(voice.steps), voice.b1 - voice.b0, device=voice.device,
                        dtype=torch.float16)
        for i, s in enumerate(group):
            e = min(total, s + size)
            p[i, :e - s] = voice.power(frames[s:e], norm[s:e]).clamp_max(3e4)
        top, arg, back = voice.track(p)
        top, arg, back = top.cpu().numpy(), arg.cpu().numpy(), back.cpu().numpy()
        for i, s in enumerate(group):
            lo = s + share // 2 if s else 0
            hi = s + size - share // 2 if s != starts[-1] else total + 1
            for score, path in _extract(top[i], arg[i], back[i], voice.steps, c.stride // 2, floor, 4, cap):
                mid = s + (path[0, 0] + path[-1, 0]) / 2
                if lo <= mid < hi:
                    t, r, k = (torch.as_tensor(path[:, j], device=voice.device) for j in range(3))
                    events.append(dict(score=score, frame=path[:, 0] + s, rate=voice.rates[path[:, 1]],
                                       freq=(path[:, 2] + voice.b0) * voice.df, power=p[i, t, r, k].float().cpu().numpy()))
        del p
    for v in events:
        v["start"], v["end"] = float(v["frame"][0] * c.hop / c.sr), float(v["frame"][-1] * c.hop / c.sr)
        v["low"], v["high"] = float(v["freq"].min()), float(v["freq"].max())
    return sorted(events, key=lambda v: v["start"])
