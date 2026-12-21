"""Dream sounds: physical voices rendered into real sea noise, with exact truth.

A voice is an oscillator whose frequency moves smoothly. It has harmonics, an
envelope and a multipath channel. Distractors are what the sea makes without a
voice: damped bubble tones, band-limited bursts and steady lines. Everything is
added to whitened recorded noise, so levels are in units of that noise.

All work is batched on the GPU. Nothing here has seen an annotation.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

SR = 48000
WIN, HOP = 1024, 256
DF = SR / WIN
B0, BINS = 12, 288                       # 562 Hz to 14.0 kHz
LOOK = WIN / 6                           # power of a unit-amplitude tone in one Hann look, in noise units


@dataclass(frozen=True)
class Prior:
    """Distribution of dreamed voices. `library` optionally mixes in contours heard on real audio."""
    per_second: float = 1.1
    short: float = 0.5                   # share of brief arches and sweeps
    look_db: tuple = (-1.0, 20.0)        # power SNR of one 21 ms look at the envelope's peak
    library: object = None               # tensor [n, 64] of log-frequency contours plus durations
    library_share: float = 0.0


def _u(n, lo, hi, g):
    return lo + (hi - lo) * torch.rand(n, device=g.device, generator=g)


def _logu(n, lo, hi, g):
    return torch.exp(_u(n, math.log(lo), math.log(hi), g))


def _smooth(n, knots, g):
    """Unit-variance random curves on `knots` points with a random length scale."""
    z = torch.randn(n, knots, device=g.device, generator=g)
    f = torch.fft.rfft(z)
    k = torch.arange(f.shape[1], device=g.device)
    cut = _logu(n, 0.7, knots / 5, g)[:, None]
    y = torch.fft.irfft(f * torch.exp(-0.5 * (k / cut) ** 2), n=knots)
    return (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1e-6)


def _spread(curve, n_out):
    return F.interpolate(curve[:, None], size=n_out, mode="linear", align_corners=True)[:, 0]


def contours(n, prior, g, knots=64):
    """Log-frequency curves [n, knots], durations [n]."""
    u = torch.linspace(-1, 1, knots, device=g.device)[None]
    brief = torch.rand(n, device=g.device, generator=g) < prior.short
    dur = torch.where(brief, _logu(n, 0.035, 0.30, g), _logu(n, 0.15, 3.0, g))
    # Brief: cubic curves, biased to arches. Long: slow wander plus vibrato.
    arch = -torch.abs(torch.randn(n, device=g.device, generator=g)) * 0.35
    flip = torch.rand(n, device=g.device, generator=g) < 0.25
    a2 = torch.where(flip, -0.6 * arch, arch)
    a1 = torch.randn(n, device=g.device, generator=g) * 0.18
    a3 = torch.randn(n, device=g.device, generator=g) * 0.06
    short = a1[:, None] * u + a2[:, None] * u ** 2 + a3[:, None] * u ** 3
    depth = _logu(n, 0.01, 0.25, g)[:, None]
    rate = _u(n, 1.5, 14.0, g)[:, None] * dur[:, None]
    phase = _u(n, 0, 2 * math.pi, g)[:, None]
    vib = (torch.rand(n, 1, device=g.device, generator=g) < 0.35) * _logu(n, 0.005, 0.06, g)[:, None]
    long = depth * _smooth(n, knots, g) + vib * torch.sin(math.pi * rate.clamp_max(knots / 4) * u + phase)
    curve = torch.where(brief[:, None], short, long)
    centre = torch.log(_logu(n, 1000.0, 11500.0, g))
    curve = curve - curve.mean(1, keepdim=True) + centre[:, None]
    if prior.library is not None and prior.library_share > 0:
        take = torch.rand(n, device=g.device, generator=g) < prior.library_share
        pick = torch.randint(len(prior.library), (n,), device=g.device, generator=g)
        real = prior.library[pick]
        shift = torch.randn(n, 1, device=g.device, generator=g) * 0.08
        curve = torch.where(take[:, None], real[:, :knots] + shift, curve)
        stretch = torch.exp(torch.randn(n, device=g.device, generator=g) * 0.12)
        dur = torch.where(take, real[:, knots] * stretch, dur)
    return curve.clamp(math.log(700.0), math.log(13500.0)), dur.clamp(0.03, 3.5)


def channel(x, g):
    """One random multipath and reverberation response per crop."""
    n, L = len(x), 2048
    ir = torch.zeros(n, L, device=x.device)
    ir[:, 0] = 1
    for _ in range(4):
        at = (_logu(n, 0.0003, 0.015, g) * SR).long().clamp_max(L - 1)
        amp = torch.randn(n, device=x.device, generator=g) * 0.4 * (torch.rand(n, device=x.device, generator=g) < 0.5)
        ir.scatter_add_(1, at[:, None], amp[:, None])
    t = torch.arange(L, device=x.device) / SR
    tail = torch.randn(n, L, device=x.device, generator=g) * torch.exp(-t / _logu(n, 0.002, 0.012, g)[:, None])
    ir = ir + tail * (_logu(n, 0.003, 0.05, g) * (torch.rand(n, device=x.device, generator=g) < 0.6))[:, None]
    size = x.shape[1] + L
    y = torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(ir, size), size)
    return y[:, :x.shape[1]]


def voices(batch, samples, prior, g, harmonics=5):
    """Waveforms [batch, samples] and truth maps [batch, BINS, frames]."""
    dev = g.device
    seconds = samples / SR
    count = torch.poisson(torch.full((batch,), prior.per_second * seconds, device=dev), generator=g).long()
    count[torch.rand(batch, device=dev, generator=g) < 0.15] = 0
    crop = torch.repeat_interleave(torch.arange(batch, device=dev), count)
    n = len(crop)
    frames = samples // HOP + 1
    wave = torch.zeros(batch, samples, device=dev)
    ridge = torch.zeros(batch, BINS, frames, device=dev)             # 1 on a detectable voice
    vague = torch.zeros(batch, BINS, frames, device=dev)             # 1 where the truth is not decidable
    slope = torch.zeros(batch, BINS, frames, device=dev)
    order = torch.zeros(batch, BINS, frames, dtype=torch.uint8, device=dev)
    if n == 0:
        return wave, ridge, vague, slope, order
    curve, dur = contours(n, prior, g)
    start = torch.rand(n, device=dev, generator=g) * (seconds + dur) - dur                 # may cross the edges
    rho = 10 ** (_u(n, *prior.look_db, g) / 10)
    # log-amplitude envelope: rounded ends, slow fading, occasional dropouts
    env = 0.35 * _u(n, 0, 1.6, g)[:, None] * _smooth(n, 64, g)
    env = env - env.amax(1, keepdim=True)
    gap_at, gap_w = torch.rand(n, 1, device=dev, generator=g), _logu(n, 0.01, 0.12, g)[:, None]
    has_gap = torch.rand(n, 1, device=dev, generator=g) < 0.25
    rise = _logu(n, 0.004, 0.06, g)
    tilt = _u(n, 0.3, 2.2, g)
    level = torch.exp(-tilt[:, None] * torch.arange(harmonics, device=dev) +
                      0.5 * torch.randn(n, harmonics, device=dev, generator=g))
    level = level * (torch.rand(n, harmonics, device=dev, generator=g) < 0.8)
    pure = torch.rand(n, device=dev, generator=g) < 0.45                                   # many calls show one line
    level[pure, 1:] = 0
    level[:, 0] = torch.where(level.sum(1) > 0, level[:, 0], torch.ones_like(level[:, 0]))
    level = level / level.amax(1, keepdim=True)
    phi0 = _u(n, 0, 2 * math.pi, g)

    def at(times, s=slice(None)):
        """Frequency and envelope of voices `s` at the given seconds [1 or n, T]."""
        rel = times - start[s, None]
        u = rel / dur[s, None]
        p = u.clamp(0, 1) * 63
        i = p.long().clamp_max(62)
        w = p - i
        c = curve[s].gather(1, i) * (1 - w) + curve[s].gather(1, i + 1) * w
        e = env[s].gather(1, i) * (1 - w) + env[s].gather(1, i + 1) * w
        edge = torch.minimum(rel, dur[s, None] - rel).clamp_min(0)
        soft = torch.sin(0.5 * math.pi * (edge / torch.minimum(rise[s], dur[s] / 2)[:, None]).clamp_max(1))
        hole = has_gap[s] & ((u - gap_at[s]).abs() * dur[s, None] < gap_w[s] / 2)
        return torch.exp(c), torch.exp(e) * soft * torch.where(hole, 0.05, 1.0)

    amp0 = (rho / LOOK).sqrt()
    clock = torch.arange(samples, device=dev)[None] / SR
    for a in range(0, n, 64):                                         # bounded memory
        s = slice(a, min(n, a + 64))
        f, e = at(clock, s)
        phase = 2 * math.pi * torch.cumsum(f.double(), 1).div(SR) + phi0[s, None]
        total = torch.zeros_like(e)
        for h in range(harmonics):
            on = (h + 1) * f < 0.47 * SR
            total += level[s, h, None] * on * torch.sin((h + 1) * phase).float()
        wave.index_add_(0, crop[s], total * e * amp0[s, None])

    tf = torch.arange(frames, device=dev) * HOP / SR
    f, e = at(tf[None])
    f2, _ = at(tf[None] + 0.002)
    rate = (f2 - f) / 0.002
    k = torch.arange(BINS, device=dev)
    looks = HOP / SR * 97.0                                           # independent looks per frame
    for h in range(harmonics):
        power = rho[:, None] * (level[:, h, None] * e) ** 2           # expected look SNR on this line
        gain = (power - torch.log1p(power)) * looks
        evidence = gain.sum(1)                                        # nats available on this line
        active = e > 0.04
        line = (h + 1) * f / DF - B0
        ok = active & (line > -1) & (line < BINS) & (level[:, h, None] > 0)
        v, tt = torch.nonzero(ok, as_tuple=True)
        if not len(v):
            continue
        sure = evidence[v] > 14
        hidden = (evidence[v] > 2.5) & ~sure
        reach = (h + 1) * rate[v, tt].abs() * HOP / SR / DF / 2       # a steep line crosses several bins per frame
        for d in range(-8, 9):
            kk = (line[v, tt].round().long() + d)
            near = torch.exp(-0.5 * (((kk - line[v, tt]).abs() - reach).clamp_min(0) / 0.75) ** 2)
            good = (kk >= 0) & (kk < BINS) & (near > 0.02)
            put = lambda m, val: m.index_put_((crop[v][good], kk[good], tt[good]), val[good])
            for m, flag in ((ridge, sure), (vague, hidden)):
                old = m[crop[v][good], kk[good], tt[good]]
                new = torch.maximum(old, (near * flag)[good])
                m.index_put_((crop[v][good], kk[good], tt[good]), new)
            if good.any():
                put(slope, ((h + 1) * rate[v, tt] / 50000.0).clamp(-2, 2))
                put(order, torch.full_like(v, h + 1).to(torch.uint8))
    return wave, ridge, vague, slope, order


def distractors(batch, samples, g):
    """Bubbles, band-limited bursts and steady lines. None of these is a voice."""
    dev = g.device
    out = torch.zeros(batch, samples, device=dev)
    t = torch.arange(4800, device=dev) / SR
    # damped tones, singly and in showers
    m = int(batch * 14)
    crop = torch.randint(batch, (m,), device=dev, generator=g)
    shower = torch.rand(batch, device=dev, generator=g) < 0.4
    keep = shower[crop] | (torch.rand(m, device=dev, generator=g) < 0.15)
    crop = crop[keep]
    m = len(crop)
    if m:
        f = _logu(m, 600.0, 9000.0, g)[:, None]
        q = _logu(m, 4.0, 45.0, g)[:, None]
        rise = _u(m, -0.02, 0.10, g)[:, None]
        amp = (10 ** (_u(m, 0, 24, g) / 10) / LOOK).sqrt()[:, None] * 2
        phase = 2 * math.pi * f * (t + rise * t ** 2 / 0.02)
        tone = amp * torch.sin(phase) * torch.exp(-math.pi * f / q * t) * (1 - torch.exp(-t * 6000))
        at = torch.randint(samples - 4800, (m,), device=dev, generator=g)
        flat = (crop * samples + at)[:, None] + torch.arange(4800, device=dev)
        out.view(-1).index_add_(0, flat.reshape(-1), tone.reshape(-1))
    # band-limited noise bursts
    b = batch
    spec = torch.fft.rfft(torch.randn(b, samples, device=dev, generator=g))
    fr = torch.arange(spec.shape[1], device=dev) * SR / samples
    centre = _logu(b, 700.0, 9000.0, g)[:, None]
    width = _logu(b, 150.0, 2500.0, g)[:, None]
    burst = torch.fft.irfft(spec * torch.exp(-0.5 * ((fr - centre) / width) ** 2), samples)
    burst = burst / burst.std(1, keepdim=True)
    ts = torch.arange(samples, device=dev) / SR
    env = torch.zeros(b, samples, device=dev)
    for _ in range(3):
        c = _u(b, 0, samples / SR, g)[:, None]
        w = _logu(b, 0.005, 0.25, g)[:, None]
        env += torch.exp(-0.5 * ((ts - c) / w) ** 2) * (torch.rand(b, 1, device=dev, generator=g) < 0.4)
    share = (width * 2.5 / 24000).clamp_max(1).sqrt()                 # band level in noise units
    out += burst * env * share * 10 ** (_u(b, 0, 18, g)[:, None] / 20)
    # steady lines through the whole crop
    on = torch.rand(b, 1, device=dev, generator=g) < 0.12
    f = _logu(b, 600.0, 9000.0, g)[:, None]
    drift = _u(b, -8, 8, g)[:, None]
    amp = (10 ** (_u(b, 0, 14, g) / 10) / LOOK).sqrt()[:, None]
    return out + on * amp * torch.sin(2 * math.pi * (f * ts + 0.5 * drift * ts ** 2))


def scramble(x, g):
    """Random sign flips destroy phase coherence and keep |x|. Returns a mix of scrambled and untouched rows."""
    period = _logu(len(x), 0.0004, 0.002, g)[:, None]
    flips = torch.rand(x.shape, device=x.device, generator=g) < 1 / (period * SR)
    y = x * (1 - 2 * (flips.cumsum(1) % 2).to(x.dtype))
    which = torch.rand(len(x), 1, device=x.device, generator=g) < 0.4
    return torch.where(which, y, x)


def make(noise, prior, g):
    """noise [batch, samples] whitened. Returns the mixture and the truth maps."""
    wave, *truth = voices(len(noise), noise.shape[1], prior, g)
    x = scramble(noise, g) + channel(wave, g)
    x = x + distractors(len(noise), noise.shape[1], g) * (torch.rand(len(noise), 1, device=g.device, generator=g) < 0.6)
    return x, truth
