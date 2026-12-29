"""The time and frequency grid that everything is measured on, and how the background is made equally loud everywhere.

1. `whiten` divides by a 20 s median spectrum. That removes steady sound.
2. `instantaneous_level` measures the noise at every moment as a median across sub-bands. A snap fills all of them, a tone only one. So
   dividing by it takes weight from snaps and not from tones.

`scramble` destroys every tone and keeps each swell and snap of the same minutes. What is still heard then, noise alone can do.
"""
import math
import os

import torch
import torch.nn.functional as F

SR = 48000
WIN, HOP = 1024, 256
DF, FRAME = SR / WIN, HOP / SR                                       # Hz per bin, seconds per frame
B0, BINS = 12, int(os.environ.get("MARINE_SOUND_BINS", 288))         # 562 Hz to 14.0 kHz. 480 bins reach 23 kHz: a trial, see docs/PLAN.md. A multiple of 16
LOOK = WIN / 6                                                       # power of a unit-amplitude tone in one Hann look, in noise units
LN2 = math.log(2)


def whiten(x, sr, nfft=2048, block=20.0, highpass=0.0, some=16):
    """Divide by a slowly varying median spectrum. White noise leaves with unit variance.

    At least `some` blocks are in the works at a time. The result is the same as for the whole sound at once, with a third of the memory. NVIDIA's library
    computes a few spectra in another way than thousands, so no part may be small.
    """
    hop, w = nfft // 2, torch.hann_window(nfft, device=x.device).sqrt()
    frames = len(x) // hop + 1
    n = max(1, round(frames * hop / sr / block))
    edges = [i * (frames // n) + min(i, frames % n) for i in range(n + 1)]                            # of the blocks
    many = max(1, n // some)
    parts = [edges[i * n // many:(i + 1) * n // many + 1] for i in range(many)]

    def spectra(a, b):
        """Frames a to b. Frame i is centred on sample i * hop, and the ends of the sound are mirrored."""
        lo, hi = (a - 1) * hop, b * hop
        s = F.pad(x[max(0, lo):hi][None], (max(0, -lo), max(0, hi - len(x))), mode="reflect")[0]
        return torch.stft(s, nfft, hop, window=w, return_complex=True, center=False)

    med = []
    for e in parts:
        p = torch.view_as_real(spectra(e[0], e[-1])).square().sum(-1)
        med += [p[:, a - e[0]:b - e[0]].median(dim=1).values for a, b in zip(e[:-1], e[1:])]
    gain = F.interpolate(torch.stack(med, 1)[None], size=frames, mode="linear", align_corners=False)[0]
    gain = gain.div_(LN2 * w.square().sum()).add_(1e-20).rsqrt_()
    gain[:math.ceil(highpass * nfft / sr)] = 0
    y = torch.zeros(frames + 1, hop, device=x.device)                # row i holds the samples before the centre of frame i. Two frames overlap in each
    for a, *_, b in parts:
        s = torch.fft.irfft(spectra(a, b).mul_(gain[:, a:b]).T, nfft) * w
        y[a:b] += s[:, :hop]
        y[a + 1:b + 1] += s[:, hop:]
    y[1:frames] /= w[:hop].square() + w[hop:].square()
    y[frames] /= w[hop:].square()
    return y.view(-1)[hop:hop + len(x)]


def instantaneous_level(x, sr, win=96, hop=24, low=1500.0, high=20000.0, some=400000):
    """Noise power against time from the median across sub-bands, at the audio rate. `some` frames (200 s) are in the works at a time."""
    w = torch.hann_window(win, device=x.device)
    band = slice(math.ceil(low * win / sr), math.floor(high * win / sr) + 1)                          # no mask: for that the processor would have to wait for the card
    frames, half = len(x) // hop + 1, win // 2
    edges = [*range(0, max(1, frames - win), some), frames]          # the last part is never just a few frames, its end has to be mirrored
    g = []
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = a * hop - half, (b - 1) * hop + half
        s = F.pad(x[max(0, lo):hi][None], (max(0, -lo), max(0, hi - len(x))), mode="reflect")[0]
        z = torch.stft(s, win, hop, window=w, return_complex=True, center=False)
        g.append(torch.view_as_real(z[band]).square().sum(-1).median(dim=0).values)
    g = (torch.cat(g) / LN2 / w.square().sum()).clamp_min(0.25)
    out = F.interpolate(g[None, None], size=len(x), mode="linear", align_corners=False)[0, 0]
    out[-(hop // 2):] = g[-1]                                        # in long sounds PyTorch reads beyond the end of g here
    return out


def scramble(x, sr, period=0.0015, seed=0):
    """Random sign flips about every `period` seconds. |x| is untouched, coherence is gone."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    flips = torch.rand(len(x), device=x.device, generator=g) < 1 / (period * sr)
    return x * (1 - 2 * (flips.cumsum(0) % 2).to(x.dtype))
