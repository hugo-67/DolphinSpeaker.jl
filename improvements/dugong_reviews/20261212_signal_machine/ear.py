"""A small network that hears voices. Its teacher is `dream.make`, never an annotation.

Input: log power of short windows matched to several chirp rates, on whitened
audio weighted against snaps. Output per time-frequency cell: log-odds that a
voice passes through it, the local slope, and which harmonic it is.
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import dream
from voice import instantaneous_level, whiten

SR, WIN, HOP, B0, BINS = dream.SR, dream.WIN, dream.HOP, dream.B0, dream.BINS
RATES = (-40000.0, -20000.0, 0.0, 20000.0, 40000.0)
CHANNELS = len(RATES) + 3
CHUNK = 1872 * HOP                                                   # 9.984 s, the stretch the network hears at once
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def use(name):
    """Compute on "cuda", "mps" (Apple, not tested yet) or "cpu". "auto" takes an NVIDIA card if there is one, and never mps."""
    global DEVICE
    there = dict(auto=True, cpu=True, cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available())
    if not there[name]:
        raise SystemExit(f"--device {name}: PyTorch finds no such device on this computer")
    DEVICE = ("cuda" if there["cuda"] else "cpu") if name == "auto" else name


class Front:
    """Waveform [batch, samples] to features [batch, CHANNELS, BINS, frames]. Frame i is centred on sample i * HOP."""

    def __init__(self, device=None):
        device = device or DEVICE

        def window(n):
            return np.hanning(n + 1)[:-1]
        t = (np.arange(WIN) - WIN / 2) / SR
        bank = [np.exp(-1j * np.pi * r * t ** 2) * window(WIN) for r in RATES]
        self.bank = torch.as_tensor(np.stack(bank), dtype=torch.complex64, device=device)
        self.hann = torch.as_tensor(window(WIN), dtype=torch.float32, device=device)
        short = np.zeros(WIN)
        short[256:768] = window(512)
        self.short = torch.as_tensor(short, dtype=torch.float32, device=device)
        self.long = torch.as_tensor(window(2 * WIN), dtype=torch.float32, device=device)

    @staticmethod
    def _power(frames, window, lo, hi, step=1):
        z = torch.fft.fft(frames * window, dim=-1)[..., lo:hi:step]
        return torch.view_as_real(z).square().sum(-1)

    def __call__(self, x):
        g = torch.stack([instantaneous_level(row, SR) for row in x])
        y, inv = x / g, 1 / g

        def cut(v, n):
            return F.pad(v[:, None], (n // 2, n // 2), mode="reflect")[:, 0].unfold(1, n, HOP)

        fy, fi, fx = cut(y, WIN), cut(inv, WIN), cut(x, WIN)
        hann2 = self.hann.square()
        norm = (fi * hann2).sum(-1)[..., None]
        lo, hi = B0, B0 + BINS
        out = [self._power(fy, w, lo, hi) / norm for w in self.bank]
        out.append(self._power(fy, self.short, lo, hi) / (fi * self.short.square()).sum(-1)[..., None])
        ly, li = cut(y, 2 * WIN), cut(inv, 2 * WIN)
        p = self._power(ly, self.long, 2 * lo - 1, 2 * hi) / (li * self.long.square()).sum(-1)[..., None]
        out.append(torch.maximum(p[..., :-1:2], p[..., 1::2]))
        out.append(self._power(fx, self.hann, lo, hi) / hann2.sum())
        return torch.log(torch.stack(out, 1) + 0.05).transpose(2, 3)


class Block(nn.Module):
    def __init__(self, a, b, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=(1, dilation), dilation=(1, dilation), bias=False), nn.BatchNorm2d(b), nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1, bias=False)

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class Ear(nn.Module):
    def __init__(self, width=(32, 48, 80, 128, 160), orders=5):
        super().__init__()
        self.inp = Block(CHANNELS, width[0])
        self.down = nn.ModuleList(Block(a, b) for a, b in zip(width[:-1], width[1:]))
        self.mid = nn.Sequential(Block(width[-1], width[-1], 2), Block(width[-1], width[-1], 4), Block(width[-1], width[-1], 8))
        self.up = nn.ModuleList(Block(a + b, b) for a, b in zip(width[:0:-1], width[-2::-1]))
        self.head = nn.Conv2d(width[0], 2 + orders, 1)
        nn.init.constant_(self.head.bias, 0)
        with torch.no_grad():
            self.head.bias[0] = -5.0

    def forward(self, x):
        x = self.inp(x / 2)
        keep = []
        for d in self.down:
            keep.append(x)
            x = d(F.max_pool2d(x, 2))
        x = self.mid(x)
        for u, k in zip(self.up, keep[::-1]):
            x = u(torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), k), 1))
        return self.head(x)


@torch.no_grad()
def listen(net, front, x, margin=1.0, batch=12):
    """Voice log-odds [frames, BINS], slope and harmonic order for one whitened recording."""
    core = CHUNK // HOP
    side = int(round(margin * SR / HOP / 16)) * 16
    frames = len(x) // HOP + 1
    span = core + 2 * side
    pad = F.pad(x, (side * HOP, (span + side) * HOP))
    logit = torch.empty(frames, BINS, dtype=torch.float16, device=x.device)
    slope = torch.empty_like(logit)
    order = torch.empty(frames, BINS, dtype=torch.uint8, device=x.device)
    starts = list(range(0, frames, core))
    for a in range(0, len(starts), batch):
        group = starts[a:a + batch]
        chunk = torch.stack([pad[s * HOP:(s + span) * HOP] for s in group])
        with torch.autocast(x.device.type, torch.float16, enabled=x.device.type == "cuda"):
            y = net(front(chunk)[..., :span].float())
        y = y[..., side:side + core].float()
        for i, s in enumerate(group):
            n = min(core, frames - s)
            logit[s:s + n] = y[i, 0, :, :n].T
            slope[s:s + n] = y[i, 1, :, :n].T
            order[s:s + n] = y[i, 2:, :, :n].argmax(0).T.to(torch.uint8) + 1
    return logit, slope, order


def whitened(x, device=None):
    return whiten(torch.as_tensor(np.ascontiguousarray(x), device=device or DEVICE, dtype=torch.float32), SR, highpass=300.0)


def load(path, device=None):
    device = device or DEVICE
    state = torch.load(path, map_location=device, weights_only=True)
    net = Ear(width=tuple(state["args"].get("width", (32, 48, 80, 128, 160)))).to(device)
    net.load_state_dict(state["ema"])
    return net.eval()
