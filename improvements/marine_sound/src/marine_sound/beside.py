"""What sounds beside a line, at the same moment?

Dugongs and dolphins make single lines, and their harmonics lie a thousand hertz or more apart. Voices of people and grunts of
fish are stacks of many lines, 100 to 600 Hz apart, and splashes are broad. The heard line itself may look like a call in all
three. No annotation is needed to measure what is beside it, and people and fish are rarely heard only once.
"""
import numpy as np
import torch

from . import describe
from .sound import HOP, SR

NAMES, COMPANY = ("comb", "beside"), ("comb60",)                     # of the line itself, and of what is heard within a minute
WINDOW, FRAMES = 3072, 60                                            # 64 ms tell lines 100 Hz apart. At most so many looks at one line
AWAY = np.arange(-1500, 1501, 10.0)                                  # Hz from the line
SPACING = np.arange(90, 661, 5.0)                                    # Hz between the lines of a stack
PLAIN = 1.0                                                          # comb of a sound without a stack, in dB: three in ten marked dugong calls have less
MANY, STACKS = 10, 2.0                                               # sounds in a minute, and their mean comb in dB, from which people talk or fish sing in chorus


@torch.no_grad()
def spectrum(w, level, events, some=64):
    """Mean power beside each heard line, in units of the noise: one row per line, one column per distance in AWAY. level: `instantaneous_level` of w.

    The distance grows and shrinks with the pitch of the line, as it does between harmonics. `some` lines go together, so that a graphics card is not left waiting.
    """
    hann, away, window = torch.hann_window(WINDOW, device=w.device), torch.as_tensor(AWAY, device=w.device, dtype=torch.float32), torch.arange(WINDOW, device=w.device)
    out = []
    for first in range(0, len(events), some):
        looks = []
        for e in events[first:first + some]:
            f, c = describe.contour(e)
            if len(f) > FRAMES:
                q = np.linspace(0, len(f) - 1, FRAMES).round().astype(int)
                f, c = f[q], c[q]
            looks.append((f, c))
        at = torch.as_tensor(np.concatenate([f for f, _ in looks]) * HOP - WINDOW // 2, device=w.device)[:, None] + window
        pitch = torch.as_tensor(np.concatenate([c for _, c in looks]), device=w.device, dtype=torch.float32)[:, None]
        inside = (at >= 0) & (at < len(w))
        at = at.clamp(0, len(w) - 1)
        g = level[at]
        power, noise = torch.fft.rfft(w[at] / g * inside * hann, 2 * WINDOW).abs().square(), (1 / g * hann).square()
        b = 0
        for f, c in looks:                                           # line by line: a card adds up a large table in another order, and late digits would change
            a, b = b, b + len(f)
            p = power[a:b] / noise[a:b].sum(1, keepdim=True)
            k = pitch[a:b] * (1 + away / float(c.mean())) * 2 * WINDOW / SR
            lo = k.floor().long().clamp(0, p.shape[1] - 2)
            u = (k - lo).clamp(0, 1)
            out.append((torch.gather(p, 1, lo) * (1 - u) + torch.gather(p, 1, lo + 1) * u).mean(0))
    return torch.stack(out).cpu().numpy()


def measures(p):
    """comb: how much louder it is one and two spacings away from the line, on both sides, than halfway between, in dB, at the spacing where that is
    largest. The median of the four, so that a second animal does not count as a stack. beside: median level 400 Hz and more away, in dB above the noise."""
    db = 10 * np.log10(np.asarray(p, np.float32) + 0.3)
    at = lambda times, s: db[:, np.searchsorted(AWAY, np.round(np.array(times) * s, -1))]
    comb = [np.median(at([-2, -1, 1, 2], s), 1) - at([-1.5, -0.5, 0.5, 1.5] if s >= 180 else [-1.5, 1.5], s).mean(1) for s in SPACING]
    return np.stack((np.max(comb, 0), 10 * np.log10(np.median(p[:, np.abs(AWAY) >= 400], 1) + 1e-3)), 1).astype(np.float32)


def measure(w, level, events):
    """Both numbers for every line heard in the whitened sound w, one row per line."""
    return measures(spectrum(w, level, events)) if events else np.zeros((0, len(NAMES)), np.float32)


def company(comb, start, end, only=None):
    """comb60: mean comb of what is heard within a minute of each sound, as if three more sounds without a stack were there. So a few sounds prove little.

    only: measure just these sounds, among all.
    """
    t = (start + end) / 2
    order = np.argsort(t, kind="stable")
    ts, total = t[order], np.concatenate(([0.0], np.cumsum(comb[order], dtype=float)))
    c, own = (t, comb) if only is None else (t[only], comb[only])
    a, b = np.searchsorted(ts, c - 60, "right"), np.searchsorted(ts, c + 60, "left")
    return ((3 * PLAIN + total[b] - total[a] - own) / (2 + b - a))[:, None].astype(np.float32)


def crowds(comb, start, end):
    """The minutes (0, 1, ...) in which people talk or fish sing in chorus: many sounds, and stacks of lines beside most of them.

    At the dugong site these are the minutes in which people handled the recorder, and one minute in a thousand besides.
    """
    minute = ((start + end) / 2 // 60).astype(int)
    return [int(m) for m in np.unique(minute) if (minute == m).sum() >= MANY and comb[minute == m].mean() >= STACKS]
