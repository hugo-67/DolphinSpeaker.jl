"""Twenty calls drawn by the computer, for `marine-sound check`. No recording is involved, so it can be in git."""
import numpy as np
import soundfile as sf

SR, SECONDS = 48000, 40


def tone(pitch, loud):
    """A sound that follows this pitch in Hz, with soft ends."""
    n = len(pitch)
    edge = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 480)
    return loud * np.sin(0.5 * np.pi * edge) * np.sin(2 * np.pi * np.cumsum(pitch) / SR)


def draw():
    """Sound, and the calls in it as (start, end, type)."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SR * SECONDS)
    for at in rng.uniform(0, SECONDS - 0.1, 120):                     # snapping shrimp
        i = int(at * SR)
        x[i:i + 480] += rng.uniform(5, 25) * rng.standard_normal(480) * np.exp(-np.arange(480) / 60)
    calls = []
    for k in range(16):                                               # a run of chirps, then trills
        at, length = 2.0 + 1.15 * k + rng.uniform(-0.1, 0.1), rng.uniform(0.09, 0.15)
        u = np.linspace(-1, 1, int(length * SR))
        calls.append((at, length, "chirp", rng.uniform(3700, 4400) * 2 ** (-0.35 * u ** 2 - 0.22 * u)))
    for k in range(4):
        at, length = 22.0 + 4.2 * k, rng.uniform(1.2, 2.2)
        u = np.linspace(0, 1, int(length * SR))
        calls.append((at, length, "trill", rng.uniform(2800, 3600) * 2 ** (0.35 * u + 0.05 * np.sin(2 * np.pi * (3 * u + rng.uniform())))))
    for at, length, kind, pitch in calls:
        i = int(at * SR)
        x[i:i + len(pitch)] += tone(pitch, 0.75)
    return (0.02 * x).astype(np.float32), [(at, at + length, kind) for at, length, kind, _ in calls]


def write(path):
    x, calls = draw()
    sf.write(path, x, SR, subtype="PCM_16")
    return calls
