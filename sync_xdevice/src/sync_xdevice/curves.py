"""Loudness curves: what the rigs are compared by. Four frequency bands, 1000 values per second, all hydrophones added up."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

RATE = 1000                                                                        # values per second
BANDS = ((2000, 4000), (4000, 8000), (8000, 14000), (14000, 24000))                # Hz; these link the rigs best (tested)
BATCH = 1000                                                                       # windows at a time, to stay in the cache


def count(frames, rate):
    """Number of values of a recording: 3 ms windows, one every millisecond."""
    hop = rate // RATE
    return max(0, (frames - 3 * hop) // hop + 1)


def loudness(x, rate):
    """Curves (bands x values, log10) of a piece of sound (samples x hydrophones)."""
    hop = rate // RATE
    size, n = 3 * hop, count(len(x), rate)
    window, freq = np.hanning(size).astype(np.float32), np.arange(size // 2 + 1) * rate / size
    bins = [slice(*np.searchsorted(freq, band)) for band in BANDS]
    x = np.ascontiguousarray((x - x.mean(0)).T)
    out = np.empty((len(BANDS), n), np.float32)
    for a in range(0, n, BATCH):
        b = min(n, a + BATCH)
        power = 0
        for channel in x:
            s = rfft(sliding_window_view(channel[a * hop:(b - 1) * hop + size], size)[::hop] * window, axis=1)
            power = power + s.real ** 2 + s.imag ** 2
        for k, band in enumerate(bins):
            out[k, a:b] = np.log10(power[:, band].sum(1) + 1e-20)
    return out
