"""Ride each instantaneous frequency and measure its amplitude relative to sidebands."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
from scipy.fft import fft

from lines import load_lines
from listen import SR, OUT, ROOT, digest, save

WIN = 1024
HOP = 256
TAPER = np.hanning(WIN+1)[:-1].astype(np.float32)


def track(audio, event):
    frames = np.arange(event["frame"][0], event["frame"][-1]+1)
    start = int(frames[0])*HOP - WIN//2
    end = int(frames[-1])*HOP + WIN//2
    first, last = max(0, start), min(audio.frames, end)
    audio.seek(first)
    x = np.pad(audio.read(last-first, dtype="float32"), (first-start, end-last))
    freq = np.interp(np.arange(len(x)) + start, event["frame"].astype(np.int64)*HOP, event["freq"])
    phase = (2*np.pi/SR)*np.cumsum(freq)
    z = x*np.exp(-1j*phase).astype(np.complex64)
    windows = np.lib.stride_tricks.sliding_window_view(z, WIN)[::HOP]
    spec = fft(windows*TAPER, workers=1)
    power = np.abs(spec)**2
    noise = np.median(power[:, np.r_[-12:-4, 5:13]], axis=1)
    main = power[:, 0] + .5 * (power[:, 1] + power[:, -1])
    # Concentration and an amplitude channel with limited sensitivity to snaps.
    snr = 10*np.log10((main + 1e-14) / (2*noise + 1e-14))
    level = 10*np.log10(main + 1e-14)
    fraction = np.abs(spec[:, 0])**2 / (main + 1e-14)
    raw = np.column_stack([snr, level, fraction, np.angle(spec[:, 0])])
    assert len(raw) == len(frames) and np.isfinite(raw).all()
    return raw


def record(item):
    key, events = item
    if not events:
        return []
    with sf.SoundFile(ROOT / key) as audio:
        assert audio.samplerate == SR and audio.channels == 1
        return [(event["index"], track(audio, event)) for event in events]


def main():
    blocks = {}
    with ProcessPoolExecutor(5) as pool:
        for values in pool.map(record, load_lines().items()):
            blocks.update(values)
    assert set(blocks) == set(range(11112))
    order = [blocks[i] for i in range(len(blocks))]
    dest = OUT / "envelopes.npz"
    np.savez_compressed(dest, data=np.concatenate(order), offset=np.cumsum([0]+list(map(len, order))))
    save(OUT / "envelopes.json", dict(input=digest(OUT / "lines.npz"), output=digest(dest),
                                     columns=["snr_db", "level_db", "fraction", "phase_rad"]))


if __name__ == "__main__":
    main()
