"""Label-independent description of every 100 ms on the original sample clock."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"
ARCHIVE = HERE.parents[1] / "dugong_contour_verifier_20261203/artifacts"
ROOT = Path("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
SR = 48000
WIN = 480
HOP = 240
FRAMES = 20
TILE = FRAMES * HOP
CHUNK = 300
WINDOW = np.hanning(WIN + 1)[:-1].astype(np.float32)
FREQUENCIES = np.arange(4, 180) * 100
BANDS = np.array([4, 8, 13, 19, 26, 34, 44, 57, 74, 96, 125, 155, 180]) - 4
NAMES = ("frequency_hz", "peak_db", "ridge_db", "occupied", "broad_db", "broad_peak_db",
         "attack_db", "decay_db", "curvature_hz", "sweep_hz", "rough_hz", "spread_hz",
         "concentration", "phase_lock", "persistence", "offset")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def cache_path(key):
    return CACHE / "words" / (key + ".npy")


def describe(pcm):
    """A sample of the dominant local motion plus broad, simultaneous activity."""
    n = len(pcm) // TILE
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(pcm, WIN // 2), WIN)[::HOP][:-1]
    z = rfft(frames * WINDOW, workers=1)[:, 4:180]
    power = z.real ** 2 + z.imag ** 2
    # Fixed 30 s background includes all sound sources. There is no event trigger.
    floor = np.median(power[::5], axis=0) + 1e-14
    db = 10 * np.log10(1e-12 + power / floor)
    broad = np.median(db[:, ::3], axis=1)
    local = (db - broad[:, None]).clip(-10, 40)
    # Reward a ridge that outlasts a single frame. Locate its strongest short piece.
    smoothed = uniform_filter1d(local, 3, axis=0)
    best = smoothed.reshape(n, -1).argmax(axis=1)
    peak_t, peak_f = np.divmod(best, len(FREQUENCIES))
    row = np.arange(n)[:, None] * FRAMES + np.arange(FRAMES)
    nearby = (peak_f[:, None] + np.arange(-11, 12)).clip(0, len(FREQUENCIES)-1)
    patch = local[row[:, :, None], nearby[:, None, :]]
    trace = patch.argmax(axis=2)
    strength = patch.max(axis=2)
    freq = np.take_along_axis(nearby, trace, axis=1)
    # Short-term stability of phase advance in three adjacent 5 ms hops at a fixed bin.
    middle = freq[:, 1:-1]
    phase = z[row[:, 2:], middle] * z[row[:, :-2], middle] * np.conj(z[row[:, 1:-1], middle]) ** 2
    coherence = phase.real / (np.abs(phase) + 1e-30)
    weight = (strength[:, 1:-1] - 8).clip(0, 16)
    lock = (weight * coherence).sum(1) / (weight.sum(1) + 1e-6)
    direction = np.diff(freq, axis=1)
    broad = broad.reshape(n, FRAMES)
    center = freq[:, 7:13].mean(1)
    before, after = freq[:, :6].mean(1), freq[:, -6:].mean(1)
    compact = np.column_stack([
        FREQUENCIES[peak_f], strength.max(1), strength.mean(1), (strength > 12).mean(1),
        broad.mean(1), broad.max(1), strength[:, 6:14].mean(1)-strength[:, :5].mean(1),
        strength[:, 6:14].mean(1)-strength[:, -5:].mean(1), 100 * (center - (before+after)/2),
        100 * (after-before), 100 * np.abs(direction).mean(1), 100 * freq.std(1),
        (patch > 10).mean((1, 2)), lock, (abs(direction) <= 1).mean(1), peak_t / FRAMES])
    # Keep 10 time steps by 11 offsets, plus the levels in twelve physical bands.
    image = patch[:, :, :22].reshape(n, 10, 2, 11, 2).mean((2, 4))
    bands = np.column_stack([local[:, a:b].mean(1).reshape(n, FRAMES).mean(1)
                             for a, b in zip(BANDS, BANDS[1:])])
    return np.column_stack([compact, bands, image.reshape(n, -1)]).astype(np.float16)


def listen(job):
    key, record, root, source = job
    path = cache_path(key)
    path.parent.mkdir(exist_ok=True, parents=True)
    info = path.with_suffix(".json")
    request = dict(audio=record, code=source)
    if info.exists() and path.exists() and read(info) == dict(request, array=digest(path)):
        return read(info)
    count = record["frames"]
    tiles = (count + TILE - 1) // TILE
    tmp = path.with_suffix(".tmp.npy")
    output = np.lib.format.open_memmap(tmp, mode="w+", shape=(tiles, len(NAMES) + 122), dtype=np.float16)
    if count:
        with sf.SoundFile(root / key) as audio:
            assert (audio.samplerate, audio.channels, audio.frames) == (SR, 1, count)
            for a in range(0, tiles, CHUNK):
                n = min(CHUNK, tiles-a)
                x = audio.read(n * TILE, dtype="float32")
                assert len(x) == min(n*TILE, count-a*TILE)
                block = describe(np.pad(x, (0, n*TILE-len(x))))
                assert np.isfinite(block).all()
                output[a:a+n] = block
    output.flush()
    del output
    tmp.replace(path)
    save(info, dict(request, array=digest(path)))
    return read(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    inventory = read(ARCHIVE / "inventory.json")["recordings"]
    source = digest(Path(__file__))
    jobs = [(k, v, args.root, source) for k, v in sorted(inventory.items())]
    start = time.monotonic()
    receipts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (job, evidence) in enumerate(zip(jobs, pool.map(listen, jobs), strict=True), 1):
            receipts[job[0]] = evidence
            if index % 10 == 0 or index == 1:
                print(index, job[0], round(time.monotonic() - start, 1), flush=True)
    save(OUT / "exposure.json", dict(files=receipts, window=WIN, hop=HOP, tile=TILE, features=NAMES))


if __name__ == "__main__":
    main()
