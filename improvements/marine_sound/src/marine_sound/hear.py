"""Listen to recordings: every line that sounds like a voice, with all that is measured about it.

The computer is kept busy. While the network hears one recording, all cores read the next ones. How much is worked on at once follows from the memory that is
free, and a full graphics card makes it slower but leaves nothing out.
"""
from concurrent.futures import ThreadPoolExecutor
from math import gcd
import os

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from . import beside, calls, computer, decode, describe, ear, near
from .sound import BINS, HOP, SR, instantaneous_level

STEP = ear.CHUNK / SR                                                # pieces of long files start on the network's own grid
MARGIN = 2 * STEP                                                    # shared by neighbouring pieces, about 20 s
HOUR, FEWEST = 60, 5                                                 # minutes in one piece, at most and at least
BLOCK = 10                                                           # seconds of sound that one core reads at a time
OWN = len(describe.NAMES)


def fetch(path, a, b):
    """Read this share of a file from front to back, so that the system keeps it in memory. A hard disk gets many times slower if all cores ask it for different places."""
    with open(path, "rb", buffering=0) as f:
        size, some = os.fstat(f.fileno()).st_size, bytearray(2 ** 23)
        f.seek(int(a * size))
        left = int((b - a) * size) + len(some)
        while left > 0 and (n := f.readinto(some)):
            left -= n


def read(path, first, n, channel=1, pool=None):
    """n samples of a recording, from sample `first` on, at 48 kHz. With a pool every core takes a block. If the file ends early, there is less."""
    with sf.SoundFile(path) as f:
        sr, total = f.samplerate, f.frames
    g = gcd(sr, SR)
    up, down = SR // g, sr // g

    def take(a, b):
        """Samples a to b at 48 kHz."""
        with sf.SoundFile(path) as f:
            f.seek(first + a)
            x = f.read(b - a, dtype="float32", always_2d=True)[:, channel - 1]
        return len(x) == b - a, x if up == down else resample_poly(x, up, down).astype(np.float32, copy=False)

    one = max(1, round(BLOCK * sr / down)) * down
    if pool and n > one:
        around = (10 * max(up, down) // up // down + 2) * down       # as far as the filter reaches
        out = np.empty(-(-n * up // down), np.float32)

        def block(a):
            b, lo = min(a + one, n), max(0, a - around)
            whole, x = take(lo, min(n, b + around))
            k, end = a * up // down, -(-b * up // down)
            if whole:
                out[k:end] = x[k - lo * up // down:end - lo * up // down]
            return whole

        fetch(path, first / total, (first + n) / total)
        try:
            if all(pool.map(block, range(0, n, one))):
                return out
        except sf.LibsndfileError:                                   # damaged. In one go it may still give a part
            pass
    return take(0, n)[1]


def pieces(path, channel=1, minutes=HOUR, pool=None):
    """A recording at 48 kHz in pieces: (offset in s, sound, first and last second this piece answers for)."""
    with sf.SoundFile(path) as f:
        sr, total, channels = f.samplerate, f.frames, f.channels
    if not 0 < total < 2 ** 62:
        raise ValueError("no readable sound. The file is empty or was cut off while recording")
    if channel > channels:
        raise ValueError(f"{path.name} has {channels} channel(s), channel {channel} was asked for")
    core = max(6, round(minutes * 60 / STEP)) * STEP
    want, at, last = round((core + 2 * MARGIN) * sr), 0, False
    while not last:
        first = round(at * core * sr)
        n = min(want, total - first)
        x = read(path, first, n, channel, pool)
        last = n < want or len(x) < n * SR // sr
        if len(x) >= SR:
            yield at * core, x, (at * core + MARGIN if at else 0), (np.inf if last else (at + 1) * core + MARGIN)
        at += 1


def voices(net, front, w, batch=4):
    """Every voice in one whitened sound, and a row of numbers for each: its own measurements, and what sounds beside it."""
    ev = calls.group(decode.decode(decode.ridges(*ear.listen(net, front, w, batch)), len(w) // HOP + 1, floor=3.0))
    if not ev:
        return ev, np.zeros((0, OWN + len(beside.NAMES)), np.float32)
    level = instantaneous_level(w, SR)
    return ev, np.concatenate((np.stack([describe.features(e, v) for e, v in zip(ev, describe.ride(w, level, ev))]), beside.measure(w, level, ev)), 1)


def card_need(samples, batch):
    """GB of graphics memory for a sound of this length: whitening it, or hearing `batch` pieces of 10 s of it at a time."""
    return 0.3 + max(16 * samples / 2 ** 30, (4.4 + 5 * BINS / HOP) * samples / 2 ** 30 + 0.75 * batch * BINS / 288)


def card_room():
    """GB that this program can still take on the graphics card, with what it holds but does not use."""
    try:
        return (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30
    except RuntimeError:                                             # not even room to start
        return 0.0


def longest():
    """Minutes of sound to work on at once: an hour, or as much as there is memory for."""
    room = card_room() if ear.DEVICE == "cuda" else 0.0
    card = room > card_need(0, 1)
    fits = computer.SHARE * computer.free() / (0.045 if card else 0.09)                    # GB for each minute: three pieces of sound, on a processor also all maps
    if card:
        fits = min(fits, next((m for m in range(HOUR, FEWEST, -5) if card_need((60 * m + 2 * MARGIN) * SR, 1) < room), FEWEST))
    return float(np.clip(fits, FEWEST, HOUR))


class Hearing:
    """The ear on this computer: on the graphics card as long as that has room, with less at a time if it must be, and else on the processor."""

    def __init__(self, file):
        self.file, self.ready = file, {}

    def ways(self, samples):
        """Where to work, and how many pieces of 10 s together. The best first."""
        if ear.DEVICE != "cpu":
            room = card_room() if ear.DEVICE == "cuda" else np.inf
            yield from ((ear.DEVICE, batch) for batch in (4, 1) if card_need(samples, batch) < room)
        yield "cpu", 1

    def __call__(self, make, samples):
        """`voices` in the whitened sound that make(device) gives."""
        reason = "it is full"
        for device, batch in self.ways(samples):
            if device == "cpu" != ear.DEVICE:
                print(f"  not possible on the graphics card, {reason}. This part is heard on the processor, which takes longer", flush=True)
            try:
                if device not in self.ready:
                    self.ready[device] = ear.load(self.file, device), ear.Front(device)
                return voices(*self.ready[device], make(device), batch)
            except RuntimeError as e:                                # its libraries have many words for a lack of memory
                if device == "cpu":
                    raise
                reason = (str(e) or repr(e)).split(".")[0]
            if device == "cuda":
                torch.cuda.empty_cache()


def sounds(files, channel, minutes, pool):
    """(file, piece) for all pieces of all files in order, and (file, None) after the last one of each. An error comes instead of what could not be read."""
    for p in files:
        try:
            for piece in pieces(p, channel, minutes, pool):
                yield p, piece
            yield p, None
        except Exception as e:
            yield p, e


def joined(parts):
    """All voices of one recording as plain arrays: when, their pitch over time, their measurements. Also its length in seconds. parts: (offset, seconds, events, rows).

    Voice i owns frame[at[i]:at[i + 1]] and freq[at[i]:at[i + 1]].
    """
    events = [dict(start=offset + e["start"], end=offset + e["end"], low=e["low"], high=e["high"]) for offset, _, ev, _ in parts for e in ev]
    frame = [e["frame"] + round(offset * SR / HOP) for offset, _, ev, _ in parts for e in ev]
    freq = [e["freq"] for _, _, ev, _ in parts for e in ev]
    x = np.concatenate([np.zeros((0, OWN + len(beside.NAMES)), np.float32), *(rows for *_, rows in parts)])
    return dict({k: np.array([e[k] for e in events]) for k in ("start", "end", "low", "high")}, at=np.cumsum([0, *map(len, frame)]),
                frame=np.concatenate([np.zeros(0, np.int64), *frame]), freq=np.concatenate([np.zeros(0, np.float32), *freq]),
                beside=x[:, OWN:], x=x[:, :OWN], near=near.setting(events, x[:, :OWN]), seconds=max((offset + seconds for offset, seconds, *_ in parts), default=0.0))


def recordings(files, ear_file, channel=1, minutes=None):
    """What is heard in each recording, in this order: arrays as from `joined`, or the error that came instead."""
    hearing, parts = Hearing(ear_file), []
    with ThreadPoolExecutor(computer.cores()) as pool:
        for p, piece in computer.ahead(sounds(files, channel, minutes or longest(), pool)):
            if piece is None or isinstance(piece, Exception):
                yield piece or (joined(parts) if isinstance(parts, list) else parts)
                parts = []
            elif isinstance(parts, list):
                offset, x, lo, hi = piece
                try:
                    ev, rows = hearing(lambda device: ear.whitened(x, device), len(x))
                    own = [i for i, e in enumerate(ev) if lo <= offset + (e["start"] + e["end"]) / 2 < hi]
                    parts.append((offset, len(x) / SR, [ev[i] for i in own], rows[own]))
                except Exception as e:                               # the other recordings go on
                    parts = e
