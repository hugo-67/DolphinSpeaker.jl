"""Reads any stretch of a recording: several .wav, .flac or .mat files as if they were one."""

import os
import threading
import zlib
from dataclasses import dataclass

import h5py
import numpy as np
import soundfile

from .recordings import extension, second_half

MAT_RATE = 500_000                  # the NI recorder's rate, for .mat files that do not store it
HDF5 = threading.RLock()            # the HDF5 library fails now and then when several threads use it at once


@dataclass
class Chunks:
    """Where the compressed pieces of a .mat file lie. The recorder writes thousands of small ones, each with all channels.
    With this they are read and unpacked without the HDF5 library, by all threads side by side."""
    shape: tuple                    # channels, samples
    dtype: np.dtype
    offsets: np.ndarray
    sizes: np.ndarray


class Unreadable(Exception):
    pass


@dataclass
class Part:
    """One file on the disk. Both halves of a .mat recording are parts of the same recorder file."""
    path: str
    frames: int
    channels: int
    rate: int
    recorder_file: int              # which file of the recording this belongs to
    size: int
    chunks: Chunks | None = None    # of a .mat file with the usual layout; found when it is first read (see mat_chunks)
    indexed: bool = False

    @property
    def is_mat(self):
        return extension(self.path) == ".mat"


class Sound:
    """A recording as one array of samples x hydrophones, read piece by piece. Safe to use from several threads."""

    def __init__(self, files):
        self.parts = []
        for i, path in enumerate(files):
            self.parts.append(_part(path, i))
            half = second_half(path)
            if half:
                try:
                    self.parts.append(_part(half, i))
                except Unreadable:
                    pass                                        # as the runner: the first half is still good
        first = self.parts[0]
        if any((p.rate, p.channels) != (first.rate, first.channels) for p in self.parts):
            raise Unreadable("its files have different sample rates or channel counts")
        if first.rate % 4000 or first.rate < 48_000:
            raise Unreadable(f"a sample rate of {first.rate} Hz is not supported")
        self.rate, self.channels = first.rate, first.channels
        # a GoPro rig's recorder has 5 channels, a mix on 1 and 2; the old device has 4, its sync tone on 4
        self.hydrophones = slice(2, 5) if first.channels >= 5 else slice(0, min(3, first.channels))
        self.starts = np.cumsum([0] + [p.frames for p in self.parts]).tolist()
        self.frames = self.starts[-1]
        self.seconds = self.frames / self.rate
        self.file_starts = [next(s for p, s in zip(self.parts, self.starts) if p.recorder_file == i) / self.rate
                            for i in range(len(files))]
        self.file_seconds = [sum(p.frames for p in self.parts if p.recorder_file == i) / self.rate
                             for i in range(len(files))]

    def read(self, a, b):
        """Samples a..b (cut to the recording) of the hydrophones, float32."""
        a, b = max(0, a), min(self.frames, b)
        out = [_read(p, max(a, s) - s, min(b, s + p.frames) - s, self.hydrophones)
               for p, s in zip(self.parts, self.starts) if s < b and s + p.frames > a]
        width = self.hydrophones.stop - self.hydrophones.start
        return np.concatenate(out) if out else np.zeros((0, width), np.float32)

    def seconds_read(self, t0, t1):
        return self.read(int(t0 * self.rate), int(t1 * self.rate))


def _part(path, i):
    try:
        size = os.path.getsize(path)
        if extension(path) == ".mat":
            with HDF5, h5py.File(path, "r") as h:
                shape = h["data"].shape
                rate = int(round(float(np.ravel(h["fs"][()])[0]))) if "fs" in h else MAT_RATE
                frames, channels = max(shape), min(shape)
        else:
            info = soundfile.info(path)
            frames, channels, rate = info.frames, info.channels, info.samplerate
    except Exception as err:
        raise Unreadable(f"{os.path.basename(path)} cannot be read ({str(err).splitlines()[0]})") from err
    if frames == 0:
        raise Unreadable(f"{os.path.basename(path)} holds no sound")
    return Part(path, frames, channels, rate, i, size)


def mat_chunks(part):
    """The index is scattered over the whole file. A hard disk needs a minute for it, unless the file has just been read from
    start to end and is in the system's file cache; that is why it is not made when the file is opened."""
    with HDF5:
        if not part.indexed:
            with h5py.File(part.path, "r") as h:
                part.chunks = _chunks(h, h["data"])
            part.indexed = True
    return part.chunks


def _chunks(h, d):
    """The Chunks of a data set, or None when it is stored in another way."""
    usual = (d.shape[0] < d.shape[1] and d.chunks and d.chunks[0] == d.shape[0] and d.compression == "gzip"
             and not d.shuffle and not d.fletcher32)
    n = -(-d.shape[1] // d.chunks[1]) if usual else 0
    if not usual or d.id.get_num_chunks() != n:
        return None
    offsets, sizes, masks = np.zeros(n, np.int64), np.zeros(n, np.int64), []

    def note(info):
        k = info.chunk_offset[1] // d.chunks[1]
        offsets[k], sizes[k] = info.byte_offset, info.size
        masks.append(info.filter_mask)

    d.id.chunk_iter(note)
    # MATLAB puts 512 bytes in front of the file; library versions differ in whether the places include them
    _, first = d.id.read_direct_chunk((0, 0))
    with open(h.filename, "rb") as f:
        for shift in (0, h.userblock_size):
            f.seek(offsets[0] + shift)
            if f.read(sizes[0]) == first:
                return None if any(masks) else Chunks(d.chunks, d.dtype, offsets + shift, sizes)
    return None


def _read(part, a, b, hydrophones):
    if part.is_mat:
        return _read_mat(part, a, b, hydrophones)
    with soundfile.SoundFile(part.path) as f:
        f.seek(a)
        x = f.read(b - a, dtype="float32", always_2d=True)
    if len(x) != b - a:
        raise Unreadable(f"{os.path.basename(part.path)} ends early")
    return x[:, hydrophones]


def _read_mat(part, a, b, hydrophones):
    n, out = hydrophones.stop, np.empty((b - a, hydrophones.stop), np.float32)
    c = mat_chunks(part)
    if c is None:
        with HDF5:
            with h5py.File(part.path, "r") as h:
                d = h["data"]
                out[:] = d[:n, a:b].T if d.shape[0] < d.shape[1] else d[a:b, :n]
                del d
        return out
    step = c.shape[1]
    with open(part.path, "rb") as f:
        for k in range(a // step, (b - 1) // step + 1):
            f.seek(c.offsets[k])
            data = f.read(c.sizes[k])
            if len(data) != c.sizes[k]:
                raise Unreadable(f"{os.path.basename(part.path)} ends early")
            x = np.frombuffer(zlib.decompress(data), c.dtype).reshape(c.shape)
            lo, hi = max(a, k * step), min(b, (k + 1) * step)
            out[lo - a:hi - a] = x[:n, lo - k * step:hi - k * step].T
    return out
