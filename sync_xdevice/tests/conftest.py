"""An invented session: every rig hears the same bursts of noise, each with its own start, speed and background noise."""

import os
import stat
from pathlib import Path

import h5py
import numpy as np
import pytest
import soundfile

RATE = 96_000
F0 = 17_600.0                                       # pitch of the invented lighter


class World:
    """What happens around the rigs, in seconds on rig A's clock."""

    def __init__(self, seed=1, seconds=130.0):
        rng = np.random.default_rng(seed)
        self.times = np.sort(rng.uniform(-20, seconds + 20, int(6 * (seconds + 40))))
        self.sounds = [rng.normal(size=int(RATE * rng.uniform(0.004, 0.05))) * rng.uniform(0.2, 1.0) for _ in self.times]

    def heard(self, start, seconds, drift=0.0, channels=3, noise=0.03, seed=0, press=None, tone=0.0, hum=0.0):
        """What a recorder writes that starts at `start` and whose clock is `drift` ppm slow. press = (t0, t1)."""
        n = int(seconds * RATE)
        k = 1 + drift * 1e-6
        x = np.zeros(n)
        for t, s in zip(self.times, self.sounds):
            i = int(round((t - start) / k * RATE))
            a, b = max(0, i), min(n, i + len(s))
            if a < b:
                x[a:b] += s[a - i:b - i]
        t = np.arange(n) / RATE
        if press and tone:
            r0, r1 = ((p - start) / k for p in press)
            on = (t >= r0) & (t < r1)
            clock = start + k * t[on]
            x[on] += tone * (np.sin(2 * np.pi * 2 * F0 * clock) + 0.3 * np.sin(2 * np.pi * F0 * clock))
        if hum:
            x += hum * np.sin(2 * np.pi * (2 * F0 - 150) * t)
        rng = np.random.default_rng(100 + seed)
        return 0.2 * (x[:, None] * [1.0, 0.8, 0.9, 0.0][:channels] + noise * rng.normal(size=(n, channels)))


def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, x, RATE, subtype="PCM_16")


def write_mat(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.create_dataset("data", data=x.T.astype("f4"), chunks=(x.shape[1], 8192), compression="gzip", compression_opts=1)
        h["fs"] = np.array([[float(RATE)]])


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


START_B, PRESS = -3.2, (12.0, 13.2)
OLD = {"20261214_15.00.00_log": 5.0, "20261214_15.01.03_log": 68.3, "20261214_15.02.06_log": 131.0}


@pytest.fixture(scope="session")
def session(tmp_path_factory):
    """New_device/A (two files), New_device/B, Old_device (.flac; .mat halves with a .flac copy; an 8 s leftover that hears
    nothing of the others) and a tap test. The folder is write-protected."""
    root = tmp_path_factory.mktemp("data") / "03. 16_12_2026, test"
    world = World()
    a = world.heard(0.0, 130, press=PRESS, tone=0.4, seed=1)
    cut = int(61.2345 * RATE)
    write_wav(root / "New_device/A/261216_001_0001.WAV", a[:cut])
    write_wav(root / "New_device/A/261216_001_0002.WAV", a[cut:])
    touch(root / "New_device/A/GH010001.MP4")
    write_wav(root / "New_device/B/261216_001_0001.WAV", world.heard(START_B, 130, press=PRESS, tone=0.3, seed=2))
    touch(root / "New_device/B/GH010002.MP4")
    first, second, third = OLD
    write_wav(root / f"Old_device/{first}.flac",
              world.heard(OLD[first], 62, channels=4, press=PRESS, tone=0.05, hum=0.05, seed=3))
    x = world.heard(OLD[second], 62, channels=4, seed=4)
    write_mat(root / f"Old_device/{second}._1.mat", x[:3_000_000])
    write_mat(root / f"Old_device/{second}._2.mat", x[3_000_000:])
    write_wav(root / f"Old_device/{second}.flac", x)
    write_wav(root / f"Old_device/{third}.flac", World(seed=9).heard(0.0, 8, channels=4, seed=5))
    for name in OLD:
        touch(root / f"Old_device/{name}.mkv")
    write_wav(root / "Old_device/UW_taptest/20261214_14.50.00_log.flac", x[:RATE])
    touch(root / "Old_device/UW_taptest/20261214_14.50.00_log.mkv")
    protect(root, False)
    yield root
    protect(root, True)


def protect(root, writable):
    for path in [Path(root), *Path(root).rglob("*")]:
        mode = path.stat().st_mode
        os.chmod(path, mode | stat.S_IWUSR if writable else mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def listing(root):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in [Path(root), *Path(root).rglob("*")]}
