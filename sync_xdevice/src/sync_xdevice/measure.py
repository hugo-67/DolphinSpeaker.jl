"""Turns the sound files into curves and lighter presses: reads every file once, with all cores, in the memory that is free.

  fetcher      one thread reads the files one after another from the disk, ahead of the rest. A hard disk that has to jump
               between files is slow, and what it has read stays in the system's file cache for the next step
  pieces       many threads unpack 10 s pieces and calculate their curves
  lighter      the first and last 4 minutes of GoPro recorders are kept from the same pass and searched for the lighter
"""

import hashlib
import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import lighter, machine
from .curves import BANDS, RATE, count, loudness
from .sound import Sound, Unreadable

PIECE_S = 10
CACHE = "sync_xdevice_cache"
VERSION = 1                                     # raise it when the calculation changes: old cache files are then ignored
SETTINGS = (VERSION, RATE, BANDS, lighter.PITCH, lighter.SEARCH_S, lighter.MIN_SCORE, lighter.MOST, lighter.AVERAGE)


@dataclass
class Measured:
    sound: Sound
    curves: np.ndarray                          # bands x milliseconds
    presses: list


# ---- cache

def cache_file(folder, recording, sound):
    """The name changes with the files' names, sizes and times, and with the settings."""
    facts = [(os.path.basename(p.path), p.size, os.stat(p.path).st_mtime_ns) for p in sound.parts]
    key = hashlib.sha256(repr((SETTINGS, recording.is_old, facts)).encode()).hexdigest()[:20]
    return os.path.join(folder, f"{recording.rig}{recording.number}_{key}.pickle")


def load(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:                           # missing or damaged: measure again
        return None


def save(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    with open(part, "wb") as f:
        pickle.dump(value, f, protocol=5)
    os.replace(part, path)


# ---- reading ahead

class Fetcher(threading.Thread):
    """Reads files from start to end so that they are in the system's file cache when the pieces need them. Stays at most
    `ahead` bytes in front of them."""
    STEP = 16 << 20

    def __init__(self, files, ahead):
        super().__init__(daemon=True)
        self.files, self.ahead = files, ahead
        self.done = {path: 0 for path in files}
        self.read = self.used = 0
        self.news, self.stopped = threading.Condition(), False

    def run(self):
        buffer = bytearray(self.STEP)
        for path in self.files:
            try:
                with open(path, "rb", buffering=0) as f:
                    while n := f.readinto(buffer):
                        with self.news:
                            self.done[path] += n
                            self.read += n
                            self.news.notify_all()
                            self.news.wait_for(lambda: self.stopped or self.read - self.used < self.ahead)
                            if self.stopped:
                                return
            except OSError:
                pass                            # the piece that needs it reports the error
            with self.news:
                self.done[path] = 1 << 62
                self.news.notify_all()

    def wait(self, path, position):
        with self.news:
            self.news.wait_for(lambda: self.stopped or self.done[path] >= position)

    def release(self, n):
        with self.news:
            self.used += n
            self.news.notify_all()

    def stop(self):
        with self.news:
            self.stopped = True
            self.news.notify_all()


# ---- measuring

class _Task:
    """What is being put together for one recording."""

    def __init__(self, recording, sound):
        self.recording, self.sound = recording, sound
        self.curves = np.zeros((len(BANDS), count(sound.frames, sound.rate)), np.float32)
        self.pieces = -(-self.curves.shape[1] // (PIECE_S * RATE))
        self.presses, self.error, self.lock = [], None, threading.Lock()
        self.kept = {}                          # part -> [first sample, samples, buffer, pieces still missing]
        if not recording.is_old:
            n = min(sound.frames, lighter.SEARCH_S * sound.rate)
            self.kept["start"] = [0, n, None, None]
            if sound.seconds > 2 * lighter.SEARCH_S:
                self.kept["end"] = [sound.frames - n, n, None, None]

    def range(self, k):
        """First and last sample of piece k. Neighbours overlap by 2 ms, so that no window is lost."""
        hop = self.sound.rate // RATE
        a = k * PIECE_S * RATE
        return a * hop, (min(a + PIECE_S * RATE, self.curves.shape[1]) - 1) * hop + 3 * hop

    def bytes_per_piece(self):
        return PIECE_S * self.sound.rate * 4 * (self.sound.channels + 6) + (30 << 20)

    def piece(self, k):
        """Measures piece k; returns the parts for the lighter search that are now complete."""
        a, b = self.range(k)
        x = self.sound.read(a, b)
        first = k * PIECE_S * RATE
        part = loudness(x, self.sound.rate)
        self.curves[:, first:first + part.shape[1]] = part
        complete = []
        for name, kept in self.kept.items():
            lo, hi = max(a, kept[0]), min(b, kept[0] + kept[1])
            if lo >= hi:
                continue
            with self.lock:
                if kept[2] is None:
                    kept[2] = np.zeros((kept[1], x.shape[1]), np.float32)
                    kept[3] = sum(self.range(j)[0] < kept[0] + kept[1] and self.range(j)[1] > kept[0]
                                  for j in range(self.pieces))
            kept[2][lo - kept[0]:hi - kept[0]] = x[lo - a:hi - a]
            with self.lock:
                kept[3] -= 1
                if kept[3] == 0:
                    complete.append(name)
        return complete

    def search_lighter(self, part, threads):
        first, _, x, _ = self.kept[part]
        rate = self.sound.rate
        with ThreadPoolExecutor(threads) as pool:                       # the hydrophones side by side
            scores = list(pool.map(lambda c: lighter.pitch_scores(np.ascontiguousarray(x[:, c]), rate), range(x.shape[1])))
            found = pool.map(lambda c: lighter.press(x, rate, c, part, first / rate), lighter.candidates(scores))
            found = [p for p in found if p]
        with self.lock:
            self.presses += found
        self.kept[part][2] = None


def measure_all(recordings, cache=None, say=lambda text: None):
    """{index in `recordings`: Measured, or the reason (str) why it cannot be used}."""
    out, tasks, names = {}, [], {}
    for i, recording in enumerate(recordings):
        try:
            sound = Sound(recording.files)
        except Unreadable as err:
            out[i] = str(err)
            continue
        if count(sound.frames, sound.rate) < 3 * RATE:
            out[i] = "shorter than 3 s"
            continue
        names[i] = cache and cache_file(cache, recording, sound)
        saved = names[i] and load(names[i])
        if saved:
            out[i] = Measured(sound, *saved)
        else:
            tasks.append((i, _Task(recording, sound)))
    if tasks:
        _measure([t for _, t in tasks], say)
    for i, task in tasks:
        if task.error:
            out[i] = task.error
            continue
        task.presses.sort(key=lambda p: (p.part != "start", -p.score))
        out[i] = Measured(task.sound, task.curves, task.presses)
        if names[i]:
            save(names[i], (task.curves, task.presses))
    return out


def _measure(tasks, say):
    cores, free = machine.cores(), machine.free_memory()
    # besides the pieces, memory is needed for the stretches kept for the lighter search and for the search itself:
    # 0.5 GB per hydrophone, all three side by side and several searches at once when that fits
    kept = [k[1] * 12 for t in tasks for k in t.kept.values()]
    spare = 0.7 * free - sum(kept)
    threads = 3 if spare > 3e9 else 1
    each = threads * int(0.5e9)
    searches = max(1, min(len(kept), int(0.5 * spare / each)))
    reserved = sum(kept) + (searches * each if kept else 0)
    workers = machine.jobs(max(t.bytes_per_piece() for t in tasks), cores, free, reserved)
    total = sum(t.sound.seconds for t in tasks)
    say(f"measuring {len(tasks)} recordings, {total / 60:.0f} min of sound: {cores} cores, {free / 1e9:.0f} GB free, "
        f"{workers} pieces side by side")
    fetcher = Fetcher([p.path for t in tasks for p in t.sound.parts], ahead=max(64 << 20, int(0.2 * free)))
    slots = threading.Semaphore(workers + 2)
    fetcher.start()

    def run(task, k, size):
        try:
            if task.error is None:
                for part in task.piece(k):
                    lighter_pool.submit(search, task, part)
        except Exception as err:                                        # one bad file must not stop the others
            task.error = str(err) if isinstance(err, Unreadable) else f"{type(err).__name__}: {err}"
        finally:
            fetcher.release(size)
            slots.release()

    def search(task, part):
        try:
            task.search_lighter(part, threads)
        except Exception as err:
            task.error = f"{type(err).__name__}: {err}"

    try:
        with ThreadPoolExecutor(searches) as lighter_pool, ThreadPoolExecutor(workers) as pool:
            for task in tasks:
                names = [os.path.basename(p) for p in task.recording.files]
                say(f"  {task.recording.rig} {task.recording.number}: {names[0]}"
                    + (f" and {len(names) - 1} more" if len(names) > 1 else "") + f", {task.sound.seconds / 60:.1f} min")
                for k in range(task.pieces):
                    slots.acquire()
                    size = _wait_for(fetcher, task.sound, *task.range(k))
                    pool.submit(run, task, k, size)
            pool.shutdown()                     # the last pieces, before the lighter searches that they start are waited for
    finally:
        fetcher.stop()


def _wait_for(fetcher, sound, a, b):
    """Waits until the samples a..b have been read ahead. Returns how many bytes they are, roughly."""
    size = 0
    for part, start in zip(sound.parts, sound.starts):
        lo, hi = max(a, start) - start, min(b, start + part.frames) - start
        if lo < hi:
            per_frame = part.size / part.frames
            size += int((hi - lo) * per_frame)
            # a .mat file is needed completely, for its index (sound.mat_chunks), unless memory is too short for that
            whole = part.is_mat and not part.indexed and part.size < fetcher.ahead // 2
            fetcher.wait(part.path, part.size if whole else min(part.size, int(hi * per_frame) + (4 << 20)))
    return size
