"""Recordings of different days must not be lined up. Uses the cache that checks/real_sessions.py has written; the data drive
is only asked for file headers.

    uv run python checks/wrong_pairs.py RESULTS
"""

import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from real_sessions import DATA, SESSIONS

from sync_xdevice import find_session, machine
from sync_xdevice.measure import CACHE, measure_all
from sync_xdevice.session import line_up


def session(results, name):
    recordings = find_session(os.path.join(DATA, SESSIONS[name])).recordings
    measured = measure_all(recordings, os.path.join(results, name, CACHE))
    return [(r, measured[i]) for i, r in enumerate(recordings) if not isinstance(measured[i], str)]


def test(job):
    """The GoPro recordings of one session, as the reference, with everything of another day beside them."""
    results, mine, other = job
    os.environ["SYNC_XDEVICE_CORES"] = "2"                                      # this process is one of many
    gopro = [x for x in session(results, mine) if not x[0].is_old]
    reference = max(gopro, key=lambda x: x[1].sound.seconds)
    out = Counter()
    for recording, measured in session(results, other):
        recording = replace(recording, rig=recording.rig if recording.is_old else "New")
        if recording.is_old:                                                    # else the raw sound would be read again
            measured = replace(measured, presses=[])
        base = replace(reference[1], presses=[]) if recording.is_old else reference[1]
        placed = line_up([(replace(reference[0], rig="A"), base), (recording, measured)])[1]
        out[placed.verdict] += 1
        if placed.verdict == "ok":
            print("ACCEPTED", mine, other, recording.files[0], placed, flush=True)
    return out


if __name__ == "__main__":
    results = sys.argv[1]
    names = [n for n in SESSIONS if os.path.isdir(os.path.join(results, n, CACHE))]
    jobs = [(results, a, b) for a in names for b in names if a[:10] != b[:10]]
    with ProcessPoolExecutor(machine.jobs(2 * 10 ** 9, max(1, machine.cores() // 2), machine.free_memory())) as pool:
        total = sum(pool.map(test, jobs), Counter())
    print(f"{sum(total.values())} wrong pairs: {dict(total)}")
    sys.exit(total["ok"] > 0)
