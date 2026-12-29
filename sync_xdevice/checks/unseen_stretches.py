"""The first 150 s of four sessions that were not used while the method was made (<data>/upload/sync_cross-device). Their files
are named directly, because the short video clips beside them are all .mkv, which the normal search takes for the old device.

    uv run python checks/unseen_stretches.py RESULTS [--against improvements/sync_cross-device_elighter/05_sound_sync/results]
"""

import argparse
import csv
import glob
import os

from real_sessions import DATA

from sync_xdevice.measure import measure_all
from sync_xdevice.recordings import Recording
from sync_xdevice.session import line_up

FOLDER = os.path.join(DATA, "upload/sync_cross-device")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--against")
    a = p.parse_args()
    for name in sorted(n for n in os.listdir(FOLDER) if n[0] == "2"):
        recordings = [Recording(rig, os.path.join(FOLDER, name, sub), [f], 1)
                      for rig, sub in (("A", "A"), ("B", "B"), ("Old", "Old_device"))
                      for f in glob.glob(os.path.join(glob.escape(os.path.join(FOLDER, name, sub)), "*__0-150s.wav"))]
        measured = measure_all(recordings, os.path.join(a.results, "unseen_" + name))
        earlier = {}
        if a.against:
            with open(os.path.join(a.against, f"unseen_{name}.csv"), encoding="utf-8", newline="") as f:
                earlier = {r["rig"]: (r["start_on_A_s"], r["verdict"]) for r in csv.DictReader(f)}
        print("==", name)
        for q in line_up([(r, measured[i]) for i, r in enumerate(recordings)]):
            start = "-" if q.start is None else f"{q.start:.4f}"
            print(f"   {q.recording.rig:3s} {start:>8s} {q.verdict:6s} earlier {earlier.get(q.recording.rig)}  {q.evidence}", flush=True)
