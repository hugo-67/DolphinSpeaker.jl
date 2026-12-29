"""Runs real sessions and compares them with earlier results. Needs the data drive (only read).

    uv run python checks/real_sessions.py RESULTS [--against FOLDER] [SESSION ...]

RESULTS     folder for the new results, one subfolder per session
--against   folder with <session>.csv of the prototype (improvements/sync_cross-device_elighter/05_sound_sync/results) or
            <session>/session_sync.csv of the Julia or an earlier Python version
"""

import argparse
import csv
import os
import sys
import time

from sync_xdevice import sync_session

DATA = os.environ.get("CALF_DATA", "/media/spin/anas2/data/calf")
SESSIONS = {
    "2026-12-16": "upload/TT-shape/7males/03. 16_12_2026/Acoustics",
    "2026-02-06": "upload/TT-shape/TDA_06022026",
    "2025-12-05": "upload/Two-way/Two-way_2males_05_12_2025",
    "2025-11-26": "upload/Three-way/Three-way_3males_26_11_2025",
    "2025-10-24": "upload/Double_4males_24_10_2025",
    "2025-10-06": "upload/Two-way/Two-way_2males_06_10_2025",
    "2025-09-30": "upload/Two-way/Two-way_2males_30_09_2025",
    "2026-02-09": "Clicktest/clicker_20260209",
    "2026-12-03a": "upload/clicker_20261203/Clicker_test/A_B_Off_Off",
    "2026-12-03b": "upload/clicker_20261203/Clicker_test/A_B_Boost_On",
    "2026-11-25": "upload/clicker_20261125",
}
SAME_S = 0.005


def earlier(folder, session):
    """{(rig, file name): (start, verdict)}"""
    for path, name, start in ((f"{folder}/{session}/session_sync.csv", "recorder_file", "start_s"),
                              (f"{folder}/{session}.csv", "first_file", "start_on_A_s")):
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as f:
                return {(r["rig"], os.path.basename(r[name])): (float(r[start] or "nan"), r["verdict"])
                        for r in csv.DictReader(f)}
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--against")
    p.add_argument("sessions", nargs="*", default=[])
    a = p.parse_args()
    compared = different = 0
    for name in a.sessions or SESSIONS:
        t = time.time()
        table = sync_session(os.path.join(DATA, SESSIONS[name]), os.path.join(a.results, name))
        print(f"== {name}: {time.time() - t:.0f} s, verdicts "
              + " ".join(sorted({f"{v}:{sum(r['verdict'] == v for r in table)}" for v in {r['verdict'] for r in table}})), flush=True)
        old = earlier(a.against, name) if a.against else {}
        for row in table:
            key = row["rig"], row["recorder_file"]
            if key not in old:
                continue
            start, verdict = old[key]
            away = (row["start_s"] if row["start_s"] is not None else float("nan")) - start
            same = verdict == row["verdict"] and (abs(away) <= SAME_S or (away != away and start != start))
            compared, different = compared + 1, different + (not same)
            print(f"   {'  ' if same else '! '}{key[0]:3s} {key[1]:32s} {start:10.4f} -> {row['start_s'] or 0:10.4f}  "
                  f"{1000 * away:+5.1f} ms  {verdict} -> {row['verdict']}  {row['source']}", flush=True)
    if a.against:
        print(f"{compared} files compared, {different} differ")
    return different > 0


if __name__ == "__main__":
    sys.exit(main())
