"""The command sync-xdevice."""

import argparse
import os
import sys

from . import OneRig, __version__, machine, plan, sync_session
from .table import worst

ABOUT = """Lines up the GoPro rigs and the old device of one session on one clock, by the sound they share, and writes
session_sync.csv and session_sync.json to the results folder. The session folder is only read."""
END = """exit status: 0 = every recording is ok or check, or there is only one rig; 1 = at least one failed;
2 = wrong arguments or nothing to line up.

It uses all cores and as much of the free memory as it needs. To leave room for other programs, set
SYNC_XDEVICE_CORES and SYNC_XDEVICE_MEMORY_GB."""


def main(arguments=None):
    parser = argparse.ArgumentParser("sync-xdevice", description=ABOUT, epilog=END,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", help="folder of one session; the rigs are found by their files, at any depth")
    parser.add_argument("results", help="where the table goes, not inside the session folder; its subfolder "
                                        "sync_xdevice_cache makes a second run fast and can be deleted")
    parser.add_argument("--dry-run", action="store_true", help="show what would be lined up, then stop; writes nothing")
    parser.add_argument("--skip-list", metavar="FILE", help="names of folders and files to leave out")
    parser.add_argument("--version", action="version", version=__version__)
    a = parser.parse_args(arguments)
    try:
        if a.dry_run:
            show_plan(a)
            return 0
        table = sync_session(a.session, a.results, a.skip_list, say=lambda text: print(text, file=sys.stderr, flush=True))
    except OneRig as only:
        print(only)
        return 0
    except (ValueError, OSError) as err:
        print(f"sync-xdevice: {err}", file=sys.stderr)
        return 2
    show(table)
    print(f"\nWritten: {os.path.join(os.path.realpath(a.results), 'session_sync.csv')}")
    return 1 if worst(table) == "failed" else 0


def show_plan(a):
    found = plan(a.session, a.results, a.skip_list)
    for r in found.recordings:
        print(f"{r.rig:3s} {r.number:2d}  " + "\n        ".join(r.files))
    if found.left_out:
        print("\nLeft out:")
        for path, reason in found.left_out:
            print(f"    {path} ({reason})")
    print(f"\n{len(found.recordings)} recordings; {machine.cores()} cores, {machine.free_memory() / 1e9:.0f} GB of memory free")


def show(table):
    width = max(len(row["recorder_file"]) for row in table)
    print(f"{'rig':3s} rec  {'recorder file':{width}s}  {'start (s)':>10s} {'ppm':>6s}  verdict  evidence")
    seen = set()
    for row in table:
        start = "-" if row["start_s"] is None else f"{row['start_s']:.4f}"
        key = row["rig_folder"], row["recording"]
        print(f"{row['rig']:3s} {row['recording']:3d}  {row['recorder_file']:{width}s}  {start:>10s} {row['drift_ppm']:+6.1f}  "
              f"{row['verdict']:7s}  {'' if key in seen else row['evidence']}")
        seen.add(key)


if __name__ == "__main__":
    sys.exit(main())
