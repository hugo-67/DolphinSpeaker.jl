"""Writes session_sync.csv and session_sync.json. The format is described in docs/session_sync_format.md; the Julia version
(src/sync_rigs.jl) writes the same one."""

import csv
import io
import json
import os
from datetime import datetime, timezone

FORMAT_VERSION = 1
COLUMNS = ("rig", "recording", "recorder_file", "rig_folder", "duration_s", "start_s", "drift_ppm", "picture_lag_s",
           "verdict", "source", "uncertainty_s", "evidence")
WORST = ("ok", "check", "failed")


def rows(placed, session):
    """One dict per recorder file. Unknown numbers are None."""
    out = []
    for p in placed:
        k = 1 + p.drift * 1e-6
        for path, before, seconds in zip(p.recording.files, p.sound.file_starts, p.sound.file_seconds):
            folder = os.path.relpath(p.recording.folder, session).replace(os.sep, "/")
            out.append(dict(rig=p.recording.rig, recording=p.recording.number, recorder_file=os.path.basename(path),
                            rig_folder=folder, duration_s=seconds,
                            start_s=None if p.start is None else p.start + k * before, drift_ppm=p.drift,
                            picture_lag_s=0, verdict=p.verdict, source=p.source, uncertainty_s=p.uncertainty,
                            evidence=p.evidence))
    return out


def _text(name, value):
    if value is None:
        return ""
    digits = {"duration_s": 4, "start_s": 4, "drift_ppm": 3}.get(name)
    if digits is not None:
        return f"{round(value, digits) + 0.0:.{digits}f}"               # + 0.0: no "-0.000"
    return f"{value:g}" if name in ("picture_lag_s", "uncertainty_s") else str(value)


def csv_text(table):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows([_text(name, row[name]) for name in COLUMNS] for row in table)
    return out.getvalue()


def worst(table):
    return max((row["verdict"] for row in table), key=WORST.index)


def info(table, session, left_out, warnings, version):
    first = table[0]
    return dict(format="session_sync", format_version=FORMAT_VERSION,
                created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                program="sync_xdevice", program_version=version, session_folder=session,
                reference={name: first[name] for name in ("rig", "recording", "rig_folder")},
                verdict=worst(table), left_out=[dict(path=p, reason=r) for p, r in left_out], warnings=list(warnings))


def remove_earlier(folder):
    """Before lining up again: when that fails now, nothing old is taken for new."""
    for name in ("session_sync.csv", "session_sync.json"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            os.remove(path)


def write(folder, table, facts):
    os.makedirs(folder, exist_ok=True)
    _replace(os.path.join(folder, "session_sync.csv"), csv_text(table))
    _replace(os.path.join(folder, "session_sync.json"), json.dumps(facts, indent=2, ensure_ascii=False) + "\n")


def _replace(path, text):
    part = path + ".part"
    with open(part, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(part, path)
