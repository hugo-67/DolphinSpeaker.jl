"""Lines up the recordings of several rigs of one session on one clock, by the sound they share.

    from sync_xdevice import sync_session
    table = sync_session("<session folder>", "<results folder>")        # one dict per recorder file
"""

import os
from importlib.metadata import version

from . import table as _table
from .measure import CACHE, measure_all
from .recordings import find_session
from .session import line_up

__version__ = version("sync-xdevice")


class OneRig(Exception):
    """There is only one rig, so nothing to line up."""


def plan(session, results=None, skip_list=None):
    """The recordings that would be lined up and what is left out. ValueError when the folders cannot be used."""
    if not os.path.isdir(session):
        raise ValueError(f"The session folder does not exist: {session}")
    session = os.path.realpath(session)
    if results is not None:
        results = os.path.realpath(results)
        if os.path.isfile(results):
            raise ValueError(f"The results folder is a file: {results}")
        if os.path.join(results, "").startswith(os.path.join(session, "")):
            raise ValueError(f"The results folder must not be inside the session folder: {results}")
    found = find_session(session, skip_list)
    if not found.recordings:
        raise ValueError(f"No recordings of a GoPro rig or the old device were found in {session}")
    return found


def _need_two_rigs(recordings):
    rigs = {r.folder for r in recordings}
    if len(rigs) < 2:
        raise OneRig(f"There is only one rig ({recordings[0].rig}): nothing to line up.")
    if all(r.is_old for r in recordings):
        raise ValueError("There is no GoPro rig, whose clock is needed as the reference")


def sync_session(session, results, skip_list=None, say=lambda text: None):
    """Lines up the session, writes session_sync.csv and .json into `results` and returns the table: one dict per recorder
    file, with the columns of docs/session_sync_format.md. The session folder is only read."""
    found = plan(session, results, skip_list)
    session, results = os.path.realpath(session), os.path.realpath(results)
    _need_two_rigs(found.recordings)
    _table.remove_earlier(results)
    measured = measure_all(found.recordings, os.path.join(results, CACHE), say)
    warnings, usable = [], []
    for i, recording in enumerate(found.recordings):
        if isinstance(measured[i], str):
            found.left_out.append((recording.files[0], measured[i]))
            warnings.append(f"{os.path.basename(recording.files[0])} was left out: {measured[i]}")
            say("WARNING: " + warnings[-1])
        else:
            usable.append((recording, measured[i]))
    if not usable:
        raise ValueError("None of the sound files can be read")
    _need_two_rigs([r for r, _ in usable])
    say("comparing")
    table = _table.rows(line_up(usable), session)
    _table.write(results, table, _table.info(table, session, found.left_out, warnings, __version__))
    return table
