"""Finds dugong calls and dolphin whistles in underwater recordings. The commands are in cli.py."""
import datetime
import os
from pathlib import Path
import traceback

HOME = Path(__file__).resolve().parents[2]                           # the folder with pyproject.toml
WEIGHTS = HOME / "weights"
LOCAL = HOME / "local"                                               # private and large files, ignored by git


def log_error(what, error):
    """Append an exception to local/error.log."""
    try:
        LOCAL.mkdir(exist_ok=True)
        with (LOCAL / "error.log").open("a") as f:
            f.write(f"\n[{datetime.datetime.now().astimezone().isoformat()}] pid={os.getpid()} {what}\n{''.join(traceback.format_exception(error))}")
    except OSError:
        pass
