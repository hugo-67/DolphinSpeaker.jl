"""Finds the recordings of a session: which folder belongs to which rig, and which sound files form one recording.

Only names are looked at; nothing is opened or written. The rules are those of src/recording_folders.jl (the runner), so
both find the same recordings. A recording is recognised by its files:
  - a folder that holds both videos and recorder files, or
  - a folder with the subfolders GoPro/ (videos) and Recorder/ or Recording/ (sound).
The old device's camera writes .mkv; every other video is a GoPro's.
"""

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

VIDEO = {".mkv", ".mp4", ".mov", ".avi"}
SOUND = {".mat", ".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3"}
COPIES_ORDER = (".mat", ".flac", ".wav")            # which copy counts when a recording exists in several formats
DEFAULT_SKIP_LIST = Path(__file__).with_name("skip_recordings.txt")


@dataclass
class Recording:
    """One continuous recording of a rig: `files` follow each other without a gap."""
    rig: str                                        # A, B, New or Old
    folder: str                                     # the rig's data folder
    files: list[str]
    number: int = 0                                 # within its folder, from 1

    @property
    def is_old(self):
        return self.rig == "Old"


@dataclass
class Found:
    recordings: list[Recording] = field(default_factory=list)
    left_out: list[tuple[str, str]] = field(default_factory=list)            # (path, reason)


# ---- names

def extension(path):
    return os.path.splitext(path)[1].lower()


def is_video(path):
    return extension(path) in VIDEO


def is_old_video(path):
    return extension(path) == ".mkv"


def is_sound(path):
    return extension(path) in SOUND


def plain(name):
    """A name as the skip list compares it: lower case, without spaces, `_` and `-`."""
    return re.sub(r"[\s_-]", "", name.lower())


def load_skip_list(path=None):
    path = Path(path or DEFAULT_SKIP_LIST)
    if not path.is_file():
        raise ValueError(f"The skip list does not exist: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [re.compile(".*".join(re.escape(part) for part in plain(line).split("*")))
            for line in lines if line and not line.startswith("#")]


def skipped(path, skip):
    return any(pattern.fullmatch(plain(os.path.basename(path))) for pattern in skip)


# ---- folders

def entries(folder):
    """The visible files and subfolders. Media files are not checked on the disk, which keeps a network drive fast."""
    files, folders = [], []
    for name in sorted(os.listdir(folder)):
        if name[0] in ".@#~":
            continue
        path = os.path.join(folder, name)
        media = is_video(name) or is_sound(name)
        (folders if not media and os.path.isdir(path) else files).append(path)
    return files, folders


def split_layout(folders):
    """The GoPro/ and Recorder/ subfolders of a recording that keeps videos and sound apart, or None."""
    def named(*names):
        return next((f for f in folders if plain(os.path.basename(f)) in names), None)
    video, sound = named("gopro"), named("recorder", "recording")
    return [video, sound] if video and sound else None


def recording_files(folder, skip):
    """The files of the recording in `folder`. Next to .mkv videos, other videos are copies or from other cameras."""
    files = _candidates(folder, skip)
    if any(map(is_old_video, files)):
        files = [f for f in files if not is_video(f) or is_old_video(f)]
    return files


def _candidates(folder, skip):
    files, folders = entries(folder)
    files = [f for f in files if not skipped(f, skip)]
    if any(map(is_video, files)) and any(map(is_sound, files)):
        return files
    folders = [f for f in folders if not skipped(f, skip)]
    for sub in split_layout(folders) or folders:
        files += _candidates(sub, skip)
    return files


def device_of(folder, videos=()):
    if any(map(is_old_video, videos)):
        return "Old"
    name = plain(os.path.basename(folder))
    return "A" if name in ("a", "newdevicea") else "B" if name in ("b", "newdeviceb") else "New"


def rig_folders(root, skip):
    """[(folder, device)] of every recording folder in `root`, at any depth, and what was left out."""
    found, left_out = [], []

    def scan(folder):
        files, folders = entries(folder)
        left_out.extend((p, "in the skip list") for p in files + folders if skipped(p, skip))
        files = [p for p in files if not skipped(p, skip)]
        folders = [p for p in folders if not skipped(p, skip)]
        videos, sounds = [p for p in files if is_video(p)], [p for p in files if is_sound(p)]
        parts = split_layout(folders)
        if videos and sounds:
            found.append((folder, device_of(folder, videos)))
        elif parts:
            videos, sounds = (recording_files(p, skip) for p in parts)
            if any(map(is_video, videos)) and any(map(is_sound, sounds)):
                found.append((folder, device_of(folder, [v for v in videos if is_video(v)])))
            else:
                left_out.append((folder, "its GoPro or Recorder folder has no recording"))
            folders = [p for p in folders if p not in parts]
        elif sounds:
            left_out.append((folder, "recorder files but no video"))
        elif videos and device_of(folder, videos) != "New":         # not the folders of drones and other cameras
            left_out.append((folder, "videos but no recorder files"))
        for sub in folders:
            scan(sub)

    scan(root)
    return found, left_out


def named_rig(folder, device, root):
    """The rig of a GoPro folder: its own name, or the nearest one above it called A or B (A/2.Off is rig A)."""
    while device == "New" and folder != root:
        if device_of(folder) != "New":
            return device_of(folder), folder
        folder = os.path.dirname(folder)
    return device, folder


def session_of(folder, root):
    """The session folder of a rig folder: the folder above the rigs, never above `root`."""
    if folder == root:
        return root
    parent = os.path.dirname(folder)
    return os.path.dirname(parent) if parent != root and plain(os.path.basename(parent)) == "newdevice" else parent


# ---- files -> recordings

def gopro_takes(files):
    """The recorder names its files date_take_number; the numbers of one take follow each other without a gap. Another
    take, a missing number or any other name starts a new recording."""
    takes, previous = [], None
    for path in sorted(files):
        m = re.fullmatch(r"(\d{6}_\d{3})_(\d{4})", os.path.splitext(os.path.basename(path))[0])
        this = (os.path.dirname(path), m[1], int(m[2])) if m else None
        if this and previous and this == (*previous[:2], previous[2] + 1):
            takes[-1].append(path)
        else:
            takes.append([path])
        previous = this
    return takes


def gopro_days(recordings):
    """The days (yymmdd) in the names of the GoPro recorder files. The old device's dates can be wrong by days."""
    names = [os.path.basename(path) for r in recordings if not r.is_old for path in r.files]
    return sorted({m[1] for m in (re.match(r"(\d{6})_\d{3}", n) for n in names) if m})


def name_time(path):
    """The date and time in an old-device file name (20261214_15.33.43_log.flac) in seconds, or None."""
    m = re.search(r"(\d{8})_(\d\d\.\d\d\.\d\d)", os.path.basename(path))
    try:
        return datetime.strptime(m[1] + m[2], "%Y%m%d%H.%M.%S").timestamp() if m else None
    except ValueError:
        return None


def second_half(path):
    """The _2.mat that continues a _1.mat, or None."""
    m = re.fullmatch(r"(.*_)1(\.mat)", path, re.IGNORECASE)
    second = m and m[1] + "2" + m[2]
    return second if second and os.path.isfile(second) else None


def old_takes(files):
    """One recording per date and time in the names. A _1.mat stands for both halves; of several copies one is used."""
    halves = {second_half(p) for p in files}

    def order(path):
        ext = extension(path)
        return COPIES_ORDER.index(ext) if ext in COPIES_ORDER else len(COPIES_ORDER), path

    chosen = {}
    for path in sorted(files, key=order):
        if path not in halves:
            chosen.setdefault(name_time(path) or path, path)
    return [[p] for p in sorted(chosen.values(), key=os.path.basename)]


def find_session(root, skip_list=None):
    """Every recording of the session in `root`: rig A, B, other GoPro rigs, then the old device."""
    skip, root = load_skip_list(skip_list), os.path.realpath(root)
    folders, left_out = rig_folders(root, skip)
    rigs = [(folder, *named_rig(folder, device, root)) for folder, device in folders]
    sessions = sorted({session_of(above, root) for _, _, above in rigs})
    # the rigs of one session can lie at two levels: <session>/New_device and <session>/Acoustics/Old_device
    if any(s != sessions[0] and not s.startswith(os.path.join(sessions[0], "")) for s in sessions):
        raise ValueError("This folder holds several sessions, give one of them:\n    " + "\n    ".join(sessions))
    found = Found(left_out=left_out)
    for folder, rig, _ in sorted(rigs, key=lambda r: (r[1] == "Old", r[1], r[0])):
        files = recording_files(folder, skip)
        # next to a GoPro video, a sound file of the same name is the camera's own sound, not the recorder's
        camera = {os.path.splitext(f)[0] for f in files if is_video(f)} if rig != "Old" else set()
        sounds = [f for f in files if is_sound(f) and os.path.splitext(f)[0] not in camera]
        for k, take in enumerate(old_takes(sounds) if rig == "Old" else gopro_takes(sounds), 1):
            found.recordings.append(Recording(rig, folder, take, k))
    days = gopro_days(found.recordings)
    if len(days) > 1:                                   # folders of many sessions can look like one: do not read terabytes
        raise ValueError(f"This folder holds recordings of {len(days)} days ({', '.join(days[:5])}{', ...' if len(days) > 5 else ''}): "
                         "give the folder of one session")
    return found
