# sync_xdevice

Lines up the recordings of several rigs of one session (GoPro rigs A and B, the old device) on one clock, by the sound they all
heard. It runs on its own: nothing else of this repo is needed. The data folder is only read.

## Run

[uv](https://docs.astral.sh/uv/) is the only thing to install; it fetches the right Python and packages the first time.

```
cd sync_xdevice
uv run sync-xdevice "<session folder>" "<results folder>" --dry-run      # which recordings are found, what is left out
uv run sync-xdevice "<session folder>" "<results folder>"
```

It writes `session_sync.csv` (one row per recorder file) and `session_sync.json`: [the format](../docs/session_sync_format.md). The Julia
version, `src/sync_rigs.jl`, writes the same. A session of three rigs takes about as long as the disk needs to read its sound; a
second run takes seconds, from `<results folder>/sync_xdevice_cache`, which can be deleted at any time.

Exit status: 0 = every recording is `ok` or `check`, or there is only one rig; 1 = at least one `failed`; 2 = wrong arguments or nothing
to line up.

It uses all cores and sizes its work to the free memory. To leave room for other programs, set `SYNC_XDEVICE_CORES=8` and
`SYNC_XDEVICE_MEMORY_GB=16`.

## From another program

```python
from sync_xdevice import sync_session
table = sync_session("<session folder>", "<results folder>")             # one dict per recorder file
```

```julia
run(`uv run --project sync_xdevice sync-xdevice $session $results`)      # an error is thrown at exit status 1 or 2
table = CSV.read(joinpath(results, "session_sync.csv"), DataFrame)
```

## How it works

1. `recordings.py` finds the rigs and their files by the same rules as the runner (`src/recording_folders.jl`).
2. `measure.py` reads every sound file once and turns it into loudness curves: four bands from 2 to 24 kHz, 1000 values per second.
   The first and last 4 minutes of a GoPro recorder are searched for the tone of the lighter, at any pitch.
3. `match.py`, rough start: the whole recording is slid along the whole reference. No file name or lighter is needed.
4. `match.py`, link: every 20 s window searches ±20 s around that on its own. The windows vote; the winner must be clearly ahead.
   Together they also give the drift.
5. `lighter.py` is a second, independent source: it confirms the sound match, or helps when that is weak.
6. `session.py` combines both into a start, a verdict (`ok`, `check`, `failed`) and the reasons. It refuses rather than guess.

How it was developed and tested: [PLAN.md](../improvements/sync_cross-device_elighter/PLAN.md).

## Tests

```
uv run pytest                                                             # invented recordings, about a minute
uv run python checks/real_sessions.py <results> --against <earlier results>     # real sessions, needs the data drive
uv run python checks/wrong_pairs.py <results>                                   # afterwards: different days must not match
```

## Separate tool: picture lag

`sync-xdevice-lag` measures how far a camera's picture is from its own sound track, with the lighter's LEDs. Lining up the rigs does not
use it. It often answers "not found". It needs ffmpeg and OpenCV:

```
uv run --extra led sync-xdevice-lag VIDEO TONE_START TONE_STOP --out evidence.jpg
```
