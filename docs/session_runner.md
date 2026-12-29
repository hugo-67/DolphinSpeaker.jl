# Process a session, or a folder of sessions

`src/runners.jl` finds every recording below a folder, picks its rig and calibration, and writes the detections to a
results folder. It handles the GoPro rigs (A and B) and the old device. The data folder is only read.

```
julia --project=. --threads=auto src/runners.jl "<session or parent folder>" "<results folder>" --dry-run
julia --project=. --threads=auto src/runners.jl "<session or parent folder>" "<results folder>"
```

Start with `--dry-run`: it lists what would run, where the results go and what is left out. `--help` lists all options.
Run it in the repository's folder. `--threads=auto` uses all cores.

**On Windows** the command is the same in PowerShell and in cmd; put paths in double quotes, without a `\` at the end:

```powershell
julia --project=. --threads=auto src/runners.jl "D:\data\04. 23_12_2026" "D:\results\23_12"
```

Needed once: Julia 1.12 and ffmpeg. Python is needed only for `--click-trains` ([below](#click-trains-need-python)).

| | Linux | Mac | Windows (PowerShell) |
|---|---|---|---|
| Julia | `curl -fsSL https://install.julialang.org \| sh` | the same | `winget install julia -s msstore` |
| ffmpeg | `sudo apt install ffmpeg` | `brew install ffmpeg` | `winget install ffmpeg` |
| the Julia packages | `julia --project=. -e 'using Pkg; Pkg.instantiate()'` | the same | `julia --project=. -e "using Pkg; Pkg.instantiate()"` |

The Windows commands and the Windows parts of the code have not been tried on a Windows computer yet.

| Option | Effect |
|---|---|
| `--only=A,B,New,Old` | only these devices; `New` is a GoPro folder not named A or B |
| `--mirror` | repeat the data folders below the results folder |
| `--skip-list=FILE` | another list of names to leave out, instead of `config/skip_recordings.txt` |
| `--methods=M1,M2` | only these methods, e.g. `Impulse1_minmax,Impulse6_srpPhat` |
| `--chunk-s=600` | block length for long sound files, in seconds; `Inf` = no blocks (below) |
| `--skip-done` | skip the recordings that are already finished, e.g. to resume a stopped batch (below) |
| `--redo-errors` | the same, but recordings that finished with a part missing run again |
| `--skip-crashed` | the same as `--skip-done`, and skip recordings in which the last run broke off (below) |
| `--force-calibration` | use the nearest calibration when none is valid for the recording date |
| `--render` | also make the video with the detections drawn on it |
| `--sync-refit` | fit the video/sound sync again |
| `--sync-rigs` | after each session, put its rigs on one clock (below) |
| `--click-features`, `--click-trains` | also write the click feature table / the click trains |

From the Julia REPL:

```julia
include("src/runners.jl")
load_pipeline()
run_recordings(plan_runs(input, output)...; render=true, sync_rigs=true)
```

## When something goes wrong: error.md and warning.md

What fails is skipped and written down, and the rest goes on. At the end the runner lists what was skipped. Two files in
the results folder hold the details. **Neither is made when there is nothing to say.**

| File | Means | Examples |
|---|---|---|
| `error.md` | something is **missing** from the results | a recording without a valid calibration, a damaged sound file, a folder that cannot be read, a video that could not be drawn |
| `warning.md` | the results are complete, but **worth a look** | a device folder without sound, a provisional calibration, an uncertain place on the common clock |

- Each error says what was skipped, the reason, the step, the file, the recording and the time. *Technical details* are folded in below it.
- The same warning for several recordings is listed once, with the recordings.
- Every run adds a part with its date and command; the newest is at the end. Delete the files whenever you like.
- The exit status is 0 when nothing is missing, 1 when there is an error, and 2 when nothing could run.

What is skipped:

| Fails | Skipped |
|---|---|
| finding clicks and tones in a sound file | this sound file; the others of the recording are analysed (status `completed_with_errors`) |
| reading a FLAC or other compressed sound file to its end (damaged) | the part that cannot be read; the rest of the file is analysed |
| the summary plot, `--render`, `--click-features`, `--click-trains` | only that |
| `--sync-rigs` for a session | `session_sync.csv` of that session |
| lining up sound and video | everything that needs the video; the clicks and tones are saved without it (below) |
| a damaged GoPro sound file between two good ones | that file and the later ones: without it, their place in time is not known. The files before it are analysed |
| anything else in a recording | the recording |
| reading a folder while searching for recordings | the folder and everything below it |

**Sound and video cannot be lined up.** `<device>/no_sync/` then holds what does not need the video: the Audacity labels
(`combined_*__audacity.txt`) and `<method>_status.csv` with the recorder's time and the direction (`px`, `py`: the pixel
where it would be in the picture). The video columns are empty, and there are no files for the web viewer. On the old
device this is done only for the recordings without a sync; the others are processed as usual.

**Sound that was not filmed** is no error. When the recorder ran longer than the camera, such files give a warning, and
their detections have no picture. A file that was filmed for 8 s or more must match the camera's sound, else there is no sync.

**A drive that disappears.** When the data or the results folder cannot be read any more, the runner looks again after
10 s, 20 s, 40 s and so on. When the drive is back, the recording starts again from the beginning. After one hour the run ends.

**Results of an earlier run** in the same place are replaced; the runner never asks. This also holds when the new run has less,
for example no sync. Only the fitted sync is used again (`--sync-refit` makes a new one). Click trains and the video with the
detections stay when they are not asked for again; they then belong to the earlier run.

## Click trains need Python

Everything but `--click-trains` runs without Python. For the click trains install [uv](https://docs.astral.sh/uv/) once:

| | |
|---|---|
| Linux, Mac | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `winget install astral-sh.uv` and, for the program `bash`, `winget install Git.Git` |

The runner does the rest: before the first recording it looks for Python with the packages it needs, and lets uv download
what is missing into the folder `.venv` of this repository. When that does not work, for example without a network, `error.md`
says why and what to do, and all recordings run without the click trains. Run the same command with `--skip-done` later to
add them. More: [python_environment.md](python_environment.md).

They take long when a recording has many clicks: about 15 minutes for 164,000 clicks.

## If Julia itself dies

Rare: the computer has no memory left, or Julia crashes. Then nothing can be logged, and the recordings after it do not
run. For a long batch there is a helper that starts the runner again:

```
julia scripts/run_batch.jl "<session or parent folder>" "<results folder>" [options]
```

It takes the same options and always works with `--skip-done`. After Julia died it goes on without the recording in which
that happened, at most 5 times. Everything on the screen is also kept in the results folder: `run_1.log`, `run_2.log`, ...
You do not need it for normal runs: ordinary errors are skipped anyway. When you start it with `systemd-run` and a memory limit,
add `-p OOMPolicy=continue`; otherwise systemd ends the helper together with the Julia that used too much.

To find the cause: `error.md` names the recording, and the end of `run_1.log` shows the last step. `signal 9` usually means
that no memory was left: close other programs, or use a smaller `--chunk-s`. Then run the recording again with `--skip-done`.

## Which folders are processed

A recording is recognised by its files, not by the folder's name:

- a folder with videos and recorder files (`Old_device`, `Old device`, `Old_acoustics`, `Acoustics`, `New_device/A`, ...);
- a folder with `GoPro/` (videos) and `Recorder/` or `Recording/` (sound) inside.

`.mkv` videos mean the old device. For a GoPro folder not named A or B, the rig comes from the camera's serial number.

**Skip list.** `config/skip_recordings.txt` holds the names that are left out: tap tests, equipment tests, annotations and
earlier results. Edit it freely; one name pattern per line. Only names *below* the input folder are checked, so a tap
test can still be run by giving its own folder as input.

## Where the results go

| Input | Results of `.../04. 23_12_2026/Acoustics/Old_device` |
|---|---|
| one session | `<results>/Old_device` |
| several sessions (`Coop`) | `<results>/TT-shape-7males-04. 23_12_2026-Acoustics/Old_device` |
| `--mirror` (`Coop`) | `<results>/TT-shape/7males/04. 23_12_2026/Acoustics/Old_device` |

Give each single session its own results folder: two sessions written to the same one overwrite each other.
`calibration_used.json` in each device folder records the
calibration, the sync, the warnings and, under `file_errors`, the files that were not analysed and why.

## Lining up the rigs of a session

Each rig is processed on its own. To play A, B and the old device side by side, put them on one clock with `--sync-rigs` (`sync_rigs=true` in
Julia; off by default). It writes `session_sync.csv` next to the rigs' result folders: [session_sync_format.md](session_sync_format.md).

- With several sessions, each one is finished completely before the next starts: its rigs, then lining them up.
- It needs only the sound, not the results of the rigs. So it also runs when a rig failed, and includes the rigs left out by `--only` or `--skip-done`.
- Sessions with one rig are passed over. If lining up fails, the next session starts.
- Recordings that are `failed` in the table are also in `error.md`, those to `check` in `warning.md`.
- The `session_sync.csv` of an earlier run is removed first. When lining up fails, there is none, and `error.md` says why.
- With `--skip-done`, a session with nothing left to run is lined up only if it has no `session_sync.csv` yet.

For one session, without the detections:

```
julia --project=. --threads=auto src/sync_rigs.jl "<session folder>" "<results folder>"
```

## Blocks (chunking)

Long sound files are worked through in blocks to save memory, and the detections are merged again. Set the block length with
`--chunk-s`, with `chunk_s` in `config/runner_settings.json`, or with `run_recordings(...; chunk_s=600)` in Julia. The option
wins over the file. The plan (`--dry-run`) shows the value in use.

| `chunk_s` | Effect |
|---|---|
| `auto` (default) | a fixed rule, not adapted to memory or content: files longer than 3 min 45 s in blocks of 3 min |
| a number, e.g. `600` | blocks of that many seconds (more than 10), for files longer than 1.25 times that |
| `Inf` (in the file `"Inf"` or `null`) | no blocks |

- Without blocks a 12-minute GoPro file or a 6-minute old-device file needs about 19 GB. The old detector could also crash at the very end of a whole file.
- Clicks practically do not depend on the blocks (16 Dec 2026: none of 75,512 on rig A, about 15 of 21,650 on the old device). Tones and `snr_db` do: each block has its own noise level. A tone that crosses a block border can be cut or listed twice there.
- `--skip-done` does not compare the block length.

## Resuming a stopped batch

Give the same command again with `--skip-done`; `--dry-run --skip-done` lists what would be skipped and why the rest
runs. A recording counts as finished when `calibration_used.json` in its results folder says `completed` or
`completed_with_errors` (a part is missing; `--redo-errors` runs these again). It runs again when:

- the last run was interrupted (`started`; `--skip-crashed` skips these) or `failed`, or the file is missing or unreadable;
- the finished run lacks something asked for now: a method in `--methods` (default all), `--render`, `--click-features`
  or `--click-trains` (also when that step failed);
- the results there are of another recording (the last five folder names differ, so another mount point is fine). They
  are overwritten, as without the option.

The calibration, the sync, the block length, the code version and the files listed under `file_errors` are not looked at. To redo results
after one of these changed (e.g. with `--sync-refit`), run without `--skip-done`.

## Old device

- **`.mat` files are read directly**; no conversion to FLAC is needed. `<name>_1.mat` and `<name>_2.mat` are one recording.
- **Videos and sound are paired by the date and time in their names.** When the same recording exists as `.mat`, FLAC and
  WAV, the `.mat` is used.
- **Files that cannot be used are left out and the rest is analysed:** empty videos, damaged sound files, a video without
  sound or sound without a video, and recordings whose sync tone cannot be found.
- **Sync tone.** Each recording is lined up by the tones at its start and end. The end tone alone is enough. In some
  sessions (18-21 May 2021, 2 June 2021, early May 2023, 15 March 2024) the camera did not record the tone at all, so they
  cannot be synced: only the results without video are made (`no_sync/`). Details: `improvements/old_device_sync_tone/REPORT.md`.
- **Before 2023-10-06 no calibration is valid.** Those recordings fail unless `--force-calibration` is given; the directions
  can then be wrong, and the results record that it was forced.

**No sound for a device.** A device folder with videos but no recorder files is not analysed. That is only a warning.

GoPro recorder files follow each other without a gap. So after a damaged file the later ones are left out too: they would
land on the wrong video frames.

## Tests

```
julia --project=. test/runtests.jl problem_log recording_folders run_batch mat_recordings
```
