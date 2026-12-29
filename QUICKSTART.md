# Quick start

One section per task. Run all commands in the folder of this repository. They are the same on Linux, Mac and Windows (PowerShell)
unless noted. Recordings are only read; keep the results folder outside the recordings.

| | |
|---|---|
| [1. Install](#1-install) | [7. Calibrate a rig](#7-calibrate-a-rig) |
| [2. Process a session](#2-process-a-session) | [8. Find dugong calls and dolphin whistles](#8-find-dugong-calls-and-dolphin-whistles) |
| [3. Process many sessions overnight](#3-process-many-sessions-overnight) | [9. Convert recordings to FLAC](#9-convert-recordings-to-flac) |
| [4. Put all rigs of a session on one clock](#4-put-all-rigs-of-a-session-on-one-clock) | [10. Draw marks on a video](#10-draw-marks-on-a-video) |
| [5. Find click trains](#5-find-click-trains) | [11. Use it from Julia](#11-use-it-from-julia) |
| [6. Play video and sound in sync](#6-play-video-and-sound-in-sync) | [12. When something goes wrong](#12-when-something-goes-wrong) |

## 1. Install

| | Linux | Mac | Windows (PowerShell) |
|---|---|---|---|
| Julia 1.12 | `curl -fsSL https://install.julialang.org \| sh` | the same | `winget install julia -s msstore` |
| ffmpeg | `sudo apt install ffmpeg` | `brew install ffmpeg` | `winget install ffmpeg` |
| uv, only for sections 5, 7, 8 | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | the same | `winget install astral-sh.uv` |

Open a new terminal, then:

```
git clone -b dev2 https://github.com/AbelHo/DolphinSpeaker.jl
cd DolphinSpeaker.jl
julia +1.12 --project=. -e "using Pkg; Pkg.instantiate()"
```

The last command downloads the Julia packages and takes a while. If `julia --version` does not say 1.12, run
`juliaup add 1.12` and `juliaup default 1.12`.

**Update later:** `git pull`, then the last command again.

## 2. Process a session

```
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>" --dry-run
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>"
```

The first command only lists what would run. The program finds the recordings by their files, and chooses the rig and the
calibration by itself.

| Add | To |
|---|---|
| `--render` | also make the video with the sounds marked in it |
| `--methods=Impulse1_minmax,Impulse6_srpPhat` | use only these methods instead of all eight |
| `--only=A,B` | process only these devices (`A`, `B`, `New`, `Old`) |
| `--force-calibration` | use the nearest calibration when none is valid for the date |

In the results folder, one folder per device:

| File | |
|---|---|
| `<method>_status.csv` | every sound: time, direction, pixel, and why one has no pixel |
| `detection_pixels__color255_webui__<method>.csv` | the marks for the web viewer |
| `combined_*__audacity.txt`, `..._video.txt` | labels for Audacity, in recorder time and in video time |
| `sync_delay.csv` | how recorder and video belong together |
| `validity_summary.png` | how many sounds fall inside the picture, over time |
| `calibration_used.json` | calibration, settings and warnings of this run |

All options: [session_runner.md](docs/session_runner.md). All files and columns: [sync_guide.md](docs/sync_guide.md#6-the-output-files).

## 3. Process many sessions overnight

Give the folder above the sessions. What fails is skipped and written down, and the rest goes on:

```
julia scripts/run_batch.jl "<folder with many sessions>" "<results folder>"
```

This runs section 2 for every session, continues where an earlier batch stopped, and starts again if Julia itself crashes. All
options of section 2 work here too. In the morning read `error.md` (something is missing) and `warning.md` (worth a look) in the
results folder. If neither is there, nothing went wrong.

After fixing a problem, this processes only what failed or is incomplete:

```
julia --project=. --threads=auto src/runners.jl "<folder with many sessions>" "<results folder>" --redo-errors
```

## 4. Put all rigs of a session on one clock

Add `--sync-rigs` to the commands of section 2 or 3, or do only this step:

```
julia --project=. --threads=auto src/sync_rigs.jl "<session folder>" "<results folder>"
```

It compares the sound that the rigs share and writes `session_sync.csv`: [the format](docs/session_sync_format.md). The Python
package [sync_xdevice](sync_xdevice/README.md) does the same without Julia.

## 5. Find click trains

Add `--click-trains` to the commands of section 2 or 3. It needs uv; Python and its packages are installed by themselves. On
Windows it also needs Git for Windows. The results are in `clicktrains/` in the device folder, as labels for Audacity and Raven,
with a summary in `notes.md`. Many clicks take long: about 15 minutes for 164,000.

## 6. Play video and sound in sync

- **As a file:** process with `--render` (section 2).
- **In a web page, from the original files:** [sync_browser.md](docs/sync_browser.md) shows the few lines that are needed.
- **By your own program:** the formulas are in [sync_delay.md](docs/sync_delay.md) (one rig) and
  [session_sync_format.md](docs/session_sync_format.md) (several rigs).

## 7. Calibrate a rig

The calibration app opens in the browser and guides you. Install it once with [SETUP.md](tools/launchers/SETUP.md), then
double-click **Calibration Assistant**. Or, from a terminal:

| Linux, Mac | Windows (PowerShell) |
|---|---|
| `uv sync --inexact` (once) | `uv sync --inexact` (once) |
| `.venv/bin/python -I tools/calibrate_rig_app.py` | `.venv\Scripts\python.exe -I tools/calibrate_rig_app.py` |

Add `--demo` to look around without measuring anything. What to record, and how to go on:
[calibration quick start](docs/clicker_calibration_v2_quickstart.md). Every screen on one page:
[guide for biologists](docs/calibrate_rig_biologist_guide.md).

## 8. Find dugong calls and dolphin whistles

For recordings of a single hydrophone, `.wav` or `.flac`. This tool works on its own and needs only uv:

```
cd improvements/marine_sound
uv run marine-sound check
uv run marine-sound run "<recordings>" "<results folder>"
uv run marine-sound report "<recordings>" "<results folder>"
```

`check` tests the installation and downloads up to 3 GB the first time. The results are tables for Raven Pro and a page,
`report.html`. Read [what it can and cannot do](improvements/marine_sound/README.md#before-you-trust-a-result) first.

## 9. Convert recordings to FLAC

**`.mat` or `.bin` of the old device:** start `julia --project=.`, then

```julia
using DolphinSpeaker
mat2flac("<folder with .mat files>"; outfilepath="<output folder>")
bin2flac("<folder with .bin files>"; outfilepath="<output folder>")
```

**`.wav`:** this keeps the originals and checks every file; it needs Python 3.10 or newer and no packages:

```
python scripts/wav2flac_ffmpeg_simple_v4.py "<folder with .wav files>"
```

Both can also delete the originals. Read `--help`, or [README_old.md](README_old.md#5-advance), before you use that.

## 10. Draw marks on a video

Try the example on any video. Without the second folder it writes next to the video:

```
julia --project=. examples/overlay_annotations.jl "<video>" "<output folder>"
```

Colours, shapes and sizes: [overlay_annotations_features.md](docs/overlay_annotations_features.md).

## 11. Use it from Julia

Start `julia --project=. --threads=auto`. The same as section 2:

```julia
include("src/runners.jl")
load_pipeline()
run_recordings(plan_runs("<session folder>", "<results folder>")...; render=true)
```

One recording folder, with every setting in your hands:

```julia
include("src/runners.jl"); load_pipeline()
set_rig_calibration!(:A)                            # :A, :B, or "rigs/calf_hk_old.json" for the old device
out = run_contiguous_folders_multitdoa_2("<recording folder>"; res_dir="<results folder>")
out.summary                                         # number of sounds per method
```

`?run_contiguous_folders_multitdoa_2` lists all settings. Longer examples: [run_multitdoa_3.jl](src/run_multitdoa_3.jl).

## 12. When something goes wrong

| | |
|---|---|
| A recording failed | the reason is in `error.md` in the results folder: [what each part means](docs/session_runner.md#when-something-goes-wrong-errormd-and-warningmd) |
| A folder is not found, or left out | `--dry-run` says why; names that are always skipped are in `config/skip_recordings.txt` |
| "No calibration is valid" | [which calibration is used when](src/clicker_calibration/calibrations/README.md), or `--force-calibration` |
| Out of memory | a smaller block length, e.g. `--chunk-s=120`, and `scripts/run_batch.jl` |
| Click trains fail | [python_environment.md](docs/python_environment.md) |
