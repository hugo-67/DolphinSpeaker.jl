# DolphinSpeaker

Shows **where in the video a dolphin sound comes from**. A camera and several hydrophones record together; the program finds clicks and whistles in
the sound, works out the direction each came from, and marks that place in the video.

It also calibrates such rigs, puts several rigs on one clock, groups clicks into click trains, and finds dugong calls and dolphin
whistles in recordings from a single hydrophone.

## Start here

Install [Julia 1.12](https://julialang.org/downloads/) and [ffmpeg](https://ffmpeg.org/download.html), then:

```
git clone -b dev2 https://github.com/AbelHo/DolphinSpeaker.jl
cd DolphinSpeaker.jl
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

See what would be processed, then process it. The recordings are only read, never changed:

```
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>" --dry-run
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>"
```

**[QUICKSTART.md](QUICKSTART.md)** has the commands for every use below, for Linux, Mac and Windows.

## What do you want to do?

| | Quick start | All details |
|---|---|---|
| Process a session, or hundreds overnight | [2](QUICKSTART.md#2-process-a-session), [3](QUICKSTART.md#3-process-many-sessions-overnight) | [session_runner.md](docs/session_runner.md) |
| Put all rigs of a session on one clock | [4](QUICKSTART.md#4-put-all-rigs-of-a-session-on-one-clock) | [session_sync_format.md](docs/session_sync_format.md) |
| Group clicks into click trains | [5](QUICKSTART.md#5-find-click-trains) | [click-train method](improvements/clicktrain_light_skill_20261210/README.md) |
| Play video and recorder sound in sync | [6](QUICKSTART.md#6-play-video-and-sound-in-sync) | [sync_guide.md](docs/sync_guide.md) |
| Calibrate a rig, or add a new one | [7](QUICKSTART.md#7-calibrate-a-rig) | [calibration quick start](docs/clicker_calibration_v2_quickstart.md), [one page for biologists](docs/calibrate_rig_biologist_guide.md) |
| Find dugong calls and dolphin whistles | [8](QUICKSTART.md#8-find-dugong-calls-and-dolphin-whistles) | [marine-sound](improvements/marine_sound/README.md) |
| Convert recordings to FLAC | [9](QUICKSTART.md#9-convert-recordings-to-flac) | |
| Draw your own marks on a video | [10](QUICKSTART.md#10-draw-marks-on-a-video) | [overlay_annotations_features.md](docs/overlay_annotations_features.md) |
| Call it from your own Julia code | [11](QUICKSTART.md#11-use-it-from-julia) | [calibration profiles](src/clicker_calibration/calibrations/README.md) |

## How it works

```
find the recordings → choose rig and calibration → line up camera and recorder → find clicks and whistles
   → time differences between the hydrophones → direction → place in the picture → tables, labels, video
```

Known rigs: **A** and **B** (GoPro with a 3-hydrophone recorder) and the **old device**. Other rigs can be added in the calibration app.

## Where things are

| Folder or file | |
|---|---|
| [src/runners.jl](src/runners.jl) | **the main program**: finds and processes recordings |
| [src/run_multitdoa_2.jl](src/run_multitdoa_2.jl) | processes one recording: detection, direction, results |
| [src/sync_rigs.jl](src/sync_rigs.jl), [sync_xdevice/](sync_xdevice/README.md) | several rigs on one clock, in Julia and as a Python package |
| [src/clicker_calibration/](src/clicker_calibration/calibrations/README.md) | calibration and the installed calibration profiles |
| [tools/calibrate_rig_app.py](tools/calibrate_rig_app.py), [tools/launchers/](tools/launchers/SETUP.md) | the calibration app and how to install it |
| [tools/web/sync_player.js](tools/web/sync_player.js) | plays camera files and recorder files in sync in a browser |
| [scripts/](scripts) | helpers, e.g. [run_batch.jl](scripts/run_batch.jl) for long batches and [compare_results.jl](scripts/compare_results.jl) |
| [config/](config/README.md), [rigs/](rigs) | settings, the list of folders to skip, rig files |
| [improvements/](improvements) | research and new methods, a folder per topic |
| [notebooks/](notebooks) | worked examples about clocks and sync |
| [reviews/](reviews) | plans, reviews and hand-offs of the development |
| [test/](test/README.md) | the tests |
| [.agents/skills/](.agents/skills) | instructions for AI agents: [run the analysis](.agents/skills/run-dolphin-analysis/SKILL.md) |

## Documents

**Processing and results**
- [session_runner.md](docs/session_runner.md): the runner, its options, what `error.md` and `warning.md` mean
- [sync_guide.md](docs/sync_guide.md): how recordings are lined up, every output file, how exact it is
- [sync_delay.md](docs/sync_delay.md) (one rig) and [session_sync_format.md](docs/session_sync_format.md) (all rigs): the two sync tables
- [sync_browser.md](docs/sync_browser.md): the browser player; [multi_rig_viewer.md](docs/multi_rig_viewer.md): the task for a viewer of several rigs

**Calibration**
- [clicker_calibration_v2_quickstart.md](docs/clicker_calibration_v2_quickstart.md): record, calibrate, use
- [calibrate_rig_driver.md](docs/calibrate_rig_driver.md), [calibrate_rig_contract.md](docs/calibrate_rig_contract.md), [calibrate_rig_sync.md](docs/calibrate_rig_sync.md): command line, file formats, sync methods
- [clicker_calibration_v2_process.md](docs/clicker_calibration_v2_process.md), [clicker_calibration_v2_handoff.md](docs/clicker_calibration_v2_handoff.md): what was found and decided

**Dugongs**
- [dugong_research_map.md](docs/dugong_research_map.md): where all dugong work is

**Development**
- [testing.md](docs/testing.md): run and add tests
- [python_environment.md](docs/python_environment.md): what needs Python, and how to set it up

**Older, kept for reference**
- [README_old.md](README_old.md): the README before December 2026, with the first functions (`process_folder`, `run_contiguous_folders`) and their settings
- [clicker_calibration.md](docs/clicker_calibration.md) and [its quick start](docs/clicker_calibration_quickstart.md): the first calibration workflow, replaced by v2
- [hydromoth_dugong_tonal.md](docs/hydromoth_dugong_tonal.md): the first dugong detector, replaced by marine-sound
- [sync_drift_study.md](docs/sync_drift_study.md): how to repeat the study of the clocks

## Good to know

- Developed and tested on Linux. The runner has also been used on a Mac. Windows instructions are there, but nobody has tried them yet.
- Licence: [MIT](LICENSE).
