# Overnight runs that finish: skip, log, continue

**State (29 Dec): steps 1 to 3 done, 4 and 5 open. See [the handoff](overnight-runs_handoff_2026-12-29.md).**

## Context

`src/runners.jl` processes many sessions overnight. On the Mac, one recording of 31 failed on 28 Dec 2026 because the recorder ran longer than the camera. Its reason never reached `error.log`. Checking the code showed more gaps: an unreadable folder stops the whole batch, an old "replace? [y/n]" question can halt it, and a dropped drive makes every remaining recording fail. A normal run also needs Python for two small steps, and `--click-trains` depends on whatever `python3` the computer has. The tests cannot be run as a whole: `test/runtests.jl` still tests PkgTemplates, the package this repo was started from.

**Goal:** whatever fails is skipped and clearly logged, and the rest continues. A normal run needs only Julia and ffmpeg. `Pkg.test()` tests this repository.

## What the user decided

- Catch errors in few places, with one helper. **Not per block**: a failing block means the sound file is skipped.
- `error.md` = something is missing from the results. `warning.md` = results complete, but worth a look. Neither is created when there is nothing to report. They replace `error.log`.
- One Julia process per batch. No restart logic in the runner; a separate helper script, documented for users.
- Drive gone: retry with growing pauses, give up after one hour.
- Sound and video cannot be lined up: still save clicks and tones without video.
- Damaged GoPro sound file in the middle: process the files before it, skip the rest.
- `--skip-done` skips recordings that finished with a part missing; new `--redo-errors` reruns those.
- "File already exists": replace, never ask; the note goes to `warning.md`.
- Click trains stay in Python. Camera identity and the summary plot move to Julia; the Python originals are kept.
- Instructions for Linux, Mac **and Windows**.
- `test/` becomes a proper Julia test folder.
- A git commit at each finished feature or milestone.
- Tones keep one noise level per block for now.

## Order and who does it

0. Main session, **before the agent starts**: start copying the real 31 Aug session from the Mac in the background (23 GB at under 4 MB/s, about 2 hours or more), detached and resumable (`rsync --partial`), to a new folder on `/media/spin/anas2` (113 GB free). Copy this plan to `reviews/plans/`.
1. **Step 1: a new Sonnet agent** (`/herdr-agent`: `hagent spawn claude test_folder --model sonnet --effort medium`). It gets this plan and only step 1. The main session reviews its commits and runs `Pkg.test()`.
2. **STOP.** The main session reports what changed, which tests pass and which failed already before, and waits. Nothing from steps 2–5 starts until the user has checked step 1 and says go.
3. **Steps 2–5: the main session itself** (the user's decision of 29 Dec, after its context was compacted), one step after
   the other, with a commit per finished feature. A fresh agent reviews all changes once at the end.
4. Main session runs the final checks.

Both agents commit each finished feature on `dev2` with its tests and docs, by explicit path. Never other agents' files, never a push. Before each spawn, check the active agents against the limits (2 Opus, 3 Sonnet). Close each agent once its work is reviewed.

## Step 1. A proper test folder (Sonnet, then stop for the user's check)

- **Remove what belongs to PkgTemplates:** `git.jl`, `interactive.jl`, `plugin.jl`, `reference.jl`, `show.jl`, `template.jl` and the package folders and `static.*` in `test/fixtures/` (all from "Initial commit", so still in git history). Check each for changes of our own first.
- **New `test/runtests.jl`**, run by `julia --project=. -e 'using Pkg; Pkg.test()'`. `Test` goes into `[extras]` and `[targets]` of `Project.toml`, so the tests see all the package's own dependencies.
  - Every test file runs in its own Julia process, because the files load different parts of `src/` under the same names. Several run at once, sized to cores and free memory.
  - One summary at the end; a failing file does not stop the others; the exit status is right.
  - Groups: default = everything that needs no recordings. `Pkg.test(test_args=["runner"])` picks files by name, `"data"` adds the tests on local recordings, `"python"` runs pytest.
- **Conventions for each file:** `test_<topic>.jl`, `using Test`, everything in `@testset`, runs alone too, writes only to temporary folders, no fixed paths of this computer. Tests on recordings are marked and skipped when the data is missing.
- Bring the odd ones in line: `test_viterbi_ridge.jl` (no testset, local path), `runtests_v2.jl` and `dolphin_whisper_domain/runtests.jl` (own runners), `run_overlay_examples.jl` (an example, moves to `examples/`). Shared code goes to `test/helpers.jl`. Topic folders and other file names stay, since docs point to them.
- A first test that `using DolphinSpeaker` loads.
- `.github/workflows/CI.yml` still tests Julia 1.0 and 1.7.2: change to Julia 1.12 on Linux, Mac and Windows. It can only be checked after a push.
- `docs/testing.md`: how to run all, one group, one file; how to add a test. Update the test commands in other docs.
- Run the whole suite once **before** the other steps and note failures that are already there.

## Step 2. One helper, two log files

**New `src/problem_log.jl`** (Base only, so the runner can load it before the analysis code):

- `attempt(f, what; skipped, needs=[])`: runs `f()`. On an error it logs and returns `nothing`. `InterruptException` (Ctrl-C) and "drive gone" always pass through. Today `process_one` in `src/run_multitdoa_2.jl` swallows Ctrl-C.
- `needs` lists the data and results folders. If one cannot be read after an error, wait 10 s, 20 s, 40 s … up to 10 min apart, at most one hour in total, then run `f` again from the start. After an hour: log it and end the batch with exit status 1.
- `log_error(...)`, `log_warning(...)`: append to `error.md` / `warning.md` in the results folder given to the runner. Created on the first entry; each run adds a heading with date and command. Thread-safe. If the results drive is gone, keep the entries in memory and write them later.
- An entry says: time, session, recording, file, step, reason in one plain line, what was skipped. The stack trace goes in a collapsed `<details>` block. The same warning for several recordings is listed once, with the recordings.
- A thin logger passes all messages on as now and copies `@warn` / `@error` into `warning.md`, so unforeseen problems are recorded too. Routine messages become `@info`, else every run would have a `warning.md`: missing time stamps in `src/audio.jl`, "no click train was found" for a quiet block, the note about blocks, the date taken from the file name.

**Used in four places only:**

| Around | Where |
|---|---|
| a recording | `run_recording` in `src/runners.jl` |
| a sound file | `process_one` in `src/run_multitdoa_2.jl` |
| an extra step: plot, render, click trains, `--sync-rigs` | existing `try` blocks in `_run_multitdoa_2`, `_mt2_write` and `sync_after`, replaced by the helper |
| a folder while searching | `folder_entries` / `find_recordings` in `src/recording_folders.jl`: an unreadable subfolder is left out and logged |

The detection code gets no `try`. `main` catches anything else, logs it and returns 1.

**Also:**
- Prompts in `src/detector.jl:255` and `src/audio.jl:481`: replace the file and write the note to `warning.md`.
- `log_failure` (`src/clicker_calibration/support.jl`) writes even handled failures to `error.log`, e.g. probing an `.rtf` file. During a runner run, keep these in memory and add them to the entry of a real error. Unchanged for the calibration app.
- `error.txt` (dot colours, `report_rgb_bands` in `src/aspod.jl`) goes to `warning.md`.
- `src/sync_rigs.jl` on its own uses the same two files. `failed` rows go to `error.md`, `check` rows to `warning.md`.
- The run ends with a list of everything skipped and the path of `error.md`.
- Options: `--redo-errors` (as `--skip-done`, but reruns `completed_with_errors`), and `--skip-crashed` (also skips recordings whose last run broke off, status `started`, and logs them).

**New `scripts/run_batch.jl`**, outside the runner, a small Julia script without packages, so it is the same on Linux, Mac and Windows. It runs the normal command with `--skip-done` in a second Julia and keeps each attempt's output as `run_1.log`, `run_2.log`, … in the results folder. If that Julia died (killed, or exit status other than 0, 1, 2), it starts it again with `--skip-crashed`, at most 5 times. Without `--skip-crashed` it would crash at the same recording again.

## Step 3. Sync: use what is good

- **Sound that was not filmed (31 Aug).** `prep_synchronize` (`src/clicker_calibration/prepare.jl:460`) and `p2_exact_sync` (`prepare_v2.jl:287`) want 2 sync points in every file. New shared rule, for sound files and videos alike:
  - overlap with the other side under 8 s (the existing `min_overlap_s`): nothing required, warning "not filmed";
  - overlap too short for two windows: one point is enough (as `p2_exact_sync` does for short videos);
  - fewer than 2 windows tried in a longer overlap: try 3 more inside it;
  - otherwise 2 points, as now. Filmed sound without sync points stays an error.
  
  Sessions that work today keep exactly the same windows and results.
- **Damaged GoPro file in the middle** (`_rs21_session_files_2`, `rig_setter_2_1.jl`): drop it and all later files, log them, continue with the ones before.
- **No sync at all** (`_mt2_sync`, `_run_multitdoa_2`): write to `<device>/no_sync/`, so it cannot be mistaken for a full result: Audacity labels and `<method>_status.csv` with recorder time and direction, video columns empty. No web CSVs, no video labels, no render. The old device's pairs without a sync go there too; the others are processed as now. Status `completed_with_errors`.
- The error text names the file and the real reason (today: `insufficient_anchors: ` and nothing after it).

## Step 4. Camera identity and summary plot in Julia

- **New `src/clicker_calibration/camera_identity.jl`**, from `tools/media_identity.py` (`identify`, `match_rig`) and the header part of `tools/gpmf_lens_info.py` (`info_for`, `parse_klv`, `read_udta`). Used by `_rs21_identify` and `_v2_gpmf_lens_infos`.
- **New `src/validity_plot.jl`** with Plots.jl (already loaded), from `tools/plot_validity_summary_2.py`; must work without a display. Called from `_mt2_write` and `preset_bridge_2_1.jl:530`.
- The Python files stay where they are: the calibration app imports them and the frozen calibration records name them. Each Julia file names its original in the header, and the other way round.

## Step 5. Python for `--click-trains`

- Add `numba` to `pyproject.toml` and `uv.lock` (it supports the pinned numpy and Python 3.12). Other pins stay as they are.
- Default Python: `_v2_default_python()` instead of plain `python3`, in `run_multitdoa_2.jl` and `clicktrain_runner.jl`: `CLICKER_PYTHON`, then `.venv` (`bin/python`, on Windows `Scripts/python.exe`, as `_pg_python` does), then `python3`.
- With `--click-trains`, check the Python packages **before the first recording**. If missing: `uv sync --frozen --inexact` (installs, removes nothing). If that fails: say how to fix it, log it, run everything else.
- Do not touch `src/python/clicktrain/scripts` and `assets`: they must equal the skill's copy. The step starts a bash script, so on Windows look for the `bash` of Git for Windows, not the WSL one; if there is none, say so and skip the step.

## Documentation (with each step)

- `docs/session_runner.md`: how to run it normally; what `error.md` and `warning.md` mean; `--redo-errors`; `no_sync/`; the separate helper `scripts/run_batch.jl`, when to use it, and finding the cause after a crash.
- Commands for Linux, Mac and Windows (PowerShell) wherever they differ: paths, installing Julia, ffmpeg and uv, `.venv`.
- `docs/python_environment.md`: Python is needed only for `--click-trains` and the calibration app; one command to set it up on all three systems.
- `docs/sync_guide.md` (`error.log`, `insufficient_anchors`), `docs/clicker_calibration_v2_quickstart.md` (`error.txt`, `clicktrain_python`), `--help`.

## Verification

**The agents, with each step** (independent test files side by side):
- `Pkg.test()` passes, apart from failures noted at the start. A test that fails on purpose gives a failing exit status, and the others still run.
- Runner: stand-ins that fail in every place in the table; the next recording still runs, the right log has one entry, a clean run creates neither file, Ctrl-C stops. Unreadable subfolder. A drive that vanishes and returns, or stays away (pauses shortened).
- `scripts/run_batch.jl` with a stand-in runner that dies on one recording: the others finish, no endless loop.
- Sync rule: the 31 Aug timeline and sync points from the failed run's `sync_affine.json` must become valid with the same fit; synthetic sessions with an unfilmed file at the end, an unfilmed video, a short overlap, and a filmed file without sync points (must still fail).
- Julia against Python: identical records for all local GoPro A, B and old-device videos under `TT-shape/`, plus the cases of `test_media_identity.py`. One plot of each compared by eye.
- Click trains: the regression in `improvements/clicktrain_light_skill_20261210/regression/` gives identical label files with the new environment.

**Main session, at the end:**
1. Review the commits against this plan; run `Pkg.test()`.
2. 16 Dec, rig A and old device: all detections and positions identical to `results/20261216_runner_sync_rigs` (only the train columns fixed on 28 Dec may differ), no `error.md`.
3. 16 Dec rig A with only the first two videos (links): the unfilmed sound file gives a warning, not a failure.
4. A small batch with faults on purpose (damaged file, no camera sound, unreadable folder): the rest finishes, `error.md` is readable.
5. A run with no Python on the path completes.
6. The real 31 Aug session from the copy: compare with the Mac's `-partial` results. The copy stays (the user's decision of 29 Dec).

Data folders stay read-only (`bwrap --ro-bind`). Long runs go through `systemd-run` with a memory limit. **Windows cannot be tried here:** the Windows parts are written with care but only checked once someone runs them there, or by GitHub after a push.

## Not included

Pushing `dev2`; the PkgTemplates leftovers in `src/` (e.g. `src/plugins/`, `src/show.jl`) and `docs/src/`; the old device's 0.207 s picture lag; one noise level per recording for tones; moving click trains to Julia.
