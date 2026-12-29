# Handoff: overnight runs that finish (steps 2 to 5)

For the session that goes on after `/compact`. Plan: [overnight-runs-that-finish_2026-12-29.md](overnight-runs-that-finish_2026-12-29.md).
Known facts and rules: [overnight-runs_opus-prompt_2026-12-29.md](overnight-runs_opus-prompt_2026-12-29.md) (written for a second
agent; now the main session's own work list). How it behaves for users: [docs/session_runner.md](../../docs/session_runner.md).

## Where it stands

| Step | State | Commits (branch `dev2`, not pushed) |
|---|---|---|
| 1 test folder | done | before |
| 2 `error.md`, `warning.md`, skip and continue, `run_batch.jl` | done; full suite passed | c110793, 03523bd, 5cf9402 |
| 3 sync: unfilmed sound, damaged middle file, `no_sync/` | done; real-data checks passed (below) | 9dcc1c0, 4d643cd |
| 4 camera identity and summary plot in Julia | done; the same records as Python for all 59 local recordings | see `git log` |
| 5 Python for `--click-trains` | done; the regression gives identical label files | see `git log` |
| final checks, then one review by a fresh agent | done | f238129, 18ddb94 |

**All steps are done** (29 Dec 2026). Full suite on f238129: 90 of 91 files passed, 1 skipped.

Real data, 29 Dec:

| Check of the plan | Result |
|---|---|
| 31 Aug session (the one that failed on the Mac) | `completed`, exit 0; only a warning that the 4th sound file was not filmed. Sync and all 244,039 detections of files 1 to 3 (methods 1 and 6) equal the Mac's `-partial` results, except the train columns (fixed on 28 Dec) |
| 16 Dec, rig A with only two videos | `completed`, exit 0, warning for the 3rd sound file. The same detections as the reference; sync within 0.2 ms |
| rig A (1 file) and the old device's 98 s file through `run_batch.jl --sync-rigs` | both `completed`; `error.md` says the old-device file cannot be placed on the clock (it was recorded half an hour later: right) |

Final checks, 29 Dec:

| Check | Result |
|---|---|
| 16 Dec, rig A and old device, `--sync-rigs --click-trains` | exit 0, no `error.md`; all detections in all 8 methods and `session_sync.csv` equal the reference; only the train columns differ (fixed on 28 Dec) |
| 31 Aug session again with the final code, over its earlier results | the same detections and the same files as before |
| batch with faults on purpose, no Python on the PATH | locked folder, damaged file, video without sound: each in `error.md`, the other recordings complete, exit 1 |
| the same with `--click-trains --skip-done`, no `.venv` | uv installed the packages by itself; only what was lacking ran |

Click trains take long for a recording with many clicks: 15 min for rig A (164,000 clicks), 9 min for the old device (64,000), on one core.

## How it is built (what the code does not say in one place)

- `src/problem_log.jl` is the only place that catches: `attempt`, `log_error`, `log_warning`, `with_problem_log`. State is one
  global, `PROBLEMS`. A run without an open log keeps its entries until one opens. `plan_runs` forgets older ones.
- An inner `attempt` without `needs` throws `DriveGone` to the outer one, which waits and starts the recording again.
- `process_one` in `run_multitdoa_2.jl` keeps such an exception in `stopped`, because `run_memory_adaptive` would swallow it.
- In `_run_multitdoa_2`, `warnings` go to `calibration_used.json` and `warning.md`; `note!(text)` only to the first (routine, or
  in `error.md` already). Every `@warn` of any code ends up in `warning.md`, so routine messages must be `@info`.
- `log_failure` (calibration code) goes to `ClickerCalibration.FAILURE_HOOK[]` during a run: a detail of the next real error.
- `calibration_used.json` says `started` from the first moment on. `--skip-crashed` looks for that; for lining up rigs it is the
  file `session_sync.running`.
- Exit status 1 now means "`error.md` has an entry", also for a sound file or a rig that could not be lined up.
- Sync rule: `prep_coverage`, `prep_more_starts`, `prep_sync_problem` in `src/clicker_calibration/prepare.jl`; used by
  `prep_synchronize`, `pg_synchronize` and `p2_exact_sync`. More windows are only tried where a session failed before.

## Differs from the plan

- Date taken from the file name stays in `calibration_used.json`, but is no warning.
- "Rows outside the filmed time" is `@info`: every GoPro recording has some.
- `run_batch.jl` first runs `--dry-run`: it checks the arguments before anything is written.
- `--click-trains` also runs on `no_sync/`.

## Step 4, as built

- `src/clicker_calibration/camera_identity.jl` (`identify_media`, `gopro_info`, `match_rig_media`) and `src/validity_plot.jl`
  (`plot_validity_summary`, loaded on first use by `validity_summary_2`).
- The Python tools stay and are not called when a recording is processed. The two identity tools got **no** comment pointing to
  Julia: their hash is part of the prepared calibration sessions, so any change would make those steps run again.
- The calibration app (`prepare_generic.jl`) still uses the Python tools, for the same reason.
- A summary plot that cannot be drawn is now an entry in `error.md` (before: a warning).
- Checked: records and rig matches equal to Python's for 59 recordings under `TT-shape/` and the 31 Aug copy, and for the made-up
  files of `test_media_identity.py`; four plots compared by eye.

## Step 5, as built

- `src/python_environment.jl` (`click_train_python` and what it uses); called once by `run_recordings` before the first recording.
  `_v2_default_python` is gone, nothing else used it.
- The scripts also need `tabulate`, which their own text does not say. `numba` and `tabulate` are new in `pyproject.toml` and
  `uv.lock`; no other version changed. Both are installed in this repository's `.venv` now.
- Packages are installed only into the project's `.venv`, never into a Python that the user chose.
- No Python: one entry in `error.md`, all recordings run, with the click feature table (Julia) but without trains. `--skip-done`
  sees that the trains are lacking.
- Fewer than 200 clicks (`inputs.min_detections` of the scripts): 0 trains and a warning, no error, because another run cannot
  change it. No clicks at all: 0 trains, no warning.
- Windows: Python prints carriage returns there, which `run_pipeline.sh` would read as part of its settings. The scripts must stay
  as they are, so `python_without_carriage_returns` puts a small script in between (tested here on Linux: same label files).

## After the review (one fresh agent, 29 Dec)

It found nothing that crashes, hangs or loops. Fixed:
- A rerun first removes what the earlier run wrote (`_mt2_remove_earlier`), so that nothing old is taken for new when the new run
  has no sync, no tones or no click trains. `sync_affine.json` stays (it is used again), and so do click trains and the video
  when they are not asked for again.
- The same for `session_sync.csv` (`remove_earlier_sync`).
- A drive that goes away while the rigs are lined up, or during the sync, is waited for (`throw_if_drive_gone`) and no longer
  logged as damaged recordings. ffmpeg gives no error in that case, only less sound: checked after reading too.
- A FLAC file that ends in the middle was analysed as far as it went without a word. Now `error.md` says how much is missing.
- `run_batch.jl` leaves out only recordings that broke off in the same batch (`DOLPHIN_BATCH_START`).
- A summary plot that failed gives `completed_with_errors`, so `--redo-errors` sees it. `CLICKER_PYTHON` may be a relative path.

## Open points found on the way

- Nothing was tried on Windows.

## To clean up at the end

- **Keep** `/media/spin/anas2/data/calf/upload/tmp_31_08_2026_test` (23 GB, the copy of the 31 Aug session): the user decided on
  29 Dec that it stays, unlike the plan said.
- The scratch folders of the session are deleted, except the results of the 31 Aug run (`out31`). Those of 16 Dec are in
  `~/Documents/data/20261216_runner_sync_rigs_clicktrains`; they were meant for `anas2`, which had disk errors on 29 Dec.

## Practical

- Do not edit `src/` while a test run or a real run reads it. Use a clone (`git clone --shared`, plus a copy of `Manifest.toml` and a
  link to `.venv`) for long runs.
- Test files run side by side with `test/runtests.jl <words>`; the full suite takes about 10 minutes.
- A run redirected to a file (`> file 2>&1`) shows its messages there only from time to time; look at the results folder instead.
- `warning.md` keeps earlier runs, so tests must delete their results folder first.
