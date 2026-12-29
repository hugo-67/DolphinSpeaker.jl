# Camera–hydrophone calibration v2: quickstart

How to calibrate a rig (camera + hydrophone/microphone array) and use the result. Works for any camera and
any array of 3 or more channels; GoPro + D3 rigs A and B are built-in presets. No AI is needed: everything
runs as code. The only person step is confirming the clicker in the review page. The optional AI pre-marking
can be switched off.

| You are… | Read |
|---|---|
| a biologist running a calibration | this page, then [`docs/calibrate_rig_biologist_guide.md`](../docs/calibrate_rig_biologist_guide.md) (one page, every screen) |
| installing it on a computer | [`tools/launchers/SETUP.md`](../tools/launchers/SETUP.md) |
| adding a new rig | [`docs/calibrate_rig_contract.md`](../docs/calibrate_rig_contract.md) §1 (`rig.json`) |
| a developer / command line | [`docs/calibrate_rig_driver.md`](../docs/calibrate_rig_driver.md) |
| looking for results, decisions, history | [`docs/clicker_calibration_v2_process.md`](../docs/clicker_calibration_v2_process.md) |
| picking up the work (state, decisions, open items) | `docs/clicker_calibration_v2_handoff.md` |

## 1. Record

Record each camera setting you will deploy in. **Current choice: Stabilisation Off on both rigs** (most
accurate on clean clicks: 1.4–1.5°), to be confirmed with the next Off session.

**Checkerboard** (underwater, same housing; one set per camera and setting):
- Hold the board still for ~3 s in every corner and edge region, including the **bottom third and the
  bottom corners** (the 2026-11-27 A boards missed those). All board corners must be in the picture.
- Add one slow sweep across the whole frame.
- Reference: what was missing for A is in [`calibration_runs/intrinsics/A/COVERAGE.md`](../calibration_runs/intrinsics/A/COVERAGE.md) (maps per mode,
  hatched cells = where to add board positions) and in the latest data check
  `$CALF_ROOT/upload/results/calibrate_rig_dev/t18_e2e/precheck/report.html` (board galleries).

**Clicker** (with the recorder; both rigs at the same time when possible):
- Hold the clicker still at many positions across the picture: top, bottom, left, right, corners, centre.
  Pause at each. Use 1–4 m distances, not only one.
- Fill the **top third** especially: in 2026-11-25 every session had no marked clicks there.
- Reference: the marked positions of the last sessions are in
  `$CALF_ROOT/upload/results/calibrate_rig_dev/precheck_demo/precheck_after_review/report.html` and
  `calibration_records/fit_reports/figures/results_frame_coverage.png`.
- If the camera records no sound, clap once in view at the start (and once at the end).

## 2. Start the app

Double-click **Calibration Assistant** (Linux `.desktop`, macOS `.command`, Windows `.bat`, in
[`tools/launchers/`](../tools/launchers/); setup in [`tools/launchers/SETUP.md`](../tools/launchers/SETUP.md)). It opens in the browser; nothing needs a terminal.

**Reviewing from another computer** on the same network: start it with
`.venv/bin/python -I tools/calibrate_rig_app.py --host 0.0.0.0` (add `--port N` if needed). It prints an address like
`http://192.168.1.12:8765/?key=...`; open that on the other computer. The `?key=` part is needed, so share the address
only with the reviewer. The review pages and reports then open on the other computer too, all through that ONE port
(8765, or the `--port` you gave): to reach it through a firewall or a router, open or forward only that port. Any name or address that reaches the computer works (for example a router's DNS name); add
`--allow-host NAME` (repeatable) to allow only those names. The custom
AI command can only be changed on the computer that runs the app.

## 3. Check my data first

Choose the recording folders (any file types; folder names don't matter). Press **Check my data**. For
each camera setting you get a coverage map, galleries of every detected frame, and one verdict:
- **green, enough:** continue;
- **amber, probably enough:** the result may be provisional;
- **red, record more first:** it says exactly what to record.

Nothing is fitted or installed in this step.

## 4. Run, review, results

1. **Start / Continue.** The lens is measured from the checkerboards, then the clicker sessions are prepared.
2. **Review.** When asked, the review page opens. Click the clicker in each frame (drag sets the radius), or
   leave the frame unmarked if the clicker isn't there. Type your name and press **Finish review**.
   Optional: AI pre-marks are off by default; they can be switched on (codex terra, then claude haiku, then none)
   in the AI settings.
3. **Continue.** The fit and checks run, and the profile is **installed automatically**:
   - *fitted* when it passes every check;
   - *provisional* (still usable, with a warning and the reasons) when it doesn't.

   Existing profiles are never overwritten.
4. **Results.** The final report shows the verdict per setting, the errors, the figures and what to record
   next. If the camera or hydrophones were moved, tick **Moved or re-mounted?** with the date on the rig
   screen before step 3.

## 5. Use it on recordings

The right profile is picked automatically from the camera, its setting and the recording date.

**Your usual way (one overlay CSV per method), calibrated:** set the rig like a `set_device__…` preset, then run.
```julia
include("run_example.jl"); include("run_multitdoa_2.jl")
set_rig_calibration!(:A)          # once: :A, :B, or "rigs/calf_hk_old.json" for the old device
res = run_contiguous_folders_multitdoa_2(folder; res_dir=res_dir)   # each folder gets its own installed calibration
```
- The rig stays set until `clear_rig_calibration!()` or another `set_rig_calibration!` call; every folder you run gets
  the installed calibration for its camera setting and date (no need to set it again). Pin one instead with
  `set_rig_calibration!(:A; setting="off")`. All options, every installed profile and a runnable example for A, B and the
  old device: [`src/clicker_calibration/calibrations/README.md`](../src/clicker_calibration/calibrations/README.md),
  [`src/run_multitdoa_3.jl`](../src/run_multitdoa_3.jl).
- **Refused** (no installed calibration for this date or setting)? The message says why. `force=true` uses it anyway:
  `set_rig_calibration!(:B; recording=folder, force=true)`. It is recorded in `calibration_used.json`. Only do this
  if the camera and hydrophones have not moved. Another video size, sample rate, channel count or camera is never forced.
- **Outputs** (`res_dir/<folder name>`): the CSVs and names of `run_contiguous_folders_multitdoa`, plus
  `<method>_status.csv` (why a click has no dot, loudness, closure, uncertainty), `calibration_used.json` and
  `sync_affine.json`. Frames count over all video files in order and come from each frame's exact time stamp; a click
  the camera did not film gets no dot (its status row says `in_video=false`). `res_dir` must be outside the recordings
  folder. `render=true` also makes the joined video, the overlay video and a final video with the recorder sound
  (`..._overlaid.mkv_DYnormalized-audio.mp4`). Since 2026-12-09 that sound is placed exactly like the CSV frames
  (per-recording sync, clock drift, picture lag), so a click is heard on the frame where its dot is drawn; frame k
  of the video is `frame` k of the CSVs. Details: `calibration_used.json` → `render`.
- **Sync and labels in video time (2026-12-10).**
  - **`sync_delay.csv`** has one row per stretch of a recorder file that one video file filmed:
    - The first columns are the old ones: `foldername,delay_s,confidence`, so old scripts keep working (approximately).
    - The other columns give the exact link in each file's own time: picture time in `video_file` = `offset_s` + (1 + `drift_ppm`/1e6) × recorder file time + `video_lag_s`, for `recorder_from_s`–`recorder_to_s`.
    - **How to play raw video and recorder files in sync** (table and formulas): [docs/sync_delay.md](sync_delay.md).
    - **Short version, two numbers** (join the GoPro chapters and Zoom files and merge; the old device per recording): [docs/sync_delay.md](sync_delay.md#joining-the-files-with-ffmpeg).
    - **In a browser without joining anything** (JavaScript player): [docs/sync_browser.md](sync_browser.md).
  - **`combined_*__audacity_video.txt`:** the click, click-train and whistle labels in video time, ready to use on the joined video. Labels the camera did not film are left out.
  - **With `render=true`:** also `combined_*__audacity_rendered.txt`, in the rendered video's time.
- **Dot colours (2026-12-10).** Each dot's colour comes from three frequency bands: red, green and blue.
  - **Defaults per device:** A and B use 1–30 / 30–60 / 60–96 kHz. The old device uses 1–30 / 30–60 / 60–160 kHz, since its recorder runs at 500 kHz.
  - **Whistle squares** use the same bands unless you set `rgb_bands_tonal`.
  - **Where they are set:** `set_rig_calibration!` sets them per device (`ANALYSIS_SETTINGS_BY_RIG` in `src/config.jl`), and the old device setters do too.
  - **To change them for the rest of the session**, set them after the setter:
    `set_rig_calibration!(:A); global rgb_bands = [[1000,25000],[25000,45000],[45000,80000]]`.
  - **For one run only:** `run_contiguous_folders_multitdoa_2(folder; res_dir, rgb_bands=[...], rgb_bands_tonal=[...])`.
  - **Bands that don't fit the recording** (above half the sample rate, or empty) are cut or left out. You get a yellow warning, also in `warning.md` in the results folder; the run goes on.
  - **Record:** `calibration_used.json` → `colour_bands` shows what was used.
  - **To compare band sets** on your own clicks, use `tools/analysis/rgb_bands_click_colours.ipynb`.
  - **All analysis settings** are listed in `config/analysis_settings.template.json` (documentation only).
- Impulse5/6 go through the calibration too: impossible delays get no dot (`impossible_tdoa`) instead of being
  moved to the edge.
- **Memory and blocks (2026-12-08):** recorder files are processed in 3-minute blocks by default (shorter files as
  one block), about 8 GB whatever the recording length; each block is trimmed so the old detector never reads past
  the end of a file. `chunk_s=nothing` forces whole files (about 1.35 GB per minute of recording plus 2 GB).
- A recorder file with no click train at all is processed without the frequency colours (its tonal rows get a
  neutral colour) instead of stopping with a BoundsError.
- Other arrays than three hydrophones: leave out the "gated" methods (`methods=[...]`).
- Recorder files in any sound format (T29): the folder's sound files are found by what they are (ffprobe), not by
  their extension; FLAC, AIFF, ... are decoded once into WAV under `<res_dir>/<folder>/decoded_audio/` (removed after
  the run) and can be cut into blocks too. A sound file that cannot be read stops the run with its name.
- Rigs whose recordings stop and start again (rig.json `sync.mode = "per_recording"`): each video file is lined up
  with its own recorder file. A sync tone (`sync.method = "sync_tone"`) is found in the camera's sound and on its
  recorder channel. See [calibrate_rig_sync.md](calibrate_rig_sync.md).
- **Click features and click trains (2026-12-11, optional, both off by default).**
  - `click_features=true` also writes `combined_impulse__audacity__features.csv`: the click feature table of the
    folder's detection labels (`extract_click_features`, one row per label line, same order).
  - `click_trains=true` (implies `click_features`) also groups the clicks into trains with the static "light" method
    (`src/python/clicktrain/`, a copy of the `clicktrain-annotation` skill's scripts; no agent involved). It writes
    `clicktrains/`:
    - `impulses_relabeled__audacity.txt` and `impulses_relabeled__raven.txt`: every detection with its train
      (`train_NNN`) or a `false …` tag (echo, multipath, noise, weak, tonal);
    - `clicktrains__audacity.txt` and `clicktrains__raven.txt`: one label per train, from its first to its last click
      (`train_NNN n=<clicks>`);
    - both Raven tables per recorder file too, in that file's own time, to open directly on one WAV:
      `<wav name>__impulses_relabeled__raven.txt` and `<wav name>__clicktrains__raven.txt`;
    - `notes.md` (counts and checks), `review/` (listening lists), `reading_copies_as_trains/` (the other reading of
      close copies), `work/`, `params.toml` (the parameter file used) and `clicktrains_run.log`.
  - Times are on the joined recorder timeline (the files one after another), like `combined_impulse__audacity.txt`.
  - Settings: the D3 array of A and B gets the settings of the reference D3 table (channels 3–5, reference 5,
    5 kHz high-pass, 0.15 ms lag search) and the `d3_dolphin_pool` preset (light's values exactly). Any other array
    gets `generic`: its sensors from `rx_vect`, the global `ref_channel`, `impulsive_band_pass` and sound speed `c`.
  - More keywords:
    - `clicktrain_preset`: `:auto` (default), `"d3_dolphin_pool"`, `"generic"` or `"odontocete_open_water"`;
    - `clicktrain_params`: sections merged into `params.toml` (a Dict, a NamedTuple or a path to a params.toml), e.g.
      `(decisions=(close_copies="echo",),)`; every parameter is in the skill's `references/parameters.md`;
    - `click_features_kw`: keywords of the feature step, e.g. `(; channels=[1,2,3,4], ref_channel=4, max_tdoa_s=0.19e-3)`;
    - `clicktrain_python`: the Python to use (default: the project's own, set up by itself when needed, see
      [python_environment.md](python_environment.md); another one needs Python 3.11+ with numpy, pandas, numba and tabulate).
  - Command line: `julia --project=. --threads=auto src/run_multitdoa_3.jl A --folder <recording folder> <results folder> --click-trains`
    (all flags in the script's header).
  - A recording with fewer than 200 clicks (`inputs.min_detections`) gets 0 trains and an empty label file, because that is
    too few to look for trains; `warning.md` says so.
  - A failure in this step is written to `error.md`, the CSVs stay, `calibration_used.json` gets `click_trains_error` and the
    status `completed_with_errors`. Otherwise `calibration_used.json` → `click_trains` records the settings, files and
    counts.
  - Decoded sound files (non-WAV recorders) are kept until this step has read them, then removed as before.

**Check that the dots land on the dolphin** (about 30 pictures to tick):
```sh
.venv/bin/python -I tools/calibrate_rig_spotcheck.py make "<res_dir>/<folder name>"     # [--from S --to S] in video seconds
.venv/bin/python -I tools/calibrate_rig_spotcheck.py serve "<res_dir>/<folder name>/spotcheck"
```
The app does the same on the **Results** screen ("Optional: test on a dolphin recording").

**Standard overlay (Impulse1 + tonal) with the video:** `run_contiguous_folders_calibrated(folder, :A; res_dir)`
(GoPro + D3) or `run_contiguous_folders_calibrated_2_1(folder, "path/to/rig.json"; res_dir)` (any rig). A
per-detection status gives the reason (e.g. `impossible_tdoa` = the delays fit no direction, usually an echo or noise).

## 6. Installed profiles today (2026-12-07)

| Rig | Setting | Profile | Status |
|---|---|---|---|
| A | HS Boost, 2025-09-01 → 2026-11-24 | `clicker_20260209_A_v2.json` (2025-09 board + Feb clicker) | fitted |
| A | Off / HS Boost 2026-11-25 → 2026-12-02; HS EIS from 2026-11-25 (open) | `clicker_20261125_A_*_v2.json` | provisional |
| A | Off, from 2026-12-03 | `gopro_d3_A__off__20261203__r2.json` (11-25 + 12-03 merged, new A Off lens) | provisional (board bottom-right; held-out 1.76°) |
| A | HS Boost, from 2026-12-03 | `gopro_d3_A__hs_boost__20261203__r2.json` (merged) | provisional (not better than uncalibrated) |
| B | HS EIS, 2026-02-01 → 2026-11-24 | `clicker_20260209_B_v2.json` | provisional (A's lens) |
| B | Off / HS EIS 2026-11-25 → 2026-12-02; HS Boost from 2026-11-25 (open) | `clicker_20261125_B_*_v2.json` | provisional (A's lens) |
| B | Off, from 2026-12-03 | `gopro_d3_B__off__20261203__r2.json` (merged, B's own lens, M1) | **fitted** (held-out 1.81°) |
| B | HS EIS, from 2026-12-03 | `gopro_d3_B__hs_eis__20261203__r2.json` (merged, B's own lens) | **fitted** (held-out 2.63°) |
| Old device | uhd_20 (4K 20 fps), from 2023-10-06 | `calf_hk_old__uhd_20__20231006__r2.json` | provisional |

Registry: `src/clicker_calibration/calibrations/registry_v2.json` (+ `registry_v2_1.json` for new installs).
Every profile, how one is chosen, and usage examples for A, B and the old device: [`src/clicker_calibration/calibrations/README.md`](../src/clicker_calibration/calibrations/README.md). Retired profiles: its `archive/` folder.

## 7. Notes

- Untested on Windows and macOS so far.
- On this lab computer only: heavy Julia runs are pinned to the E-cores (local CPU fault; see
  `calibration_runs/crash_probe/REPORT.md`). This is not part of the code.
