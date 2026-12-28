# Camera–hydrophone calibration v2: process notes

**Status (2026-11-28):** working notes. This document records what was established, how, and why, so that
it can become the final turnkey procedure for calibrating any new recording rig. Sections marked
**[established]** are settled; **[provisional]** may still change; **[todo]** are not built yet.

The goal is a mostly automated, reproducible process. Given the right recordings, code runs every step.
People or AI agents only:
- confirm clicker positions in a review UI;
- review a few QA images.

When the data is insufficient, the code says exactly what is missing.

Related documents:
- `docs/clicker_calibration_v2_contract.md`: binding schemas, lens model formulas, interfaces.
- `reviews/plans/read-reviews-camera-calib-review-2026-11-jaunty-nova.md`: the approved plan, including the findings on v1.
- `reviews/clicker_prep_workflow_audit_2026-11-28.md`: why the v1 preparation was slow, and the v2 design.
- `calibration_runs/intrinsics/A/COVERAGE.md`: checkerboard coverage reports for A.
- `<calf root>/docs/calibration_inventory.md`: which recordings belong to which rig.
- `calibration_records/`: committed provenance (pre-registrations, lens models, fit drivers, plans, per-session reports) behind the installed profiles.

## 1. What is calibrated, and the model

A rig is a GoPro HERO9 plus a 3-hydrophone planar array (0.18 m equilateral, Zoom F6 channels 3–5).
The calibration maps an acoustic time-difference-of-arrival (TDOA) triple to a pixel. It has two parts.

1. **Camera intrinsics (lens):** from a checkerboard recording, one model per (camera, stabilisation mode).
   **[established]** The lens family is `superview2d`: SuperView's 2-D dewarp on an inner square-pixel
   pinhole. It reaches 1.3–2.0 px held-out RMS. The standard models reach 5–16 px:
   pinhole, fisheye, and plain SuperView.
2. **Array-to-camera rotation (extrinsics):** from a clicker recording, with the lens fixed as a prior.
   **[established]** The physics is fixed rather than fitted:
   - relative channel delay offsets b = 0 (the F6 samples all channels at once; fitting b was
     degenerate with the rotation);
   - one sound speed per site (runtime input, default 1530 m/s; `sound_speed_water(T, S)` once
     temperature and salinity are known).
   Only the rotation R (M0), or R plus one focal scale (M1), is fitted. The fit is a robust Wahba/SVD
   on angular residuals. Models are selected by leave-block-out validation that is pre-registered
   before any held-out replay.

What v1 got wrong, and why v2 is built this way, is in the plan's "Findings" section. In short, the
8-parameter v1 model traded delay offsets against rotation, and sound speed against focal length. Its
loss also let the fit give up on bad events. Profile B v1 collapsed to fy = 204 px.

**One profile per (rig, stabilisation mode, mounting period).** The GoPro stabilisation setting changes
the image scale and crop, and it is recorded per clip in the GPMF metadata:
- `EISA` = "HS Boost": ZFOV 122.113;
- `EISA` = "HS EIS": ZFOV 138.034;
- `EISE` = N ("Off"): ZFOV 148.277.

The runtime refuses any video whose camera serial (CASN), lens mode (VFOV), stabilisation mode (EISA) or
ZFOV differs from the profile's.

## 2. Data required to calibrate a rig

For each stabilisation mode that will be used in deployments:

| Recording | Requirement | How it is checked |
|---|---|---|
| Checkerboard video (underwater, same housing) | Several clips: the board still in each corner and edge region, plus at least one slow sweep across the whole frame, including the **bottom third and bottom corners**. All board corners must be visible. | `tools/checkerboard_coverage_report.py quick <videos>` gives PASS or a hatched map of missing regions |
| Clicker video plus F6 audio (same session) | The clicker held still at many positions across the image (top, bottom, corners) and at 1–4 m. Pauses between positions. Ideally both rigs recording at once (A/B cross-check). | `prepare_v2` summary, and the event coverage report after fitting **[todo: a pre-fit coverage gate]** |
| Board inner-corner count | e.g. 9×6 (auto-detected if not given) | probe step |
| Optional | Water temperature and salinity; square size (metric poses only); camera-to-array offset | not required |

Lessons from the existing data:
- **Board coverage:** corner clips held still give only 2–4 distinct views each, so the sweep clip is
  essential. Off and HS EIS on 2026-11-27 lacked the bottom third.
- **Stabilisation:** prefer **Off**, or at least one fixed mode per rig. With EIS on, the image is
  warped per frame (GPMF IORI).
- **Multipath:** the clicker must be recorded where its direct path dominates. Sessions with strong
  multipath need the acoustic gate (§3 step 6).

## 3. Pipeline (commands)

Python runs from the repo uv environment (`uv sync`; `.venv/bin/python -I`, see
`docs/python_environment.md`). Julia runs as `julia --project=. --startup-file=no --threads=auto`, with
`include("src/clicker_calibration/ClickerCalibration.jl")`. The calf data root moves between mounts;
tools honour `$CALF_ROOT`.

| # | Step | Command | Who | Status |
|---|---|---|---|---|
| 0 | Identify clips: camera serial, lens mode, stabilisation, ZFOV | `tools/gpmf_lens_info.py FILE...` (also inside every later step) | code | established |
| 1 | Checkerboard coverage check (no fit) | `tools/checkerboard_coverage_report.py quick <folder / list / videos> [--pattern 9x6]` | code; a person reads the PASS/LOW verdict | established |
| 2 | Lens intrinsics per mode | `tools/checkerboard_intrinsics.py run --device A --eis-mode "HS Boost" --clips clips.csv --pattern 9x6`, then `checkerboard_coverage_report.py runs <run dirs>` | code; a person glances at `qa/` | established. **Off only:** then run `tools/image_circle.py <run dir>`, which writes `image_circle` into intrinsics.json. Re-running checkerboard_intrinsics.py drops it, so rerun this after. Rays outside r − 1% are invalid at runtime and in fits. |
| 3 | Prepare the clicker session: detection, TDOA, sync, event frames, IORI, A/B matching, split | `tools/run_clicker_prepare_v2.jl PLAN.json` through `tools/run_clicker_job.py` | code (about 2–4 min per session) | established |
| 4 | AI pre-labels of the clicker position | `tools/clicker_session_v2.py terra-prompt` / `terra-chunks` / `merge-prelabels` (agent: codex luna or terra, or claude haiku) | AI agent | established; prompts need tightening [todo] |
| 5 | Human confirmation: **mark the clicker or leave it unmarked**, nothing else. Marked frames are fit-eligible; unmarked ones (clicker absent, occluded or irrelevant) are excluded. Medium is an optional note in the UI (key m); it is never used for fitting, because the calibration clicker is always underwater. | `tools/clicker_session_v2.py review <session dir>` (click places the centre; drag sets the radius), then `ingest <dir> --reviewer NAME` | **person** (minutes per session) | established |
| 6 | Delay tables, then the constrained fit | `p2_write_estimator_review(dir)`, then `fit_constrained_v2_session(dir; device, out_dir, preregistration, lens_prior, transfer_profiles)` | code | established; **acoustic quality gate being added (v5)** |
| 7 | Review and install the profile | Read `comparison.md`/`report.json`; copy `calibration_v2.json` to `src/clicker_calibration/calibrations/` (never edit the run output), set `valid_from`/`valid_until` (and `mount_note` if the mount is uncertain), and list it in `calibrations/registry_v2.json` (device, EIS mode, ZFOV, CASN, window, file, sha256, fitted/provisional). `test/clicker_calibration/test_profile_registry.jl` checks the hashes; its expected set of installed profiles is updated with it. | person or agent | installed 2026-11-28: Nov-2026 A and B in Off, HS EIS and HS Boost (B provisional), plus the Feb A (HS Boost) and B (HS EIS) profiles, valid to 2026-11-24. Manual for now [todo: acceptance criteria] |
| 8 | Run on recordings | `run_contiguous_folders_calibrated(folder, :A; res_dir, c_m_s)`: by default (`calibration_path=:auto`) `select_profile_v2` picks the registry profile from the first chapter's EISA/ZFOV/CASN and the recording date. Exactly one must match, else it errors and lists them; a path overrides it. Provisional status, mount notes and dates within 30 days of a window edge are warned and written with the registry entry to `calibration_used.json`. Then drift-aware sync, exact frames, NaN-safe overlay. | code | established; first real rollout 2026-11-28 (Tutti 2026-11-13, §5) |

## 4. Validation rules (always)

- The train/held-out split is fixed (`split.json`) before annotation, by 30 s blocks with every 5th held out.
- Selection rules are pre-registered (`calibration_runs/clicker_20260209/constrained_v2/preregistration_v*.json`)
  before any held-out replay. Amendments never edit earlier versions and disclose what had been seen.
- Report angular error (deg), not pixel RMS. Invalid and impossible rays count as failures, never as clamped pixels.
- Compare against the uncalibrated D3 baseline and against the rig's other profiles (the transfer test).

### Tests

Run both after any change to the v2 code. Both use synthetic data and committed fixtures only.

```sh
julia --project=. --startup-file=no --threads=auto test/clicker_calibration/runtests_v2.jl   # about 3.5-4.5 min
test/clicker_calibration/run_v2_python_tests.sh                                             # about 30 s
```

They need `uv sync` (`.venv`) and ffmpeg. The Julia suite also runs the v1 preset test, to show v1 is
unchanged. Names after `runtests_v2.jl` (e.g. `fit session`) run only the matching files.

Data-dependent checks are separate: `test/clicker_calibration/data/runtests_v2_data.jl`. They need the frozen
preregistrations, A's checkerboard intrinsics, the 2026-02-09 sessions and orientation CSVs under
`calibration_runs/`; a check whose inputs are absent is skipped. The real folder sync also needs the
2026-02-09 recording under `$CALF_ROOT` and `CLICKER_DATA_HEAVY=1` (about 13 min). Exact paths are in
`test/clicker_calibration/data/README.md`.

## 5. Results so far

| Profile / session | Lens | Held-out median | Notes |
|---|---|---|---|
| A, 2026-02-09, HS Boost (v2 installed) | A hs_boost__2025-09 | 1.47° (v1 5.65°) | 1.10° excluding multipath-flagged events |
| B, 2026-02-09, HS EIS (v2 installed, provisional) | A hs_eis shape, f fitted | 4.71° | waits for B checkerboard |
| 2026-11-25, all modes, ungated | per mode | 8–19° (baseline 11–21°) | dominated by clicks not heard by both rigs and by inconsistent delays |

**2026-11-25 sessions after the label-free gate** (pre-registration v5/v6: heard by both rigs and GCC closure
< 0.5 sample; the gate was chosen after seeing errors, so the numbers are optimistic). Results are in
`calibration_runs/clicker_20261125/constrained_v2_gated_r2/`. B uses A's lens shape, so B is provisional.

| mode | rig | model | held-out v2 / baseline (n) | all clean clicks v2 / baseline (n) | within 5° |
|---|---|---|---|---|---|
| Off | A | M1/srp | 28.66 / 32.28 (10)* | **1.49 / 6.32 (61)** | 69% |
| Off | B | M1/srp | 27.08 / 24.68 (10)* | **1.40 / 6.25 (57)** | 74% |
| On (HS EIS) | A | M0/gcc | 1.53 / 4.57 (18) | 2.08 / 4.69 (74) | 61% |
| On (HS EIS) | B | M0/srp | 3.13 / 6.50 (17) | 2.54 / 5.27 (54) | 61% |
| Boost | A | M0/gcc | 3.60 / 3.44 (12) | 1.97 / 2.33 (68) | 65% |
| Boost | B | M1/srp | 1.87 / 1.67 (13) | 3.01 / 2.56 (71) | 65% |

\* Off held-out is dominated by one 5 s window (block 19, 574–579 s). There, both rigs agree acoustically
but point about 40–49° away from the marked clicker, and the uncalibrated baseline is equally wrong: an
acoustic anomaly (reflection or another source), not a calibration error. Off A also has two 28–29° clicks in block 24. Outside it, the Off held-out
clicks are mostly 0.2–2°.

Open findings:
- Focal length: the 8–11% gap above the checkerboard was mostly bad events (angular compression).
  On gated events A remains about 4% above (both modes, both estimators); B is 0.99–1.08×. A
  focal-vs-board-distance degeneracy or a ~4% sound-speed error remain possible.
- Rotation stability: A agrees within 0.2–1.2° across Feb/Nov and modes, and the Feb A profile
  transfers to Nov Boost (2.99° held-out). A vs B agree within 0.2–0.8° in Nov. B Feb differs from
  B Nov by 3.1–3.6° (pitch), consistent with a remount or with the contaminated ungated Feb fit.
- The gate keeps about half of the clicks. A fresh, untouched session is needed to confirm it.
- **Heavy tail after the gate (2026-11-29):** 12–35% of the gated clicks are still > 15° off, for v2 and
  the uncalibrated baseline alike (acoustic outliers, not calibration). Medians are reliable, single clicks
  are not. Deployment output needs a per-click quality flag that works with one rig.
  In the frame plot, the large errors point mostly upward, towards the water surface: probably surface
  reflections (a hypothesis to test, e.g. by depth and range).
- In HS Boost, v2 is no better than the uncalibrated baseline (A 1.97° vs 2.33°; B 3.01° vs 2.56°; held-out
  A 3.60° vs 3.44°, B 1.87° vs 1.67°). In Off and On, v2 is 2–4× better.
- Figures: `calibration_records/fit_reports/figures/` (error CDFs, frame coverage, rollout overlay frames with
  the detection dots drawn), made by `tools/calibrate_rig_reports.py figures OUT FIT_DIR...` and
  `result-frame RESULTS_DIR FRAME OUT.png`. Held-out = training-only fit; unplaced clicks count as misses
  (from `evaluation.json`). The older `calibration_records/fit_drivers/plot_gated_results_20261125.py` took its
  held-out numbers from the final refit, which was wrong; it is superseded.
- The per-frame EIS correction cannot be identified at the clicker events so far.

**First real rollout, Tutti 2026-11-13 (HS Boost, both rigs; 2026-11-28).** Driver
`calibration_runs/rollout/run_tutti.jl`, outputs under
`$CALF_ROOT/upload/results/calibrated_v2_rollout_20261128/tutti_20261113/`.
- Profile selection behaved as designed. A auto-selected `clicker_20260209_A_v2.json`, with a warning
  because the date is 11 days from that profile's window edge. B auto was refused: no B HS Boost profile
  covers dates before 2026-11-25, and the B remount date is unknown. The error lists the installed
  profiles and the explicit override. B explicit ran with the provisional `clicker_20261125_B_hs_boost_v2.json`.
- Sync: 6/6 anchors were inliers, residuals < 50 µs. Overlay videos were written, and
  `detection_pixels_valid.csv` has no NaN.
- About 64% of the pixel rows are NaN (status `nonfinite`). Almost all are **impossible TDOAs**: the
  plane-wave disk test fails (|uv| > 1), which v2 refuses rather than clamps. The legacy optimiser
  (`tdoa2dir`) always returns an angle, so the same clicks appeared there at extreme angles, mostly out of
  frame. Per-row reasons (T17/T23, 2026-11-29): impulsive NaN rows = impossible_tdoa (A 2280, B 2597) plus
  invalid_distortion (A 44, B 49: finite rays beyond the superview2d range). Tonal NaN rows are `no_direction`
  (the runner keeps no delays for them). Delays reach
  100 samples, against a physical maximum of 22.6 samples at 192 kHz. Sound speed (1450–1530 m/s)
  changes the fraction by only 3 points.
- **By time:** in 0–160 s and after 361 s the rig is out of the water (as the user noted); there,
  92–100% of rows are NaN. Underwater (160–361 s): A has 39–62% NaN, 19–53% outside the frame
  (clicks from outside the field of view), and up to 29% in frame.
- **Visual check (overlay frames):**
  - A (Feb profile): dots on the dolphin's melon (frames 11080–11085).
  - B (provisional): mixed. At frame 17734 one dot is on the head and the others are scattered. At frame
    20641 the dots are about 800 px from the dolphin. B is not trustworthy until its checkerboard and
    remount questions are resolved.
- `detection_pixels_valid.csv` drops only NaN rows; `outside_image` rows (e.g. px 9304) are kept on purpose.
  Use `detection_pixels_status.csv` == `ok` for in-frame points. **[todo]** Have the status file name the
  reason (`impossible_tdoa`, `behind_camera`, `outside_image_circle`) instead of a generic `nonfinite`, and
  print a per-run time-binned validity summary.

## 6. Data-sufficiency feedback

Exists now:
- `checkerboard_coverage_report.py quick`: PASS, or the exact LOW regions plus hatched cells.
- `checkerboard_coverage_check.py`: pass/fail per region.
- The prepare_v2 summary: events, sync anchors, A/B match rate.
- `fit_constrained_v2_session`'s lens-coverage report: events falling in under-covered lens regions.

**Turnkey driver (built 2026-11-29; plan `reviews/plans/calibrate-rig-turnkey-driver-2026-11-29.md`).**
Any camera and any array of 3 or more channels (rig file `rig.json`, contract `docs/calibrate_rig_contract.md`).
- **App:** the Calibration Assistant (`tools/calibrate_rig_app.py`; launchers in `tools/launchers/`, setup in
  `tools/launchers/SETUP.md`).
- **Driver:** `tools/calibrate_rig.py` (API: `docs/calibrate_rig_driver.md`). Stages S0 discover → S1 board
  coverage → S2 intrinsics (+ the image circle when detected) → S3 prepare (generic) + coverage gate →
  S4 AI pre-labels (optional, off by default; when on: codex terra → claude haiku → manual) → S5 human review → S6 fit +
  acceptance → S7 auto-install → S8 optional dolphin spot check (off unless a recording is given: about 30 video frames with the `Impulse6_srpPhat` dot, ticked by a person) → S9 final report.
- **"Check my data" (pre-check):** coverage maps, galleries of every detected frame, and a per-setting
  sufficient / marginal / insufficient verdict with recording instructions (`tools/calibrate_rig_reports.py`).
  Before review it uses rough sound-only positions, which overstate the top third (echoes). After review it
  uses the marked positions.
- **Acceptance** (`calibration_records/preregistration/acceptance_v1.*`): lens coverage, gated held-out
  < 3°, beats the uncalibrated baseline, ≥ 6 of 9 regions, rotation within 2° of the previous profile. A
  failure installs the profile as **provisional**, with the reasons. Installs never overwrite: new
  `registry_v2_1.json` entries; the only change to an existing entry closes the previous open-ended window
  (with a backup and a change log).
- **Runtime for any rig:** `run_contiguous_folders_calibrated_2_1(folder, rig; res_dir)`, with per-row status
  reasons and a validity summary.
- **Status:** tested on synthetic generic rigs and on the A/B data piecewise. A full end-to-end run (T18) is
  next. macOS/Windows untested.
- **Acceptance applied to the six 2026-11-25 fits: all would be provisional.**
  - A lens coverage is LOW in every mode (the 2026-11-27 boards).
  - B lenses are borrowed from A.
  - Off A held-out is spoiled by the anomaly block.
  - Boost does not beat the baseline.
  - B rotations are 3.1–3.6° from Feb.

  The installed registry was not changed.
- **Outlier study** (`calibration_records/fit_reports/outlier_study_20261129.md`, preregistration v7):
  - 73% of the > 15° errors point up (p = 3e-6), and 90/97 are also wrong for the baseline (acoustic):
    consistent with surface reflections.
  - Received level predicts them best (AUC 0.83), but no single-rig flag met the pre-registered bar.
  - A relative-level confidence hint needs a fresh session (v8).

## 7. Change log (key decisions)

- 2026-11-16: v1 diagnosed (degenerate B, parameter trade-offs). v2 adopts zero offsets, runtime c, a lens prior, and an explicit device.
- 2026-11-16: GoPro SuperView in every clip; stabilisation mode per clip (EISA/ZFOV) becomes part of the profile identity.
- 2026-11-16: per-frame drift-aware sync (61–65 ppm Zoom↔GoPro). Overlay frame numbering fixed (0-based floor; the old path drew 1–2 frames late). NaN rows crashed the overlay.
- 2026-11-28: checkerboard lens family `superview2d` selected in every mode. The coverage report becomes step 1.
- 2026-11-28: prepare_v2 takes about 2 min per session instead of about 2 h. Human review replaces AI-only labels.
- 2026-11-28: new sessions show that an acoustic quality gate is required (cross-rig match plus GCC closure).
- 2026-11-28: Off-mode image-circle mask (A Off: r 1395 px, 96% of the frame inside; 1% margin kept although the port outline is slightly flatter at the bottom corners).
- 2026-11-28: label-free gate (pre-registration v5) and marked-only label policy (v6). Off fitted with the image circle; Off is the most accurate mode on clean clicks.
- 2026-11-28: the review is simplified to mark/unmark only. Medium is derived (marked = underwater), as the user decided; the 6 sessions were re-sealed.
- 2026-11-28: first real rollout (Tutti 2026-11-13). Selection and refusal work; NaN pixels are impossible TDOAs (acoustic, mostly out-of-water parts), refused by design rather than clamped.
- 2026-11-29: turnkey driver, generic rigs, pre-check, acceptance_v1 and never-overwrite install built (T15–T23). The three machine freezes were local CPU hardware errors, not code (calibration_runs/crash_probe/REPORT.md, local note only).
- 2026-11-30: the Nov-2026 A profiles are marked provisional per acceptance_v1 (files unchanged, still selectable). Deployment mode decided: **Stabilisation Off on both rigs**, to be confirmed with a new Off clicker session (A+B together) and new checkerboards (B all; A Off/On bottom third). Quickstart: docs/clicker_calibration_v2_quickstart.md.
- 2026-11-30: calibrated multitdoa runner `run_contiguous_folders_multitdoa_2` with `set_rig_calibration!`/`set_rig_calibration_auto!` (Impulse5/6 now go through the profile; impossible delays are refused, no longer clamped) and the dolphin spot check as S8 (T26; plan reviews/plans/calibrate-rig-multitdoa-spotcheck-2026-11-30.md).
- 2026-12-01: final code review (T27) and fixes of groups A + C (T28); generic-rig plan approved.
- 2026-12-01 → 07: generic rigs (T29). Synthetic rigs fitted; the old device (IP camera + NI recorder) calibrated as rig calf_hk_old, provisional. Matched-filter sync bursts per recording and a 0.207 s picture lag (generic_v2–v4).
- 2026-12-07: new boards (dense scan, partial boards, view picker): B's own lenses. Clicker 2026-12-03 (A+B Off/Off, A Boost + B On). Merged 11-25 + 12-03 fits (v8 merge rules): B Off and B HS EIS fitted, A Off and A HS Boost provisional. Focal-bounds bug fixed. Installs committed; superseded profiles archived.
- 2026-12-08: set the rig once, profile chosen per folder; pin by setting; runner block default and no-click guard; examples src/run_multitdoa_3.jl / 3.1.jl verified on TDA 2026-02-06 for A, B and the old device. App: AI off by default, review scope in the UI, one-port remote access.
- 2026-12-09: `render=true` fixed: the recorder sound in the rendered video is placed like the CSV frames (per-recording sync, drift, picture lag); the old device's join works; far-off dots no longer stop the overlay. CSV guard: a per-recording piece maps only into its own video (TDA frames unchanged). Verified on TDA 2026-02-06: Old and B sound within ~1 ms of the marker frames (hand-off §11).
- 2026-12-10: dot colour bands became a per-device analysis setting (`rgb_bands`, `rgb_bands_tonal`): config.jl default, device setters, `set_rig_calibration!` table, user global, runner keyword. Old device blue band up to 160 kHz; `sig2rgb` never NaN; warnings and error.txt for bands that do not fit; analysis settings template; colour notebook (hand-off §12).
- 2026-12-10: `sync_delay.csv` written again (compact; one row per stretch of a recorder file filmed by one video file, in file time; old columns first) and Audacity labels in video time (`combined_*__audacity_video.txt`, and `_rendered.txt` with render). error.txt starts afresh per run.
- 2026-12-10: how to sync raw files yourself: docs/sync_delay.md (table, formulas), docs/sync_simple.md (two numbers, ffmpeg; since 2026-12-28 part of docs/sync_delay.md), docs/sync_browser.md + tools/web/sync_player.js (browser playback, tested in Node).
- 2026-12-11: optional click feature table and click-train association in the runner (`click_features`, `click_trains`, off by default; `src/clicktrain_runner.jl`, Python copy in `src/python/clicktrain/`), with Audacity and Raven labels per click and per train; `run_multitdoa_3.jl` flags `--folder`, `--click-trains`, … On the reference D3 labels it reproduces the light run byte for byte (hand-off §13).
