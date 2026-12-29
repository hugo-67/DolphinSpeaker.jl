# Camera–hydrophone calibration v2: hand-off (updated 2026-12-11)

Wrap-up of the lead session that ran from 2026-11-16 to 2026-12-08: what was built, what was decided, where
everything lives, and what is still open. §1–§6 describe the system and the conventions; §7–§10 record the work from
2026-12-01 onwards (old device, new boards and clickers, merged fits, set-once usage, rendered video sound).
Start here, then use:
- `src/clicker_calibration/calibrations/README.md`: every installed profile, how one is chosen, and usage examples
  for A, B and the old device;
- `docs/clicker_calibration_v2_quickstart.md`: how to use it;
- `docs/clicker_calibration_v2_process.md`: results, history, change log;
- `docs/calibrate_rig_driver.md`: the driver API;
- `docs/calibrate_rig_contract.md`: rig file, profile and registry formats;
- `docs/calibrate_rig_biologist_guide.md`: the one-page user guide.

## 1. Where it started

`reviews/camera_calib_review_2026-11-15.md` showed the v1 clicker calibration was degenerate:
- delay offsets traded off against rotation, and the centre against the focal length;
- B collapsed to fy = 204 px.

The goal became:
- calibrations that work for rigs A and B on real recordings;
- in the end, a **reproducible, mostly code-driven, turnkey process for any new rig**, with exact feedback when
  data is insufficient.

Plans: `reviews/plans/read-reviews-camera-calib-review-2026-11-jaunty-nova.md` (v2),
`reviews/plans/calibrate-rig-turnkey-driver-2026-11-29.md` (turnkey),
`reviews/plans/calibrate-rig-multitdoa-spotcheck-2026-11-30.md` (in progress).

## 2. What exists now

**The physical model v2**:
- zero delay offsets, runtime sound speed, a robust rotation;
- a model ladder: M0 = rotation only, M1 = rotation + focal-length scale;
- pre-registered held-out selection (preregistrations v1–v7 in `calibration_records/preregistration/`).

**Lens.** GoPro SuperView needs the 2-D dewarp family `superview2d`, measured from checkerboards per
stabilisation mode (1.3–2.0 px held-out). The Off mode has a round image circle (r ≈ 1395 px); outside it
nothing is valid.

**Acoustic gate**: a click is used when heard by both rigs and GCC closure < 0.5 sample. Even after the gate,
12–35% of clicks are > 15° off for v2 and the uncalibrated baseline alike. These are acoustic outliers, mostly
pointing up (surface reflections?) — `calibration_records/fit_reports/outlier_study_20261129.md`.

**Installed profiles** (as of 2026-12-08): the full table is in `src/clicker_calibration/calibrations/README.md`
(and quickstart §6). Briefly:
- A HS Boost 2025-09-01 → 2026-11-24: fitted (Feb session + 2025-09 board).
- 2026-11-25 → 2026-12-02 (A and B Off/HS EIS/HS Boost): provisional; B's used A's lens.
- From 2026-12-03, merged 11-25 + 12-03 fits with each setting's newest board lens:
  - **B Off and B HS EIS: fitted** (B's own lenses);
  - A Off and A HS Boost: provisional.
- Old device (`calf_hk_old`, uhd_20) from 2023-10-06: provisional.

Registry: `src/clicker_calibration/calibrations/registry_v2.json` (1.0) + `registry_v2_1.json` (every install since the
turnkey system). Superseded profiles live in `calibrations/archive/` (their entries name `archive/<file>`).

**Turnkey system** (T15–T25):
- **App.** "Calibration Assistant": a local web app (`tools/calibrate_rig_app.py`, launchers in
  `tools/launchers/`).
- **Driver.** `tools/calibrate_rig.py`. Stages:
  - S0 discover → S1 "Check my data" (pre-check with galleries and verdicts) → S2 lens (+ image circle);
  - S3 prepare → S4 optional AI pre-marks → S5 human review (mark/unmark);
  - S6 fit + pre-registered acceptance (`acceptance_v1`) → S7 auto-install (never overwrites; failing checks →
    provisional; same-campaign re-installs supersede their own entry) → S8 optional dolphin spot check → S9 final
    report.
- **Generality.** Any camera, any array of ≥ 3 channels (`rig.json`), any audio format, three sync methods
  (camera audio, marked clap(s) with a drift prior, an offset).
- **Generic runtime.**
  - The user's multitdoa workflow, calibrated (2026-12-08): set the rig ONCE with `set_rig_calibration!(:A)` / `(:B)` /
    `("rigs/calf_hk_old.json")`, no folder.
    - Every `run_contiguous_folders_multitdoa_2(folder; res_dir)` then picks that folder's installed profile (camera
      setting + date) and records it in `calibration_used.json`.
    - `set_rig_calibration!(:A; setting="off")` pins one setting.
    - Runnable examples: `src/run_multitdoa_3.jl` (loop) and `src/run_multitdoa_3.1.jl` (three explicit steps).
    - Optional (2026-12-11, off by default): `click_features=true` / `click_trains=true` add the click feature table
      and the click-train association (§13).
  - `run_contiguous_folders_calibrated_2_1(folder, rig_file; res_dir)`: Impulse1 + tonal with video, per-detection
    status reasons.
- **End-to-end verified on the real A/B data** (T18). It reproduces the hand-made lenses, events, fits (rotation
  within 0.018°) and verdicts. Report: `calibration_records/fit_reports/t18_turnkey_e2e_20261130.md`.
- **Speed** (T25): one configuration 119 → 21.8 min; the full A/B campaign 94 → 56 min.
- **Defaults** (as of 2026-12-08):
  - checkerboard detection runs one fresh process per frame (bit-identical runs, ~3% slower;
    `--shared-board-detection` restores the old pool);
  - dense board scan with partial boards and a coverage/pose view picker (`board_scan="dense"`, since 2026-12-07);
  - S8 is off unless a dolphin recording is given;
  - **AI pre-marks OFF** (`prelabel="off"`, since 2026-12-07);
  - review scope chosen in the app (everything or gated, per campaign or recording);
  - merged multi-session fits for the D3 presets (`merge_sessions="auto"`, earlier sessions via `extra_sessions`);
  - the runner processes plain WAV in 3-minute blocks (`chunk_s=:auto`, since 2026-12-08).
- **App access from another computer:** `tools/calibrate_rig_app.py --host 0.0.0.0` (one public port; review pages and
  campaign files go through it, with campaign files sandboxed; the page needs the printed `?key=` address).
  `--allow-host NAME` locks the accepted names. Plain HTTP: over the internet, use a VPN or SSH tunnel.
- **Tests:** `julia --project=. test/runtests.jl` ([testing.md](testing.md)); `test/clicker_calibration/` (Julia, ~67.4k checks; registry tests read the committed snapshot
  `test/clicker_calibration/fixtures/registry_snapshot/` plus a generic live-registry check),
  `test/calibrate_rig/runtime/*.jl`,
  the Python tests (`test/runtests.jl python`), `tools/test_calibrate_rig*.py`, `test/calibrate_rig/`.

**Clock drift study** (another session, committed): recorder–GoPro drift is +60…+67 ppm and stable per rig. A
per-recording affine sync is within ¼ frame; the old constant delay is wrong by 1–8 frames.
`docs/sync_drift_study.md`.

## 3. User decisions (chronological, still in force)

- **Review = mark or unmark the clicker only.** Medium is an optional note, never used for fitting.
- **Install A now; B is provisional** until its checkerboards exist.
- **B remount: unknown.** The user will investigate another day (B's Feb→Nov rotation differs by 3.1–3.6°).
- **The end user is a non-technical biologist:** a web app, no CLI, plain language, the review UI opens
  automatically.
- **Turnkey:**
  - auto-discovery (any media extension, via ffprobe);
  - generic rigs;
  - "Check my data" before the full suite;
  - a final report;
  - automatic install that never overwrites (failing checks → provisional, but usable).
- **AI pre-labels:** optional and OFF by default (since 2026-12-07); when chosen: codex terra → claude haiku → manual; the user may choose harness, model
  and effort. **No real AI annotation runs for testing** (token cost); not today either.
- **Must run on Linux, macOS and Windows** (only Linux is tested so far — fine for now).
- **The Nov-2026 A profiles are marked provisional** per acceptance_v1 (files unchanged, still selectable).
- **Deployment mode: Stabilisation Off on both rigs**, to be confirmed with a new Off session.
- **Reproducible board detection is the default;** shared workers stay as an option.
- **The results folder is chosen in the app** (default `~/CalibrationAssistant/calibrations` when `CALF_ROOT` is
  unset).
- **S8:** no short-excerpt test (recordings start with set-up time). It is the multitdoa dolphin spot check, optional
  and off by default.
- **The machine freezes were local CPU hardware (i7-14700K machine-check errors), not code.** Code stays general
  and uses all cores. Only agents running heavy Julia on this machine prefix `taskset -c 16-27`.
  `calibration_runs/crash_probe/REPORT.md`. The user's fix: BIOS update + Intel Default Settings (still pending on
  2026-12-08). The faulty core is kernel core_id 24 = logical CPUs 12-13 (a P-core). On 2026-12-08 the user asked
  for the TDA runs to use all cores without pinning (they completed).

**Decisions from 2026-12-01 onwards:**
- **Generic rigs** (plan `reviews/plans/calibrate-rig-generic-rigs-2026-12-01.md`): synthetic first, then the old
  device. Amendments, each committed before the fits it governs:
  - generic_v2: brown_conrady with fx ≠ fy allowed for non-GoPro cameras;
  - generic_v3: the closure gate as a time, 2.6 µs;
  - generic_v4: matched-filter sync bursts + camera picture lag estimated on training clicks, with the measured
    +0.207 s as a check.
- **Review scope:** only the gated clicks unless the user picks "everything"; chosen in the app per campaign or
  recording. **AI pre-marks off by default**; the user marks by hand (old device, 2026-12-03 session).
- **Merged fits** (preregistration_v8_merge, approved 2026-12-07): one rig, setting and mounting per fit; each session
  keeps its gate, speed, sync and split. Rule 6: the partner rig is the one recorded at the same time, whatever its
  camera setting (A Boost + B On are paired).
- **Focal-bounds bug fix** approved and applied (ac45ecf). The amendment "always refine the focal length from the clicks
  (M1)" is **not** agreed; discuss first. Instead: re-film B Off (and A Boost) boards with tilted views (§9).
- **Commit the installed profiles** (A/B 2026-12-03 merged fits + old device): done (c20d2bf).
  - Superseded profiles are moved to `calibrations/archive/`.
  - The 2026-12-08 → 2026-12-07 approval-date typo in the v8 rules was fixed, and every recorded hash was carried
    through without refitting (7491e36).
- **Set the rig once:** the runner chooses the profile per folder (2026-12-08). App reachable from another computer
  on one port with a key.

## 4. Working conventions (for the next lead or agent)

- **Git:**
  - commit only this work, by explicit paths;
  - never stage others' pending files (`.CondaPkg/meta`, `.gitignore`, `docs/error.log`, `src/run_hydromoth.jl`,
    `src/run_syncVid.jl`, `scripts/`, `tools/clicktrain_agent_template/`, other sessions' `sync_drift_*`);
  - agents never use git;
  - **run `sync` after every commit** (a crash once wiped a fresh commit);
  - `.gitattributes`: Windows scripts keep CRLF, JPEGs are binary.
- **Existing functions** that predate 2026-11-16 are never edited: new `*_2` copies.
- **Agents (Herdr):**
  - at most 2 Opus + 3 Sonnet working at once;
  - a model and effort per task in every plan;
  - small fixes are done by whoever finds them, with no hand-offs;
  - before a NEW task, `/compact` an agent with a large context (send the raw `herdr agent prompt NAME "/compact"`)
    or start a fresh one;
  - briefs live in files (`calibration_runs/lead_notes/*.txt`);
  - the shared rules are in `calibration_runs/lead_notes/common.txt`.
- **Questions to the user** go through the question tool or the Telegram skill, never buried in a long reply.
- **hagent:**
  - the lead's Herdr name can be lost after a restart; restore it with
    `herdr agent rename "$HERDR_PANE_ID" cal2-lead-1116`;
  - a patched hagent (state dir independent of the current folder; name restore; send retry) is in
    `ai_coder_stuff/.claude/skills/herdr-agent/hagent`, for the user to install;
  - it appears to be installed now (it restores the lead's name by itself); still run hagent from the repo root.
- **Data:**
  - the calf root moves between mounts (`$CALF_ROOT`, now `/media/spin/anas2/data/calf`);
  - source data is read-only;
  - large outputs go under `$CALF_ROOT/upload/results/calibrate_rig_dev/`, not the repo (disk nearly full).

## 5. Open items and next steps

**Current state (2026-12-10):** all of §5's earlier items are done or superseded. Still open:
- **Calibration:**
  - the tilted-board recording (§9);
  - deciding on "focal from clicks";
  - the user judging the spot-check galleries (Tutti, 2025 old device);
  - Windows/macOS runs;
  - B's remount date.
- **Rendered video (§11):**
  - rig A was not rendered (only Old and B);
  - per-recording videos for the old device instead of one joined video were offered, not decided;
  - the user still has to watch `TT-shape/TDA_06022026_render_2/{Old,B}` (41 GB; Old there has the old colours) and
    `TDA_06022026_render_3/Old` (12 GB, the new colour bands).
- **Colours (§12):**
  - the ~3 kHz peak in the whistle rows on every device (pump or sync tone?): possibly false whistle detections;
  - KIV: move all analysis settings to a per-device config file (plan
    `reviews/plans/rgb-bands-analysis-setting-2026-12-10.md`).
- **Sync (§12b, §12c):**
  - `tools/web/sync_player.js` is tested in Node only, not yet in a real browser;
  - old scripts that read one `delay_s` (`add_offset_to_audacity_file` in `src/run_hydromoth.jl`, `webui_frame_offset`
    in `src/compare_tdoa.jl`) still ignore drift and per-recording offsets. Updating them waits for the other
    pending edits in `run_hydromoth.jl`; use the `_video` label files meanwhile.
- **Deletable result folders** (under `TT-shape/`):
  - `TDA_06022026_multitdoa_3_firstrun_errors` (1.9 GB);
  - `TDA_06022026_multitdoa_3/B_stopped_partial` (0.5 GB);
  - `TDA_06022026_rgb_check` (0.8 GB);
  - the render folders after watching.
- **This machine:** machine-check errors continue. Unpinned runs had ffmpeg segfaults on CPUs 12–13, a Julia
  segfault on CPU 5 and two full crashes (2026-12-09/10); retries succeeded. The user runs at full CPU until
  further notice; the BIOS update is still pending.

1. **Done (T26, 2026-11-30):** `reviews/plans/calibrate-rig-multitdoa-spotcheck-2026-11-30.md`.
   - **Setters** in `config.jl`: `set_rig_calibration!` (explicit, `force=`), `set_rig_calibration_auto!`,
     `clear_rig_calibration!`, `current_rig_calibration`; the logic is in
     `src/clicker_calibration/rig_setter_2_1.jl`.
   - **`run_contiguous_folders_multitdoa_2`** (`src/run_multitdoa_2.jl`): affine sync, exact frames, Impulse5/6
     through the profile, `<method>_status.csv`, no video work unless `render=true`. Long plain-WAV files run in
     3-minute blocks, with one click threshold per file.
   - **The S8 spot check** (`tools/calibrate_rig_spotcheck.py`): the default S8 mode, still off unless a recording
     is given. Option `smoke_force` and an app checkbox were added beyond the plan.
   - **Validation, Tutti 2026-11-13:**
     - Impulse1 equals T23's runner (17355/17355 rows; the blocks are identical to whole files).
     - Impulse5/6 move by a median of 37–52 px.
     - About 210 T5 clicks per rig become `impossible_tdoa` instead of being clamped.
     - Before → after: about 3 min and 12 GB whole-file; the 3-min blocks take 8.3 GB.
     - Galleries: `$CALF_ROOT/upload/results/calibrate_rig_dev/t26_multitdoa/blocks/{A,B}/spotcheck/index.html`.
       The user still has to judge them; no hit rate was decided.
   - **Open from T26:**
     - N ≠ 3 arrays have no closure gate (the gated methods are refused);
     - a pre-existing `process_detections` BoundsError (tonal clip past the end of a file): fixed 2026-12-08, since
       every plain WAV now runs in trimmed blocks;
     - off-picture pixels can be huge in the CSVs;
     - picks can fall where the camera is above water;
     - the new Results card has not been looked at in a browser.
2. **S8 stays off by default** (user, 2026-12-01): it needs a dolphin recording picked on the Results tab.
3. **Final code review done** (T27, codex gpt-6.2-sol/xhigh): `reviews/calibrate_rig_review_2026-12-01.md`, 1 critical,
   21 important, 3 minor.
   - Groups A + C (18 findings: affect A/B use or a fresh install; hardening) were fixed by T28 (claude opus/high,
     2026-12-01), each with a test: registry lock + one atomic replace per registry file, source fingerprints in
     stage keys, content-keyed fit/acceptance/install resume, exact-PTS frames and sample-based file starts in the
     multitdoa runner, per-chapter setting checks, unique campaign/recording ids, per-rig validity dates, a
     separate origin for campaign pages. Tutti A: every filmed row keeps its frame.
   - Group B (the generic-rig promise: I03, I05, I06, I08, I12, I21, M02, plus T28's leftovers) is the draft plan
     `reviews/plans/calibrate-rig-generic-rigs-2026-12-01.md`, to finish before a non-D3 or non-GoPro rig is
     calibrated.
4. **New recordings:** recorded and processed (§8). The boards of 2026-12-01 and the A+B clicker session of
   2026-12-03 gave B its own lenses and fitted Off/HS EIS profiles. Next recordings: the tilted-board routine in §9.
5. **Later or optional:**
   - the B remount date;
   - one small real AI pre-label test;
   - Windows/macOS runs (known risks: OpenCV with non-ASCII paths, `QUICK_COVERAGE.md` encoding, old
     `.venv/bin` defaults in `prepare_v2.jl`/`calibration_v2.jl`);
   - `brown_conrady` focal scaling for non-GoPro cameras (refused clearly today);
   - M3 offsets for arrays with N > 3 (diagnostic only);
   - the full test run peaked at 22–24 GB per 15-min recording; the block default (2026-12-08) keeps it at about
     10–17 GB;
   - the guide's screenshots predate the one-card checklist.
6. **Agents at hand-off:**
   - `cal2-t3-fit-1116`: compacted; the fitter author; for the B refit.
   - `cal2-t15-driver-1129`: compacted; the driver author.
   - Closed 2026-12-01 (work committed): T12, T16, T17, T22, T26, T27, T28.
   - `cal2-t29-generic-1201`: closed 2026-12-07 (generic rigs + old device, §7).
   - `cal2-t30-boards-1207` (claude opus): boards, clicker 2026-12-03, merged fits, one-port app, transfer analysis;
     idle, its work committed.
   - `cal2-t25-syncdrift-1130`, `sync-meas-1207`: the user's sync agents (drift study; old-device offset/drift).

## 7. Old device (2026-12-07, done; provisional)

Plan `reviews/plans/calibrate-rig-generic-rigs-2026-12-01.md` phase 2, rig `rigs/calf_hk_old.json` (IP camera 3840x2160
20 fps + NI recorder 500 kHz, calf_hk 0.4 m triangle, ch4 sync bursts).
- **Sync:** matched filter on the start (3 kHz) and end (2 kHz) bursts, per recording pair (protocol generic_v4,
  e2cf3b3); it agrees with the sync agent's `scripts/flac_video_sync_drift.py` to 0.0005 ms. Drift is per campaign
  (2023-10-06 clicker +20.8 ppm; 2025-10-06 -38..-59 ppm).
- **Picture lag:** the IP camera's picture lags its own audio; the rig declares +0.207 s (SD 0.027 s, measured on the
  2018 sync_test IP camera by the sync agent). The clicker data could not pin it down (flat criterion, estimate 0 ms),
  so the prior is used and the profile is provisional (v4 rule).
- **Lens:** brown_conrady fx != fy (generic_v2), 2.74 px held-out; board misses the bottom-left.
- **Profile:** `calf_hk_old__uhd_20__20231006__r2.json`, PROVISIONAL: held-out 2.32 deg vs uncalibrated 2.17 deg
  (28 clicks). Installed files in `src/clicker_calibration/calibrations/` are untracked (the user decides).
- **Comparison** (same 28 held-out clicks, median / within 5 deg): old `process_folder` Impulse2 4.75/57%; new
  method without profile Impulse5 4.33/54%; with profile Impulse2 2.39/79%, Impulse6 2.94/82%. The gain comes mostly
  from the measured lens and the sync, not from the clicker rotation fit.
- **Dolphin spot check** (2025 Old_device, six pairs): 15 of 30 picks in the picture; the lead's impression: only
  about 4 on a dolphin, the rest in open water. Not yet judged by the user. Gallery:
  `$CALF_ROOT/upload/results/calibrate_rig_dev/t29_old/campaign/smoke/calf_hk_old__d97d11d906/spotcheck/index.html`.
- **Open:** the 20-s pair 14.58.00 fails in the runner (BoundsError in the pre-2026-11-16 `extract_clips` when a file
  has no click; needs a guard in the new runner); runtime Impulse5 vs fit prediction ~53 px; the report could not read
  driver fit results before 92b2d1b (fixed).
- Details: `calibration_runs/lead_notes/t29_phase2_handoff.md` (local), `<t29_old>/compare_v4/comparison_v4.md`.

## 8. New boards and clickers, merged fits (2026-12-07, done)

- **Boards** (5815611; `calibration_records/fit_reports/t30_boards_20261207.md`):
  - dense scan, partial boards and a smart view picker are the driver default;
  - B's own lenses: Off 1.46 px, HS EIS 1.40 px. B's focal length is 6% longer than A's, so B's profiles need a refit;
  - A Off 1.49 px, with the bottom row covered.
  - The user's earlier "0 usable pictures" was a CPU fault (kernel core_id 24 = CPUs 12-13) that killed the worker
    pool. The pool now retries.
- **Clicker 2026-12-03** (4633a2a; `.../t30_clicker_20261207.md`):
  - A+B Off/Off and A Boost + B On, prepared in `$CALF_ROOT/upload/results/calibrate_rig_dev/t30_clicker/campaign`;
  - the A/B offset search was widened to 60 s (12-03: 2.19 s).
- **Merged fits** (a2e3851 v8 merge rules, 2c35dd1 code; `.../t30_merge_20261207.md`):
  - one rotation per (rig, setting) from 2026-11-25 + 2026-12-03, with per-session held-out, mount check and transfer test;
  - partner rig by simultaneous recording;
  - review scope (everything / gated) chosen in the app per campaign or recording.
  - The 11-25 sessions are the campaign's `extra_sessions`.
- **Done 2026-12-07:** the user reviewed (gated scope, no AI); merged fits installed and committed (c20d2bf):
  B off FITTED (M1, 1.81 deg held-out), B hs_eis FITTED (2.63), A off provisional (1.76), A hs_boost provisional
  (2.32, not better than uncalibrated). Transfer analysis and the focal-bounds bug fix (ac45ecf):
  `calibration_records/fit_reports/t30_transfer_20261207.md`. Registry tests now read a committed snapshot (8b1b173).
  Profile table: quickstart §6.

## 9. FOLLOW-UP when new checkerboard data arrive (agreed 2026-12-07)

**Why:** the clicks and the board lenses disagree on the focal length (B Off +11%, B On +4%; A Boost board focal 1520 vs 1601
px from the same clips), see `calibration_records/fit_reports/t30_transfer_20261207.md`. The lens tool's own check flags B Off
(diagonal FOV 88.8 deg vs about 92.4 expected). 103 of B Off's 115 views came from 2 of its 11 clips, probably a narrow
range of board angles. Square-on boards pin the distortion; only tilted boards pin the focal length.

**Recording routine** (B Off first; also A Boost; A Off bottom-right; B On optional), per setting:
- Same camera, setting, housing, underwater. The board is flat and rigid, with no glare.
- Distances: mostly 0.7-1.5 m (board about 1/4-1/2 of the picture width) plus a few at 2 m or more.
- 9 positions: centre, 4 corners, 4 edge middles (Off mode: inside the round picture).
- At each position, hold still 2-3 s for each pose:
  - square-on;
  - top edge away, then bottom edge away (30-45 deg);
  - left edge away, then right edge away (30-45 deg);
  - optionally a diagonal (one corner away).
- At a couple of positions, also turn the board 30-45 deg within its own plane.
- Keep all board corners visible where possible.
- About 45 poses, about 5 min per setting; one or several clips.

**Then:**
- Run S1/S2 (dense scan).
- Check that the board focal agrees with the clicks (B Off clicks: about 1230 px) and that the medium check passes.
- Rerun the merged fits.

**Optional tool addition (offered, not decided):** a data-check item that reports the spread of board tilts per setting and
warns when tilted views are missing.

**Not agreed:** a lens amendment "always refine the focal from the clicks (M1)". Discuss with the user before writing it. M1 already
competes under the current rule (after the `_cf_focal_bounds_2` fix).

## 10. Using the profiles, app access, clean-up (2026-12-07 → 2026-12-08)

- **Set the rig once** (87e0fe9).
  - `set_rig_calibration!(rig)` with no folder; every `run_contiguous_folders_multitdoa_2(folder; res_dir)` then
    selects that folder's profile (`_rs21_with_folder_profile_2` in `src/clicker_calibration/rig_setter_2_1.jl`) and
    restores all globals afterwards.
  - `set_rig_calibration!(rig; setting=...)` pins the newest installed profile of that setting.
  - `recording=` / `calibration_path=` work as before.
- **Runner fixes** (87e0fe9, `src/run_multitdoa_2.jl`):
  - `chunk_s=:auto` = 3-minute blocks for any plain WAV longer than 225 s, else one trimmed block. This fixes the old
    detector's end-of-file BoundsError and caps memory at about 10–17 GB (was 38.8 GB).
  - A file with no click train is processed uncoloured (neutral colour) instead of crashing in `extract_clips`.
- **Examples, verified on `TT-shape/TDA_06022026`**: `src/run_multitdoa_3.jl` and `src/run_multitdoa_3.1.jl`. Selected
  profiles: A `clicker_20260209_A_v2`, B `clicker_20260209_B_v2`, Old `calf_hk_old__uhd_20__20231006__r2`.
  - Every file completed; the two scripts' CSVs are byte-identical.
  - Results in `$CALF_ROOT/upload/results/TT-shape/TDA_06022026_multitdoa_3{,.1}/`.
  - Old device: each recording pair synced on its own (offset −0.49…−0.10 s; drift −39…−53 ppm from its own bursts;
    the last short file borrowed the session's drift), plus the 0.207 s picture lag.
  - A/B: one session-wide affine sync (+62.7 / +65.8 ppm). The overlay frame numbers include all of this
    (`_mt2_video_time` → `_mt2_frames_2`, exact frame timestamps).
- **App**:
  - `--host 0.0.0.0` with a key, then one public port (ab1db44, 69729da, 511f643, 33fb764);
  - AI pre-marks off by default;
  - review scope in the UI (2c35dd1);
  - final-report reading of driver fits fixed (92b2d1b).
- **Profiles folder clean-up** (608ae23): superseded profiles in `calibrations/archive/` (README there); the main
  `calibrations/README.md` lists every profile, selection and usage. Installs never reuse an archived name.
- **Dates:**
  - work dated 2026-12-08 in early notes really happened on 2026-12-07; reports renamed `_20261207` (759cdd8);
  - the v8 rules' approval date was corrected and every hash re-recorded without a refit (7491e36; the
    `registry_changes.log` "rehash" line lists the old → new sha256).

## 11. Rendered video: sound placed like the CSV frames (2026-12-09)

Plan: `reviews/plans/render-sound-sync-drift-lag-2026-12-09.md`. Code in
`src/run_multitdoa_2.jl`; `_mt2_render` (kept, no longer called) is replaced by `_mt2_render_2`.
- **What was wrong with `render=true`.** The markers were on the right frames (they come from the CSVs), but:
  - the old device's join failed: its camera's mu-law sound cannot be copied into MP4;
  - the recorder files were glued end to end and shifted by ONE offset (`combine_vidau(...; vidau_syncdiff)`). That
    ignored drift (A/B +63/+66 ppm, ~0.1 s by the end of the 26-minute TDA video), the old device's per-recording
    offsets (−0.49 … 3.05 s: recording 5's sound ~3.5 s early) and the 0.207 s picture lag;
  - the record pointed at the joined copy; a full joined copy of the recorder audio stayed in the results folder.
- **Now.**
  - `_mt2_join_video_2`: picture only, and it checks that every camera frame is in the joined video.
  - The overlay is drawn as before (`overlay_annotations_on_video`, untouched), only with rows within one dot radius of
    the image. Flagged directions far outside the picture project to pixels like 1e10, which stopped rig B's overlay.
  - `_mt2_add_sound_2` lays the recorder sound on the overlay video with `_mt2_output_map_2`: the same mapping as the
    CSV frames (sync pieces, drift, lag, exact chapters), measured on the overlay's own frame times.
    - Each (recorder file × sync piece × chapter) stretch is cut by samples and speed-corrected (`asetrate`,
      rounded to 1 Hz: ≤ 1 ms over a 9-minute chapter).
    - Each stretch is placed at its exact sample (`adelay`) and mixed. Sound the camera did not film is left out.
    - Loudness normalised as before; output AAC at ≤ 96 kHz, all recorder channels.
  - Frame k of the final video = `frame` k of the CSVs.
  - `calibration_used.json` → `render`: final video, segments, lag, rounding. A render failure no longer fails the run:
    `render_error`, status `completed_with_errors`.
  - Full ffmpeg threading: no `-filter_threads 1` as in `combine_vidau`. That workaround was likely the CPU fault below.
- **CSV guard** (`_mt2_with_pieces_2`): each per-recording sync piece knows its own video file. A sound recorded after
  its own video ended is now "not filmed" instead of landing on the next recording's first frames. TDA did not have
  such sounds: recomputing every TDA frame gives identical frames and `in_video` for A, B and Old.
- **Verified on `TT-shape/TDA_06022026`** (results in `$CALF_ROOT/upload/results/TT-shape/TDA_06022026_render_2/{Old,B}`).
  29 loud clicks per device, spread over the session; the recorder sound was cross-correlated with the final video's
  sound at the expected time:

  | Device | Misalignment | One frame | Click time inside its CSV frame |
  |---|---|---|---|
  | Old | median −0.03 ms, max 0.28 ms | 50 ms | 29/29 |
  | B | median 0.44 ms, max 1.02 ms | 16.7 ms | 29/29 |

  - B's overlay writer added 2 blank frames at the end. Camera frame k = overlay frame k was checked at frames 100,
    40000 and 95000; the run records a warning about it.
  - Run times: detection as before (B ~17–23 min, Old ~25 min); join + overlay 15–45 min; sound step 16–20 min.
  - Local check scripts (not in git): `calibration_runs/render_check_20261209/`.
- **This machine.** The first unpinned render attempts crashed inside ffmpeg (libx264, libswresample) on logical
  CPUs 12–13, with kernel machine-check errors, and the machine crashed once. That is the local CPU fault
  (`calibration_runs/crash_probe/REPORT.md`), not the code; retries completed.
- **Tests:**
  - `test/calibrate_rig/runtime/test_render_2.jl` (32026 checks): a click is heard during its marker's frame, with drift,
    lag, chapters, per-recording pieces and the guard; an ffmpeg end-to-end test places clicks to the sample;
  - `test_multitdoa_2.jl` render checks the record and the sound stream.

## 12. Dot colours as a per-device analysis setting (2026-12-10)

Plan: `reviews/plans/rgb-bands-analysis-setting-2026-12-10.md` (first draft `_v0`). Commits 58baadc, 8cc21fe, cfad869,
8c4b4ee, c60c4f9, 2a82284 and 51064ac.

- **Why.** The colour bands were fixed in `process_detections` (`src/aspod.jl`) at 1–30 / 30–60 / 60–96 kHz. The
  `rgb_bands` global set by `set_device__ophk_acoustic_D3` was never used. On the old device (500 kHz) everything
  above 96 kHz was ignored. On A and B, blue almost never wins, because their click energy ends around 65–80 kHz.
- **The user's rule.** Colour bands are an analysis setting, never calibration: the rig and profile JSON files stay
  untouched.
- **How a run gets its bands.** The global `rgb_bands` / `rgb_bands_tonal` is read by `process_detections` by default
  (`rgb_bands=rgb_bands`). The last one set wins:
  1. the `config.jl` default (note that `config.jl` applies `set_device__calf_hk` when it loads);
  2. the device setters;
  3. `set_rig_calibration!` / `set_rig_calibration_auto!`: the rig's entry in `ANALYSIS_SETTINGS_BY_RIG`, or the
     default bands for a rig that is not listed;
  4. `global rgb_bands = ...` set by the user.

  The runner keywords `rgb_bands=` / `rgb_bands_tonal=` apply to one run only. The detection preset that the
  calibration runs per folder (`set_device__ophk_acoustic_D3`) no longer resets the bands (`preset_bridge_2_1.jl`).
- **Values.**
  - A and B: 1–30 / 30–60 / 60–96 kHz.
  - Old: 1–30 / 30–60 / 60–160 kHz.
  - Whistles: the click bands (`rgb_bands_tonal = nothing`). The user chose not to give whistles their own bands
    for now.
  - The notebook `tools/analysis/rgb_bands_click_colours.ipynb` shows the spectra, colour shares and alternatives.
  - Whistle rows show a strong ~3 kHz peak on every device (pump or sync tone?), worth checking as possible false
    whistle detections.
- **Robustness.** `sig2rgb` (`src/dsp.jl`) was edited in place: identical output wherever it was valid, never NaN.
  - A band past fs/2 is cut. An empty or invalid band gives 0 for that colour. A band narrower than a bin uses the
    nearest bin. A wrong shape falls back to the default bands.
  - NaN channels count as 0. Silent clips are grey.
  - `check_rgb_bands` gives plain messages. `report_rgb_bands` writes a yellow warning and a line in
    `<results>/error.txt`, once per run; block mode writes to the run folder via `rgb_report_dir`.
  - `calibration_used.json` → `colour_bands`.
- **Template.** `config/analysis_settings.template.json` (documentation only) lists every analysis setting with
  today's values per device. It is generated by `tools/analysis/make_analysis_settings_template.jl` from the real
  setters and a calibrated activation.
- **KIV.** Move all analysis settings into a per-device config file (see the plan).
- **Rule change.** For backward-compatible extensions the user prefers editing the original function (with a test
  that old outputs are unchanged) over `_2` copies. `process_detections` and `sig2rgb` were edited this way.
- **Tests.**
  - `test/calibrate_rig/runtime/test_rgb_bands.jl`;
  - colour checks in `test_multitdoa_2.jl`;
  - the synthetic runner CSVs are byte-identical to before (73 files).
- **Verified on TDA 2026-02-06** (full CPU; Julia v2 suite 67422 pass).
  - B rerun: all 22 CSVs byte-identical to `TDA_06022026_multitdoa_3.1/B`, no `error.txt`.
  - Old rerun with `render=true` in `$CALF_ROOT/upload/results/TT-shape/TDA_06022026_render_3/Old`: its 67,792
    click dots went from R 26 / G 43 / B 32 % to R 27 / G 53 / B 20 %. The notebook predicted 27 / 53 / 19 %. No
    `error.txt`. The final video ends in `_DYnormalized-audio.mp4`.

### 12b. sync_delay.csv again, and Audacity labels in video time (2026-12-10)
- **Why.** The old runner (`run_contiguous_folders`) wrote `sync_delay.csv` (one delay per folder). The new runner
  wrote only `sync_affine.json`, so `add_offset_to_audacity_file(...; offset=:auto)` (`run_hydromoth.jl`) and the web
  UI frame offset (`compare_tdoa.jl`) found nothing.
- **`sync_delay.csv` now** has one row per stretch of a recorder file that one video file filmed. These are the
  stretches of `_mt2_output_map_2`, the CSV frames' own mapping.
  - The old columns come first (`delay_s` on the joined timelines at the row's start, as before; `confidence` empty).
  - Then `recorder_file`, `video_file`, `recorder_from_s`, `recorder_to_s`, `offset_s`, `drift_ppm` and
    `video_lag_s`, all in file-local time: picture time in `video_file` = `offset_s` + (1 + `drift_ppm`/1e6) ×
    recorder file time + `video_lag_s`.
  - Then `recorder_file_start_s` and `video_file_start_s`, the files' starts on the joined timelines.
  - Player algorithm and worked example: `docs/sync_delay.md`.
  - TDA: Old has 5 rows, each recording with its own video file, offset and drift, and lag 0.207 s. B has 5 rows,
    one per (recorder file, GoPro chapter) pair, with one drift (+65.8 ppm).
- **`combined_*__audacity_video.txt`** (picture time in the joined camera files) and, with render,
  **`combined_*__audacity_rendered.txt`**.
  - TDA Old: all 67,792 click labels map into both.
  - B: 228,014 of 245,252 (the recorder ran longer than the camera).
- **`error.txt`** now starts afresh with each run of a results folder.
- **Old scripts:** they still apply one delay, the first row's, so they miss drift and per-recording offsets. Use the
  `_video` label files instead of shifting labels.

### 12c. Syncing raw files yourself (2026-12-10)
- `docs/sync_delay.md`, "Joining the files with ffmpeg" (was `sync_simple.md`): two numbers per session (A/B: join the GoPro chapters picture-only with their time stamps,
  join the Zoom files, merge with one ffmpeg command) or per recording (the old device, with its picture lag).
- `docs/sync_browser.md` + `tools/web/sync_player.js`: browser playback of the raw files without joining (video as
  master clock, rate 1/k, gentle correction). Test: `node tools/web/test_sync_player.mjs`; it reproduces every TDA
  detection's `t_video_s` to within 0.001 µs, and the simulated loop stays within 4.3 ms.
- `docs/sync_delay.md`: the full table and formulas.

## 13. Click features and click trains in the runner (2026-12-11)
- **What.** Two optional steps at the end of `run_contiguous_folders_multitdoa_2`, both off by default, after
  `combined_impulse__audacity.txt` is written. Plan: `reviews/plans/clicktrain-runner-integration_2026-12-11.md`.
  - `click_features=true`: `combined_impulse__audacity__features.csv`, the click feature table
    (`extract_click_features`).
  - `click_trains=true` (implies the features): the static "light" click-train method on that table, then Audacity
    and Raven labels of every click with its train and of every train, on the joined recorder timeline and per
    recorder file. Outputs in `<res>/<folder>/clicktrains/`; the list is in the quickstart.
- **Code.**
  - `src/clicktrain_runner.jl`: `clicktrains_for_results_2` (also usable on an existing result folder),
    `clicktrain_features_2`, `clicktrain_params_2`, `run_clicktrains_2`, `clicktrain_raven_2`.
  - `src/python/clicktrain/`: a byte-identical copy of the skill's scripts and presets
    (`improvements/clicktrain_light_skill_20261210/clicktrain-annotation/`). The test
    `regression/tests/test_runner_copy.py` in the improvements folder fails while the two differ, so change the skill
    first and copy.
  - `src/run_multitdoa_2.jl`: keywords `click_features`, `click_trains`, `clicktrain_preset`, `clicktrain_params`,
    `click_features_kw`, `clicktrain_python`; a failure becomes `click_trains_error` and status
    `completed_with_errors`.
  - `src/run_multitdoa_3.jl`: flags `--folder`, `--click-features`, `--click-trains`, `--clicktrain-preset`,
    `--close-copies`, `--whole-files`.
- **How the features match one joined recording.** The D3 reference table was made from the three WAVs joined into
  one. The runner reads each recorder file once, plus a margin of its neighbours (the noise block that straddles the
  join and the click window), so a click near a file boundary sees the same samples and the same noise blocks.
  Peak times are put back on the joined timeline, and the bout and ICI columns are recomputed over the whole table.
  Memory stays at one recorder file.
- **Settings.** The D3 array (channels 3–5 on the 0.18 m triangle at 192 kHz, rigs A and B): channels 3–5,
  reference 5, 5 kHz high-pass, 0.15 ms lag search, preset `d3_dolphin_pool`. The detector's global `ref_channel` is
  3; the reference table used 5, and the preset's cue values were fitted on that table, so 5 is kept. Other arrays:
  preset `generic` with the sensors of `rx_vect`, the global `ref_channel`, `impulsive_band_pass`, `c`, and
  `max_tdoa_s = max(0.15 ms, 1.15 × aperture / c)`.
- **Checked on `Two-way_2males_06_10_2025/New_device`** (3 WAVs, 2.1 + 2.1 + 1.6 GB):
  - **The new steps alone**, on the reference detection labels
    (`results/tmp_20261007/.../New_device_short/combined_impulse__audacity.txt`, 135,200 lines): both label files
    are byte-identical to the light run's (`clicktrains__audacity.txt` md5 7f04107b…, `impulses_relabeled__audacity.txt`
    md5 4d144526…; 1,204 trains, 59,774 clicks in trains). The feature table equals the reference table, except 21
    rows whose values differ by one step in the last rounded digit (scattered in time, not at the file joins). The
    Raven tables hold the same labels and times as the Audacity files. Time: features 84 s, trains about 2 min.
  - **The whole runner**, `src/run_multitdoa_3.jl A --folder …/New_device <res> --click-trains --whole-files`
    (18.5 min in all; features 65 s, trains 153 s; status `completed`):
    - the same 135,200 detections with the same labels, but files 2 and 3 start 0.333 µs and 0.417 µs earlier than
      in the 2026-10-09 reference. The runner now uses exact sample counts (file 2 starts at 143,054,912 / 192,000 s);
      the old runner used durations rounded to the µs. The new times are the right ones;
    - every acoustic feature (TDOA, levels, spectrum) is identical; peak times move by up to 0.5 µs and 845
      intervals by 0.001 ms (one rounding step);
    - 1,203 trains (light 1,204) and 59,766 clicks in trains (light 59,774). Light's `train_1150` (8 irregular clicks
      at 1734.34 s, intervals 2.1–6.2 ms) now chains differently: only a 4-click piece forms and is rejected as too
      short. 23 rejected detections change their reject tag (echo / noise / weak / tonal). Every other train has the
      same clicks (against light: click F1 0.9999, pair F1 1.0000).
  - So the new steps reproduce light exactly on the same input; the one-train difference comes from the more exact
    detection times, and shows that a borderline train can flip on a sub-µs change.
- **Per-file Raven tables:** a train that crosses a file join is listed in the file where it starts; its end lies
  past that file's end.

