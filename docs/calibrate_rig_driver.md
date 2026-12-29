# calibrate_rig driver: API reference (T15, for the web app T16)

`tools/calibrate_rig.py` turns folders of recordings into an installed calibration. It is resumable and
reports in plain language what passed and what is missing. The web app (`tools/calibrate_rig_app.py`, T16)
uses only this Python API. The CLI is a thin wrapper over the same calls.

Plan: `reviews/plans/calibrate-rig-turnkey-driver-2026-11-29.md`. Rig file and profile spec:
`docs/calibrate_rig_contract.md`.

```python
import sys; sys.path.insert(0, "tools")
import calibrate_rig as cr
c = cr.open_campaign(paths=["/data/clicker_20261125", "/data/checkerboard_20261127"])   # or work_dir=...
c.precheck(on_progress=cb)        # "Check my data" (nothing fitted or installed)
c.advance(on_progress=cb)         # runs until a person is needed, a step fails, or everything is done
c.checklist()                     # one card per camera setting (+ a few general items), worst first
c.review_targets(); c.finish_review(session_dir, "Abel")
```

## 1. Calls

| call | returns | notes |
|---|---|---|
| `discover(paths, exclude=(), workers=8, on_progress=None)` | `Inventory` (a dict) | Read-only and writes nothing. Takes every file under the paths, with any extension. |
| `open_campaign(work_dir=None, paths=None, rig=None, options=None)` | `Campaign` | Creates or reopens a campaign. A new campaign needs `paths`. With no `work_dir`, the work dir is `<root>/<campaign>/`, where `<root>` is `$CALIBRATE_RIG_WORK_ROOT`, else `$CALF_ROOT/upload/results/calibrate_rig`, else `~/CalibrationAssistant/calibrations` (any OS, nothing machine-specific), and `<campaign>` is derived from the folder names plus a short hash of their full paths (T28), so the same folders reopen the same campaign and two surveys with the same folder names stay apart. An existing work dir (also one named the pre-T28 way) is reopened only when its state lists exactly these folders (`find_campaign_dir`). `rig` is a rig path, rig dict, preset id or a list of them. A work dir inside a source folder is refused (`ValueError`, plain message). |
| `Campaign.status()` | dict | `{campaign, work_dir, paths, stages:[{id, title, status, message, started, finished, level}], next, needs_person, failed, finished, busy, precheck, counts, rigs, options}`. Cheap; it never walks the folders. |
| `Campaign.precheck(on_progress=None, force=False)` | verdict dict + `items` | Runs S0, the (full) prepare of every clicker session (T21) in the session dirs S3 uses, then T22's `run_precheck`; the board size it finds is kept for S2. Writes `precheck/report.html` (serve the whole `precheck/` folder: relative links), `precheck/verdict.json` and the checklist. It is cached by an input hash; `force=True` reruns it. On a missing part: `{"status": "failed", "items": [...]}`. |
| `Campaign.advance(until=None, on_progress=None)` | `status()` | Runs the stages in order. It stops at `needs_person`, at `failed`, or after the stage `until`. Done stages whose inputs did not change are skipped. |
| `Campaign.checklist()` | `[item]` | General questions first, then one card per camera setting, then the few other general items (section 4). Also writes `checklist.json`, `checklist.md` and `checklist_details.json`. |
| `Campaign.detail_items()` | `[item]` | Every step item the cards are made from, worst first (also in `checklist_details.json`). |
| `Campaign.review_targets()` | `[{session_id, rig_id, setting_id, session_dir, label, n_frames, ingested, receipt_sha256, review_command}]` | `review_command` is the argv that starts the review UI (`clicker_session_v2.py review <dir>`; the app adds `--port`/`--reviewer`, or calls T21's functions directly). |
| `Campaign.finish_review(session_dir, reviewer)` | `{ok, message, remaining, receipt?}` | The "Finish review" button: ingest + seal, then S5 is re-checked. It never raises for a person's mistake (undecided frames, empty name, wrong folder); `message` says what to do. Call `advance()` afterwards to continue. |
| `Campaign.set_rig(rig, source="user")` | `{rig_id, problems:[str]}` | The rig wizard's Save. `problems` is a list of plain messages from `check_rig`. The rig is stored in `<work>/rigs/<rig_id>.json`. |
| `Campaign.assign_camera(camera_key, rig_id)` | — | Answers "Unknown camera": every video of that camera belongs to the rig. |
| `Campaign.set_setting(recording_id, setting_id)` | — | Answers "Which camera setting is …?". |
| `Campaign.set_sync(session_id, method, offset_s=None, events=None)` | — | Answers "Sound and video not lined up". `method` is `camera_audio`, `marked_event` (`events=[{t_video_s, t_rec_s, video_file?}]`) or `offset` (`t_video = t_rec + offset_s`). |
| `Campaign.exclude_session(session_id, excluded=True)` | — | "Continue without this session". |
| `Campaign.set_options(**opts)` | — | Changes options. Only the stages that read an option rerun. |
| `Campaign.inventory()`, `.rigs()`, `.resolve()`, `.report_spec()` | dicts | Read-only views. `resolve()` gives `{videos, boards, clickers, rigs}`: which rig and setting each recording belongs to. |
| `list_rig_presets()` | `{rig_id: rig}` | T20's `src/clicker_calibration/rigs/*.json`. A built-in copy of the A/B presets is used only when those files are missing. |
| `new_rig_template(identity, rig_id=None, n_channels=None)` | rig dict | The wizard's prefilled skeleton (camera match and one setting, taken from a video's identity). Sensors are left empty. In the "Unknown camera" form, the template comes from a video paired with a recorder file (with `n_channels` from that recorder), else from a video with its own sound, else from the first video. |
| `check_rig(rig)` | `[str]` | Plain-language problems (contract §1.3); `[]` means usable. |
| `launch(work_dir, action="advance" \| "precheck", until=None, force=False)` | `BackgroundRun` | **Recommended for the app.** Runs the whole precheck or advance in a separate, detached process. Raises `CampaignBusy` at once when the campaign is running, and `ValueError` for an unknown action or campaign. |
| `BackgroundRun.poll()` / `.wait(timeout=None)` | dict | `{run_id, action, state: starting \| running \| done \| failed \| busy \| cancelled, pid, started, finished, progress: {stage, message, fraction} \| None, result, message (plain), detail (technical)}`. `result`: for precheck `{settings: {key: verdict}, report_path, verdict_path, items, status}`; for advance, `status()`. A worker that died without finishing reads as `failed` ("Press Continue to run it again"). |
| `BackgroundRun.cancel()` | dict | Stops the worker and everything it started (Julia, ffmpeg); the interrupted stage is marked failed, so Continue resumes it. |
| `latest_run(work_dir)` | `BackgroundRun \| None` | Re-attaches after the app restarts. Status file: `<work>/runs/<run_id>.json` (written atomically by the worker; the pid sits beside it in `<run_id>.pid`). |

Errors the app should catch: `CampaignBusy` (another window holds `<work>/.lock`; show its message) and
`ValueError` (bad input; plain message). Every other failure is turned into a `failed` stage plus a FAIL
checklist item.

**Progress callback:** `on_progress({"stage": id, "message": str, "fraction": float | None})`, the same
shape as T22's. A callback that raises is ignored. A long job reports the last line of its log as the message.

**Concurrency:** `precheck`, `advance` and `finish_review` take an exclusive non-blocking OS lock on
`<work>/.lock`: `fcntl` on POSIX, `msvcrt` on Windows, one `FileLock` class in `tools/run_calibrate_job.py`.
The OS releases it when the process dies. Called in-process, they are safe from a worker thread of a
threaded server. Every part that forks or is heavy runs in a CHILD process through the job runner, and no
signal handlers are installed in the caller. This covers T22's `run_precheck` (its board engine forks),
`build_final_report`, Julia, and the lens measurement, all through `Campaign.call_in_process`. `launch()`
isolates the whole run as well. `status()` reads the in-memory state. After a background run, reopen with
`open_campaign(work_dir)` to read the file. A stage left `running` when nobody holds the lock (for example
after a crash) is marked `failed` on open with "Press Continue to run it again".

## 2. Options (`state.options`)

| key | default | meaning |
|---|---|---|
| `campaign` | from the folder names | name of the campaign |
| `pattern` | `None` (detected) | checkerboard inner corners, e.g. `"9x6"` |
| `thresholds` | `None` (T22 defaults) | pre-check / coverage-gate thresholds, passed to T22 |
| `prelabel` | `"off"` | `"off"` (no AI; the default since 2026-12-07), `"default"` (codex terra → claude haiku → manual, T16's chain), or `{harness, model, effort}` |
| `smoke` | `False` | S8, **optional**: a folder (a dolphin recording) or `{rig_id: folder}`; `True` = the first clicker folder of each rig; `False` = skip. CLI `--smoke [FOLDER]`; app: "Optional: test on a dolphin recording" on the Results tab. |
| `smoke_mode` | `"spotcheck"` | `"spotcheck"`: calibrated multitdoa runner in 3-minute blocks, then a gallery of picked detections to tick (§3a). `"full"`: the whole `run_contiguous_folders_calibrated_2_1` run (slow, ~1.35 GB per minute of recording). CLI `--smoke-mode`. |
| `smoke_method` | `"Impulse6_srpPhat"` | spot check: the localization method whose dots are judged (`--smoke-method`) |
| `smoke_n` | `30` | spot check: number of pictures (`--smoke-n`) |
| `smoke_force` | `False` | spot check: use the new profile although the recording's date or setting is not the one it was installed for (`set_rig_calibration!(...; force=true)`; shown as a warning). CLI `--smoke-force`; app: checkbox. |
| `registry` | `None` | install target (file or dir); `None` = `CLICKER_REGISTRY_V2`, else the installed registry |
| `fit_preregistration` | `None` | `None` = the tracked `calibration_records/preregistration/preregistration_v6.json` for the GoPro + D3 presets and `preregistration_generic_v4.json` for every other rig (T29 phase 2: `_v2` lets a non-GoPro camera's lens be brown_conrady with fx ≠ fy; `_v3` also makes the closure gate a time, 2.6 µs, which preparation's gate (the data check, the review scope) uses too, as the session's `gate_closure_s`; T29 v4: `_v4` adds the matched-filter sync for sync-tone rigs and, for a rig that declares `camera.video_lag_s` with its sd, the picture lag estimated from the training blocks and checked against it); the effective file is always written into the fit config, its content keys the fit folder, and it is checked before the data check (T29), before S3 and in Setup (T28) |
| `board_max_views` | `100` | T29 phase 2: rigs other than the GoPro + D3 presets put at most this many checkerboard views per setting into the lens fit (spread over the clips, 40 per clip at most as before); `None` = 40 per clip only. Changing it re-measures the lens |
| `review_scope` | `None` | T29 phase 2: which pictures the AI pre-marks and the person reviews. `"gated"` = only the frames of clicks the fit can use (preparation's label-free gate passed, a valid direction, sync mapped to one frame, heard by the partner rig when there is one; `<session>/review_scope.json`, bound to frames.csv); the other frames are sealed as `excluded`. `"all"` = every frame (before T29). `None` = gated for every rig except the GoPro + D3 presets (all). T30c: also a dict `{"*": campaign default, <session_id>: "all"\|"gated"}` (per-session choice; the app's card "Which pictures do you want to check?" on step 3 sets it via `Campaign.set_review_scope`, and `review_scope_overview()` gives both picture counts and the review time with and without AI suggestions, 1.5 / 3 s a picture). Fixed once the session's review is finished (a change is refused with a plain message) |
| `workers` | `None` = every core (`default_workers()`: the CPU affinity on Linux) | parallel ffprobe, board detection, lens-fit and data-check workers |
| `board_scan` | `"dense"` | T30: the data check and the lens scan every `board_scan_step`-th frame of each checkerboard video at 900 px wide (`findChessboardCornersSBWithMeta` + `CALIB_CB_LARGER`, so boards cut by the picture edge or the image circle count with every visible corner), judge blur on the board itself (edge width), and pick the views over the whole setting: near-duplicate poses out, then the view that adds the most rarely covered picture cells and new pose first, up to `--max-views` (120 for the presets; `board_max_views` for other rigs). Only the picked frames are extracted at full size, where the ladder detection runs, extended by `CALIB_CB_LARGER`. A board worker that dies (segfault, out of memory) is retried and logged to `docs/error.log`. `"sampled"` (CLI `--sampled-board-frames`): the earlier 3 frames per second with 40 views per clip. Part of the S1/S2 keys only when dense, so earlier campaigns re-measure on their next run. Lens tool: `checkerboard_intrinsics.py run --scan [--scan-step K]` (its default stays the sampling, so earlier lens runs reproduce) |
| `board_scan_step` | `3` | T30: with `board_scan` dense, scan every k-th frame (1 = every frame; at 60 fps 3 = 20 frames per second) |
| `merge_sessions` | `"auto"` | T30c: fit ALL reviewed sessions of one (rig, setting) together (`fit_constrained_v2_1_sessions_2`, one mounting: one rotation and focal scale, one lens; each session keeps its gate, sound speed and split; held-out also per session). `"auto"` = on for the GoPro + D3 presets when there is more than one session; `True`/`False` = always/never (CLI `--merge-sessions auto\|on\|off`). A merged fit needs the merge rules `calibration_records/preregistration/preregistration_v8_merge.json` and also reports the installed earlier profile of the setting on every session (transfer test). Part of the S6 key only when not at its default |
| `extra_sessions` | `[]` | T30c: sealed session folders of EARLIER calibrations (same rigs), e.g. `.../t25_full/sessions/off_01__ec5104f50b/gopro_d3_A`, merged with this calibration's reviewed sessions of the same rig and setting (CLI `--extra-session DIR`, repeatable). A folder without a finished review, without its delay table (`estimator_review.csv`) or of another rig is left out with a plain item. No automatic search across calibrations yet |
| `isolated_board_detection` | `True` | default: one fresh process per checkerboard frame, so board detection is bit-identical on every run (OpenCV's `findChessboardCornersSB` depends on earlier calls in its process; with shared workers ~7% of borderline frames changed between two runs; cost ~+3% detection time). `False` (CLI `--shared-board-detection`): the shared worker pool. Lens tool: `checkerboard_intrinsics.py run --shared-detection` / env `CHECKERBOARD_ISOLATED_DETECTION=0`. |
| `sound_speed_m_s` | `None` | S8 fallback when the rig has none (else 1530) |
| `simulate` | `False` | **testing and app development only**: `SimulatedHooks` write small fake outputs for every stage within seconds |

CLI: `--pattern`, `--prelabel default|off`, `--prelabel-harness/--prelabel-model/--prelabel-effort`,
`--registry`, `--no-smoke`, `--simulate`, `--rig` (repeatable), `--campaign`, `--work-dir`.

## 3. Stages and state

`<work>/state.json`, schema `calibrate_rig/1`:
`{schema, campaign, created, updated, work_dir, paths, options, rigs:{rig_id:{path, sha256, source}},
overrides:{cameras, settings, sync, excluded_sessions}, stages:{id: {status, started, finished, outputs,
verdict:{level, items}, message, input_hash, runs}}, precheck, jobs}`.

Status values: `pending | running | needs_person | done | failed | skipped`.

| stage | title shown | what it does | output (under `<work>/`) | needs a person when |
|---|---|---|---|---|
| `S0_discover` | Find and identify the recordings | ffprobe each file (T21 `media_identity.identify`), link chapters, group folders, match rigs | `inventory.json` | unknown camera; setting not unique; a camera-audio rig whose video has no sound |
| `S1_board_coverage` | Check the checkerboard and clicker coverage | = `precheck()` (reused when the pre-check is current); prepares the sessions fully, in `sessions/` | `precheck/`, `sessions/` | — |
| `S2_intrinsics` | Measure the camera lens | `checkerboard_intrinsics.py run --pattern <the data check's size>` per (rig, setting), then image-circle **detection** (written only when black corners are found, whatever the mode). T29: any frame size (the tool reads it from the clips); for rigs other than the D3 presets the clips' camera identity (with the rig's camera name) goes in with `--camera-identity`, so the lens file carries the canonical camera key; every lens family is fitted and the preregistered rule picks one (`selection.lens_family_choice`; generic-2 rule via `--lens-rule generic-2` for non-presets). T29 phase 2: for non-presets at most `board_max_views` (100) board views per setting go into the fit (`--max-views`, spread over the clips), since S2 time grows with the views. Frames wider than 2704 px (the old device's 4K) are searched for the board at 1152 px wide and the corners mapped back and refined at full size (`detect_scale_2`): at full 4K size OpenCV found the old device's board in 1 of 60 frames, at 0.3 in 60 of 60; GoPro 2.7K and smaller frames are searched exactly as before. T30: with `board_scan` dense (the default) the tool runs `--scan --scan-step <board_scan_step>` (scan, pick, extract the picks; see the option); a data check that stopped with an error reads as a FAIL with "press Check my data again", never as "0 usable pictures" | `intrinsics/<rig>__<setting>__<hash>/` | — (no boards → `skipped` + MISSING) |
| `S3_prepare` | Prepare the clicker recordings | reuses the data check's sessions (T21 reruns only the rough positions, with the measured lens), then T22's `clicker_coverage_verdict` gate per (rig, setting) | `sessions/<group>__<hash>/<rig>/` | sync failed (`needs_sync`), recording refused, or no session |
| `S4_prelabel` | AI pre-marking of the clicker | T16 `prelabel_runner.run_prelabel` per session; an existing `prelabels.csv` is reused and the AI is NOT run; any failure → manual. T29 phase 2: first writes `<session>/review_scope.json` (option `review_scope`); the AI and the review see only those frames. T29 v4: a session not yet reviewed whose videos another session of the same rig in this campaign has a FINISHED review of (it was prepared again, e.g. with another sync or picture lag, so other pictures were chosen) gets those human marks as pre-marks in `prelabels.csv` (`clicker_session_v2.previous_marks_2`: the same picture → its mark; else between the marks of the pictures around it (≤ 0.3 s); else the earlier mark of the same click; annotator `previous-review:...`, the note says which); then no AI is run | `<session>/calibrate_rig_prelabel.json` | — |
| `S5_review` | Your review of the clicker positions | done when every session has a valid `human_confirmation.json` | — | until every target is ingested |
| `S6_fit` | Calculate the calibration | T17 runner, stages fit+acceptance, one sealed session per (rig, setting), or (T30c `merge_sessions`) all reviewed sessions of the (rig, setting) plus `extra_sessions` in one merged fit; every setting in ONE Julia process | `fits/<rig>__<setting>__<hash>/` | no lens for a setting |
| `S7_install` | Check and install the calibration | T17 runner, stage install (always installs; provisional on failed criteria; never overwrites); one Julia process | `…/install.json` | — |
| `S8_smoke` | Test run on one recording | spot check (§3a): `set_rig_calibration!` + `run_contiguous_folders_multitdoa_2` for every rig in one Julia process, then the pictures. `smoke_mode="full"`: the generic runtime runner (T23) as before. | `smoke/<rig>__<hash>/` (spot check: `…/spotcheck/index.html`, `spotcheck.json`, `answers.json`) | — (failures are WARN) |
| `S9_report` | Final report | T22 `build_final_report(out_dir, report_spec())` | `report/index.html` | — |

**Idempotence and invalidation.** Each stage stores `input_hash`, a hash of its own inputs: S0 hashes the
file listing (path, size, mtime); later stages hash their plan slice, the rig hashes, the options they read
and the upstream `outputs.fingerprint`. A rerun skips a stage whose hash is unchanged. A change reruns
exactly the stages it reaches. Session, intrinsics and fit dirs carry a hash of their inputs in their name,
so changed inputs make a new dir and **old dirs (and a person's review work in them) are never deleted or
overwritten**. A finished session dir whose manifest says `complete` is reused; it is prepared again only when
its lens prior changed (`calibrate_rig_session.json` `lens_prior_used`), and then T21's stage cache reuses every
step and only rewrites the pre-check table (rough positions).

**Speed.** Nothing is computed twice and every core is used:
- `workers` defaults to every core;
- the data check prepares the sessions once, fully, for S3 (a light prepare cost as much, since both extract the
  frames), with `session_tasks` sessions at the same time (one per 12 threads and 6 GiB free: frame extraction fills the CPU) and `frame_tasks`
  ffmpeg jobs (half the cores, shared; each ffmpeg decode already uses about 3 threads);
- the board size is probed once (T22's data check, first setting) and given to the other settings and to S2;
- per-frame board results (probe, detection) are cached by the frame's pixels in `<work>/cache/board_frames/`
  (`CHECKERBOARD_FRAME_CACHE`, set for every job), so S2 reuses the data check's detections exactly;
- S6, S7 and S8 each start ONE Julia process for all settings / rigs;
- the test run reads video timestamps from the container packets (`fit_folder_sync_affine_packets`), not by
  decoding every frame, and writes no overlay video.

**Jobs.** Long stages run through `tools/run_calibrate_job.py`, the portable job runner (Linux, macOS,
Windows; psutil process trees). It writes the same receipts as `run_clicker_job.py` and shares the same
heavy-job lock file, so the two runners queue behind each other. Every child Python is started as
`python -X utf8 -I ...` (`py_cmd`), because on Windows `-I` ignores `PYTHONUTF8` and the default code page
would break non-ASCII names. The driver's own files are read and written as UTF-8. Progress messages
skip juliaup's update notice and bare JSON punctuation. The receipt goes to
`<work>/jobs/<name>__<time>/result.json`, the job log to `process.log`, and failures are appended to
`docs/error.log`. Unexpected Python errors in the driver are also appended to `docs/error.log`
(worker `calibrate_rig`).

## 3a. Dolphin spot check (S8)

Runtime (`src/run_multitdoa_2.jl`, `run_contiguous_folders_multitdoa_2`): `run_contiguous_folders_multitdoa`
with the active rig calibration (`set_rig_calibration!`, `config.jl`; logic in
`clicker_calibration/rig_setter_2_1.jl`), the affine sync and exact chapter frames, no video work unless
`render=true`. Impulse5/6 directions go through the calibration. It writes the same overlay CSVs per method plus
`<method>_status.csv` (`row, frame, time_s, t_video_s, in_video, chapter, frame_pts_s, kind, file, status,
closure_samples, closure_ok, residual_samples, srp_score, level_db, snr_db, train_id, train_size,
angle_gain_deg_per_sample, uncertainty_px, px, py`), `frame_map.json`, `calibration_used.json`, `sync_affine.json`.
Since T28: the frame is the last frame whose exact PTS (container packets) is at or before the click (`chapter`,
`frame_pts_s`); recorder files are placed by the sync's sample counts (`recorder_file_starts_s`); a click the camera
did not film keeps its status row (`in_video=false`) but has no pixel in the drawable CSVs; a cached
`sync_affine.json` is reused only with the same sync settings, drift prior and tools (`runner_sync_key`); a results
folder equal to or inside the recordings folder is refused before anything is written. On D3-format media a failed
camera-audio fit falls back to the marks or offset the person gave. Long recorder files (plain WAV) are cut
into blocks (`chunk_s`): one click threshold for the whole file, so impulse detections match a whole-file run;
the tonal noise level adapts per block, so the tonal detections differ from a whole-file run.

Pictures (`tools/calibrate_rig_spotcheck.py`): `spotcheck(res_dir, method, n=30, bins=15, out)`. Picks use only
acoustic quality (filmed, in a click train, direction possible, GCC closure ≤ `closure_max`; then loudness, low
closure and residual), the best ⌈n/bins⌉ of each equal part of the video time, at least 1 s apart. Where the dot
lands is never used; picks outside the picture are listed separately with counts. Ticks are saved to
`answers.json` (app route `POST /api/spotcheck/answer {id, folder, pick, answer}`; command line:
`calibrate_rig_spotcheck.py serve`). Since T28 a pick id is `<method>:<row>:<hash>` of what is judged (recorder
time, frame and its PTS, the dot, the profile file and sha256): a rebuilt gallery whose row shows something else
gets a new id, and answers of pictures that are gone move to `answers_archive.json`. A runner result with failed
recorder files gives `complete: false`, `failed_files` and a warning in the gallery, and an `S8.<rig>.incomplete`
WARN item. In the app, campaign files (reports, galleries) are served by a second server with their own file token,
reached through the app's port (T30d, see "App network access") with a sandbox CSP: they run in an opaque origin and
can only read campaign files and save the spot-check tick. `hit_rate(out)` gives the line of the final report; new ticks make S9 rerun
on the next Continue. Nothing is judged automatically.

## 4. Checklist: one card per camera setting

`checklist()` returns (and writes to `checklist.json`, schema `calibrate_rig/checklist/2`):
1. the general questions (items with a `form`, `blocking` or `session_dir`: unknown camera, setting, sync, review);
2. ONE CARD per camera setting (rig + setting), worst first;
3. the few other general items that need attention (e.g. a missing tool, unreadable files, a failed test run),
   and the final report. Step items that are only "OK" are left out (they are in the reports).

A card is an item (so any item renderer shows it) with a `card` key:
```json
{"id": "card.gopro_d3_B/off", "stage": "S7_install", "level": "WARN", "title": "GoPro B, Stabilisation off",
 "detail": "Installed, marked provisional: the lens was measured on another camera; ...",
 "action": "<the actions joined>",
 "card": {"rig_id": "gopro_d3_B", "setting_id": "off", "verdict": "Provisional",
          "actions": ["Film the checkerboard with GoPro B in this setting: ...", "..."], "report": "<work>/report/index.html"}}
```
- `verdict`: `Ready` (PASS) | `Provisional` (WARN) | `Needs more recordings` (MISSING) | `Not installed`
  (WARN while not calculated yet, FAIL when refused or failed).
- `actions`: at most 3, deduplicated, each under 200 characters, built from the structured results (the data
  check's low regions, T17's failed criteria, a borrowed lens) by `tools/calibrate_rig_cards.py`.
- A step item belongs to a card when its id names `<rig_id>/<setting_id>`; data-check items are therefore
  replaced by the card, which uses the fit and install results as soon as they exist.
- The details (every step item) stay in `checklist_details.json`, `detail_items()` and the reports.

Step items (the input of the cards, and the general items):

```json
{"id": "S0.camera.TestCam_X1", "stage": "S0_discover", "level": "MISSING",
 "title": "Unknown camera: please name it",
 "detail": "2 video recording(s) come from a camera this program does not know (TestCam, X1, 320x240, ...)",
 "action": "Open 'Rig settings' and either pick the rig this camera belongs to, or create a new rig: ...",
 "blocking": true,
 "form": {"kind": "new_rig", "camera_key": "TestCam|X1", "template": {"...rig.json skeleton..."}, "recordings": ["..."]}}
```
- `level`: `PASS | WARN | MISSING | FAIL`. Items are sorted worst first, and ids are stable across reruns.
- `title`, `detail` and `action` are plain language; `action` is always "what to do next".
- Optional keys:
  - `blocking` (true: the stage waits for an answer);
  - `form`, which the app turns into a form:
    - `new_rig` → wizard (then `set_rig` or `assign_camera`);
    - `pick_setting` `{recording_id, rig_id, choices}` → `set_setting`;
    - `sync` `{session_id}` → `set_sync`;
    - `exclude_session` `{session_id}` → `exclude_session`;
  - `session_dir` (review items);
  - `path` (report);
  - `files` (skipped files);
  - `verdict` (pre-check verdict word);
  - `detail_technical` (for the maintainer; hide it by default).
- Pre-check verdicts map `sufficient → PASS`, `marginal → WARN`, `insufficient → MISSING`. The S3 gate maps
  `ok / marginal / insufficient / missing` to PASS / WARN / MISSING / MISSING.
- "Not available yet: …" (FAIL) means another task's file is not installed. The run resumes at that
  step once it is.

## 5. Discovery rules

- Every file under the inputs, in any extension; the campaign's work dir is excluded.
- Classification: an empty file → skipped. ffprobe unreadable → skipped ("not a video or sound file"). A
  real video stream that is not cover art → video, unless it is a still image (an image demuxer or ≤ 1
  frame), which is skipped. Audio streams only → audio.
- Multi-file recordings, per folder and kind, in time order:
  - video: GoPro chapters (`GHccNNNN`, `GXccNNNN`, `GOPRNNNN`/`GPccNNNN`), else contiguous creation times
    (±2 s) with the same camera and setting;
  - audio: BWF timecode contiguity (`time_reference`, ±10 ms), else numbered parts (`take_0001`,
    `take_0002`), else contiguous times;
  - parts must share channels and sample rate.
- Start times: the file's time tags; T29 phase 2: a file without any (the old device's `.mkv`/`.flac`) gets the
  date-time written in its name (`20231006_11.37.13_log.flac`, `2025-10-06_14-27-56.wav`, `20251006_142756.mkv`;
  `start_source: "file name"`), so its video and recorder files pair by time. The runtime's profile choice reads the
  recording date the same way (tag, else file name, else the file time, with a warning).
- Sessions (one per folder):
  - video + audio → clicker. Each video recording is paired with the sound recording(s) that really
    overlap it: more than min(30 s, 25 % of the shorter recording). Recorder clocks can be minutes off, so
    an edge overlap does not count. With no overlap, the pairing is a guess (WARN). A sound file that
    overlaps no video → "not used" (PASS item);
  - video only → checkerboard;
  - audio only → WARN.
- Clicker sessions of different rigs with the same setting and overlapping times get the same group
  label, so T21 cross-checks them (A/B recorded together).
- T29 (per-recording sync): a folder whose camera's rig declares `sync.mode = "per_recording"` is not chained (each
  file its own recording), and its video k + recorder file k (same count, in time order, overlapping) become ONE clicker
  session (`sync_mode: per_recording`) whose pairs preparation syncs one by one. A generic rig (not a GoPro + D3 preset)
  without a mode gets the same when its folder holds two or more separate video recordings, each with one recorder file.
- Recording ids are `<parent>__<folder>__<first file stem>`; a name shared by several recordings (`take.mov` +
  `take.wav`, or the same folder names under two inputs) gets the media type, then a hash of its files, and keeps
  the shared name as `legacy_id`: a setting answer saved under it is not applied (the person is asked again) (T28).
- Files replaced in place (same name, other size or time) are new inputs for the data check, the lens and the
  preparation (their keys hold `[path, size, mtime_ns]`): a new folder is made, the earlier one and its review are
  kept. Stages finished before T28 are accepted once and keyed by their sources from then on (T28).
- Dates (T28): `valid_from` is the earliest clicker take of THAT rig and setting (or the declared re-mount date,
  checked against that rig's takes only). A take without a recording date is never replaced by today's date: S6
  asks for the date (MISSING item).
- Camera key: T21's `camera_key` (GPMF CASN, else serial, else make|model). With none,
  `unnamed:<w>x<h>@<fps>:<codec>`.
- Rig: an override, else the unique campaign rig whose `camera.match` fits, else a matching preset (added
  automatically), else the single campaign rig with an empty match `{}` ("any video"), else "Unknown
  camera". Setting: T21 `match_rig`, or an override.
- Dry run on the real A/B data (`test/calibrate_rig/driver`, 2026-11-29): 47 files, 6 skipped, 6 clicker
  sessions and 3 board groups (A only). The pairing is the same as the hand-made prepare_v2 plans
  (Boost = `261125_003.WAV` for A and B; `261125_002.WAV` is not used). MISSING: no B checkerboards.

## 6. Interfaces called (owners)

| hook | called as | owner |
|---|---|---|
| identity | `media_identity.identify(path)`, `match_rig`, `setting_matches`, `camera_matches` | T21 |
| prepare | `julia tools/run_calibrate_prepare_generic.jl PLAN.json` (via run_calibrate_job), PLAN `{sessions:[{session_dir, session, mode, rig_path, setting_id, videos, audio, sync?, lens_prior?}], cross_check, mode, session_tasks, options:{frame_tasks}}` (`prepare_sessions_generic_2`); reads `<session_dir>/prepare_generic_manifest.json` `{status: complete \| light_complete \| needs_sync \| refused \| failed, message}` | T21 |
| pre-check | `calibrate_rig_reports.run_precheck(out_dir, checkerboard=[{rig_id, setting_id, setting_label, videos}], sessions=[dirs], pattern, thresholds, workers, on_progress, expected=[{rig_id, setting_id, setting_label}])` | T22 |
| S3 gate | `calibrate_rig_reports.clicker_coverage_verdict(rows, width, height, thresholds)` with the rows of `<session>/precheck_events.csv` | T22 |
| final report | `calibrate_rig_reports.build_final_report(out_dir, spec)`; `spec = Campaign.report_spec()`. Falls back to a short built-in page | T22 |
| intrinsics | `checkerboard_intrinsics.py run --device <rig_id> --eis-mode <eis or setting> --clips clips.csv --out <dir>`, then `calibrate_rig.py _image-circle RUN_DIR` (detection-based) | existing |
| pre-labels | `prelabel_runner.run_prelabel(session_dir, choice, on_progress=None) -> {status: done \| manual \| skipped, harness, model, message}`; `choice` = `"default"` or `{harness, model, effort}` (`"off"` never reaches it). **Expected file `tools/prelabel_runner.py`: tell T15/the lead if you name it differently.** | T16 |
| ingest | `clicker_session_v2.ingest(session_dir, reviewer)` (SystemExit messages translated) | T21 |
| fit / install | `julia tools/run_clicker_fit_install_v2.jl CONFIG.json [CONFIG.json ...]` (all settings of a stage in one process; exit 1 when any failed, each CONFIG's `fit_install_log.json` says which); CONFIG `calibrate_rig/fit_install_config/1` with `stages` `["fit","acceptance"]` (S6), then `["install"]` (S7); reads `acceptance.json`, `install.json`, `fit_install_log.json` | T17 |
| spot check | a generated `spotcheck_run.jl` (paths from `spotcheck_config.json` in `ARGS`, one per rig; writes `spotcheck_status.json` `{status, results_dir \| message}`), then `calibrate_rig_spotcheck.spotcheck(res_dir, method, n, out)` via `call_in_process` | T26 |
| smoke (`smoke_mode="full"`) | a generated `smoke_run.jl` with no paths in its code (they come from the `smoke_config.json` files in `ARGS`, one per rig, run one after the other; each writes `smoke_status.json`; on Windows every path handed to Julia uses forward slashes): `run_contiguous_folders_calibrated_2_1(folder, rig_path; res_dir, c_m_s)` if defined (T23), else `run_contiguous_folders_calibrated(folder, :A/:B; calibration_path=<installed file>)` for the D3 presets | T23 / existing |

## 7. Tests

```sh
.venv/bin/python -I -m pytest -p no:cacheprovider -q tools/test_calibrate_rig.py test/calibrate_rig/driver
.venv/bin/python -I -m pytest -p no:cacheprovider -q tools/test_calibrate_rig_spotcheck.py
julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_multitdoa_2.jl
```
- `tools/test_calibrate_rig.py`, about 5 s, on synthetic folders made with ffmpeg at test time: a non-GoPro
  video with audio plus a 4-channel FLAC, GoPro-named video-only chapters, a BWF recording in two parts,
  junk files with odd extensions, a still image, an mp3 with cover art, and a video with a `.weird`
  extension. It covers discovery, grouping, resume, invalidation, the simulated full flow with review,
  stub failures, lock and crash recovery, checklist wording, the CLI, and (T25) every-core workers, the data
  check's prepare reused by S3, the board size handed to S2, one Julia job per stage, the per-setting cards and
  the board frame cache.
- `test/calibrate_rig/driver/test_driver_portable.py`, about 7 s: per-OS venv python, forward slashes, the
  default work root (no machine paths), import without `fcntl`, `FileLock` on POSIX across processes and
  the Windows branch through a fake `msvcrt`, the job runner (env, failure logging, timeout kills the whole
  tree, safe from a thread, serialised), `call_in_process`, `launch`/`poll`/`wait`, dead-worker detection,
  `cancel` killing the tree, and a smoke script with no pasted paths. A real Windows or macOS run still
  needs a machine of that OS.
- `test/calibrate_rig/driver/test_driver_real_dry_run.py`: discovery + S0 on the real A/B folders,
  read-only (it checks that the source folders are unchanged); skipped when the data is absent.

## App network access (2026-12-07)

`tools/calibrate_rig_app.py --host 0.0.0.0 [--allow-host NAME]` listens on the network (default 127.0.0.1).
- The main page from another computer needs `?key=<app token>`; the printed address includes it.
- Host names (2026-12-07):
  - Default (127.0.0.1): only 127.0.0.1 and localhost.
  - `--host` without `--allow-host`: ANY host name or address works, including a router's DNS name and a forwarded
    port of another number. The protection is the `?key=` page address and the app token. In this mode the page,
    which holds the token, needs `?key=` under every name except 127.0.0.1/localhost, even from this computer
    (DNS rebinding). A review save must carry the page's own Origin.
  - `--allow-host NAME` (repeatable) locks the names to the ones given, plus 127.0.0.1/localhost, and the port must be
    the app's own. Any other name gets a plain message that says which option to change.
- ONE port (T30d, `make_server_2`): only the app's port binds `--host`. The files server and each review server keep
  their own random port but bind 127.0.0.1 only; the app forwards to them, so only the app's port has to be opened or
  forwarded (firewall, router). Every URL handed to a page is a path on the app's port:
  - `/review/<review key>/...` -> that session's review server. The review key is random, handed out only through the
    API (`/api/review/open`, app token); the page uses relative URLs. Trusted app code, same origin. A POST's Origin
    must be the app's address; the app rewrites Host and Origin to the internal address.
  - `/files/<file token>/<campaign id>/...` -> the files server. Every response gets
    `Content-Security-Policy: sandbox allow-scripts allow-popups allow-forms allow-downloads; frame-ancestors 'self'
    http://<host>` (no allow-same-origin), `nosniff` and `no-store`: campaign HTML (reports, data-check pages,
    galleries) runs in an opaque origin and cannot read the app page, its token, its storage, or call the API.
  - `POST /api/spotcheck/answer` with the FILE token (the gallery's tick, Origin `null`) -> the files server; the CORS
    preflight (`OPTIONS`, Origin `null`) is answered for that route only, and file responses to an Origin `null`
    request carry `Access-Control-Allow-Origin: null` (the gallery reads its `answers.json`). With the app token the
    same path is the app's own route.
  - Forwarding: GET/HEAD/POST, responses streamed in 64 KB pieces, status and content type passed on, hop-by-hop
    headers dropped, 120 s timeout, a plain 502 message when the internal server is gone, 404 for an unknown review key.
  `make_server` (separate ports on the same host, T28/I17) is kept for its tests; `main()` uses `make_server_2`.
- Changing the custom AI command is refused from other computers.
