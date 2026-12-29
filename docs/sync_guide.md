# Synchronization guide: how recordings are lined up

Start here to understand how this repo puts a camera's picture and a recorder's sound on the same clock, what a run
writes. Written 2026-12-27; formats and numbers were checked on real results.

| Part | For |
|---|---|
| [1. The short version](#1-the-short-version) | everyone |
| [2. The rigs](#2-the-rigs) – [4. How each rig is synced](#4-how-each-rig-is-synced) | understanding the sync |
| [5. Running it](#5-running-it), [6. The output files](#6-the-output-files) | using the results |
| [7. Building the viewer](#7-building-the-viewer) | where to find it |
| [8. Accuracy](#8-accuracy-and-limits) – [10. Code map](#10-code-map) | reference |

All pages about sync:

| Page | For |
|---|---|
| this one | how each rig is lined up, what a run writes, how exact it is |
| [sync_delay.md](sync_delay.md) | camera and recorder of **one rig**: the table, its formulas, joining files with ffmpeg |
| [session_sync_format.md](session_sync_format.md) | **all rigs** of a session on one clock: the table and its formulas |
| [sync_browser.md](sync_browser.md) | the ready browser player for one rig |
| [multi_rig_viewer.md](multi_rig_viewer.md) | building a viewer |
| [calibrate_rig_sync.md](calibrate_rig_sync.md) | reference: all sync methods and settings |
| [session_runner.md](session_runner.md) | running a session |

## 1. The short version

- A rig is one camera plus one multi-channel recorder. They have separate clocks, start at different moments, and run
  at slightly different speeds.
- A run finds two numbers that link them, an **offset** and a **drift**, plus a fixed **picture lag** for the old device:

  ```
  picture time in the video file = offset_s + k × time in the recorder file + video_lag_s        k = 1 + drift_ppm / 1e6
  ```
- **`sync_delay.csv` holds these numbers for every stretch of every file.** With it and the original media, a player
  needs nothing else to stay in sync.
- **`<method>_status.csv` holds every detection** with its recorder time, video time, frame time and pixel.
- `tools/web/sync_player.js` already plays the original video files with recorder sound in sync in a browser.

What one run does, per recording folder:

```
find the files → pick rig + calibration → SYNC camera and recorder → detect clicks and whistles in the sound
   → time differences between hydrophones → direction → pixel in the video → frame on screen at that moment → files
```

## 2. The rigs

| | GoPro rigs A and B | Old device |
|---|---|---|
| Folder names | `New_device/A`, `New_device_B`, `New_device`, ... | `Old_device`, `Old_acoustics`, `Acoustics`, ... |
| Video | several `.MP4` chapters of one continuous recording | one `.mkv` per recording of up to 6 min |
| Picture | H.264, 2704×1520, 59.94 fps | H.264 or HEVC, 3840×2160, 20 fps, **some frames missing** |
| Camera sound | AAC, 48 kHz: hears the pool | 8 kHz: carries the sync tone, not the pool |
| Recorder | Zoom F6 `.WAV`, 192 kHz, 24-bit, 5 channels | NI recorder `.mat` or `.flac`, 500 kHz, 4 channels |
| Hydrophone channels | 3, 4, 5 (1 and 2 are a mix of them) | 1, 2, 3 (channel 4 is the sync tone) |
| File layout | recorder files follow each other without a gap | each video has its own sound file; unknown pause between recordings |
| Rig file | `src/clicker_calibration/rigs/gopro_d3_A.json`, `..._B.json` | `rigs/calf_hk_old.json` |
| How the rig is recognised | camera serial number | `.mkv` videos |

Other rigs can be described with a `rig.json`; their sync methods are in [calibrate_rig_sync.md](calibrate_rig_sync.md).

## 3. The time axes

Most viewer bugs come from mixing these up.

| Name | Zero | Where it appears |
|---|---|---|
| **recorder file time** `r` | first sample of one recorder file | `recorder_from_s`, `recorder_to_s` |
| **joined recorder time** | first sample of the folder's first recorder file | `time_s`, `combined_*__audacity.txt` |
| **video file time** `v` | start of one video file (`video.currentTime`) | `frame_pts_s` |
| **joined video time** | start of the folder's first video file | `t_video_s`, `combined_*__audacity_video.txt` |
| **frame number** | first frame of the first video file = 0, counted on through all files | `frame` |

```
joined recorder time = recorder_file_start_s + r          joined video time = video_file_start_s + v
```

- `t_video_s` is **picture** time: the 0.207 s that a run assumes for the old device are already in it. Do not add them again.
- "Joined" means the files end to end. For the old device this is **not** clock time: the pauses between recordings are
  left out.
- `chapter` in the detection tables is the 1-based number of the video file, in the order of `frame_map.json`.

## 4. How each rig is synced

### GoPro A and B: by the pool sound both devices heard

One offset and one drift for the whole folder.

1. The recorder files are joined; so are the camera's sound tracks (the padding at the end of each AAC track is removed).
2. 6-second pieces of recorder channel 1 are searched in the camera sound (200–800 Hz), giving a rough line.
3. About 20 pieces spread over the recording are matched again at 48 kHz (200 Hz–10 kHz).
4. A robust straight line through those matches gives offset and drift. Pieces that do not stand out or do not fit the
   line are dropped; with too few left the sync fails instead of guessing.

Code: `fit_folder_sync_affine_packets` (`prepare_generic.jl`) → `prep_synchronize`, `prep_fit_sync` (`prepare.jl`) →
`_fsync_assemble` (`folder_sync.jl`), all in `src/clicker_calibration/`. Drift is typically +60 to +66 ppm: 0.1 s over 26 minutes.

### Old device: by a tone recorded on both sides

One offset and one drift **per recording**, because the offset changes every time (from −2.2 s to −0.1 s in the 66 recordings studied).

1. Each recording has a 0.25 s, 3 kHz tone at its start and a 2 kHz tone about 27 s before its end. Both are wired to
   recorder channel 4 and to the camera's sound input.
2. Videos and sound files are paired by the date and time in their names.
3. Each tone is timed on both sides with a matched filter. Start and end tone together give offset and drift.
4. **Only one tone usable:** it gives the offset; the drift comes from the session's other recordings, or is taken as 0 when none has two tones.
5. **No usable tone:** that recording is left out and the others continue.
6. The run then adds a fixed picture lag of 0.207 s from the calibration. Measurements do not support it: see [section 8](#picture-lag-known-not-corrected-yet).

Code: `_rs21_session_files_2`, `_rs21_pair_by_time_2!` (`rig_setter_2_1.jl`), `pg_sync_per_recording_2`,
`pg_sync_from_tone_mf_2` (`sync_generic_2.jl`), `_mt2_drop_unsynced_2!` (`src/run_multitdoa_2.jl`). Which old sessions have
no tone at all: `improvements/old_device_sync_tone/REPORT.md`.

### Older runners

| Function | Sync |
|---|---|
| `run_contiguous_folders_multitdoa_2` (used by `src/runners.jl`) | offset + drift, exact frame times. **Use this one.** |
| `run_contiguous_folders_calibrated_2_1`, `run_contiguous_folders_2` | offset + drift |
| `run_contiguous_folders`, `run_contiguous_folders_multitdoa` | one constant delay, no drift |
| `process_one_set`, `process_folder` | one constant delay per file pair, no drift |

Results of the constant-delay runners have a `sync_delay.csv` with only `foldername,delay_s,confidence`. The viewer cannot
use those: run the folder again with `src/runners.jl`.

### Lining up different rigs with each other

A run treats every rig on its own. `src/sync_rigs.jl` puts A, B and the old device of a session on one clock, by the sound they
share, and writes `session_sync.csv`: [session_sync_format.md](session_sync_format.md). How well it was tested:
`improvements/sync_cross-device_elighter/PLAN.md`.

## 5. Running it

```
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>" --dry-run      # look first
julia --project=. --threads=auto src/runners.jl "<session folder>" "<results folder>"
```

About 15–20 minutes per rig. Each rig gets its own results folder, `<results>/A`, `<results>/B`, `<results>/Old_device`.
Add `--click-trains` for click trains and `--render` for a finished video. All options: [session_runner.md](session_runner.md).

The data folder is never written to. The sync is stored in the results folder and reused by the next run when the media
and the sync settings are unchanged (`--sync-refit` forces a new one).

**Did the sync work?** In `calibration_used.json`: `status` is `completed`, or `completed_with_errors` with the files that
were left out in `file_errors`; `sync_fit.status` is `valid`. When the sync fails, `status` is `failed`, `error` says why,
and there is no `sync_delay.csv`.

## 6. The output files

### Needed by a viewer

| File | What it is |
|---|---|
| `sync_delay.csv` | **the sync**: one row per stretch of a recorder file filmed by one video file |
| `<method>_status.csv` | **all detections** of one method: times, frame, pixel, quality |
| `detection_pixels__color255_webui__<method>.csv` | how to draw them: colour, opacity, shape. **Same rows, same order** as the status file |
| `frame_map.json` | video files in order, `fps`, frames per file, frames before each file, first and last frame time |
| `calibration_used.json` | rig, status, warnings, left-out files, colour bands, recorder start times |
| `rig.json` | hydrophone channels (`array.sensors[].recorder_channel`), sample rate, reference hydrophone |

**`sync_delay.csv`**: `foldername, delay_s, confidence, recorder_file, video_file, recorder_from_s, recorder_to_s, offset_s,
drift_ppm, video_lag_s, recorder_file_start_s, video_file_start_s`. Use `offset_s` and `drift_ppm`. `delay_s` is an old,
approximate value kept for old scripts. For a `.mat` recording `recorder_file` is the `_1.mat`; it stands for both halves.

**`<method>_status.csv`** (one row per click, or per frame of a whistle):

| Column | Meaning |
|---|---|
| `row` | row number, the link to the drawing file |
| `kind` | `impulsive` (click) or `tonal` (whistle) |
| `file`, `time_s` | recorder file; **joined** recorder time. File time = `time_s − recorder_file_start_s` |
| `t_video_s` | joined video (picture) time |
| `chapter`, `frame_pts_s` | video file number and the time **in that file** of the frame on screen |
| `frame` | frame number over all video files, from 0 |
| `in_video` | `false`: the camera was not filming; do not draw |
| `px`, `py` | pixel in the original picture, origin top left; `NaN` when there is no valid direction |
| `status` | `ok`, `outside_image`, or why there is no pixel: `outside_image_circle`, `invalid_distortion`, `impossible_tdoa`, `behind_camera`, ... |
| `train_id`, `train_size` | detector's click group (simple rule; for real trains use `clicktrains/`) |
| `closure_ok`, `closure_samples` | do the three hydrophone delays agree? `false` = less reliable direction |
| `snr_db`, `level_db` | loudness over the background, and absolute. The background is that of the 3-minute block, so `snr_db` can jump by several dB at a block border; `level_db` cannot |
| `uncertainty_px` | estimated direction uncertainty in pixels |

Clicks come first, then whistles; the rows are **not** sorted by time. Quality columns are empty for whistles.

**Drawing file**: `frame, px, py, radius, r, g, b, a, shape, type`. Colours are 0–255 (0–1 in `detection_pixels.csv`).
Red, green and blue are the energy in the low, middle and high band of `calibration_used.json` `colour_bands`; `a` is the
opacity, from the loudness. Shapes: **circle** = click, **triangle** = click whose delays do not agree, **square** = whistle.

**Methods.** `Impulse1_minmax`, `Impulse2_xcorrMaxEnergy`, `Impulse3_envelopeFiltered`, `Impulse4_xcorrMaxPeak`,
`Impulse5_gccPhatGuided`, `Impulse6_srpPhat`: the same clicks, a different way to find the direction. `Impulse5g` and
`Impulse6g` keep only clicks whose delays agree. Default for display: `Impulse6_srpPhat`, which `--render` uses too.

### Labels

Tab-separated `start, end, label`, without a header. Clicks have start = end.

| File | Time axis |
|---|---|
| `combined_impulse__audacity.txt`, `combined_tonal__audacity.txt`, `combined_impulsetrain__audacity.txt` | joined recorder time |
| `<recorder file>__blocks_impulse.txt`, `__blocks_tonal.txt`, `__blocks_impulse_train-only.txt` | time in **that recorder file**. `blocks`: worked through in 3-minute blocks to save memory, and merged again |
| the `combined_` files with `__audacity_video.txt` | joined video time, filmed parts only |
| the `combined_` files with `__audacity_rendered.txt` (`--render`) | time in the rendered video |
| `clicktrains/clicktrains__audacity.txt`, `clicktrains/impulses_relabeled__audacity.txt` (`--click-trains`) | joined recorder time |
| `clicktrains/<file>__clicktrains__raven.txt`, ... | time in that recorder file, for Raven |

### Other files

- `sync_affine.json`: how the sync was found (matches, residuals, input files); `pieces` for the old device. For checking a
  sync, not for playing.
- `multitdoa_summary.csv`: clicks per method and how many fall inside the picture.
- `detection_pixels.csv`, `detection_pixels_valid.csv`, `detection_pixels_status.csv`: method 1 only, older format.
- `validity_summary.csv`: share of usable directions per 10 s.
- `combined__..._overlaid.mkv_DYnormalized-audio.mp4` (`--render`): one finished video with dots and recorder sound, already in sync.
- `error.md`, `warning.md` (next to the device folders, only when there is something to say): what is missing and why, and what is worth a look ([session_runner.md](session_runner.md)).

## 7. Building the viewer

- One rig in a browser, ready to use: [sync_browser.md](sync_browser.md) (`tools/web/sync_player.js`).
- A viewer with detections, waveform and spectrogram, for one rig or several: [multi_rig_viewer.md](multi_rig_viewer.md). Requirements,
  inputs, algorithm, traps, tests.

## 8. Accuracy and limits

| | Typical | Note |
|---|---|---|
| Time mapping, `sync_delay.csv` against the detections | exact | 491,577 detections of A, B and the old device checked |
| A and B, recorder ↔ camera sound | 0.1–0.2 ms | residual of the fit |
| Old device, two tones | 2.5 ms (worst 14 ms) | per recording |
| Old device, end tone only | 7 ms, or 15 ms without a measured drift (worst 32 ms) | largest at the start of the file |
| Old device, picture lag of 0.207 s | ± 27 ms | measured on an older camera of this type; does not fit this one, see [below](#picture-lag-known-not-corrected-yet) |
| One video frame | 17 ms (GoPro), 50 ms (old device) | the limit of what can be seen |
| Browser playback | a few ms | depends on the browser |

- Sound needs 0.7 ms per metre of water. A dolphin 10 m away is heard 7 ms after the picture shows it. This is not corrected.
- Good sync does not mean good direction. The calibrations of the old device and of some GoPro settings are provisional;
  `calibration_used.json` `warnings` says so. The viewer should show these warnings.

### Picture lag: known, not corrected yet

A camera's picture and its own sound track are not exactly in step, and the difference changes between sessions. Measured
with the lighter's LEDs (light against tone) in nine sessions from October 2025 to December 2026, and on 16 Dec 2026
also with the clicker (thumb against click). Negative = the picture shows a moment before the sound:

| Camera | Sessions | Lag | What a run assumes |
|---|---|---|---|
| GoPro A | 9 | -0.04 to -0.10 s | 0 |
| GoPro B | 4 | -0.08 to -0.12 s | 0 |
| Old device | 5 | -0.04 to +0.04 s | +0.207 s |

- Uncertainty per value: 0.01-0.03 s. The values include about 10 ms of travel of the sound through air. Within one session
  A and B stay the same; the old device's lag changes a little from file to file.
- Effect: a dot is drawn on a frame that is too late, by about 0.1 s for B and 0.17-0.25 s for the old device. Sound
  positions and directions themselves are not affected.
- To measure it: `improvements/sync_cross-device_elighter/06_led_finder/run_all.py`. It needs the LEDs clearly in view and says
  "not found" otherwise, which is often: 2 of 9 on sessions it had never seen.
- **Decision for now (2026-12-28): runs are unchanged, and the work on lining up different rigs assumes a lag of zero.**

## 9. When the sync fails

| Message or sign | Meaning | What to do |
|---|---|---|
| `Sound and video could not be lined up: ...` in `error.md` (A, B; status `insufficient_anchors` in `sync_affine.json`) | the reason follows: too few matching places, a filmed file without a match, or no steady clock | check that the camera has sound, and that the recorder files are from this session and this rig, not copied from the other one |
| `... was not filmed` in `warning.md` | the recorder ran longer than the camera (or the other way round) | nothing: the rest is lined up as usual |
| `start sync burst was not found` (old device) | the tone is missing on one side | nothing if the camera did not record it; otherwise mark a clap ([calibrate_rig_sync.md](calibrate_rig_sync.md)) |
| `not lined up with ...` in `file_errors` | one old-device recording has no sync | the others are fine; its clicks and tones are in `no_sync/` |
| old-device video and sound do not belong together | file names without a date and time are paired in order | give correct names to **copies**, never rename the originals |

When nothing can be lined up, the clicks and tones are still saved, without the video, in `<device>/no_sync/`
([session_runner.md](session_runner.md)). Rule for A and B (`prep_coverage` in `src/clicker_calibration/prepare.jl`): every
sound file and every video needs 2 matching places. One is enough when the filmed part is too short for two (under 13.2 s), and none is needed
when less than 8 s was filmed.

## 10. Code map

| What | Where |
|---|---|
| Command line, finding recordings | `src/runners.jl`, `src/recording_folders.jl`, `config/skip_recordings.txt` |
| One folder from sync to output files | `run_contiguous_folders_multitdoa_2` in `src/run_multitdoa_2.jl` |
| – sync and its cache | `_mt2_sync` |
| – recorder time → video time → frame | `_mt2_video_time`, `_mt2_frames_2`, `_mt2_pts_tables` |
| – writing `sync_delay.csv`, detections, labels | `_mt2_sync_delay_csv_2`, `_mt2_write`, `_mt2_audacity_video_2` |
| – rendered video | `_mt2_render_2`, `_mt2_add_sound_2` |
| Choice of sync method | `fit_folder_sync_affine_2` in `src/clicker_calibration/prepare_generic.jl` |
| Camera-sound sync | `src/clicker_calibration/prepare.jl`, `folder_sync.jl` |
| Tone sync, per recording | `src/clicker_calibration/sync_generic_2.jl` |
| `.mat` reading, frame times | `pg_read_mat`, `pg_audio_info`, `pg_video_info` in `prepare_generic.jl` |
| Browser playback | `tools/web/sync_player.js` |

Tests:

```
node tools/web/test_sync_player.mjs [results folder ...]
julia --project=. --startup-file=no test/clicker_calibration/test_t29_v4.jl                  # tone sync
julia --project=. --startup-file=no test/clicker_calibration/test_v2_folder_sync.jl          # camera-sound sync
julia --project=. --startup-file=no test/calibrate_rig/runtime/test_multitdoa_2.jl           # frames and output files
julia --project=. --startup-file=no test/calibrate_rig/runtime/test_mat_recordings.jl        # .mat, pairing, left-out files
```
