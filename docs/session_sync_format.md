# `session_sync.csv`: all rigs of a session on one clock

This file says where every recorder file of a session lies on one common clock. GoPro rigs A and B and the old device each
record on their own; with this file their sound, and through `sync_delay.csv` also their video, can be played side by side.

- **Written by:** `src/sync_rigs.jl` (Julia) and the Python package `sync_xdevice`. Both write exactly this format.
- **Read by:** viewers and analysis scripts. How to build a viewer on it: [multi_rig_viewer.md](multi_rig_viewer.md).
- Format version 1, 2026-12-28.

## 1. The session clock

- **Zero** is the first sample of the reference recording. It runs at the speed of that recorder.
- The **reference** is rig A's longest recording; without a rig A, that of the first GoPro rig.
- Times on it are called `T`, in seconds. `T` can be negative: a rig may have started before the reference.

## 2. Where it is

In the results folder, next to the rigs' result folders of `src/runners.jl`:

```
<results folder>/
  session_sync.csv      the table below: all that a viewer needs from the rig sync
  session_sync.json     how it was made (section 5)
  A/  B/  Old_device/   results of the runner for each rig (sync_delay.csv, detections, ...)
```

Nothing is ever written into the data folder.

## 3. The table

**One row per recorder file.** A GoPro recording of three files has three rows. A `.mat` recording in two halves has one row:
the `_1.mat` stands for both, as in `sync_delay.csv`.

| Column | Meaning |
|---|---|
| `rig` | `A`, `B`, `New` (a GoPro rig that is not marked as A or B) or `Old` |
| `recording` | number of the recording within its `rig_folder`, from 1, in time order. Files of one recording follow each other without a gap |
| `recorder_file` | file name without folder; the same name as in the runner's `sync_delay.csv` and detections |
| `rig_folder` | the rig's data folder, relative to the session folder given to the program, with `/` (`.` = that folder itself). Its last part is the name of the rig's result folder |
| `duration_s` | length of the file (both halves for `.mat`) |
| `start_s` | `T` of the file's first sample. Empty = not known |
| `drift_ppm` | how much faster (+) `T` runs than this file's own time, in millionths. 0 when it could not be measured |
| `picture_lag_s` | how much later this rig's camera shows a moment than its own sound track has it. **Always 0 for now**: assumed, not measured (section 7) |
| `verdict` | `ok`, `check` or `failed` (section 6) |
| `source` | what the start is based on: `reference`, `sound`, `sound+lighter`, `lighter`, `file_name` or `none` (section 6) |
| `uncertainty_s` | how far off `start_s` may be. Empty = not known |
| `evidence` | the same in words, for people. Do not read values from it |

Rows: the reference recording first, then the other GoPro rigs, then the old device; within a rig by recording and file.
`rig_folder` + `recorder_file` is unique.

**Writing it.** UTF-8, comma-separated, one header line, `\n` line ends, decimal point. A field with a comma or a quote is quoted
(RFC 4180). `duration_s` and `start_s` have 4 decimals, `drift_ppm` has 3. Unknown = empty, never `NaN`.

**Reading it.** Use a real CSV reader: names and `evidence` contain commas. Find columns by name and ignore unknown ones;
later versions may add columns at the end.

Example (16 Dec 2026, shortened):

```
rig,recording,recorder_file,rig_folder,duration_s,start_s,drift_ppm,picture_lag_s,verdict,source,uncertainty_s,evidence
A,1,261216_001_0001.WAV,New_device/A,745.0109,0.0000,0.000,0,ok,reference,0,reference
A,1,261216_001_0002.WAV,New_device/A,744.9442,745.0109,0.000,0,ok,reference,0,reference
B,1,261216_001_0001.WAV,New_device/B,744.9442,0.3462,-3.660,0,ok,sound+lighter,0.01,"sound 53/63 windows, rival 1, ..."
B,1,261216_001_0002.WAV,New_device/B,745.0109,745.2877,-3.660,0,ok,sound+lighter,0.01,"sound 53/63 windows, rival 1, ..."
Old,1,20261214_15.33.43_log.flac,Old_device,360.0000,0.3167,8.495,0,ok,sound+lighter,0.01,"sound 14/34 windows, rival 1, ..."
Old,2,20261214_15.39.44_log.flac,Old_device,360.0000,361.1297,8.495,0,ok,sound,0.01,"sound 33/34 windows, rival 0, ..."
```

## 4. Calculating with it

`r` = time in a recorder file, `v` = time in a video file, both from the start of that file.

```
session time of a sample:     T = start_s + (1 + drift_ppm / 1e6) * r
sample at a session time:     r = (T - start_s) / (1 + drift_ppm / 1e6)          in this file if 0 <= r < duration_s
```

The picture comes from the rig's own `sync_delay.csv` ([sync_delay.md](sync_delay.md)); take its row with this `recorder_file` and
`recorder_from_s <= r < recorder_to_s`:

```
picture at that sample:       v = offset_s + (1 + sync_delay.drift_ppm / 1e6) * r + picture_lag_s          in its video_file
```

- **Use `picture_lag_s` of this table, not `video_lag_s` of `sync_delay.csv`**, as soon as more than one rig is shown. The runner
  assumes 0.207 s for the old device, which does not fit any measurement of it.
- The two drifts are different things: here recorder against reference, there camera against recorder.
- From rig to rig: `v` (rig 1) → `r` → `T` → `r` → `v` (rig 2).

**Check your code with this.** The lighter goes on and off on 16 Dec 2026, with the numbers above and the `sync_delay.csv` of the runs
of 23 Dec 2026. "LED in the picture" was read by eye; the rest is calculated from `T`.

| | `T` | A: `r` / `v` | B: `r` / `v` | Old: `r` / `v` |
|---|---|---|---|---|
| Tone starts | 60.722 | 60.722 / 21.547 | 60.376 / 20.971 | 60.405 / 60.257 |
| LED in the picture | | 21.505 | 20.854 | 60.300 |
| Tone stops | 62.187 | 62.187 / 23.012 | 61.841 / 22.436 | 61.870 / 61.722 |
| LEDs in the picture | | 22.973 | 22.322 | 61.800 |
| End of the session, press starts | 1832.709 | 342.754 (file 3) / 199.038 (`GH04`) | 342.414 (file 3) / 198.478 (`GH04`) | |
| LED in the picture | | 198.999 | 198.365 | |

The remaining differences, up to 0.12 s, are the picture lags.

## 5. `session_sync.json`

For tracing a result and for error reports. A viewer can do without it, except that `session_folder` is a good first guess for where the media are.

| Field | Content |
|---|---|
| `format`, `format_version` | `"session_sync"`, `1` |
| `created_utc` | `"2026-12-28T06:30:00Z"` |
| `program`, `program_version` | `"sync_rigs.jl"` or `"sync_xdevice"`, and its version or git commit |
| `session_folder` | full path on the computer that made it |
| `reference` | `{"rig": "A", "recording": 1, "rig_folder": "New_device/A"}` |
| `verdict` | the worst verdict in the table |
| `left_out` | `[{"path": "...", "reason": "..."}]`: recordings found but not used |
| `warnings` | list of sentences |

`format_version` changes only when the meaning of an existing column or field changes.

## 6. How far to trust it

| `verdict` | Meaning | A viewer should |
|---|---|---|
| `ok` | lined up, clear evidence | use it |
| `check` | probably right, but weaker evidence, or two sources disagree | use it with a visible warning |
| `failed` | not lined up; `start_s` is empty | show the rig on its own, not beside the others |

| `source` | Based on | `uncertainty_s` |
|---|---|---|
| `reference` | it is the clock | 0 |
| `sound` | the sound the rigs share: voices, steps, splashes, dolphins | 0.01 |
| `sound+lighter` | the same, and the lighter's tone was found at the expected moment too | 0.01 |
| `lighter` | only the lighter's tone | 0.02, or 0.25 when it was too faint to time exactly |
| `file_name` | only the time in the file name, relative to the other old-device files | 1 |
| `none` | nothing | empty |

When sound and lighter disagree, the `verdict` is `check`, the `source` is `sound` and `uncertainty_s` is empty. A file with `source` `lighter`
or `file_name` is never `ok`. Tests behind these values: `improvements/sync_cross-device_elighter/PLAN.md`.

## 7. Limits

- **Sound needs time.** 0.7 ms per metre in water, 3 ms per metre in air. The same click reaches rigs 10 m apart up to 7 ms apart. `start_s`
  is an average over many sounds from different places, so 10 ms is as good as it gets. That is enough to watch rigs side by
  side, not to calculate a position from the arrival times at two rigs.
- **Pictures are not corrected.** GoPro pictures come 0.04-0.12 s before their own sound, those of the old device are within 0.04 s
  ([sync_guide.md](sync_guide.md), section 8). `picture_lag_s` is the place for a correction later. Read it, even though it is 0 today.
- The old device pauses about 0.75 s between recordings. No row covers those moments.
- One GoPro recording after another in the same folder (a second take) has its own rows and its own start.

## 8. Making it

```
julia --project=. --threads=auto src/sync_rigs.jl "<session folder>" "<results folder>"          # default
```

`src/runners.jl` does it after each session with `--sync-rigs` ([session_runner.md](session_runner.md)).

The Python version, [`sync_xdevice/`](../sync_xdevice/README.md), takes the same two folders. For both:

- **Exit status:** 0 = every recording is `ok` or `check`, or there is only one rig; 1 = at least one `failed`; 2 = wrong arguments or nothing
  to line up, also when no GoPro recording can be read. Then no files are written.
- **One rig only:** they say so and write no files.
- **Not a single session:** they stop with status 2, before reading any sound, when the GoPro recorder files are from different days (by the
  dates in their names). The old device's dates do not count; they can be wrong by days.
- **A recording that shares no time with the reference** cannot be placed on its clock and is `failed`, even if it fits another one.

For the same session both must give the same rows, the same `verdict`, and `start_s` within 5 ms.
