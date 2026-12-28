# `sync_delay.csv`: camera and recorder of one rig

`run_contiguous_folders_multitdoa_2` writes `sync_delay.csv` into every results folder. It holds everything a player
needs to put the camera files and the recorder files back together, with no other file:
- the clock drift between camera and recorder (A/B about +63 to +66 ppm, about 0.1 s over 26 min);
- for the old device, a separate offset and drift for each recording;
- the picture lag that the run assumed (old device 0.207 s, GoPro 0; [not supported by measurements](#the-old-devices-picture-lag)).

This page has the table, the formulas and a recipe for joining files with ffmpeg. For the whole picture (rigs, sync methods, all output
files), start with [sync_guide.md](sync_guide.md). In a browser, without joining anything: [sync_browser.md](sync_browser.md).
Several rigs together: [session_sync_format.md](session_sync_format.md).

> **No sync needed?** Use the rendered video (`render=true`, `..._DYnormalized-audio.mp4`): its recorder sound is
> already placed this way.

## The table

One row = one stretch of one recorder file that one video file filmed. Rows are in recorder order. A recorder moment
that is in no row was not filmed: for example before the camera started, after it stopped, or in the tiny gap
between two GoPro chapters.

| column | meaning |
|---|---|
| `foldername` | the recording folder |
| `delay_s` | **old meaning**, kept for old scripts: on the joined timelines, video time = recorder time + `delay_s`, at the start of this row. Approximate (see the end of this page). |
| `confidence` | empty (the old runner's score; fit quality is in `sync_affine.json`) |
| `recorder_file`, `video_file` | the two files this row links |
| `recorder_from_s`, `recorder_to_s` | the stretch, in **recorder file time** (s from that file's first sample) |
| `offset_s`, `drift_ppm` | the link: see below |
| `video_lag_s` | how much later the camera's picture shows a moment than its own sound (s), as **assumed** by the run |
| `recorder_file_start_s`, `video_file_start_s` | where the two files start on the joined timelines (files one after another) |

All times are in seconds. A **video file time** is the player's position in that file (`video.currentTime`), with
time 0 at the file's start. This assumes the file's first frame has time stamp 0, as on the GoPros and the old
device's camera; otherwise subtract `first_pts_s` from `frame_map.json`.

## The formulas

Let `k = 1 + drift_ppm / 1e6`. In a row, for a recorder file time `r` with `recorder_from_s <= r < recorder_to_s`:

```
camera-sound time in video_file:  s = offset_s + k * r
picture time in video_file:       v = offset_s + k * r + video_lag_s
```

The other way: for the picture at video file time `v`, the recorder file time is

```
r = (v - video_lag_s - offset_s) / k      valid only if recorder_from_s <= r < recorder_to_s
```

Joined timelines (as in the CSVs' `time_s` / `t_video_s` and `combined_*__audacity_video.txt`):
- recorder time = `recorder_file_start_s + r`;
- video time = `video_file_start_s + v`.

**Frames.** In a video file, the frame shown at `v` is the last frame whose time stamp is at or before `v`. For the
GoPros that is `floor(v * fps)`. **Not for the old device:** its videos have missing frames, so this is wrong for about a
third of the detections. Use `chapter` and `frame_pts_s` from `<method>_status.csv` instead. The overlay CSVs count frames over all video files in order: add the
frames of the earlier files (`frame_map.json`, `cum_frames_before`).

**Playing it.** The video is the clock and the sound follows, at `1/k` times the video's speed. This is ready made for a browser:
[sync_browser.md](sync_browser.md) (`tools/web/sync_player.js`).

To show a label or a click given in recorder time on the video, use the forward formula with the row that contains `r`. The
`combined_*__audacity_video.txt` labels are already converted: they are in joined video time.

## The old device's picture lag

`video_lag_s` is what the run assumed: 0 for the GoPros and 0.207 s for the old device. **Measurements do not support the 0.207 s**: the old
device's picture is within 0.04 s of its own sound, GoPro pictures come 0.04-0.12 s early ([sync_guide.md](sync_guide.md#picture-lag-known-not-corrected-yet)).

- To see sound and picture together, use 0 instead of `video_lag_s`.
- To reproduce the run's own dots and video labels, use `video_lag_s`: `t_video_s`, `frame_pts_s` and the `_video` labels contain it.

## Example: rig B, TDA 2026-02-06

| recorder_file | video_file | recorder_from_s | recorder_to_s | offset_s | drift_ppm |
|---|---|---|---|---|---|
| 260206_002_0001.WAV | GH010059.MP4 | 38.665 | 570.161 | −38.667 | 65.756 |
| 260206_002_0001.WAV | GH020059.MP4 | 570.171 | 745.011 | −570.209 | 65.756 |
| 260206_002_0002.WAV | GH020059.MP4 | 0 | 356.657 | 174.851 | 65.756 |
| 260206_002_0002.WAV | GH030059.MP4 | 356.667 | 745.011 | −356.690 | 65.756 |
| 260206_002_0003.WAV | GH030059.MP4 | 0 | 143.152 | 388.369 | 65.756 |

Here `k = 1.0000657564`.
- **Example 1.** GH020059 at `v` = 300 s: row 2 gives `r = (300 + 570.209)/k = 870.152`, outside 570.171–745.011.
  Row 3 gives `r = (300 − 174.851)/k = 125.141`, inside. So play 260206_002_0002.WAV from 125.141 s.
- **Example 2.** The recorder ran 38.7 s before the camera started, so the first 38.665 s of file 0001 are not in
  any row (not filmed).
- **Example 3.** File 0003 runs past the end of GH030059, so it is filmed only up to 143.152 s.

The old device has one row per recording, each with its own `video_file`, offset and drift, and
`video_lag_s = 0.207`.

## Joining the files with ffmpeg

To make one video file with the recorder's sound. `pan` takes one hydrophone (channel 5 on A and B, 3 on the old device; ffmpeg counts from 0):
a mix of all channels cancels parts of the clicks and would contain the old device's sync tones. `lag` is the picture lag (see above), `k = 1 + drift_ppm / 1e6`.

### Rigs A and B: one offset and drift for the whole session

1. **Join the GoPro chapters,** picture only, keeping their time stamps:
   `ffmpeg -f concat -safe 0 -i chapters.txt -map 0:v -c copy gopro_joined.mp4`
2. **Join the Zoom files** end to end (a WAV concat; no gap, no trim).
3. **Take `offset_s` and `drift_ppm` from the first row of `sync_delay.csv`.** It links Zoom file 1 with chapter 1, which both start the session.
4. **Merge:** cut the Zoom sound before the video's start (`a = -offset_s / k`) and correct its speed:
   ```
   ffmpeg -i gopro_joined.mp4 -i zoom_joined.wav -filter_complex \
     "[1:a]pan=mono|c0=c4,atrim=start=<a>,asetpts=PTS-STARTPTS,asetrate=<round(fs / k)>,aresample=48000[a]" \
     -map 0:v -map "[a]" -c:v copy -c:a aac merged.mp4
   ```
   For rig B on TDA 2026-02-06 (offset -38.667402 s, drift +65.756 ppm, fs 192000): `a = 38.664859` and `asetrate=191987`.

- Do not re-encode the joined video at a constant frame rate. GoPro chapters have about 10 ms more sound than picture, and a constant-rate
  copy loses that: 10 ms off at chapter 2, 20 ms at chapter 3.
- Do not skip the drift. It is about 0.1 s by the end of a 26-minute session.

### Old device: every recording on its own

Each `.mkv` has its own sound file and its own row. Do not join the recordings and use one row: the offset changes from one to the next.
Let `s = offset_s + lag`, the picture time at which the sound file starts:

- **`s` < 0:** cut `-s / k` seconds from the start of the sound: `atrim=start=<-s/k>,asetpts=PTS-STARTPTS`.
- **`s` > 0:** delay the sound by `s` seconds: `adelay=delays=<round(s * 48000)>S:all=1`, placed after `aresample=48000`.

```
ffmpeg -i rec.mkv -i rec.flac -filter_complex \
  "[1:a]pan=mono|c0=c2,<atrim or nothing>,asetrate=<round(500000 / k)>,aresample=48000<,adelay if s > 0>[a]" \
  -map 0:v -map "[a]" -c:v copy -c:a aac rec_merged.mp4
```

The `.mkv`'s own sound (the sync tones) is left out with `-map 0:v`. TDA 2026-02-06, with `lag` = 0:

| Recording | offset_s | drift_ppm | Do | asetrate |
|---|---|---|---|---|
| 20260206_10.49.47 | -0.493169 | -38.93 | cut 0.493188 s | 500019 |
| 20260206_10.55.48 | -0.095360 | -53.42 | cut 0.095365 s | 500027 |

## Old scripts that read `delay_s`

Old scripts take `delay_s` of the first row and treat it as constant, for example
`add_offset_to_audacity_file(...; offset=:auto)` in `src/run_hydromoth.jl` and the web UI frame offset in
`src/compare_tdoa.jl`. That ignores the drift:
- A/B: the error grows by about 66 ms per 1000 s, reaching about 0.1 s, or 6 frames at 60 fps, at the end of a
  26-minute video.
- Old device: it also ignores each recording's own offset (−0.49 … 3.05 s on TDA) and the picture lag.

For anything exact, use the formulas above or the `_video` label files.
