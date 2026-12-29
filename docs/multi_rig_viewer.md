# Hand-off: a viewer for several rigs in sync

For the agent who builds it. **Goal:** play the videos of all rigs of a session side by side, with the sound of one of them, and
below them the waveform and spectrogram of every rig. Detections are drawn on the videos (where) and on the sound (when).
Everything stays in sync while playing and after a jump. With one rig it is the same viewer with one panel.

This page is the task. The formats it builds on:

| Page | Read it for |
|---|---|
| [session_sync_format.md](session_sync_format.md) | the clock that all rigs share, with a worked example to test against |
| [sync_delay.md](sync_delay.md) | recorder file ↔ video file of one rig |
| [sync_browser.md](sync_browser.md) | the ready player for one rig, `tools/web/sync_player.js`. **Build on it** |
| [sync_guide.md](sync_guide.md), sections 2, 3, 6 and 8 | the rigs, the time axes, all columns of the detection files, how exact it is |

## 1. What the user sees

- One seek bar for the whole session: the session clock `T`.
- One panel per rig: its video with the detections, and its name. Panels can be hidden and enlarged.
- Below, for each rig, waveform and spectrogram, stacked on the **same time axis**, with one cursor through all of them.
- Sound of one rig at a time, selectable.
- Marks of the detections on the sound, in the same colour as on the video. Clicking one jumps there in all panels.
- A rig that was not recording at this moment shows an empty panel saying so. The others go on.
- A rig with `verdict` `check` shows a warning; one with `failed` is not lined up and must not look as if it were.

## 2. What it reads

| File | From | For |
|---|---|---|
| `session_sync.csv` | results folder | recorder files of all rigs on the clock `T` |
| `<rig>/sync_delay.csv` | the runner's result folder of each rig | recorder file ↔ video file |
| `<rig>/<method>_status.csv`, `<rig>/detection_pixels__color255_webui__<method>.csv` | " | detections: time, pixel, colour, shape |
| `<rig>/frame_map.json`, `calibration_used.json`, `rig.json` | " | frame times, warnings, hydrophone channels |
| `.MP4`, `.mkv`, `.WAV`, `.flac`, `.mat` | session folder, **read only** | picture and sound |

- The result folder of a rig has the name of the last part of `rig_folder`. If it is not there, let the user pick it.
- Match media by file name, below a session folder that the user can choose; `session_folder` in `session_sync.json` is a first guess.
- **Incomplete sessions are normal**, so nothing may depend on all files being there:

| Missing | Still possible |
|---|---|
| `session_sync.csv` | each rig on its own |
| the runner's results of a rig | its sound; no picture, no detections, because only `sync_delay.csv` links picture and sound |
| one recording in `sync_delay.csv` | everything except that recording's picture |

## 3. The model

Keep everything of one rig in one object with a small interface, all in session time:

```
rig.soundAt(T)      -> {recorderFile, r} or null        session_sync.csv
rig.pictureAt(T)    -> {videoFile, v} or null           + sync_delay.csv, + picture_lag_s
rig.timeOf(videoFile, v) -> T                           the way back
rig.detections(T0, T1)   -> rows                        from the server, sorted by T
```

Convert every detection to `T` once, when loading. Its time in the recorder file is `time_s - recorder_file_start_s` (from
`sync_delay.csv`); then the formula of the format page. From then on no other time axis is needed for them.

`parseSyncDelay`, `recorderAt` and `pictureAt` in [`tools/web/sync_player.js`](sync_browser.md) do the single-rig part and are tested. They add
`video_lag_s`: set `row.lag` to the `picture_lag_s` of `session_sync.csv` after parsing. Do not parse `session_sync.csv` with that
file's simple comma split; its fields can contain commas.

## 4. Keeping it in sync

**One master, the others follow.** The master is the rig whose sound is played, because a jump in the sound is the most annoying.

1. Master: `SyncedPlayer` keeps its video and sound together. For each shown frame (`requestVideoFrameCallback`, `mediaTime`) calculate `T`.
2. Every other rig: `pictureAt(T)` gives where its video should be. Compare with its own `mediaTime`:

   | Difference | Do |
   |---|---|
   | below half a frame of that camera (8 ms GoPro, 25 ms old device) | nothing |
   | up to 0.3 s | change `playbackRate` by a few percent until it fits |
   | more, or another file | seek |

3. After a seek or a file change, wait until **all** visible videos have the new frame (`seeked`, then a frame callback), then start together.
4. While paused, seek every video to exactly the frame that belongs to `T`. This is the state in which people compare rigs, so it must be exact.
5. Master not recording at this moment (pause of the old device, end of a rig): run `T` on the computer's clock until it is back,
   or change the master.
6. The cursor in all waveforms and spectrograms is at `T`. Draw their axis in `T`; within a window of some seconds the drift is far below
   a pixel, so shifting by `start_s` is enough.

When clocks are mixed up, the error grows with time. Test near the end of a session, not only at its start.

## 5. Detections

**On the video**
- Show a detection when its `T` lies between the frame on screen and the next one, and let it fade over 100-300 ms (adjustable, with an "exact
  frame only" setting): one GoPro frame is 17 ms, and only about a quarter of the frames have a dot.
- Go by `T`, not by `frame_pts_s`: that was calculated with the lag the run assumed, 0.207 s for the old device. Going by `T` keeps dots and
  picture consistent. Offer an adjustable lag per camera; 0 is the default. Never use `frame / fps`: the old device's videos have missing
  frames, so it is wrong for 31 % of its detections.
- Only rows with `in_video = true` and a finite `px`, `py` inside the picture. Pixels are for the original size (2704×1520, 3840×2160): scale by
  `shown width / original width` and allow for black borders.
- Up to 72 dots fall on one frame: use a `<canvas>`, not one HTML element per dot.

**On the sound**
- A mark at `T` in that rig's own waveform and spectrogram, in the same colour. Rows that were not filmed belong here too.

**In general**
- Colours, opacity and shapes are in `detection_pixels__color255_webui__<method>.csv`: same rows, same order as `<method>_status.csv`. Show
  `Impulse6_srpPhat` first; that is what the runner's own videos use.
- Useful filters: method, clicks or whistles, `closure_ok`, minimum `snr_db`, maximum `uncertainty_px`.
- Rigs detect separately. The same click can appear in all of them, up to about 10 ms apart, as separate rows without a link between
  them. Do not merge them.
- Up to 210,000 rows and 50 MB per rig, **not sorted by time**. Load them on the server, sort by `T`, send time slices with the needed columns.

## 6. Waveform and spectrogram

- Calculate them on the server from the **original** sound, for the visible window plus a margin, and cache the tiles. A file is 2 GB. A 48 kHz
  playback copy only has sound up to 24 kHz, and most of a dolphin click is higher.
- Reading a window: WAV by seeking; FLAC with `ffmpeg -ss`; `.mat` with `h5py.File(p)["data"][channel, a:b]` (channels × samples, channel from 0) or
  `pg_read_mat(path, channels, from, to)` in Julia. For a `_1.mat`, the samples after its end are in the `_2.mat`; `pg_read_mat` handles this,
  `h5py` does not. One second takes about 0.1 s.
- Frequencies go up to 96 kHz (A, B) and 250 kHz (old device). A 1024-point FFT is 5 ms long on A and B. Whistles need a longer window than
  clicks, so make the size a setting.
- Hydrophones: channels 3, 4, 5 on A and B (1 and 2 are a mix of them), 1, 2, 3 on the old device (4 has the sync tones). `rig.json` lists them.

## 7. Media and server

**Playable copies.** Browsers play neither the recorder files nor, reliably, `.mkv`. Three original videos at once (two 2704×1520 at 60 frames/s, one
3840×2160 at 20) are also too much for many computers. So make copies once, in a cache folder. Tested: none of these shifts any time.

| From | Do |
|---|---|
| any video, smaller copy (recommended for several rigs) | `ffmpeg -i IN -map 0:v:0 -vf scale=1280:-2 -fps_mode passthrough -enc_time_base:v demux -c:v libx264 -preset veryfast -crf 23 -g 30 -movflags +faststart OUT.mp4` |
| `.mkv` with H.264, full size | `ffmpeg -i rec.mkv -map 0:v:0 -c copy -movflags +faststart rec.mp4` |
| `.mkv` with HEVC (many 2021-2025 files), full size | the same with `-tag:v hvc1`; whether it plays depends on browser and hardware (not tested) |
| Zoom `.WAV` | `ffmpeg -i rec.WAV -af "pan=mono\|c0=c4" -ar 48000 -c:a flac rec.WAV.flac` |
| `.flac` of the old device | the same with `c0=c2` |
| `.mat` | ffmpeg cannot read it: first write its samples to a sound file (`_mt2_ffmpeg_sound_2(mat, dir)` in `src/run_multitdoa_2.jl` does it with both halves), then as `.flac` |

- `-g 30` puts a key frame every 30 frames, which makes jumping fast. 100 s of old-device video took 8 s on this computer. With an NVIDIA card
  `h264_nvenc` should be faster (not tested). `-enc_time_base:v demux` needs a recent ffmpeg; 9.0 was used here.
- Never convert a video to a constant frame rate, never trim a copy or change its speed.
- Use all cores for preparing, but limit the number of parallel jobs by free memory.

**Server.** It must answer HTTP Range requests (status 206), or the browser cannot seek. Python's `http.server` does not; FastAPI/Starlette's file
response or nginx do. GoPro files have 4 GB: stream them, never load them into memory.

## 8. Traps

- File names can contain spaces, commas and dots (`20261214_15.33.43_log..mat`).
- `sync_delay.csv` is **not** quoted, `session_sync.csv` is. A comma in the device folder's own name would shift the columns of the first; no
  such folder is known.
- A moment can have no recorder sound or no picture: before a rig starts, after it stops, about 10 ms between GoPro files, 0.75 s between
  old-device recordings.
- On A and B the recorder file changes in the middle of a video file. On the old device both change together.
- `video_file` is `*` when a run was forced to use a constant delay: not usable.
- Results made on the other computer contain paths like `/Users/Beluga/...`: match by file name.
- Clicks come first, then whistles in the status files; quality columns are empty for whistles.

## 9. Test data on this computer

| | 16 Dec 2026, three rigs |
|---|---|
| Session folder | `/media/spin/anas2/data/calf/upload/TT-shape/7males/03. 16_12_2026/Acoustics` |
| Results | `/media/spin/anas2/data/calf/upload/results/20261216_runner_sync_rigs`: `A`, `B`, `Old_device`, made by one runner call with `--sync-rigs` |
| `session_sync.csv` | already in that results folder |

- The last old-device video (`20261214_16.03.47_log.mkv`) was cut off while recording: 99.9 s of good pictures, but no duration in its header. Do not rely on the duration that the file or the browser gives.
- To test an incomplete session, use `/media/spin/anas2/data/calf/upload/results/new_20261223`: its old-device folder is called `Old_device_temp`, and that last recording has no row in `sync_delay.csv`.
- Ignore the session's `od2` folder: the same old-device recordings as `.mat`, and a tap test.
- More three-rig sessions, sound and video but no runner results yet: `/media/spin/anas2/data/calf/upload/TT-shape/TDA_06022026`.
- The external drive is slow (about 150 MB/s) and shared. Copy what you test with, or use playback copies on the internal disk.

## 10. When it is done

1. **The numbers:** the table in section 4 of the format page comes out within 5 ms (the file and the example come from two programs).
2. **The lighter:** go to `T` = 60.72. All three videos show a hand with the lighter, and the blue LED comes on within 0.12 s of that moment in each.
   The recorders of A and B show a line at 35.2 kHz that starts at the cursor. Go to `T` = 1832.71: the same
   again on A and B; the old device's panel says that this recording has no picture link (see section 9).
3. **The clicker:** two clicks at `T` = 64.77 and 65.15 in the sound of all rigs, with a thumb on a blue clicker in the pictures.
4. After 10 minutes of playing without a jump, and after 20 random jumps: each visible video is within one of its own frames of `pictureAt(T)`,
   and the sound within 20 ms.
5. The seek bar works over the old device's pauses, over file changes of A and B (they do not change at the same moment), and before and after a rig's
   recording.
6. Changing the master rig does not move `T`.
7. With `session_sync.csv` missing, or a rig's results missing, the rest still works and the viewer says what is missing.

Suggested order: load and show one rig ([sync_browser.md](sync_browser.md)) → second rig's video following → all three with pause and jump exact →
waveforms and spectrograms on the common axis → detections → preparing playback copies from the interface.

## 11. Not part of this

- Correcting the picture lag. The user decided to assume zero for now (2026-12-28).
- Combining the directions of several rigs into one position.
- Changing `session_sync.csv`. If the viewer lets people shift a rig by hand, store that in a file of its own and show that it is in use.
