# Lining up rigs A, B and the old device automatically (plan, 2026-12-28)

## What the data shows
Checked in detail: `03. 16_12_2026` and `TDA_06022026` (three rigs each); start of all 32 local recordings.

| Source | A / B | Old device | Precision |
|---|---|---|---|
| Lighter tone (sound) | mostly very clear: score 62-100, anything else <= 32; but only 22-33 in 3 of 9 network samples | faint: found in 4 of 5 sessions, using the GoPro's tone as reference | ~5 ms (GoPro) |
| Clicker (sound) | clear | clear on 16 Dec | ~1 ms, but press and release look alike |
| Voices, steps, pool sound | works | works for every file, also under water | ~5 ms |
| Lighter LEDs (picture) | clear | clear, also when the tone is not audible | 1 frame (17 / 50 ms) |
| Old camera's on-screen clock | - | bridges the pauses between files | 1 frame (50 ms) |

- The lighter's pitch changed: 16.1 kHz (Oct 2025 - Feb 2026), 17.6 kHz (Oct 2026 on). Do not fix the pitch.
- Cameras show a moment earlier or later than their own sound, and it differs per session (picture minus sound, s):
  16 Dec: A -0.04, B -0.11, old +0.04. TDA: A -0.08, B -0.095, old -0.04. The runner assumes 0, 0 and +0.207.

## Method
1. GoPro recorders: find the lighter tone at any pitch in the first and last 4 minutes -> rough offset between A and B.
2. Old device: look for that same tone, using the GoPro's as reference.
3. All other sound: match many separate 20 s windows for every pair of rigs and every old-device file -> final offset and drift.
   Also the fallback when there is no lighter.
4. Picture: near the known time, look for "exactly one blue LED during the press" -> picture lag of each camera. No AI model.
5. Accept only when two independent sources agree within 20 ms (one frame for the picture). Otherwise mark "check by eye"
   and save a small picture of the evidence. Never guess.

Output per session: `session_sync.csv` (rig, file, start on the common clock, drift, picture lag, sources used, verdict).

## Steps
1. Sound (method 1-3), tested on all local multi-rig sessions.
2. LED finder (method 4), same sessions, checked against frames read by eye.
3. Unseen sessions from the network (4 MB/s, so a sample), including ones without a lighter and deliberately mismatched pairs.
4. Move it into the repo in Julia next to the runner, with tests and docs.

## Decisions (user, 2026-12-28)
- Accuracy goal: one video frame, for watching the rigs side by side.
- Picture lag: noted in `docs/sync_guide.md` (section 8), but assumed zero in this work. Ask again if that causes a lot of trouble.
- Unseen test sessions: short stretches in `/media/spin/anas2/data/calf/upload/sync_cross-device` (see its `manifest.csv`).
- Production code runs at full computer capacity by default without crashing (all cores, sized to the free memory).

## Making the results again
In `05_sound_sync/` (Python with numpy, scipy, soundfile, h5py). `CALF_DATA` = data drive (only read), `SYNC_CACHE` = folder for intermediate curves
(about 1 GB), `SYNC_CORES` = fewer cores if something else is running. Results go to `results/`, which is not committed.

| What | Command |
|---|---|
| Line up local sessions | `python3 solve.py 2026-12-16` (names in `sessions.py`) |
| Wrong pairs, whole sessions / first 150 s / short pieces | `controls.py` / `short_start.py 150 wrong` / `N=18 controls_short.py` |
| Known sessions, first 150 s only | `short_start.py 150` |
| Unseen sessions: start, later stretches | `unseen.py`, then `unseen_later.py` |
| Picture lag of every camera | `../06_led_finder/run_all.py` (also needs opencv and ffmpeg) |

## Status (2026-12-28)
- Step 1 (sound) done. 11 local sessions: B 6 of 6, old device 37 of 38 files ok, one 21 s leftover marked "check". Where the lighter can be
  timed exactly it agrees with the sound within 2 ms on the old device and 8 ms on B. Two of the sessions are from before the lighter.
- Wrong pairs accepted: 0 of 683 (whole sessions), 0 of 42 (first 150 s), 0 of 448 (short pieces).
- Unseen sessions, first 150 s only: version 1 solved 1 of 3 completely, the others were marked "check" or refused, none wrong. After adding the
  rule "lighter and sound agree" the untouched 4th session (24 Nov) was solved completely. 23 Dec: old device refused, its hydrophones do not
  hear the lighter; the camera sees it. Later in all four sessions (13-31 min) everything still lines up within 9 ms.
- Step 2 (LED finder) done: measures the picture lag where the LEDs are clearly visible (24 of 33 presses), never wrong where it answered, but only
  2 of 9 on unseen sessions (sun, weak battery, lighter hidden). Lining up the rigs does not need it, so it stays a separate tool.
- Step 4 done: `src/sync_rigs.jl` (Julia, the default) and `sync_xdevice/` (Python), written separately after the same method. They agree on all 88
  recorder files of the 11 sessions: same verdicts, starts within 2.1 ms. Both write `docs/session_sync_format.md`.
- Known error of this prototype, corrected in both: it loses 2.4 ms at every boundary between recorder files, so later old-device files start up
  to 5 ms too early here.
