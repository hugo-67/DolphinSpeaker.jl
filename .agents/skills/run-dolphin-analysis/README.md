# Details for `run-dolphin-analysis`

For what [SKILL.md](SKILL.md) does not cover. Read only the section you need.

- [First time on a computer](#first-time-on-a-computer)
- [More options](#more-options)
- [Long runs: detached, watching, stopping](#long-runs-detached-watching-stopping)
- [Exit status and states](#exit-status-and-states)
- [Is the result plausible?](#is-the-result-plausible)
- [When something is missing](#when-something-is-missing)
- [The results](#the-results)
- [Read more](#read-more)

## First time on a computer

`julia --version` must say 1.12, `ffmpeg` and `ffprobe` must be there, and `julia --project=. -e "using Pkg; Pkg.instantiate()"`
must have run once. How to install them: [QUICKSTART.md](../../../QUICKSTART.md#1-install).

## More options

| The user wants | Add |
|---|---|
| only some devices | `--only=A,B,New,Old` |
| it quicker, one method is enough | `--methods=Impulse6_srpPhat` |
| less memory used | `--chunk-s=120` |
| a calibration although none is valid for the date | `--force-calibration`, only when the user agrees: directions can be wrong |

Default is all eight methods. They find the same clicks and differ in the direction. For showing marks, `Impulse6_srpPhat` is usual.
Space: about 1 GB for 30 minutes of two rigs; with `--render` several times more. All options: `--help`.

## Long runs: detached, watching, stopping

Linux; survives the end of your session, and `OOMPolicy=continue` lets `run_batch.jl` go on after a memory crash. Fit `MemoryMax` to
the computer:

```
systemd-run --user --unit=dolphin -p MemoryMax=70G -p OOMPolicy=continue --working-directory="$PWD" --setenv=PATH="$PATH" \
  julia scripts/run_batch.jl "<data>" "<results>" <options>
```

Mac: `nohup caffeinate -i julia scripts/run_batch.jl ... > /dev/null 2>&1 &`. Windows: a window that stays open.

- `run_batch.jl` keeps the output in `<results>/run_1.log`, `run_2.log`, ... Logs can lag behind; look at the results folders too.
- One batch at a time: it uses all cores and sizes itself to the free memory when it starts.
- Do not edit `src/` or switch the branch meanwhile. For other work use a clone.
- "The drive ... cannot be read. Looking again in ..." means it waits for the drive, up to an hour. Tell the user.
- Stop only your own process (Ctrl-C, or `systemctl --user stop dolphin`). `--skip-done` continues later.

## Exit status and states

| Exit status | |
|---|---|
| 0 | nothing is missing |
| 1 | something is missing: see `error.md`. The rest is complete |
| 2 | wrong arguments, or nothing to run |
| 3 (`run_batch.jl`) | Julia died too often; the same command goes on |

State of a recording in `calibration_used.json`: `completed`; `completed_with_errors` (a part is missing); `failed`; `started` (still
running, or Julia died).

## Is the result plausible?

Finished is not the same as right.

- No clicks at all, or far fewer than in similar sessions: check the sound before you call it a quiet session.
- `no_sync/` instead of the usual files: sound and video could not be lined up. The clicks and tones are there, without the video.
- A small share inside the picture is normal for many methods, because animals are often out of view. In a good session of rig A it was
  25 % for `Impulse1_minmax` and 59 % for `Impulse6_srpPhat`. Close to zero for all methods is suspicious.
  A higher share does not mean a more accurate method.
- `session_sync.csv`: `ok` can be used, `check` needs a person to look, `failed` has no place on the clock.
- "Provisional" calibration: usable, but it did not pass all its checks. Pass this on.

## When something is missing

The reason in `error.md` is written for people and often ends with "What to do". Common ones:

| Reason | Do |
|---|---|
| no calibration is valid for the date | tell the user. The old device before 2023-10-06 has none. `--force-calibration` only if they agree |
| no readable recorder file, damaged file | the copy may be broken: compare its size with the original. Do not repair it |
| sound and video do not match, no sync tone | often really not recorded (known for some old-device sessions). Use what is in `no_sync/` |
| no sound track in the video | the camera's sound was off; same as above |
| a sound file "was not filmed" (warning) | normal when the recorder ran longer than the camera |
| Python, uv or packages (click trains) | [python_environment.md](../../../docs/python_environment.md), then again with `--skip-done --click-trains` |
| Julia ended in the middle of it, signal 9 | no memory left: `--chunk-s=120`, close other programs, then `--skip-done` |

After the cause is gone, use `--redo-errors`: it repeats only what failed or is incomplete. Running it again with the cause unchanged gives
the same error, so do not loop.

If it looks like a mistake in the program, show the user the entry with its technical details. Fix code only when asked.

## The results

One folder per device below `<results>`; with several sessions one folder per session above that.

| File | Holds |
|---|---|
| `<method>_status.csv` | every sound: time in recorder and video, frame, pixel, `status` (why there is no pixel). Clicks (`impulsive`) first, then tones (`tonal`); not sorted by time |
| `multitdoa_summary.csv` | clicks per method, and how many are inside the picture |
| `detection_pixels__color255_webui__<method>.csv` | the marks for the web viewer, same rows as the status file |
| `combined_*__audacity.txt`, `..._video.txt` | labels in recorder time, in video time |
| `sync_delay.csv` | how recorder and video belong together |
| `calibration_used.json` | status, calibration, warnings, `file_errors` |
| `clicktrains/` | click trains, with `notes.md` as the summary |
| `../session_sync.csv` | all rigs on one clock |

For click trains use `clicktrains/`, not `train_id` in the status file, which is a much simpler grouping.

## Read more

| Question | |
|---|---|
| any option, what is skipped when, resuming, old device | [session_runner.md](../../../docs/session_runner.md) |
| every column, how exact the sync is | [sync_guide.md](../../../docs/sync_guide.md) |
| which calibration is used when | [calibrations/README.md](../../../src/clicker_calibration/calibrations/README.md) |
| lining up rigs without the analysis | `julia --project=. --threads=auto src/sync_rigs.jl "<session>" "<results>"`, [format](../../../docs/session_sync_format.md) |
| is a new run the same as an old one | `julia --project=. scripts/compare_results.jl "<new device folder>" "<old device folder>"` |
| making a calibration | [calibration quick start](../../../docs/clicker_calibration_v2_quickstart.md) |
| dugongs, a single hydrophone | [marine-sound](../../../improvements/marine_sound/README.md) |
