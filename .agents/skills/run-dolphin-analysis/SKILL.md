---
name: run-dolphin-analysis
description: Run, resume or check the DolphinSpeaker.jl analysis of camera + hydrophone recordings (GoPro rigs A and B, old device) - clicks, whistles, their place in the video, rigs on one clock, click trains. Use when someone wants a session, folder or overnight batch processed, asks whether a run is done or why a recording failed, or wants error.md, warning.md or a results folder explained. Not for making calibrations or for dugong recordings.
---

# Run the dolphin analysis

`src/runners.jl` finds the recordings below a folder, picks rig and calibration, and writes the results. What fails is skipped and logged.
Run everything in the root of the repository; quote paths.

## Rules

- Never write into the data folder; the results go outside it.
- Results in the same place are replaced without asking. If `<results>` is not empty, use another folder or `--skip-done`, or ask.
- Never change code, settings or calibrations to make a run succeed. `--force-calibration` only when the user agrees.
- When a drive gives read errors, stop and tell the user.

## Steps

1. **Plan.** Add options only for what is asked, then look at what would run. If an expected recording is missing, say so first.

   ```
   julia --project=. --threads=auto src/runners.jl "<data>" "<results>" <options> --dry-run
   ```

   | Wanted | Option |
   |---|---|
   | video with the marks | `--render` |
   | all rigs on one clock | `--sync-rigs` |
   | click trains | `--click-trains` |
   | continue a stopped batch | `--skip-done` |
   | repeat what failed or is incomplete | `--redo-errors` |

2. **Run.** It takes roughly as long as the recordings, so start it in the background, without a time limit. One session: the same command
   without `--dry-run`. Many sessions or overnight, which also survives a crash of Julia:

   ```
   julia scripts/run_batch.jl "<data>" "<results>" <options>
   ```

3. **Check.** Exit status 0 = nothing is missing, 1 = something is.

   ```
   julia --project=. --startup-file=no .agents/skills/run-dolphin-analysis/scripts/summarize_results.jl "<results>"
   ```

   Then read, in `<results>`, `error.md` (something is missing) and `warning.md` (complete, but worth a look). The newest run is at the
   end; no file means nothing to report.

4. **Report.** How many of how many were processed, every skipped recording with its reason, what needs a look, where the results are.
   Do not call it successful while `error.md` has entries from this run. After the cause is fixed, use `--redo-errors`; without a fix the
   same error comes back.

## Details

[README.md](README.md), only the section you need: first installation, more options, long runs, plausible results, common errors, what each
result file holds.
