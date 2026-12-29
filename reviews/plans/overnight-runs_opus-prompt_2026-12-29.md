# Prompt for the Opus agent, steps 2-5

Started by the main session after the owner's go:
`hagent spawn claude overnight_runs --model opus --effort high -- "$(sed '1,/^---$/d' reviews/plans/overnight-runs_opus-prompt_2026-12-29.md)"`

---
You work in /home/spin/Documents/GitHub/DolphinSpeaker.jl, branch dev2. Do steps 2, 3, 4 and 5 of the approved plan reviews/plans/overnight-runs-that-finish_2026-12-29.md, one after the other. Read the whole plan first, then docs/session_runner.md, docs/testing.md and docs/sync_guide.md. Step 1 (the test folder) is done. After each step send a short message (what changed, commits, test result) and go on with the next step without waiting, unless you get an objection.

Known already, so you need not find it again:
- Tests: `julia --project=. test/runtests.jl <words>` picks files, `data` adds the ones on recordings, `Pkg.test()` runs all (about 13 min) and passes completely. Tests replace functions with stand-ins, see test/test_recording_folders.jl.
- Failed session of 31 Aug: log at /home/spin/Documents/data/beluga/mnt/results/acoustics/error_log.md. Its sync_affine.json (23 good points; the 4th sound file is filmed for 0.00 s) is in ".../Altruism-5 females-Step2-00. 31_08_2026/Acoustics/". That mount is a slow connection to another computer (4 MB/s) and read-only for you: read only small files there. The recordings are being copied to /media/spin/anas2/data/calf/upload/tmp_31_08_2026_test (only the main session uses them).
- Local recordings to try: /media/spin/anas2/data/calf/upload/TT-shape/7males/03. 16_12_2026/Acoustics (A, B, old device). A finished run of it to compare with: /media/spin/anas2/data/calf/upload/results/20261216_runner_sync_rigs. Only train_id and train_size may differ from it (fixed later, commit 8e37060).
- The old device's 6th recording there (20261214_16.03.47_log) is only 98 s long: good for quick full runs, about 2 minutes. It has no click trains.
- A folder of links to a few files of a recording works as a small session.
- chunk_s is a fixed rule, set with --chunk-s or config/runner_settings.json. Do not change the tones' noise level per block.
- A cut-off video without a duration in its header is handled (6345f99, `cut_off` in pg_video_info).
- When a sound file or video chapter is left out, everything after it on the joined timeline moves. That is why a damaged file in the middle ends the GoPro recording there.
- The Python tools/gpmf_lens_info.py and tools/media_identity.py are named with their hashes in frozen calibration records: you may add nothing but a comment line to them, and check first that no test or record compares the hash. If one does, leave the file as it is and mention the Julia version only in the docs.
- The project has no Windows computer to try. Say so where it matters.

Rules:
- Commit each finished feature on dev2 with its tests and docs, plain short messages ("feat(runner): ...", "fix(sync): ..."). `git add <explicit paths>` and `git commit -- <explicit paths>` only. Other agents work in this repository (improvements/marine_sound): never add, change, stash or reset their files. Never push. End each message with: Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
- Before each commit run the affected tests; after each step the whole suite. Never weaken a test to make it pass; report it.
- Everything under /media/spin is read-only for you: run with `bwrap --dev-bind / / --ro-bind /media/spin /media/spin ...` and write results to your scratch folder. Large trial output: delete it when you are done, only what you made yourself.
- Never change anything in ~/.julia or in another shared folder; ask.
- Production code uses all cores and sizes itself to the free memory; no limits tuned to today's load. For your own runs: below 40 GB in total; runs over 10 minutes through systemd-run --user with MemoryMax.
- No subagents. Stop only processes you started, by process id.
- Plain English, short sentences in docs, messages and log texts; the readers are biologists. Never write names of people.
- Prefer small changes to the existing code. If something in the plan turns out wrong or much larger than expected, say so before building it.

When done, send DONE with, per step: commits, what was tested and how, what differs from the plan and why, what is not tested, open problems.
