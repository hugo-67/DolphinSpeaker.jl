# Dugong research map

Where everything about dugong calls is in this repository, as of 28 December 2026.

**[local]** means the file is on the main machine only and not in git.

## Start here

| You want to | Go to |
|---|---|
| Find calls in recordings | [USAGE.md](../improvements/dugong_reviews/20261212_signal_machine/USAGE.md) of the current detector |
| Know what worked, what did not, and why | [REVIEW.md](../improvements/dugong_reviews/20261227_progress_review/REVIEW.md) |
| Know what to do next | [PLAN.md](../improvements/dugong_reviews/20261227_progress_review/PLAN.md) |
| Follow what was done lately, step by step | [PROGRESS.md](../improvements/dugong_reviews/20261227_progress_review/PROGRESS.md) |
| Hear typical calls and typical mistakes | `improvements/dugong_reviews/20261227_progress_review/listen.html` [local] |
| Train the detector again | [DEVELOPMENT.md, section 7](../improvements/dugong_reviews/20261212_signal_machine/DEVELOPMENT.md#7-build-it-again) |
| Reproduce an older number | `REPRODUCE.md` in that folder |

## Recordings and marks

All on the external drive, under `/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/`. HydroMoth, 48 kHz, 16 bit, mono, 50 minutes recorded in every hour.

| Folder | Recorded | Files | Hours | Marked chirps | Marked trills |
|---|---|---:|---:|---:|---:|
| `D1_080426` | 8 to 11 April 2026 | 73 | 60.7 | 391 | 135 |
| `D1_120426` | 12 to 15 April 2026 | 77 | 62.6 | 443 | 105 |
| `D1_180626` | 18 to 22 June 2026 | 99 | 82.2 | 123 | 63 |

- The marks are one Raven table per folder, `*.Table.1.selections.txt`, next to the recordings.
- The counts are the marks used for scoring: 834 chirps and 240 trills in April. Marks with a doubtful label, such as "Possible trill", are left out. The statistics in `docs/private/` include eight of them.
- The marks are not complete. By your ear, about two thirds of the unmarked sounds listed in April are clear calls. In June you were sure of 30% and unsure about another 36%.
- One April recording is empty, and one marked recording is missing from the drive.
- Sounds marked "Whistle" are dolphins, apart from slips.
- The same drive holds HydroMoth recordings from Langkawi (88 recordings, 72 hours, no dugongs) and Perlis-Kedah (dugongs were never annotated, so nobody can say), SoundTrap recordings from Datai (13, 10 hours), two dolphin trips of 2024 with 2,089 marked whistles, and dolphin trips on eight more dates from 2020 to 2023 with a towed recorder, two of them with Irrawaddy dolphins. `scripts/more_places.py list` in the review folder names them all.

## The current detector

Folder: [`improvements/dugong_reviews/20261212_signal_machine/`](../improvements/dugong_reviews/20261212_signal_machine/). Version 3 since 28 December. Versions 1 and 2 are still there and give the same results as before.

| File | What it does |
|---|---|
| `find_calls2.py` | **the tool**, version 3: recordings in, Raven tables and a list of calls out. Also collects the best sounds of a place for a quick look (`rate.py`) and checks itself (`example.py`) |
| `report.py`, `selftest.py` | one page about a deployment without listening: were there dugongs, would they have been heard, what else is there |
| `one_call.py` | which heard lines are one call, and which are machine tones |
| `around.py` | how high the sounds around a sound are |
| `beside.py` | what sounds beside a line at the same moment. Tells people talking and grunting fish from single lines |
| `weights/names_v3.npz` | decides which tones are dugong calls, dolphins, or could be either. Learned from the April marks and from 138 recordings of places and trips without dugongs |
| `weights/names_v2.npz` | the same in version 2, from the April marks, 12 recordings of Langkawi and two meetings with dolphins |
| `find_calls.py` | version 1 |
| `weights/known_calls.npz`, `weights/compared.json` | shapes of June's marked calls, and what the tool lists at places known so far. For the report |
| `weights/ear_april.pt` | hears tones. Trained on synthetic calls in April sea noise, no marks |
| `weights/names_april.npz` | the same decision in version 1, from the April marks only |
| `ear.py`, `decode.py`, `calls.py` | listen, link points into lines, group harmonics |
| `describe.py`, `table.py`, `name.py` | measure each line and its neighbours, then score it |
| `dream.py`, `train.py`, `wake.py` | make synthetic calls and train |
| `june.py`, `results/june_exam.json` | the June test, settings frozen before its marks were read |
| `results/review/` | your verdicts on 14 April 05:00 |
| `artifacts/heard/*/table.pkl` [local] | every sound heard, with its line and measurements |

How a version of the naming step is taught and checked, all in [`20261227_progress_review/scripts/`](../improvements/dugong_reviews/20261227_progress_review/scripts/):

| File | What it does |
|---|---|
| `recipe.py`, `teach.py` | what versions 2 and 3 are taught with, and teaching them with every date and place held out |
| `more_places.py` | hears all 138 recordings from places and trips without dugongs, and counts what each version lists there |
| `beside_site.py` | adds the measurement of `beside.py` to the sounds of April and June, which were heard before it existed |
| `versions.py` | puts a version together and tests that the tool itself gives the measured numbers |
| `scorecard.py` | all checks of two versions side by side, at the same share of April's marks found |
| `how_loud.py`, `among_dolphins.py`, `high_runs.py`, `scrambled.py` | the checks with known calls added, and with every tone destroyed |
| `known_calls.py`, `compared.py` | what the report needs: June's calls as shapes, and what version 3 lists at the dugong site and at places without dugongs |
| `answers.py` | the report about all 22 deployments and trips on the drive. Those without dugongs are judged by models that never heard them |
| `copies.py` | whether a recording is a copy or a cut-out of another |
| `own_ear.py` | whether training the hearing part on a place's own background helps. It does not |
| `irrawaddy.py` | how marked Irrawaddy whistles are heard and named. The start of the [training command](../improvements/marine_sound/docs/PLAN.md) |
| `rebuild.py` | makes every file that is not in git again |

## Research folders, oldest first

All under `improvements/`. "Best 1,233" is the common yardstick: how many of April's 1,074 marked calls are among the best 1,233 detections.

| When | Folder | Question | Answer | Still used for |
|---|---|---|---|---|
| 28 Nov | [`tonal_ridge_20261128`](../improvements/tonal_ridge_20261128/REPORT.md) | Can a hand-built tone tracker do it? | No. June: 84% found with 2,871 unmarked detections per hour, or 41% with 6 | the `:ridge` option in Julia, `event.py` |
| 1 Dec | [`dugong_chirp_trill_20261201`](../improvements/dugong_chirp_trill_20261201/JUNE_BENCHMARK.md) | A neural network that scores boxes? | No. June: about 90% found, but in 164,022 detections | comparison |
| 3 Dec | [`dugong_contour_verifier_20261203`](../improvements/dugong_contour_verifier_20261203/HANDOFF.md) | A second network that checks each box? | Better, not enough. Best 1,233: 384 | `inventory.json` and `annotations.json` |
| 10 Dec | [`dugong_drasdic_20261210`](../improvements/dugong_drasdic_20261210/REPORT.md) | A released model that needs few examples? | No. Best 1,233: 29 | nothing |
| 12 Dec | [`dugong_paired_source_20261212`](../improvements/dugong_paired_source_20261212/FINAL_REVIEW.md) | Train on the same noise with and without a call? | No. Better on made-up sound, worse on real sound | nothing |
| 12 Dec | [`dugong_reviews/20261212_detector_postmortem`](../improvements/dugong_reviews/20261212_detector_postmortem/README.md) | What happened up to 11 December? | Summary, now replaced by the review above | history |
| 12 Dec | [`dugong_reviews/20261212_low_supervision_options`](../improvements/dugong_reviews/20261212_low_supervision_options/README.md) | What could work with little annotation? | Two ideas, both tested, neither enough | the old detector's list of 1,233 |
| 12 Dec | [`dugong_reviews/20261212_recall_tail`](../improvements/dugong_reviews/20261212_recall_tail/README.md) | Why is high recall so expensive? | Searching near other detections helps long lists only | nothing |
| 12 Dec | [`dugong_reviews/20261212_shared_blind_spot`](../improvements/dugong_reviews/20261212_shared_blind_spot/README.md) | What had every review missed? | Proposed training on synthetic calls | the idea that worked |
| 12 Dec | [`dugong_reviews/20261212_signal_machine`](../improvements/dugong_reviews/20261212_signal_machine/README.md) | Learn to hear from synthetic calls? | **Yes. This is the current detector.** Best 1,233: 700 | everything |
| 12 Dec | [`dugong_reviews/20261212_acoustic_company`](../improvements/dugong_reviews/20261212_acoustic_company/README.md) | Cut and rank the detected lines differently? | Small gains on an early version | nothing |
| 13 Dec | [`dugong_reviews/20261213_contour_identity`](../improvements/dugong_reviews/20261213_contour_identity/REPORT.md) | Rank and count better? | 13 more calls in a short list. Counting unsolved | the rating page and its sampling |
| 26 Dec | [`dugong_reviews/20261226_owner_audit`](../improvements/dugong_reviews/20261226_owner_audit/REPORT.md) | What do your 1,009 ratings say? | Short list 91% clear calls, weak end 52 to 55% | the ratings |
| 26 Dec | [`dugong_reviews/20261226_multiresolution`](../improvements/dugong_reviews/20261226_multiresolution/REPORT.md) | Do shorter windows find the missed chirps? | 3 more matches | nothing |
| 27 Dec | [`dugong_reviews/20261227_call_evidence`](../improvements/dugong_reviews/20261227_call_evidence/REPORT.md) | Report only the audible part of a line? | Tighter boxes around the same calls | an optional reporting layer |
| 27 Dec | [`dugong_reviews/20261227_progress_review`](../improvements/dugong_reviews/20261227_progress_review/REVIEW.md) | Where do we stand? | Review and plan. Your verdicts on June: 61% real. Versions 2 and 3 of the tool | start here |

## Data that several folders need

Losing one of these breaks the scoring of April or June. Only the last three are in git.

| What | Where |
|---|---|
| List of April recordings and date groups [local] | `improvements/dugong_contour_verifier_20261203/artifacts/inventory.json` |
| April marks in one file [local] | `improvements/dugong_contour_verifier_20261203/artifacts/annotations.json` |
| Every sound heard, April and June [local] | `improvements/dugong_reviews/20261212_signal_machine/artifacts/heard/` |
| Scores with each date held out [local] | `improvements/dugong_reviews/20261213_contour_identity/results/rank/` |
| Your 59 verdicts on June [local]. Cannot be made again | `improvements/dugong_reviews/20261227_progress_review/vetting/june_reel.Table.1.selections_ABEL.txt` |
| Your 1,009 ratings | `improvements/dugong_reviews/20261226_owner_audit/inputs/owner-20261218.json` |
| Which detections were drawn for rating | `improvements/dugong_reviews/20261213_contour_identity/results/audit_route/private/` |
| Your verdicts on 14 April 05:00 | `improvements/dugong_reviews/20261212_signal_machine/results/review/` |

## The older detectors in the Julia package

They still run, but find far less than the current detector.

| Where | What |
|---|---|
| `src/config.jl:418` | `set_device__hydromoth_dugong`, settings for the first tone detector |
| `src/detector_tonal.jl:208` | `detect_tonal`, the first tone detector |
| `src/detector.jl:72` | `detect_impulseNtonal`. `tonal_method=:ridge` selects the November tracker |
| `src/detector_tonal_ridge*.jl`, `src/tonal_ridge_profile.json` | the November tracker and its weights |
| `src/run_hydromoth.jl` | script that runs the first detector over the dugong folders |
| `test/test_hydromoth_dugong_preset.jl` | test of the settings. Run by `test/runtests.jl` ([testing.md](testing.md)). The tracker has no test |
| [`docs/hydromoth_dugong_tonal.md`](hydromoth_dugong_tonal.md) | manual for both |

## Everything else

- `docs/private/dugong_analysis/` [local]: statistics of the marks, with an HTML report and one normalised table.
- `reviews/plans/`: the plans behind the November and early December work (`tonal-detector-new*`, `dugong-chirp-trill-contour-verifier_2026-12-03.md`).
- `/media/spin/anas2/data_res/dolphin/marecet/drc/`: results. `dugong_calls_20261227_v2/` is the current detector on all three deployments, `dugong_calls_20261227/` is version 1, `old/` is the first detector of November. The current detector on Perlis-Kedah is in `../perlis/dugong_calls_20261227_v2/`.
- `docs/error.log`: failures of long runs.
- `.hagent/` [local]: names and logs of the agents that did the work.

## Python

Use `/home/spin/miniconda3/bin/python`. It has torch, soundfile and numba. The repository's own `.venv` does not, and cannot run the dugong tools.

## Reading the older reports

| Word | Meaning |
|---|---|
| `june_a`, `june_b`, `june_b2`, "main" | versions trained on June sea noise. `june_b2` is the last one and the "main" detector of later reports |
| `april_b`, "repeat" | the version trained on April sea noise. This is the packaged one |
| matched | one detection overlaps one mark by at least 0.30 in time |
| found | matched, or a detected line runs through at least half of the mark |
| S, C, G, R | ranked by sound only, with neighbours, both lists together, or chirps and trills ranked separately |
| R28, C24 | that ranking, cut at 28 or 24 detections per hour |

## Traps

- **The manual in `docs/` describes the old detectors.** Nothing in `docs/`, `src/` or the main README mentions the current one yet.
- **`find_calls.py check` fails on a fresh clone.** Its example sound was taken out of git on 27 December. It works on the main machine.
- **`src/run_hydromoth.jl` uses `/media/spin/anas/`** in lines 43 and 51. The drive is now `/media/spin/anas2/`.
- **April and June are used up as tests.** Every method since November was chosen by looking at April, and June has been opened.
- **A blind picture test is still unread** in `20261212_signal_machine/results/blind_reread/`. Do not open `sheet_key.json` before someone judges the pictures.
- **Folders named `artifacts/` are not in git.** They exist on one disk only.
