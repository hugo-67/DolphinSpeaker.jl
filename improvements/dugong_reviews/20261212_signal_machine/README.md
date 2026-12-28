# A machine that dreams sounds to learn to hear them

**Recommendation: replace the box-proposal detectors with this one.** It learns to hear voices from synthetic calls mixed into unlabelled sea noise, so it needs no annotation to detect. A handful of existing marks then tells it which voices are dugongs. On April dates its naming step never saw, it finds 93% of annotated chirps and 94% of annotated trills at 28 detections per hour. The earlier detectors needed about 1,900 per hour for 90%.

> **Update, 28 December 2026.** Use version 3, `find_calls2.py` ([manual](USAGE.md)). Abel has now judged both months by ear, and that replaces the AI reader's precision figures below:
>
> | Default list. A sound he was unsure about counts half | April | June |
> |---|---:|---:|
> | Real calls, version 1 | 84% (sure ones only: 78%) | 60% (47%) |
> | Real calls, version 3 | 85% (80%) | 64% (49%) |
> | Marked chirps and trills found, version 3 | 93% and 92% | 93% and 97% |
>
> The recall goal is met in both months, the precision goal only in April. Version 3 names dolphins, which version 1 lists as chirps, and recognises people talking and grunting fish. At Langkawi and Datai, where there are no dugongs, it lists 2 sounds per hour where version 1 lists 114, tested with models that never heard the place. It learned all that without any new annotation. Its known faults: about a quarter of the sounds of Irrawaddy dolphins are taken for dugongs, and dugongs are partly missed while people talk next to the recorder. [Review](../20261227_progress_review/REVIEW.md)

**June, the independent exam.** Settings were frozen and committed before its labels were read, and the ear was trained on April noise only. The setting worth 24 detections per hour in April gave 923 detections (11 per hour) over 82 hours:

| June, 123 chirps and 63 trills | Detections | Matched at IoU ≥ 0.30 | Found |
|---|---:|---:|---:|
| Earlier network, high recall | 164,022 | 110 + 58 | – |
| Earlier ridge detector, review setting | 599 | 35 + 43 | – |
| **This detector, frozen setting** | **923** | **108 + 49** | **115 + 61 (93% and 97%)** |
| This detector, best 599 | 599 | 103 + 47 | 108 + 58 |

The recall goal is met on independent data. The precision goal is not. A blind audit by an AI reader, since replaced by Abel's own verdicts, rated 64% of the 923 clear calls (58–71%), or 75% with possible ones. Most of the shortfall is people talking while the recorder was deployed for ten minutes and later retrieved. Dropping those two stretches removes no annotated call and gives an estimated 80% clear (91% with possible ones) at 9.3 per hour. Abel's verdicts did not confirm that: 61% without those stretches. [Exam](results/june_exam.json), [frozen settings](results/june_frozen.json), [audit](results/blind_june/precision.json), [after the fact](results/june_posthoc.json)

![What the recorder heard and what the ear hears](results/figures/listening.png)

## Where it stands against the goal

The goal is above 90% recall for each type and above 80% precision at one setting. April comes within a few points and does not reach it.

| April, held-out dates | Chirps found | Trills found | Clear calls (90% interval) | With possible calls |
|---|---:|---:|---:|---:|
| 10 per hour | 71% | 57% | 95% (91–98) | 99% |
| 20 per hour | 90% | 84% | 84% (79–88) | 94% |
| 28 per hour | 93% | 94% | 75% (71–79) | 89% |

- **Found** means matched one-to-one at temporal IoU ≥ 0.30, or at least half traversed by a heard contour inside the annotated band. The second clause is new. It matters for trills, because the annotator often boxed only the loud stretches of one continuous call. By IoU alone, everything the ear hears covers 770 of 834 chirps and 193 of 240 trills.
- **Clear calls** comes from a blind audit of 200 spectrogram close-ups with hidden controls. The reader was an AI, not a dugong expert. It called 23 of 25 annotated controls and 2 of 35 scrambled-noise controls clear. Detections touching an annotation count as calls.
- **A person has since vetted one recording.** April 14 05:00 had no annotation. Of the 119 detections there at 28 per hour, Abel confirmed 114 as calls of the right type, was unsure about 5 and rejected none. The same calls show that the AI reader misses many faint ones, so the table understates precision. Corrected for that, it seemed to be about 90% at 20 and 28 per hour. That rested on a single calling bout, and his later ratings of eight days do not support it (see the update above). [Verdicts](results/review/), [calibration](results/blind_calibration/calibration.json)
- The settings were developed on April. Only the naming step was held out by date.

![Operating points](results/figures/operating_point.png)

## The annotations are the bottleneck now

Raven confirms only 57% of the top 1,233 detections. The audit says about 95% are calls. April 14 05:00 has no annotation at all and holds about 59 chirps, many in evenly spaced runs. [Spectrogram](results/unannotated_bout_20260414_050000.png)

Two consequences for the project:

- Precision measured against Raven understates every detector, including the earlier ones, and can no longer rank good ones.
- Mining "hard negatives" trained the earlier models to reject real calls.

## How it works

1. **Dream.** A renderer draws smooth frequency curves with harmonics, fading, echoes and random loudness. It mixes them into recorded sea noise together with things that are not voices: bubble tones, noise bursts and steady lines. Truth is exact at every point of the spectrogram. [`dream.py`](dream.py)
2. **Listen.** A small network (5 million weights, about an hour on one GPU) learns the odds that a voice passes through each point. A decoder links them into whole contours. [`ear.py`](ear.py), [`decode.py`](decode.py)
3. **Check against scrambled sound.** Random sign flips destroy every tone and keep every snap and swell. What the ear still hears there is its false-alarm rate for those very minutes, with no labels.
4. **Wake.** Contours heard on real audio season the next round of dreams. [`wake.py`](wake.py)
5. **Describe.** Multiplying the sound by the call's own contour turns the call into a standing tone. That gives clean measurements of shape, harmonics, steadiness and envelope. [`describe.py`](describe.py)
6. **Name.** Existing marks are positives and everything else is *unknown*, not negative. Voices that resemble marked calls count partly as calls. [`name.py`](name.py)

![Review yield](results/figures/review_yield.png)

## Options considered

### Option 1. Dream, listen, name (built, recommended)

It removes the two things that held the earlier work back: scarce correlated positives and contaminated negatives. The ear is close to what physics allows. It finds half of synthetic chirps at 16.9 dB, where an ideal filter that already knows the call's exact shape needs about 15 dB. Better detection will not bring much more for chirps. Better naming and better truth will.

![Sensitivity](results/figures/sensitivity.png)

Ten marked chirps and ten marked trills already beat the best earlier queue. About thirty of each are enough.

![Few labels](results/figures/few_labels.png)

### Option 2. Borrow a foundation model for naming (tested, keep as a second opinion)

Perch 2.0 is a public bioacoustic model reported to transfer well to underwater sound. Given the same heard calls and the same marks, its embeddings match 513–560 annotated calls at 10 per hour, against 647 for the 32 physical measurements. Both together gain slightly (937 against 918 found in 3,000). It adds a 400 MB model for little. It could pay off where call types are many and shapes are complex. [`perch.py`](perch.py), [Perch 2.0 on marine sound](https://arxiv.org/abs/2512.03219)

### Option 3. A pure evidence tracker (tested, keep for places without a GPU budget for training)

Matched chirp filters plus dynamic programming, scored as a likelihood ratio, with no training at all. It works, but it pays for every bend of a chirp and breaks long trills. It needs 1.3 dB more signal on chirps and never finds half of the trills. [`voice.py`](voice.py)

## Is it general?

- **Dolphins.** The same weights, played humpback dolphin recordings at half speed and not retrained, match 1,823 of 2,089 annotated whistles in time and band (87%). Displaced in time, the same detections match 7%. [`dolphins.py`](dolphins.py)
- **Whistle types.** From ten examples of each of six contour types on one encounter, types on the other encounter are named with 47% balanced accuracy (chance is 17%), and 61% from all examples. That is useful for sorting, not for unattended typing.
- **Atlas.** Without any label, April's voices sort into 24 kinds that read at a glance: arches, steep sweeps, wavering trills, flat machine lines. Naming a kind once labels all its members. [Picture](results/atlas_heard_june_b2.png), [table](results/atlas_heard_june_b2.tsv)
- **Limit.** It hears tonal voices only. Clicks, pulses and grunts need their own renderer in the dream. The rest of the pipeline would stay the same.

## What I would do next

Written on 13 December. The current plan is [PLAN.md](../20261227_progress_review/PLAN.md).

1. **Have a person check about 60 unannotated detections drawn at random from many recordings.** Done by Abel on 18 December (April) and 27 December (June). `find_calls2.py test` draws such a set for any deployment.
2. **Qualify on new recordings.** Both months are now used. Annotate a few fresh, randomly chosen hours in full, without showing the detector's output.
3. **Extend the dream** to pulsed and noisy calls, and to clicks, if the aim is every sound and not only tonal ones.

## Known weak spots

- One call can be listed twice: as a harmonic at twice the frequency (5 pairs among the 119 vetted detections) or split by a click (2 pairs). Joined in version 2.
- A few calls in the vetted minutes were not detected.
- Found at 28 per hour: 34 of 47 calls above 8 kHz, 85 of 106 marked faint, and 58 of 78 on April 9. [By group](results/strata_heard_june_b2_28.json)
- Using neighbouring calls helps overall but costs isolated calls on short lists (42 against 58 of 88 at 10 per hour). At 28 per hour the cost is 78 against 82.
- People talking over the recorder are voices too. The first three minutes of each deployment are skipped, which was too short in June. Trim recordings to the time in the water, using the field log.

## Run it

```bash
pip install -r requirements.txt
python find_calls2.py check
python find_calls2.py run "MY_RECORDINGS" "MY_RESULTS"
python find_calls2.py report "MY_RECORDINGS" "MY_RESULTS"
```

This writes one Raven table per recording, a list of all calls, and one page that says whether dugongs called there and whether the tool would have heard them. [USAGE.md](USAGE.md) explains the settings, the results and what to do when something goes wrong. The weights are in [`weights/`](weights/), so nothing else is needed. Long steps should go through [`job.py`](job.py), which runs them outside the terminal with a memory cap and records failures in `docs/error.log`.

| To reproduce | Command |
|---|---|
| Train an ear | `python train.py ears/NAME.pt --noise D1_180626 --avoid SCAN --library LIBRARY` |
| Scan and describe | `python hear.py ears/NAME.pt heard/NAME`, then `python table.py heard/NAME` |
| Score April | `python evaluate.py heard/NAME`, `python strata.py heard/NAME 28` |
| Audit by eye | `python audit.py draw heard/NAME results/blindN`, then `count` |
| June exam | `python june.py freeze ...`, commit, `python june.py test` |
| Versions 2 and 3: naming model and acceptance | `scripts/recipe.py`, `scripts/teach.py` and `scripts/versions.py` in [20261227_progress_review](../20261227_progress_review/HANDOFF.md) |
| The counting rules | `python test_rules.py` |

Scans and tables are in `artifacts/`, which is not tracked. The final weights are in `weights/`, which is. [DEVELOPMENT.md](DEVELOPMENT.md) tells how it was built, everything that was tried and how to train it again. Findings worth keeping are in [learnings.md](learnings.md).
