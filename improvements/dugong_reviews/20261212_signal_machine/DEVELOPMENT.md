# How this detector was developed

The full trail, 12–13 December 2026: what was tried, in order, how each attempt performed, why it was kept or dropped, and how to build the final version again. [README.md](README.md) has the result, [USAGE.md](USAGE.md) the instructions, [learnings.md](learnings.md) the findings worth reusing.

**Contents.** [1 Starting point](#1-starting-point) · [2 What was tried, in order](#2-what-was-tried-in-order) · [3 What was observed](#3-what-was-observed) · [4 The final version in detail](#4-the-final-version-in-detail) · [5 Why it looks the way it does](#5-why-it-looks-the-way-it-does) · [6 Which data did what](#6-which-data-did-what) · [7 Build it again](#7-build-it-again) · [8 Use it](#8-use-it) · [9 What comes next](#9-what-comes-next)

Terms used throughout:

- **Matched**: one-to-one with a Raven mark at temporal IoU ≥ 0.30. This is how every earlier campaign counted.
- **Found**: matched, or at least half of the mark's duration is traversed by a heard contour inside its band (±150 Hz). New here, because the annotator often boxed only the loud parts of one long call.
- **Scrambled**: the same audio with random sign flips. No tone survives, every snap does. What is heard there is a false alarm.
- **10/h, 24/h …**: the best-ranked detections, that many per recorded hour. April is 123.32 h with 834 chirps and 240 trills. June is 82.17 h with 123 and 63.

## 1. Starting point

Eight earlier campaigns proposed boxes and then scored them. Their best April queues matched 107, 384 (436 in one exploratory replay) and 702 (802 in another) marked calls at 2, 10 and 50 per hour. Reaching 90% recall took about 1,900 detections per hour. Their common diagnosis was a base-rate problem: too many look-alikes.

**The first hour changed the question.** I drew 36 random detections that earlier work had called "distant false alarms" among the top 10/h. Many were textbook dugong chirps that nobody had marked. That gave three working beliefs, all confirmed later:

1. Calls here are *one smooth oscillator*: ∩-shaped chirps of 60–150 ms at 3–5 kHz, and long wavering trills. Almost everything else is shrimp snaps, bumps and bubbles. "Is there a voice?" is a physics question that needs no labels.
2. The marks are incomplete, so unmarked sound is *unknown*, not negative. Hard-negative mining had been teaching models to reject real calls.
3. Precision measured against the marks is wrong, and more wrong for better detectors.

Hence the design rule: **separate existence (is there a voice, label-free) from identity (whose voice, few labels).**

## 2. What was tried, in order

### 2.1 Hand-built evidence tracker (`voice.py`, kept as a baseline)

Whiten, weight by inverse noise power, correlate with short chirps of several rates, link by dynamic programming over frequency and chirp rate. The score is a log-likelihood ratio in nats, so it doubles as a false-alarm bound.

| Step | What happened | Fix |
|---|---|---|
| First version: 4 ms hop, 7.5 kHz/s rate steps | A 120 ms chirp paid about 1.2 nats of "path cost" per 4 ms. Only 128 of 321 calls matched on the pilot file (April 11 02:00) | 8 ms hop, rates in whole bins per hop |
| Second version | Noise cost too little to cross. Paths chained two calls seconds apart | End a path once it has lost 5 nats from its best (as in gene alignment) |
| Scrambled audio as control | 1 false path per hour still scored 183 nats | High-pass first, take the noise level from sidebands, admit one outlier look per thousand. Strongest false path 180 → 27 nats |
| Cost tuning on injected calls in scrambled audio, without labels | Best: bend 2.5, slack 2, drop 5. Half of chirps found at about 20 dB | – |
| Real calls | On the pilot 197 of 321 matched. 49 were not heard, and 75 were heard only at the tip of the arch or chained together | **Not fixable by tuning**: an arch changes rate all the time and pays for it |

**Decision.** The prior over whole contours matters more than the transform. Hand-writing that prior failed, so learn the detector from examples of it. Two ideas survived into everything after: scrambled audio as a label-free control, and the snap-resistant noise weighting.

### 2.2 First ear: learn from dreamed calls (`dream.py`, `ear.py`, `train.py`)

Synthesise smooth voices with exact truth, mix them into real sea noise, train a small U-Net to mark them. Training noise came from June and testing was on April, so no test sound was ever heard in training. No annotation was used.

`june_a`: 3.1 M weights, 10 h of June noise, 6,000 steps, 19 minutes.

| April, no labels at all | 2/h | 10/h | 50/h | Scrambled control |
|---|---:|---:|---:|---|
| Best earlier queue, with all labels | 107 | 384 (436) | 702 (802) | – |
| `june_a`, mean odds | 161 | 549 | 923 | 0.5/h false at 24/h heard, 2/h at 39/h |

Already after 2,000 steps the pilot file gave 287 of 321 marked calls in 424 detections, with 3 in its scrambled copy. This was the turning point, and the approach was fixed from here on.

Ways to rank without labels (2 / 10 / 50 per hour): sum of odds 106 / 419 / 919, mean of the best eight frames 144 / 566 / 917, mean odds held back under eight frames 164 / 552 / 923. The last one is used (`decode.confidence`).

**What was still missed** (first decoder): of 91 unmatched chirps, 37 were not heard, 44 were heard only in part, and 10 lay under a longer contour. Of 51 unmatched trills, 37 lay under a longer contour, 11 were not heard and 3 were heard in part. The longer contours are right: the sound is continuous and the annotator split it. Hence the second measure, *found*.

### 2.3 Describe each call by riding its contour (`describe.py`)

Multiplying the sound by `exp(-i·phase)` of the call's own contour makes it a standing tone. That gives clean envelopes of the call, its harmonics (2×, 3×, ½×, 1½×) and, at two unrelated ratios, the noise. It yields 32 numbers per call.

### 2.4 Name the voices from existing marks (`name.py`)

Each April date group was scored by a model fitted on the other three. Groups: A = 8 and 15, B = 9 and 14, C = 10 and 13, D = 11 and 12 April, the same as in earlier campaigns.

| Ranking of `june_a` detections | 2/h | 10/h | 50/h |
|---|---:|---:|---:|
| Gradient-boosted trees, sound only | 190 | 647 | 926 |
| Logistic regression, sound only | 173 | 633 | 921 |
| Trees, sound and neighbouring calls ("company") | 194 | 652 | 928 |

Trees were kept. The AUC against the marks was 0.92–0.95. If one unmarked voice in eight is a real call, a *perfect* ranker would score only about 0.94, so this measure was exhausted.

### 2.5 A foundation model instead (`perch.py`, dropped)

Perch 2.0 embeddings of the same calls, same held-out dates:

| View | AUC | 10/h | Found in the top 3,000 |
|---|---:|---:|---:|
| 32 physical measurements | 0.924 | 647 | 918 |
| Perch, recording as it is | 0.912 | 534 | 867–875 |
| Perch, call alone rebuilt from its contour | 0.855 | 560 | 826 |
| Both added | 0.950 | 653 | 937 |

Dropped: 400 MB and 12 minutes per scan for about 2%. It may be worth returning to where call types are many.

### 2.6 How few labels are enough? (`few.py`)

Shrinkage discriminants from *k* chirps and *k* trills against all heard voices, eight random draws, final decoder:

| Marks of each type | 1 | 3 | 10 | 30 | 100 | all |
|---|---:|---:|---:|---:|---:|---:|
| Matched at 10/h | 297 | 445 | 537 | 582 | 591 | 601 |

### 2.7 Sorting without labels (`atlas.py`)

t-SNE with density clustering gave three useless clusters, because the voices form a continuum. A Gaussian mixture on the measurements, with the number of kinds chosen by BIC, gives 24 readable kinds, several of them almost pure chirps or trills.

### 2.8 Is the rest really false? First audits

- **Blind audit 1** (120 panels, whole-band pictures, one window): clear calls were 0 of 24 scrambled, 22 of 24 annotated and 17 of 24 unannotated detections in the top 1,233.
- **April 14 05:00** had no annotation and a whole calling bout. A person later confirmed it (2.15).
- **Rhythm** (`company.py`): calls come in runs of similar calls. Comparing unannotated detections with annotated ones and with displaced times gives 76% calls in the top 1,233 (62–100%).

### 2.9 Wake: season the dreams with real contours (`wake.py`)

Scan June with `june_a`, keep the 932 clearest contours, and draw half of the dreamed shapes from them. Also keep heard voices out of the training noise, play noise backwards half of the time, use lower signal levels and a wider net.

`june_b`: 5.1 M weights, 12 h, 14,000 steps, 63 minutes. Marked calls at 10/h: 642 against 647. **No gain on April.**

### 2.10 Measure sensitivity directly (`limits.py`)

Because the marks could no longer tell detectors apart, I injected synthetic calls (drawn by a separate generator) into an hour of scrambled April noise and set every method to 5 false events per hour:

| Level at which half are found, E/σ² | Chirps | Trills |
|---|---:|---:|
| Ideal filter that already knows the shape | about 15 dB | about 15 dB |
| `june_b` | 16.9 dB | 21.4 dB |
| `june_a` | 17.2 dB | 22.6 dB |
| Evidence tracker | 18.2 dB | never |

So the wake step did help (0.3 and 1.2 dB), and chirp detection is about 2 dB from what physics allows. **Consequence: stop improving detection, work on naming and on the truth.**

### 2.11 Another species (`dolphins.py`, `dolphin_shapes.py`)

The same `june_b` weights on humpback dolphin recordings (384 kHz, reduced to 96 kHz and played at half speed), not retrained: 1,823 of 2,089 annotated whistles matched in time and band (87%), 7% when displaced in time. Six whistle shapes are named across encounters at 47% balanced accuracy from ten examples each, and 61% from all.

### 2.12 What holds the ranking back?

Tested on `june_b`, after dropping the first three minutes of each deployment, where people talk over the recorder:

| Change | 2/h | 10/h | 50/h |
|---|---:|---:|---:|
| Sound only | 177 | 638 | 928 |
| Sound and company | 184 | 667 | 929 |
| Sound only, loudness removed | 172 | 599 | 923 |
| Sound only, **unmarked calls counted partly as calls** | 184 | 674 | 928 |
| **Sound and company, with that correction** | **189** | **697** | 928 |

The last row was adopted. This is direct evidence for working belief 2.

### 2.13 Trace faint calls to their ends (`decode.py`)

Detect with a high threshold, then follow the ridge outward through fainter cells. On the five recordings richest in calls (719 marks):

| Decoder | Detections | Matched | Found |
|---|---:|---:|---:|
| Before | 1,876 | 651 | 671 |
| **Follow down to −3** | 1,888 | 657 | 681 |
| Follow down to −2 / −4 | 1,872 / 1,906 | 662 / 657 | 680 / 686 |
| Average of two ears | 1,800 | 652 | 679 |
| Average with time-reversed listening | 1,750 | 650 | 672 |
| Both averages | 1,738 | 654 | 680 |
| Lower event or cell threshold | 2,196 / 1,866 | 659 / 654 | 682 / 680 |

Averaging trims the list by 4–8% but finds nothing new for two to three times the work, so it was not adopted.

**Final April numbers** (`june_b2`: `june_b` weights, new decoder, corrected naming): 201 / 700 / 961 matched. *Found*: 89.8% of chirps and 84.2% of trills at 20/h, 92.2% and 89.6% at 24/h, 92.9% and 93.8% at 28/h. At 28/h: 78 of 88 isolated calls, 85 of 106 faint ones, 34 of 47 above 8 kHz, and 58 of 78 on April 9.

### 2.14 The June exam (`june.py`)

A third ear, `april_b`, was trained on April noise only, so June stayed unheard. The naming model was learned from all April marks. Settings and score checksums were committed (`7be6d0b`) before the June labels were read, once.

| Setting carried over from April | Detections | Matched | Found |
|---|---:|---:|---:|
| 10/h | 251 | 81 + 32 | 84 and 38 |
| **24/h (the main setting)** | **923** | **108 + 49** | **115 of 123 chirps, 61 of 63 trills** |
| 40/h | 1,863 | 110 + 50 | 117 and 62 |
| *Earlier network, high recall* | *164,022* | *110 + 58* | – |
| *Earlier ridge detector, review setting* | *599* | *35 + 43* | – |

The same *score* gave 11/h in June, not 24/h. Carry over the score, never the rate. People talking during ten minutes of deployment and at retrieval filled about 150 places. Dropping them, decided after seeing June, leaves 766 detections (9.3/h) and loses no marked call.

### 2.15 How precise is it? Audits, then a person

All audits were read by an AI from spectrogram close-ups, blind, with annotated and scrambled controls.

| Audit (one window, 1024 samples) | Clear calls in the list |
|---|---|
| April 10/h, 20/h, 28/h | 95%, 84%, 75% |
| June main setting | 64%, or 80% without deployment and retrieval |

**Then Abel vetted all 119 detections (28/h list) in April 14 05:00**, listening and switching window lengths. 114 are calls, all with the right type. 5 are uncertain and none is clearly wrong. The notes also say:

- Two pairs (54/55 and 93/94) are one call split in two. They need merging.
- Some detections are harmonics of another one. The data show five pairs at 1.96–2.09 times the frequency.
- A few calls in the same minutes were not detected.
- **The faint ones only become clear at other window lengths.**

**That calibrates the AI reader** (`calibrate.py`). On calls Abel confirmed, the one-window reading recognised 49 of 54, 33 of 43 and 6 of 17 in the three score bands, and it called 4 of 180 scrambled controls clear. So the audits understate precision. Corrected for this, April precision is 98% at 10/h, 90% at 20/h and 93% at 28/h (90% interval 86–98). The last two differ only by noise: the lowest band rests on 17 calls. All of it rests on one recording, whose calls are about as loud as those elsewhere in the same band. Section 9 describes the better measurement that is prepared.

### 2.16 Mishaps worth remembering

- A decoder test kept 25 GB of maps in RAM. `systemd-oomd` killed the terminal, the session and a training run. Since then long steps run through `job.py`, and `train.py` resumes.
- I first reported 19.5 dB for trills by reading the wrong column. The value is 21.4 dB.
- The first close-ups were too small and one window only. Both made real calls look like nothing.
- The repository's `* eol=lf` rule corrupts binary files. See `.gitattributes` here.

## 3. What was observed

### Science: the calls and the sea

- **Chirps** are ∩-shaped or falling sweeps, mostly 60–150 ms at 3–5 kHz, with a smaller group at 7–10 kHz. Some of those are second harmonics of a fainter fundamental. Steep parts reach several tens of kHz per second.
- **Trills** are one unbroken wavering line at 2–5 kHz for 0.2–6 s, sometimes with stair-like pitch steps. What was annotated as several trills in a row is often one continuous sound with loud and faint stretches.
- **Harmonics are weak and unreliable.** The second harmonic of marked chirps is typically 21 dB below the main line, and sometimes it is the louder one. They must never be required, only merged.
- **Chirps come in regular runs**, about every 0.5 s in the April 11 bout and 0.7 s on April 14. That rhythm is evidence in itself: 60% of unannotated detections near the top have a similar voice within 10 s, against 6% by chance.
- **Loudness.** Signal-to-noise of one 21 ms look, averaged over the call (10th / 50th / 90th percentile): marked chirps 9 / 14 / 19 dB, marked trills 7 / 13 / 21 dB, unmarked voices 4 / 9 / 14 dB. People mark the loud ones, which is why ranking by loudness looks good against the marks.
- **The best window depends on the sweep.** A tone sweeping at rate r stays in one bin only for about 1/√r, so steep chirps show at 256–512 samples and trills at 1024–2048. Tilting the window to the sweep removes the conflict, which is why the ear gets five tilts.
- **The background** is dominated by snaps every few tens of milliseconds, strongest above 2 kHz. Below 1.2 kHz there are water and contact bumps. The recorder's noise floor steps near 5.3 kHz, so pictures need levelling per frequency.
- **What else has a voice here:** people talking at deployment and retrieval (dense harmonic stacks), flat machine or boat lines lasting seconds, and bubble tones, which ring for a few milliseconds only.
- **Marks are concentrated.** One 50-minute file holds 321 of 1,074. Weighting recordings by the square root of their marks stops it from owning the naming model.

### Engineering

- **Two harmonics of one call drift apart in ratio on steep sweeps**, so a fixed ratio tolerance fails exactly for chirps.
- **The sign-flip period matters.** Flips every 1.5 ms left smeared remains of strong trills. 0.7 ms does not.
- **The U-Net is not shift-invariant.** Its poolings give a 16-frame grid (85 ms). Long files must be cut on the 9.984 s chunk grid.
- **Training on scarce truth:** the share of voice cells is about 0.3%, so they carry up to five times the weight, and the decoder subtracts 1.6 (≈ ln 5) again.
- **Slope output earns its place.** It tells the linker where a ridge goes next, so crossings and short gaps resolve without search.
- **Speed.** A 50-minute recording takes 5 s end to end on an RTX 4090 and about 8 min on 28 CPU threads. Peak memory is 7.5 GB of GPU for a whole recording, or 1.7 GB in 10-minute pieces, and 5 GB of RAM.
- **GPU whitening of an hour** needs several GB in one go. Do it in place and free the previous recording first.
- `complex.abs()` in this PyTorch build needs a runtime compiler library that is not on the default path. Use squared real and imaginary parts.
- Boosted trees slowed to a crawl while another job used the cores. Limit their threads (`OMP_NUM_THREADS`) on a shared machine.
- Detached steps need their own systemd unit. `nohup` stays in the terminal's memory group and dies with it.
- The USB disk can reappear under another mount (`anas`, `anas2`). `data.py` looks for the live one when first needed.

## 4. The final version in detail

```mermaid
flowchart LR
 A[48 kHz sound] --> B[Whiten over 20 s<br>weigh down snaps]
 B --> C[8 views: 5 chirp rates,<br>3 window lengths]
 C --> D[Ear: odds of a voice<br>at every point]
 D --> E[Link into contours]
 E --> F[Merge harmonics]
 F --> G[Ride the contour:<br>32 measurements + company]
 G --> H[Name: call or not,<br>chirp or trill]
```

**Front end** (`voice.py`, `ear.py`). High-pass at 300 Hz. Divide by the median spectrum of 20 s blocks (2048-sample window), interpolated in time. Noise power against time: 96-sample windows every 24 samples, median across 1.5–20 kHz, so a snap counts and a tone does not. Samples are weighted by its inverse. Eight log-power maps on one grid (256-sample hop = 5.33 ms, 46.9 Hz, 288 bins from 562 Hz to 14 kHz): Hann 1024 at chirp rates −40, −20, 0, 20 and 40 kHz/s, Hann 512, Hann 2048, and unweighted Hann 1024.

**Network.** U-Net with residual blocks, widths 40-64-104-160-208, four halvings in both axes, dilations 2, 4, 8 in the middle, 5.1 M weights. Outputs per cell: voice log-odds, local slope, harmonic number 1–5. It has no frequency input, so it treats all pitches alike.

**Dreams** (`dream.py`), 4.1 s each, 16 per step:

| Part | Distribution |
|---|---|
| Number | Poisson, 1.1 voices per second, none in 15% |
| Shape | Half from the library of heard contours (±8% frequency, ±12% duration). The rest: half brief cubic curves of 35–300 ms biased to arches, half long wanders of 0.15–3 s, a third of those with vibrato |
| Pitch | 1–11.5 kHz, log-uniform, for the generated shapes |
| Loudness | peak signal-to-noise of one 21 ms look: −2 to 18 dB |
| Harmonics | up to 5, random tilt. 45% show a single line |
| Envelope | random fading, rounded ends, a dropout of 10–120 ms in 25% |
| Sea path | up to 4 echoes within 15 ms, decaying tail |
| Not voices (60% of crops) | bubble tones, band-limited bursts, steady lines |
| Background | real noise without heard voices, ±15% gain, time-reversed in half, phase-scrambled in 40% |

Truth is 1 on every line with more than 14 nats of evidence. Lines with 2.5–14 nats are left out of the loss, because nobody could know.

**Training** (`train.py`). Cross-entropy with voice cells weighted up to 5 times (removed again in the decoder), plus 0.2 × slope error and 0.1 × harmonic number. AdamW at 2e-3, one-cycle, weight decay 0.01, mixed precision, gradient clipping at 1, averaged weights (0.999). 14,000 steps.

**Decoder** (`decode.py`). Ridge tops with log-odds above −1, capped at 6, linked over up to 10 frames (53 ms), at 1 nat per skipped frame and 1 nat per bin off the predicted slope. A path ends after losing 12 nats. Events need a score of 3. Ends are then followed through cells above −3, with at most 2 gaps.

**Harmonics** (`calls.py`). Two lines merge if they share at least 4 frames and half of the shorter one, with a steady ratio within 2.5% of a small whole-number ratio.

**Naming** (`name.py`). 32 measurements of the call plus 10 of its company (how many voices and how many similar ones within 10 s, 60 s and 600 s, gaps before and after). Six bags of 250 small trees (12 leaves, learning rate 0.04). Each recording weighs with the square root of its marks. Marks of other kinds are left out. Unmarked voices enter twice, as call and as not-call, in proportion to a first cross-fitted estimate (Elkan and Noto 2008). Chirp or trill: logistic regression on ranks. Cuts: 0.79 clean, −2.60 balanced, −4.76 complete.

## 5. Why it looks the way it does

| Choice | Reason |
|---|---|
| Synthetic calls instead of marks | 1,074 marks from a few bouts are too few, correlated and incomplete. The renderer gives unlimited, varied calls with exact truth |
| Real recorded noise, not synthetic | Shrimp, flow and recorder noise are hard to imitate and free to record |
| Train on one deployment, test on the other | The test sea is never heard in training, so the result is transfer, not memory |
| Scrambled sound as control | It keeps the snaps of those very minutes and cannot hold a call. It replaces verified negatives |
| Leave undecidable lines out of the loss | Punishing guesses on inaudible calls teaches the wrong threshold |
| Segment points, then link | Boxes hid the difference between a ridge and a burst, and broke long trills |
| Existence before identity | Detection became label-free, and naming then needs about ten marks per type |
| Physical measurements, not embeddings | Better, smaller, explainable, and independent of the ear |
| Unmarked ≠ negative | Gave 30–36 more marked calls at 10/h with no new data |
| Freeze, commit, then open June | The only protection against fooling oneself after a day of looking at April |
| No ensembles, no foundation model | Two to three times the cost for nothing found |

## 6. Which data did what

| Data | Used for | Not used for |
|---|---|---|
| June sound, unlabelled | Training noise and contour library of `june_a`, `june_b` | Anything in `april_b` or its naming |
| April sound, unlabelled | Training noise and contour library of `april_b` | Training `june_a`, `june_b` |
| April marks (1,074 chirps and trills) | Naming, held out by date group for all April numbers, all together for June. Choosing company, the correction, the decoder and the settings | Training any ear |
| June marks (186) | Opened once, after the freeze | Every choice before it |
| Earlier campaigns' files | Inventory and parsed April marks (`dugong_contour_verifier_20261203/artifacts`), matching code (`tonal_ridge_20261128/event.py`) | – |
| Dolphin marks | One test | Any tuning |
| Abel's 119 verdicts | Calibrating the audits | Not yet in the naming model |

April was used for development, so its numbers are optimistic in that sense. June is the independent result. Both are now used up. The shipped weights are `april_b`, the ones examined on June.

## 7. Build it again

Python 3.12, torch 2.11, RTX 4090 (24 GB). Run from this folder. Put `python job.py start NAME --memory 24 --` in front of long steps.

```bash
# First ear, label-free, on June noise. The exact script for june_a is at commit bd402b3;
# the present one adds --avoid, time reversal and --width.
python train.py ears/june_a.pt --noise D1_180626 --hours 10 --steps 6000                            # 19 min
python hear.py ears/june_a.pt heard/june_a                                                           # April, 20 min
python hear.py ears/june_a.pt heard/june_a_on_june --folder D1_180626                                # 15 min

# Second ear: dreams seasoned with contours heard in June
python wake.py heard/june_a_on_june libraries/june_a.npz                                             # 932 contours
python train.py ears/june_b.pt --noise D1_180626 --hours 12 --avoid heard/june_a_on_june \
  --library libraries/june_a.npz --library-share 0.5 --look-db -2 18 --width 40 64 104 160 208 \
  --steps 14000 --seed 1                                                                             # 63 min
python hear.py ears/june_b.pt heard/june_b2 && python table.py heard/june_b2                         # 30 min
python evaluate.py heard/june_b2 && python strata.py heard/june_b2 28                                # April numbers
python limits.py ears/june_a.pt ears/june_b.pt && python dolphins.py ears/june_b.pt                  # sensitivity, dolphins

# Final ear, on April noise only, then the exam
python wake.py heard/june_b libraries/april_b.npz                                                    # 3,647 contours
python train.py ears/april_b.pt --noise D1_080426 D1_120426 --hours 12 --avoid heard/june_b \
  --library libraries/april_b.npz --library-share 0.5 --look-db -2 18 --width 40 64 104 160 208 \
  --steps 14000 --seed 2                                                                             # 63-79 min
bash exam.sh            # scans April and June, describes the calls, freezes the settings
python june.py test     # only after committing results/june_frozen.json
```

`heard/june_b` (the scan before contours were followed to their ends) made the April library. A new scan with the present decoder will give slightly longer contours. Training is seeded, but GPU arithmetic is not bit-exact, so expect the same performance and not the same weights. `weights/ear_april.pt` = `ears/april_b.pt`, `weights/ear_june.pt` = `ears/june_b.pt`, `weights/contours_*.npz` = the two libraries.

| Script | Role |
|---|---|
| `dream.py`, `train.py`, `wake.py` | make training sound, train, collect contours |
| `ear.py`, `voice.py`, `decode.py`, `calls.py`, `hear.py` | listen and link |
| `describe.py`, `table.py`, `name.py` | measure and name |
| `find_calls.py`, `weights/`, `example/` | the packaged tool |
| `score.py`, `evaluate.py`, `strata.py`, `june.py`, `june_posthoc.py` | scoring |
| `blind.py`, `audit.py`, `june_audit.py`, `calibrate.py`, `reread.py`, `company.py` | is it really a call? |
| `limits.py`, `dolphins.py`, `dolphin_shapes.py`, `few.py`, `perch.py`, `atlas.py` | side experiments |
| `review_table.py` | Raven table for a person to vet |
| `job.py`, `exam.sh` | run long steps safely |
| `data.py`, `look.py`, `scan.py`, `figures.py` | access, pictures, tracker scan, figures |

## 8. Use it

[USAGE.md](USAGE.md) is the full guide. In short:

```bash
pip install -r requirements.txt
python find_calls.py check                                  # should end with "OK. Everything works."
python find_calls.py run MY_RECORDINGS MY_RESULTS           # add --setting clean or --setting complete
```

Tested on 13 December from a fresh clone in a new environment without a GPU: all 19 calls of the example were found. On two June recordings it gives the same 169 and 119 calls as the exam.

## 9. What comes next

### Next steps, in this order

| | Step | Why now | Done when |
|---|---|---|---|
| 1 | Read the blind session that is already drawn (`reread.py`) | A fairer precision figure without anyone's time | `results/blind_reread/precision.json` exists |
| 2 | Merge split calls and harmonics in `calls.py` | Abel asked for it, and it makes every count honest | All 7 known pairs merge, no confirmed separate calls merge, April recall does not fall |
| 3 | Check the 54 voices in April 14 05:00 that were heard but ranked below the cut | Tells whether ranking loses real calls there | Each is judged blind, with scrambled controls |
| 4 | Short review reel: about 60 random unmarked detections from many recordings in one sound file with one table | The only way to know precision across the data | Abel's verdicts are in `results/review/` |
| 5 | Teach the naming model with all verdicts (`teach` command) | The correction in 2.12 showed that better labels pay directly | Better than now on held-out dates, then frozen as version 2 |
| 6 | Recognise speech, splashing and handling | Most false calls in June | The June deployment and retrieval minutes are rejected without being told the times |

Details for 1–4:

- **1.** 366 sounds at four window lengths: 80 vetted calls, 140 April and 81 June detections nobody marked, 65 scrambled controls. The pictures are in `results/blind_reread/` on this machine (not in git, `python reread.py draw` redraws them). Read them without opening `sheet_key.json`, write `judgements.json` (`{"0": "call" | "possible" | "other" | "none", …}`), then run `python reread.py count`. The formula was fixed beforehand in the script.
- **2.** The table has two same-line splits (ratio 1.02 and 1.09, overlapping by 21–26 ms: rows 54/55 and 93/94) and five harmonic pairs at 1.96–2.09 (rows 81/82, 84/85, 87/88, 104/105, 108/109). For harmonics, compare the contours after the best time shift of a few milliseconds, or let the tolerance grow with the slope. For splits, join pieces that overlap or nearly touch, differ by under about 10% in frequency and continue each other's slope. Two different animals calling at once must stay separate.
- **3.** Of 173 voices heard in that recording, 54 rank below the cut. Abel will not box the missed calls: most are very faint, several are audible but barely visible in a spectrogram, and only a few could be marked. So true recall cannot be measured here, and the misses sit near the limit of what can be seen. Blind checks of such calls would need listening, not only pictures.
- **4.** Add a few scrambled controls and say so.

### Broad directions

1. **A complete reference.** Every result now hits the limit of the marks. Detector finds, person vets, model learns, and the reference grows. New recordings can enter the same loop without being annotated first.
2. **Non-voices as first-class sounds.** Give the dream speech, splashes, engines, clicks, pulses and grunts with their own renderers, and let the ear say which kind it hears. That turns a tonal detector into a general one and solves step 6 at the root.
3. **From calls to behaviour.** Calling rates by hour and tide, bouts, who answers whom, and individual signatures in the contour measurements. This is what the counts are for, and it needs step 2 first.
4. **Other species and places.** The dolphin test suggests that only names need to be learned again. Try it properly: an ear trained on that sea's own noise, names from ten marks per type, and a held-out encounter.
5. **Into DolphinSpeaker.** The network and the trees are plain arrays, so a Julia port or a call from the existing pipeline is feasible once version 2 is settled.
6. **Not worth more effort now:** larger networks, ensembles, lower thresholds, or tuning against the April marks. Chirp detection is already within about 2 dB of the physical limit.
