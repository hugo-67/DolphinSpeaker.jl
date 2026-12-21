# Learnings

Scientific and engineering findings that should outlive this experiment. Newest sections last.

## What the old numbers were really measuring

- **The reference is incomplete, and the top of every old queue is full of real calls.** A random 36 of the 438 "distant" 10/h alerts contained textbook arch chirps that nobody annotated (April 12 15:00 at 1785.6 s, April 13 01:00 at 2077.2 s, April 13 20:00 at 1866.0 s) and long harmonic calls. Raven precision understates a good detector, and it understates a better detector more.
- **Hard-negative mining is unsafe on unlabelled audio.** With random misses by the annotator, a classifier of "annotated vs everything else" still ranks correctly, because unannotated calls only scale the odds. Mining breaks that: it concentrates weight on exactly the unannotated calls.

## Physics of the detection problem

- Chirps here are ∩-shaped arches, 60–150 ms, usually one visible line at 3–5 kHz. Trills are one long wavering line. Both are a single smooth oscillator. Nearly everything else is broadband snaps, low-frequency bumps and damped bubble tones.
- **Phase scrambling is a label-free null.** Random sign flips about every 0.7–1.5 ms leave |x| untouched, so every snap and swell stays, but no oscillator survives. Detections on the scrambled copy give the false-alarm rate of the same minutes. Very strong calls leave a smeared residue, so use 0.7 ms or less.
- **Weight samples by 1/instantaneous noise power, taken as the median over sub-bands.** A snap fills all sub-bands and a tone fills one, so snaps lose weight without touching the call. Scoring the weighted window by its own noise sum keeps unit-mean noise power.
- **Cap the evidence of one look.** With a pure exponential noise model a single loud 21 ms frame scored 180 nats in scrambled audio. Admitting one outlier look per thousand, and normalising by the louder sideband, cut the strongest false path from 180 to 27 nats and the count above 10 nats by five.
- **A hand-built path tracker pays for curvature.** Dynamic programming over (frequency, chirp rate) charges an arch for every change of rate, so only its tip scored and time overlap failed. Cheap bends instead let paths cross 300 ms of noise and chain neighbouring chirps into one 2 s event. The prior over whole contours matters more than the transform.

## Learning from dreamed sounds

- **A network trained only on synthetic voices in unlabelled sea noise transfers to real dugong calls.** The teacher is a renderer (smooth contour, harmonics, envelope, multipath, SNR) plus distractors (bubbles, bursts, steady lines). Truth is exact at every time-frequency cell, positives are unlimited, and no unverified negative is needed.
- **First ear, 19 minutes of training, June noise only, scored on all of April.** No labels: 923 marked calls in 50 alerts/h (best earlier queue 802). Every marked call except about 5% is heard somewhere in 90 events/h. The earlier detectors needed about 1,900/h for 90%.
- **The ear joins what the annotator split.** 37 of 51 "missed" trills lie under one longer contour. The sound really is continuous; the annotator boxed the loud stretches. Report one-to-one IoU for comparison with history, and "half traversed by a heard contour" for science.
- **It hears any voice.** People talking during deployment fill the first minutes of two recordings with harmonic stacks. Existence (is there a voice?) and identity (whose?) are separate questions and should be separate stages.

## Naming

- **Existing marks plus a held-out date split rank heard calls at 194 / 652 / 928 marked calls per 2 / 10 / 50 alerts/h** (history: 107 / 384 / 802).
- **Ten chirps and ten trills are enough.** Shrinkage discriminants from a handful of marks against all heard voices give 444 marked calls at 10/h with 3+3 marks, 533 with 10+10, 593 with 30+30, 609 with all of them. Labels stop mattering at about 30 per type once detection is solved without them. [Numbers](results/few_heard_june_a.json)
- **Riding the contour beats a foundation model.** 32 measurements of the demodulated call (shape, harmonics, steadiness, envelope) rank 647 marked calls at 10/h. Perch 2.0 embeddings of the same calls rank 513–560. Added together they gain a little (found in 3,000: 937 vs 918).

## Truth

- **Whole calling bouts are missing from the reference.** April 14 05:00 has no annotation and about 59 evenly spaced arch chirps between 375 s and 825 s. [Spectrogram](results/unannotated_bout_20260414_050000.png)
- **Blind read with hidden controls** (one AI reader, not an expert): 0 of 24 scrambled controls looked like a call, 22 of 24 annotated ones did, and so did 17 of 24 unannotated detections in the top 1,233 (3 more were human speech). In ranks 1,233–3,000 it was 6 of 24 clear and 4 possible. [Judgements](results/blind1/judgements.json), [key](results/blind1/key.json)
- **Calling rhythm agrees.** Share of unannotated detections with a similar voice within 10 s, compared with annotated calls and displaced times, implies 76% calls [62–100] in the top 1,233. Other sources that come in runs inflate this, so treat it as an upper estimate lower in the list.
- **AUC against Raven is saturated.** If about one unlabelled voice in eight is a real call, a perfect classifier scores about 0.94. The sound-only ranker is at 0.92. Raven can no longer tell good rankers apart.

## Sensitivity and generality

- **The ear is about 2 dB from the physical limit for chirps.** Synthetic calls in scrambled April noise, five false events per hour: half of chirps are found at E/sigma^2 = 16.9 dB. A matched filter that already knows the exact shape needs about 15 dB. The hand-built tracker needs 18.2 dB. Trills: 21.4 dB for the ear. The tracker breaks them into pieces and never finds half. [Curves](results/limits.json)
- **Longer training, a wider net and dreams seasoned with real contours bought sensitivity, not Raven agreement.** The second ear gains 0.3 dB on chirps and 1.2 dB on trills, yet April agreement is unchanged (642 vs 647 at 10/h, 967 vs 973 found at 50/h). Compare detectors with injections. Agreement with incomplete marks no longer moves.
- **The same weights hear humpback dolphins.** SoundTrap audio played at half speed, no retraining: 1,823 of 2,089 annotated whistles match in time and band (87%), against 7% when detections are displaced in time. [Counts](results/dolphins_june_b.json)
- **Contour descriptions carry whistle types, with limits.** From 10 examples per shape on one encounter, six contour types are named on the other with 47% balanced accuracy (chance 17%), 61% from all examples. Label-free sorting agrees only partly with the annotators' types (adjusted mutual information 0.23). [Numbers](results/dolphin_shapes_june_b.json)

## Final pipeline

- **Count unmarked voices partly as calls.** The positive-unlabelled correction raised matched calls at 10/h from 638 to 674 by sound alone, and from 667 to 697 with neighbouring calls. This is the gain that treating unknown as negative had been hiding.
- **Detect with a high threshold, trace with a low one.** Following a detected ridge outward through fainter cells raised calls found on five recordings from 671 to 681 of 719. Averaging two ears or listening backwards added none.
- **Neighbouring calls help long lists and hurt isolated calls on short ones** (42 vs 58 of 88 isolated calls at 10/h, 78 vs 82 at 28/h).
- **April, held-out dates, 28/h:** 93% of chirps and 94% of trills found, 75% clear calls in a blind audit.
- **June, frozen settings:** 115 of 123 chirps and 61 of 63 trills found in 923 detections over 82 h. The earlier network needed 164,022 for similar recall. Recall transferred fully. The same score gave 11/h instead of 24/h, so a fixed score, not a fixed rate, is the setting to carry over.
- **Speech is the main false alarm.** A fixed three-minute skip failed in June, where deployment took ten minutes and retrieval was also recorded. Use the field log to trim recordings.

## From the first expert vetting

- **114 of 119 detections in an unannotated recording are real calls** of the right type, 5 are uncertain, none is clearly wrong (April 14 05:00, all ranks down to 28/h). [Verdicts](results/review/)
- **One spectrogram window is not enough to judge faint calls.** With a 1024-sample window only, an AI reader recognised 49/54, 33/43 and 6/17 of the confirmed calls in falling score bands. Redrawn at 512 samples most of the missed ones show a clear contour, because steep sweeps smear in longer windows. Show 256 to 2048 side by side, and correct audits for what the reader misses. [`calibrate.py`](calibrate.py)
- **Short steep harmonics escape a fixed ratio test.** Five harmonic pairs measured 1.96–2.09 instead of 2: a few milliseconds of offset on a steep sweep shift the ratio beyond 2.5%.

## Shipping a model

- **Store tree ensembles as plain arrays.** Nodes of scikit-learn boosted trees in one `.npz` with a 10-line walker give bit-identical scores, with no pickle and no library version to match.
- **Split long sound on the network's own chunk grid.** Pieces that start off the grid changed 15% of borderline detections, on the grid 5%.
- **Check `.gitattributes` before committing binaries.** `* eol=lf` marks every unlisted file as text and can rewrite bytes in weights.
