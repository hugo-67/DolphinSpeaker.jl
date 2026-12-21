# Proposal: train on parameterized synthetic sources at deployment prevalence, select in the deep tail

Zero new human annotations. Decisive test reuses the archived April proposal pool,
date-group rotations and evaluation of the paired-source experiment.

## What was missing (evidence in `02_PROBE_RESULTS.md` and `learnings.md`)

1. **The deciding regime was never optimized or profiled.** Model selection happened
   at F2 and 2/10/50 reviews/h (moderate recall). Qualification lives in the extreme
   score tail (cutoff ≈0.0013 vs ≈0.996 at F2 on the same pool), where the burden is
   233,380 unmatched for 968 hits. Features and rankings chosen at F2 were assumed
   to transfer; the one tail-focused measurement before this review (recall-tail
   slot reallocation) only rearranged the same scores.
2. **Positives are scarce and correlated; negatives are effectively infinite and diverse.**
   834 chirps come from a handful of encounters (Apr 11 alone: 326; one pilot file: 313).
   Every classifier must learn invariance to pulses, choruses, boats and flow from those
   correlated positives, while hard-negative mining supplies millions of diverse
   weak negatives — themselves contaminated by construction (fragments, faint tail
   calls, unannotated tonal sounds). Our visual read shows the surviving top-queue
   "negatives" are mostly real tonal sounds, 6/18 indistinguishable from chirps by eye.
3. **Every tested context is the wrong scale or the wrong sign.** Local (±2 s),
   encounter (±30 s boost), file-relative level, ±5 min soundscape excess, and
   same-recording recurrence have now all been measured: recurrence and 5-min excess
   are *reversed* (calls are the recurrent, episode-locked class), persistence is
   null, pulse erasure is null, time-median filtering erases chirps, and duplicate
   clustering collapses only 1.24× while destroying recall. There is no remaining
   cheap feature/context trick; the missing ingredient is training signal that
   teaches *what a dugong source is* across all backgrounds, at deployment prevalence.
4. **Paired-source learning failed for an identified reason that synthetic sources fix.**
   Donor masks carried donor background, so "recover the addition" rewarded detecting
   addedness (sham response rose .676→.773) and natural ranking worsened. A
   parameterized source has no donor background to leak, and anti-source shams can
   penalize addedness directly.

## The method

**Step 1 — measure the source family from existing references (fit groups only).**
Track ridge contours inside fit-side Raven boxes (existing tracker). Per subtype,
estimate distributions of: duration, start/end frequency, normalized sweep shape
(direction, curvature, excursion), harmonic profile (fundamental + 2nd/3rd relative
levels, including the common near-absent cases), amplitude envelope, and for trills
the pulse/AM pattern (rate, depth, gap structure) from ridge-amplitude envelopes.
No new labels; parameters are fit-group statistics.

**Step 2 — synthesize sources and render them into real backgrounds.**
Waveform synthesis per draw: harmonic FM chirp (contour sampled from the measured
family, randomized within it) or pulsed-AM trill; randomized harmonic stack,
duration/frequency jitter beyond the observed range ±20%, mild propagation
filtering (random low-pass slope) and an optional delayed attenuated copy
(multipath). Mix into unlabeled background excerpts sampled from fit-group
recordings — random times **and** detector-confuser segments — at SNR sampled
from the measured reference SNR distribution including the faint tail, at
deployment-like prevalence (most windows source-free).

**Step 3 — anti-source negatives (the paired-source lesson, built in).**
Same renderer, same beds, same energy, wrong morphology: time-reversed contours,
stationary tones at matched centre/bandwidth, random-walk contours, chirps with
trill AM and vice versa, harmonic stacks with dugong-like fundamentals but
non-dugong sweep. These are explicit negatives. A model that fires on "any added
tonal energy" is penalized by construction.

**Step 4 — train the same compact scorer on the same archived pool.**
Identical network, inputs (512/2048 STFT raw + background-relative channels),
proposal pool (839,159 floor-0.075 boxes), rotations and compute budget as the
paired-source experiment's ordinary arm. Training mixture:
- synthetic source-in-background examples (majority) with box/contour labels;
- anti-source examples as negatives;
- real reference boxes, encounter-capped (no encounter contributes >5% of real
  positives) so Apr 11 cannot dominate;
- real proposals as **PU-weighted unlabeled** examples (prevalence-corrected),
  sampled across score-rank bands — explicitly *not* hard-mined top-only, so the
  faint tail is not taught as negative (stage-4 band measurements set the bands).

**Step 5 — decode as before.** Score the archived pool (decisive test), then, only
if the gate below passes, continuous scanning with the existing extent assembly
for trills. No bounding-box invention outside the evaluated pool for the claim.

## Falsification gates (pre-registered; tail first)

Reproduce the archived extent strict point on held rotations first
(751 chirps + 217 trills, 233,380 unmatched, cutoff located retrospectively
only to *measure* the burden; transfer claims use calibration-group cutoffs).

- **Gate 1 (same-pool, decisive):** at ≥751/≥217 held hits, unmatched ≤ 23,338
  (10× below extent) **and** gains present outside Apr 11 **and** anti-source
  response no higher than the ordinary arm's response to the same anti-sources.
  A 10× cut is chosen because it is the smallest change that alters the research
  conclusion (it was the paired review's own design target); it is not close to
  qualification (241 unmatched allowed) and we do not claim otherwise.
- **Gate 2 (transfer):** calibration-fixed cutoff reaches the moderate target
  (≥473 chirps, ≥140 trills) with ≤1,344 unmatched (half the archived extent burden).
- **Gate 3 (sham audits):** source-free beds and anti-source beds through the
  identical renderer must not elevate scores vs the ordinary arm; reversed-contour
  probes on held real refs must score below the refs themselves.
- If Gate 1 fails, stop. The synthetic–real gap is then the measured conclusion,
  and the fallback deliverable is the bout-triage layer below — not another scorer cycle.

## Fallback deliverable available now (no training)

Bout-density triage from the saved 50/h queue (`analyze_bout.py`): flagging
300 s windows with ≥2 alerts retains ≥90% of both subtypes in 501/1,478 windows
(66% review reduction; 3.37 false windows/h); 60 s windows give 90% review
reduction at 4.78 false windows/h. This is honest assisted-review triage, not
autonomous detection, and it caps the human cost while any event-level method
is developed. Keep the two-neighbor allocation only inside already-flagged
windows, where its isolated-trill losses can be excluded by construction
(all-hours route for isolated calls remains mandatory).

## Risks and limits (stated plainly)

- Synthetic–real gap is the main risk: real trill pulse structure, harmonic phase
  relations, multipath and recorder artifacts may not be captured by the
  parameterized family. The ordinary-arm comparison and Gate 3 exist to detect
  exactly this; including wide domain randomization trades gap for specificity.
- Zero-label experiments can establish Raven agreement only. The >90%/>80%
  qualification claim still requires fresh, exhaustively annotated continuous
  recordings (June is historical and may not be reused for tuning) — budget for
  that at qualification time, not now.
- If the deep-tail probe (stage 4 addendum in `02_PROBE_RESULTS.md`) shows a
  feature that already separates in the tail, incorporate it as one more
  PU-band input rather than a veto; measured sign reversals above forbid
  hard rules.

## Why this and not the previously proposed agenda

- Postmortem E1 (1,500 verified confusers) needs the human labels this proposal
  avoids, and our visual read predicts many of those labels will be
  "unresolvable tonal sound" — useful science, but not a detector.
- Dense decomposition (E2) and contrastive learning (E3) still train on the same
  scarce, correlated positives with weak negatives; they change the output head,
  not the training-signal asymmetry identified above.
- More encounter boosting, recurrence/persistence vetoes, pulse removal,
  time-median channels and cluster merging are now measured and excluded
  (`02_PROBE_RESULTS.md`), so the remaining lever with orders-of-magnitude
  headroom is the training distribution itself.
