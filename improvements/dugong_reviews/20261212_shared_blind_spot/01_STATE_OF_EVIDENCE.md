# State of the evidence — what the three dugong reviews established

Scope: chirps and trills only. April development corpus: 150 entries, 123.32 h,
834 chirps + 240 trills (one recorder, D1, hourly 48 kHz mono FLACs, Apr 8–15).
June (D1_180626, 82.17 h, ~2.26 refs/h) is a historical benchmark, not reused here.
Qualification target throughout: >90% recall per subtype **and** >80% pooled
precision at one fixed operating point on fresh continuous data. No method has met it.

## 1. `20261212_detector_postmortem` — synthesis, no new training

Chronology Nov 12–Dec 11. Headline facts (all reproduced in its `metrics.csv`):

| Family | Best result | Why it did not qualify |
|---|---|---|
| Tonal preset / multires ridge | April 668 matches at ~1,084 unmatched; June recall-first 84% at 2,871 unmatched/h | June precision 0.07% recall-first; transfer failure |
| Multiscale CNN (512/2048 STFT, 250 Hz–16 kHz) | April proposals ~98% recall; June 89.4% chirp / 92.1% trill recall | 163,854 June unmatched (0.10% reference precision) vs ~0.51 FP/h allowed |
| Acoustic + context reranking | 330→345 at 10/h (real neighbors; shifted 308) | +15 hits; displaces isolated/high-band calls |
| Two-view contour verifier | Held F2 0.109→0.373; 614 matches, 3,322 unmatched at F2 | Lowering floor .075→.05: proposals 839k→2.20M, F2 fell to 0.277, 10/h fell 285→162 |
| Owner-reviewed contours (37 marks) | 6 subtype fixes (0/6→3/6 correct) | Overall regression: F2 .373→.336, unmatched 3,322→4,371; 975/1,049 extra in no-target recordings |
| Assembly / morphology–geometry | 384/1,233 at 10/h (30.4%←31.1% ref. precision); extent 330, 702 at 50/h | Missed prespecified 396 gate; worse than extent at 50/h (664 vs 702); oracle ceiling 727/215 < 751/217 needed |
| DRASDIC (full April) | 10/h: 19 vs extent 330 | No selective nuisance learning |
| OpenL3 / few-shot feedback (41.67 h subset) | 10/h-equivalent: 32 / ≤20 vs extent 141 on that subset | Real vs phase-randomized feedback equal (18–20 vs 19–21) |

Its root causes: (1) base-rate arithmetic — at June prevalence the allowed false-alarm
rate is ~0.5/h, ~3,900× below the CNN's unmatched rate; (2) negatives never verified —
weak background is not a confirmed negative; (3) box supervision credits everything in
the rectangle; (4) duration/frequency ranges overlap almost completely (80–160 ms:
656 matches vs 202,372 unmatched; 2–4 kHz: 661 vs 171,411); (5) fragmentation —
long trills exported as many short boxes; (6) effective diversity is low (Apr 11 =
326/834 chirps; pilot file alone 313 chirps); (7) Raven incompleteness cuts both ways
(real unannotated chirp found in a no-target file; 22/24 random unmatched CNN boxes
had no visible isolated contour).

Its proposed agenda (E1–E5) is dominated by one item that needs new human labels:
a 1,500-item verified hard-confuser set with blinded expert review. Dense
decomposition (E2) and matched-confuser contrastive learning (E3) also presuppose
verified negatives. Bout detection (E5) is explicitly a different, easier task.

## 2. `20261212_low_supervision_options` — two label-free routes, both then tested

- **Option 1, paired source separation.** Same background twice, known call added to
  one copy; train F(b+s)−F(b)≈s with nuisance-invariance. A later implementation
  (`../../dugong_paired_source_20261212/FINAL_REVIEW.md`, the immediate successor
  experiment) halved synthetic insertion error (median rel. error .736→.441) but
  **worsened** natural ranking (transferred F2: 204/102 chirp/trill vs ordinary
  227/122; 10/h both 135; verifier 288) and raised sham-insertion response
  (.676→.773). Diagnosis: extracted donor masks carry donor background, so "recover
  the addition" rewards recovering any added sound. Stopped at proposal scoring.
- **Option 2, encounter-conditioned search.** ±30 s around 10/h alerts covers 4.89 h
  holding 755/834 chirps and 200/240 trills (shifted control: 94/36) — alerts do
  locate calling stretches. But fixed-budget replays gave no acoustic-recognition
  effect: real-patch neighbor 434, swapped-patch 433, geometry-only 436 of 1,233,
  with 49/52 net extra on Apr 11; the pooled paired-source replay gained chirps at
  10/h but lost 16 trills (isolated trills 9→3). Its own context bound: with the
  tested 4× odds cap, ≥48,720 unmatched are forced at strict recall.
- **Harmonic probe** (its `probe_harmonics.py`, the only prior raw-audio probe):
  tracked 2×-path support ≥3 dB for 67/834 chirps, 18/240 trills, and a similar
  share of distant unmatched alerts; matched-pair median difference only +0.62 dB.
  Hard harmonic requirements discarded.
- Its closing suggestion list ends with a synchronized hydrophone pair, which the
  existing corpus cannot supply (single recorder D1; hourly sequential files).

## 3. `20261212_recall_tail` — where the last recall points get expensive

No training; replays on archived scores. At the strict research queue (24,305 slots =
751+217 hits + 23,337 unmatched allowance), time-only ranking found 686 chirps +
198 trills with 23,372 unmatched — still missing both targets. Of the 148 missed
chirps only 13 retain any band-compatible piece in the selected boxes (trills 20/42).
A two-neighbor (±5 s, ≥2 distinct alerts) slot allocation raised 50/h from 734 to
802 (45/68 extra outside Apr 11) and the 24,305-slot wide pool to 933, but at 10/h
it is a wash (349 vs 348) and it lost an isolated trill. Its stated next step is a
whole-trill boundary estimator — i.e., more work on fragmentation, the regime that
is <1% of the high-recall burden.

## 4. Cross-review synthesis: the shared frame

All three reviews, and every campaign they summarize, share one experimental frame:

1. **Local box classification.** Proposals are scored from the box and ≤±2 s of
   context (verifier wide view ±2 s coarse; local view box +56 ms). Encounter
   work extends the window to ±30 s but only as a *boost* from other alerts.
   Nothing in any tested model sees ±1 min to ±hours of the same recording —
   the scale at which soundscape episodes (choruses, boat passes, flow states,
   machinery duty cycles) live and at which a confuser class repeats.
2. **Global training, local normalization.** Backgrounds are normalized over
   ~0.25–4 s (CNN past-2 s mean; verifier 251-frame/1 s smoother; morphology
   2 s knots). A minutes-long interference episode is therefore *the signal* to
   every stage, never the background. No model was given the recording's own
   long-term spectrum or a ±5 min soundscape median as context.
3. **Weak negatives treated as negatives.** Hard-negative mining labels distant
   proposals negative by default. That pool necessarily contains fragments,
   unannotated faint calls, and the tail events needed for 90% recall — mining
   can teach rejection of exactly the weak-call tail, and no review measured
   the contamination or concentrated mining in the score tail where
   qualification is decided.
4. **Evaluation at review budgets / F2, qualification in the tail.** Headline
   comparisons live at 2–50 reviews/h or moderate recall (~57%). The deciding
   regime is the extreme score tail (cutoffs ~0.005 vs ~0.8 at 10/h) where
   lowering the CNN cutoff gained 8 chirps for 50,454 unmatched. Features and
   rankings selected at F2 were never re-validated in that tail
   (`20261212_recall_tail` is the partial exception, and it only reallocates slots).
5. **April reuse.** Every "held" number rotates four April date-groups; June is
   known. Apparent gains of a few % are within date-group resampling noise
   (e.g., geometry-replay gain −3…+58 when one date is removed).

What none of the reviews did: measure, on raw audio and with existing labels only,
whether matched boxes differ from distant high-scoring boxes in any property at
the minutes-to-hours scale (ridge persistence into flanks, ±5 min soundscape-relative
level, recurrence of the same patch/context far away in the same recording,
episode density), and whether such a property survives in the deep score tail.
The paired-source final review names this gap in one sentence ("reject recurrent
interference using other examples of the same noise from the recording… untested
hypothesis"); the postmortem's E1 would answer a related question but at the cost
of ~1,500 new human judgments.

`02_PROBE_RESULTS.md` reports new measurements of exactly those properties.
`03_PROPOSAL.md` builds the label-free method on whichever of them actually separate.
