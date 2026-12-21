# Dugong detection and source identification

*Implementation plan for review · 13 December 2026*

**Keep the current signal machine as the baseline.** It follows moving tones, groups harmonics and uses existing marks to rank likely dugong calls. My earlier proposal jumped too quickly to a learned fingerprint encoder. I would first test two changes using the signals we already have.

The field goal remains **>90% recall per subtype and >80% independently verified dugong precision at one frozen setting**. Use one-to-one matching for event counts and contour coverage for finding audio worth inspecting. Neither pipeline has established the joint goal. The first implementation needs **zero new human judgments**.

| Decision for this review | First test | What would justify the change? |
|---|---|---|
| Which calls should a person inspect? | Give strong local sounds a route into the list even when context is weak. | Cover >90% of each subtype with ≥10% fewer alerts while protecting isolated calls. |
| How many events should be exported? | Keep each voice whole for listening. Split only the reporting intervals at supported pauses. | Improve distinct trill matches at equal cost against both whole and equally divided tracks. |
| Should we train an encoder? | Audit the calls that the two lists disagree on. | Recurring, acoustically confusable sources remain after accounting for boundaries and handling. |

[Implementation order and handoff](#7-implementation-handoff-after-review)

## 1. Why the plan changed

I checked the [review addendum](SIGNAL_MACHINE_UPDATE.md) against the [signal-machine report](../20261212_signal_machine/README.md), code, score arrays and frozen hashes. The earlier [acoustic study](README.md) remains a record of the first detector, `june_a`. This plan supersedes its recommendation to make the hybrid the default.

**Two definitions matter.** A *match* pairs one detection with one reference at temporal intersection-over-union (IoU) ≥0.30, with neither reused. *Found* is the union of those matches and references for which a selected contour covers at least 20 of 40 evenly spaced times inside the marked band expanded by 150 Hz each way. A single long contour can cover several marks. A time-only match can also be in the wrong band. Report both and their difference by reference ID. [Matching](../20261212_signal_machine/score.py) · [Coverage](../20261212_signal_machine/evaluate.py)

| April, 834 chirps and 240 trills | Alerts | Matched chirps / trills | Found chirps / trills |
|---|---:|---:|---:|
| Early `june_a`, signal naming with neighbors | 1,233 | 530 / 122 | 537 / 142 |
| Early `june_a`, our padded ranker | 1,233 | 595 / 132 | unreported |
| Final decoder `june_b2`, sound alone | 1,233 | 545 / 133 | 557 / 155 |
| Same, with neighbors | 1,233 | 582 / 118 | 593 / 136 |
| Same, with neighbors | 2,959 | 752 / 183 | 769 / 215 |
| Same, with neighbors | 3,452 | 758 / 188 | 775 / 225 |
| Same, with neighbors | 6,166 | 768 / 193 | 785 / 228 |
| Same, every retained contour | 10,661 | 770 / 193 | 787 / 228 |

I recounted the current rows from the saved April scores. Different training splits, recipes and opening exclusions prevent attributing the early 727 versus 652 matches to padding alone. The old 1,016 at 50/h is a one-to-one count with a second detector. The new 1,013 at 50/h is a coverage count on whole contours. [Early scores](../20261212_signal_machine/results/heard_june_a.json) · [Padded scores](results/partition/padded.json) · [Current scores](../20261212_signal_machine/results/heard_june_b2.json)

- **Ranking has a small, testable opportunity.** At 2,959 slots (24/h), sound alone found 739/219 and context found 769/215. The lists exchanged 521 detections each way. Simply keeping both lists would cost 3,480 reviews, already more than the 3,452 at 28/h. Eight trills and seven chirps were found only by sound alone. Four trills and 37 chirps were found only with context. Context needs two net trills to clear 751/217 by coverage. There is no guarantee that a score can identify those exchanges. At 10/h, context also lost 16 of the 88 isolated calls on net. [Isolation counts](../20261212_signal_machine/results/strata_heard_june_b2_10.json)
- **Ranking cannot solve event counting alone.** Even matching the 10,661 unsplit contours against trills alone yields only 193 one-to-one matches, 24 short. On `june_a`, splitting at envelope troughs matched 211 trills versus 198 with the same number of evenly spaced cuts. The fallback added only one chirp and 12 trills after rematching for 1,429 extra alerts. [Partition](PARTITION.md) · [Rematching](results/sensitivity.json)
- **June was a frozen transfer test of a different model.** At the April 24/h score cut, `april_b` emitted 923 alerts in 82.17 h (11.2/h). It matched 108/123 chirps and 49/63 trills and found 115/123 and 61/63. Only coverage cleared 90% for both. Its direct training backgrounds were April recordings. Training also excluded windows using a `june_b` scan of April, so the upstream selection had June-noise ancestry. The model and cuts were frozen before this exam opened its labels. Record the upstream models that supplied the library of real contours too. Treat every new June comparison as post hoc. [Freeze](../20261212_signal_machine/results/june_frozen.json) · [Exam](../20261212_signal_machine/results/june_exam.json) · [Noise selection](../20261212_signal_machine/train.py)
- **Precision needs an independent sample.** Raven annotations are incomplete. The old hybrid's 1,010 matches among 7,031 alerts (14.4%) measure reference agreement. Its true precision is unknown. The newer April audit estimated 95.2% clear at 1,233 and 74.7% at 3,453. June estimated 64.1% at 923. One AI reader judged sampled panels. The estimator automatically credited detections within 250 ms of a mark, including any annotation type in the April code. It credited 875/1,233 before judging the remaining stratum. Speech around deployment and retrieval mattered in June. Removing those intervals after inspection gave **79.5%** clear on 766 alerts. None of these estimates transfers to a different queue. [April audit](../20261212_signal_machine/results/blind3/precision.json) · [Sampling assumptions](../20261212_signal_machine/audit.py) · [June audit](../20261212_signal_machine/results/blind_june/precision.json) · [Post hoc trim](../20261212_signal_machine/results/june_posthoc.json)

## 2. Baseline and data contract

Create `improvements/dugong_reviews/20261213_contour_identity/` for the implementation. Read the following inputs under `../20261212_signal_machine/artifacts/`. Preserve the existing caches, scores and freezes. The reference versions are signal-machine through `8738531`, acoustic-company `5643d74`, and the review note at `a3f2d39`.

| Role | Frozen input and treatment |
|---|---|
| Field reference | `ears/april_b.pt`, `names/june_exam.pkl` and full-precision `cuts["24/h"] = -2.6027089115259328` from the June freeze. I verified that `names/april.pkl` is byte-identical, and that the stored June score vector matches its hash. Use this cutoff only with that scoring model. |
| Main April comparison | `heard/june_b2` uses `ears/june_b.pt` and the newer high-threshold detection followed by low-threshold extension. This ear used unlabelled June background for training. There are 11,066 grouped tracks before and 10,661 after the opening exclusion. Reproduce sound-only and sound-plus-context scores. |
| Second April comparison | `heard/april_b` has 8,790 grouped tracks, 8,529 retained. Generate the missing April evaluation with refitted out-of-fold naming. The ear saw unlabelled April audio. This checks sensitivity to the front end. |
| Historical controls | `june_a` has 11,112 untrimmed tracks. `june_b` has 11,108 with the older decoder. Use them for provenance and exact replay. Keep the archived box detector only as a measured fallback candidate. |

### First executable step — make comparisons trustworthy

1. **Snapshot.** Build `inputs.py` to read the signal-machine tables, grouped and raw detections, scores and original inventory. Record SHA-256, code revisions, checkpoint arguments, background, wake library and avoidance lineage, sample rates, exposure and file coverage in `results/manifest.json`. Account for all 150 entries, including the zero-frame file. Store a stable parent ID from pool, recording and member track IDs. Preserve sample bounds, original frame indices, frequencies, odds, slopes, harmonic members, discrete gaps and core offsets. For older tracks without a `core` field use the full trace and record that substitution. Replace hard-coded 11,112 checks with per-pool assertions. [Decoder](../20261212_signal_machine/decode.py) · [Serialized fields](../20261212_signal_machine/hear.py)
2. **Keep the same exposure.** Reproduce historical `name.settled` exactly, including the order of feature calculation and removal. It uses the first recording *with detections* in each deployment. The old hybrid retained 320 alerts in the two April opening windows. Use the same 180 s exclusion on both arms of the April comparison, anchored to the actual first file of each deployment. Recompute context after masking and run a full-exposure sensitivity check. For future operation use independently recorded in-water intervals. If logs are missing, retain full exposure and flag suspected handling and speech. Record all excluded marks and seconds. June’s post hoc windows are diagnostic only. [Operational CLI](../20261212_signal_machine/find_calls.py) does not apply `settled` and defaults to a quota. Add a wrapper for deployment masks and `--score`. Test parity against the frozen score vector before comparing new methods. Use unrounded internal scores for decisions.
3. **Replay.** Build `metrics.py` and `replay.py`. Reproduce the counts in §1, persisting row IDs and score vectors. Write `heard_april_b.json` and a paired `pu_ablation.json`. Keep published and corrected runs under distinct IDs. Resolve count drift on the same inputs before comparing new methods. Preserve historical floor-based sweep sizes 2,466 and 3,452 versus audit sizes 2,467 and 3,453. Pick exact sizes for new comparisons and score each audit on its actual IDs. Verify all 149 nonempty April scans and the 99 June scan entries separately from zero-output counts. `heard/june_b2/null` points to the old decoder's null folder and `heard/april_b` lacks a matching null. Generate matching scrambled controls before attributing selectivity to a decoder. Never overwrite the original exam files.
4. **Separate replay from the new comparison.** Published naming fits three date groups and scores the fourth. `name.held_out` normalizes weights using the full marked set before splitting. Keep that behavior for exact historical replay only. For new tests use the [existing rotations](../../dugong_contour_verifier_20261203/protocol.json) below. Compute weights, positive-unlabelled (PU) shares, scaling, mixture models and embeddings using fit data only, including inside each cross-fit. Flip held labels in a test fixture and require identical ranks and cuts. A frozen feature extractor can still have seen the background. Describe this as a held-date test of naming. [Naming code](../20261212_signal_machine/name.py)

| Held | Fit | Calibrate |
|---|---|---|
| A (Apr 8, 15) | C+D | B |
| B (Apr 9, 14) | A+D | C |
| C (Apr 10, 13) | A+B | D |
| D (Apr 11, 12) | B+C | A |

## 3. First experiment — let an isolated call stand on its own

**Hypothesis.** A neighboring call can make a weak contour worth reviewing, but a quiet neighborhood should not bury a clear trill. Measure which calls move in and out when the queue fills.

Use `june_b2` on April for the main comparison and repeat the exact recipe on April tracks from `april_b`. Build `ranking.py`. Keep the same eligible parent IDs, labels, folds and learning budget within each contrast.

| Arm | Fixed recipe | Question |
|---|---|---|
| S | [32 physical measurements](../20261212_signal_machine/describe.py) from seven frequency ratios, six-model PU ranker | What does the local sound establish? |
| C | S with the [ten neighbor features](../20261212_signal_machine/table.py), refitted | What does the current context model add or lose? |
| G | Use the better of S and C after calibrating them to the same workload scale | Can a single queue protect isolated calls? |
| Controls | S and C without PU refitting, C with the neighbor timeline circularly displaced by 37% of file duration and the query left in place, duration/pitch/density alone | Separate unmarked-call weighting, timing and easy shortcuts. |
| Feature challenger | Replace the 32 features by [our 31](partition.py) on the **same unsplit grown contours**, then concatenate both sets. Use the same labeling and learner as S. | Does the old ranker's advantage come from better local information? |

The PU improvement in [the notes](../20261212_signal_machine/learnings.md) lacks a paired result file. Use the [contour-to-mark rule](../20261212_signal_machine/table.py) and mask conflicting labels. A target label requires at least half of the track inside the expanded box. This fit rule measures the fraction of the **track** and the coverage metric measures the fraction of the **mark**. In each fit, predict marking scores out of fold, split each unmarked row into positive and negative shares via `name.unlabelled`, and retain the reference square-root weighting by recording. Log the estimated marking rate. Missing entire bouts can violate its assumption of a constant marking rate. Fit the chirp/trill head on marked fit rows only, with a common model per pool across S, C and G. The no-PU control tests the effect of the correction. Never mine high-scoring unmarked calls as confirmed negatives.

**Implement G as a union with one budget.** For each rotation and nominal rate `R`, let `K = floor(R × calibration hours)`. Find the largest common depth `m` such that the union of the top `m` S and top `m` C calibration lists fits in K slots, including score ties. Save both unrounded score cutoffs. On held files accept a parent if either score clears its cutoff. Count a shared parent once. If the lists are identical the rule returns the original list. Greater disagreement reduces the depth of both inputs, so protection of isolated calls is an empirical question.

For pooled ranking diagnostics, assign each score the number of equally or more highly scored calibration parents per hour. Use the smaller of those two rates first, then C, S and stable ID for ties. Never impose a quota per file. [Earlier rate test](results/operating_local.json)

**Freeze before scoring.** Test G calibrated at 24/h against S and C at 24/h and C at 28/h. This is a nominal 14.3% reduction from 28/h. Measure the actual cost after threshold transfer. Separately compare pooled lists at 247, 1,233, 2,466, 2,959, 3,452 and 6,166 parent alerts. Maintain a coverage ledger and an event ledger.

| Development decision | Rule on the held outputs |
|---|---|
| Broad review | Require ≥751 chirps and ≥217 trills found, ≥10% fewer actual alerts than C at 28/h and at least as many isolated finds as C at 24/h. If C at 28/h falls short of the recall goal, report absolute results and leave matched-coverage savings open. |
| Short review | At 1,233 slots require at least C's total found and recover half the isolated gap when S leads C. For the historical 42 versus 58 that means at least 50 isolated finds. |
| Selection | Decide each budget separately. Prefer S or C if equally effective at the same or lower cost. Keep G only if the gain repeats in direction on the second ear and survives the audit in §5. |

- Report gains, losses and exchanged identities by date, subtype, absence of another reference midpoint within 10 s in the file, faint labels, midpoint ≥8 kHz, April 9 and all dates excluding April 11. Retain the older 30 s interval-gap isolation as a separate column. At 28/h the published C counts are 78/88 isolated, 85/106 faint, 34/47 high-band and 58/78 on April 9. Show the second ear and remove-one-date sensitivity before describing a gain as robust. [Strata](../20261212_signal_machine/results/strata_heard_june_b2_28.json)
- Resample whole dates with cuts fixed. Report exposure, alerts/h, matches and found by reference subtype, correctly typed matches, time IoU ≥.50, joint time IoU ≥.30 and band IoU ≥.10, duplicates, merges and Raven-relative F2. Keep the earlier [unmatched-count gates](PROTOCOL.md) for historical comparison only.

## 4. Separate experiment — count gestures without losing the parent voice

Keep one stable parent for review and attach zero or more timestamped child events for counting. A continuous oscillator can fade without stopping. Integrate its estimated frequency to get phase and measure the signal in the oscillator’s moving frame.

\[
\phi(t)=2\pi\int_0^t \hat f(u)\,du,\qquad z(t)=\operatorname{LPF}\{x(t)e^{-i\phi(t)}\}.
\]

The low-pass filter (LPF) follows the moving tone. A dip in the envelope of `z` relative to nearby frequency bands can identify a pause. Echoes can cause similar dips. The experiment must separate those cases.

1. **Measure the ceiling first.** On both new pools compare the detected core, the full grown track, padding, troughs, equal-count uniform cuts on the same parents and conservative troughs. Reuse [the original envelope](envelope.py) and [partition constants](partition.py), including 16 ms outer padding, 64 ms minimum and 40% retained span. The conservative policy is the prespecified challenger. Match the number of uniform cuts to each policy separately, parent by parent. Regenerate the envelopes from raw April audio keyed to the new frames. Contrast the core with the grown span to detect double extension.
2. **Test at fixed cost.** First hold parent selection and scores fixed. Report all emitted children and review seconds. Then recompute descriptors on each child and refit the ranking at equal exported event counts, with the same training roles and PU treatment. Exclude siblings from neighborhood features and keep siblings together in every split. The primary event comparison uses 3,452 rows, with 1,233 and 6,166 as sensitivity checks. Disallow overlapping alternatives from a single parent. Compute parent found, child found and independent one-to-one assignments for the children. Restrict traversal to actual contour support within each child. Padding adds no frequency observations. A box-only backup can contribute through matching only. Log how often added matches occur inside an already found parent.
3. **Check for false boundaries.** For each held group, draw 100 pairs of injections. In the same background compare a continuous faded trill with two distinct gestures matched in total duration, pitch excursion and energy. Use identical mixtures across policies. Report misses before conditioning on detection. Include nearby unrelated chirps, machinery, speech where available and overlapping independent bands. Compare false splits, missed splits, merges and boundary error versus the count-matched control. Repeat on identically decoded phase-scrambled audio. Scrambling tests accidental structure in that surrogate. It also destroys coherent non-target voices.
4. **Adopt an event layer** only if it improves one-to-one trill matches over both whole and equal-count outputs at the same event budget on both ears, preserves chirp matches and parent coverage, and retains the gain at .50 without increasing false splits on continuous injections versus the fixed trough rule. If the new ceiling is still below 217, state that limit. A gain confined to box overlap is a reporting improvement.

Test the [old fallback](rescue.py) only if a distinct-event deficit remains. At 6,166 slots, protect the first 20/h and reserve one in four later slots for nonduplicate predicted trills. Compare with filling all slots from the primary list. Refit the backup with PU weights on training data and verify its generator ancestry. Rematch the entire output with and without the backup. Separate newly covered references from changes in who matched an existing one. Require net gains at equal cost and a blind check of extra alerts before adoption.

## 5. Audit the actual decision

Build `audit_pairs.py` around [the blind display](../20261212_signal_machine/blind.py). Freeze the candidate and comparator outputs before drawing. For broad review compare G at 24/h with C at 28/h, and for a short-list claim compare G with C at exactly 1,233 slots. Audit each claimed operating point separately. If G fails, audit the strongest remaining simple choice against its incumbent. The old 7,031-alert list would need its own sample for any precision claim.

- Form a union of shared, gained and lost IDs at the compared thresholds. For changed boundaries, keep parent links and inspect child validity and duplication separately. Sample across these groups and both marked and unmarked intervals. Include deployment edges, speech, uncertain families and score bands. Retain every inclusion probability. A mark within 250 ms earns no automatic credit.
- For the primary comparison start with 200 real panels sampled without replacement, 50 from each side of the disagreement and 100 shared, plus 25 hidden annotated and 35 matched scrambled controls. Predefine how unused allocations are redistributed. Hide recording, source model, label, rank and pool. Record clear target, possible, other tonal source, speech/handling, no call and unresolved separately. Report sampling-weighted estimates for each list and paired changes with recording-block intervals. Keep possible and unresolved explicit. A single AI reader provides a diagnostic. For a research recommendation require the lower end of the 90% paired interval for the change in clear fraction to exceed −5 percentage points. Otherwise leave the decision open.
- No required owner review in this implementation. Prepare an optional packet of at most 24 high-information examples spanning disagreement, uncertain families, the [April 14 unmarked bout](../20261212_signal_machine/results/unannotated_bout_20260414_050000.png) and random windows. Use the targeted packet to diagnose errors. Only the probability sample supports a population estimate. Keep any later adjudication versioned and out of the evaluated fits. If an independent blinded reader is unavailable, preserve the packet and mark precision pending.

## 6. When a fingerprint encoder earns a trial

**Defer the encoder until the common-pool comparison and blind audit identify a recurring confusion between coherent sources.** If handling intervals, inconsistent annotations or boundary conventions explain the difference, address those directly. The roughly 2 dB gap to an idealized chirp detector concerns [synthetic injections in scrambled sound](../20261212_signal_machine/results/limits.json) at a specific noise rate. It is a sensitivity check. It cannot tell whose voice was recorded.

There is already an [atlas of 24 kinds](../20261212_signal_machine/results/atlas_heard_june_b2.tsv) fitted on 2,570 clear contours. Its 16-feature Gaussian mixture forces an assignment. A high-confidence group can still mix sources. The [few-example ranking](../20261212_signal_machine/results/few_heard_june_b2.json) averaged 537 matches at 10/h from ten marks of each type and 582 from thirty. Our 50.1% three-way result used supplied centers and a different task. The [Perch comparison](../20261212_signal_machine/README.md) reports 513–560 versus 647 matches for physical features on the earlier pool. A new representation must add information beyond these baselines.

**Proposed small pilot**

1. Test whether *the order of changes* in pitch, harmonic strength and amplitude contains source information lost in the 32 summaries. First use eight ordered time bins as a cheap control. Keep absolute duration and pitch as separate covariates. Keep neighboring events out of the fingerprint.
2. If audited confusion recurs across recordings and survives the simple controls, use a masked 1-D temporal encoder with three residual blocks, 48 channels, kernel 5, dilations 1/2/4 and a normalized 32-dimensional output. Inputs are the pitch path, derivative, seven log-envelope magnitudes, core and missing-frame masks. Use the stored magnitudes in `table.pkl`. Recompute complex projections if testing phase. Fit on the two training groups only. Freeze a single recipe before held scoring, using 3,000 updates of 64 pairs with seeds 11, 23 and 47.
3. Render two independent observations of the same fit-side trajectory over different beds, gain, mild channel filtering and echoes. Minimize squared distance between paired embeddings with batch variance and covariance penalties to prevent collapse. Repeat with shuffled pairings and the same training budget. Use distinct fit-side donor and recipient recordings. Re-extract both views with the frozen front end so the encoder cannot read the renderer’s exact trajectory. Include matched trajectories with different modulation, renderer-only shams, pulse overlaps and the existing [synthetic distractors](../20261212_signal_machine/dream.py). Include speech/handling as a separate challenge. Test whether the embedding recognizes the bed or renderer. Score invariance on held pairs separately from natural ranking. Inferring the identity of an individual animal is outside this experiment.
4. Freeze the encoder. Compare duration/pitch/density, ordered bins, physical features, fit-only atlas posteriors, embedding alone and physical plus embedding through the same PU ranker. Include Perch on identical IDs where available. Use the same sampled examples for every representation at 3, 10, 30 and all marks per type. Use the [shrinkage classifier](../20261212_signal_machine/few.py) for the few-example test with fit-only scaling, separate from full-data PU ranking. Randomize time order as a control. Promote only for a ≥10% reduction in actual alerts at retained coverage over the strongest simple comparator on the main pool, with the direction repeated on the second pool, preserved isolated finds and favorable paired audit. Otherwise retain physical measurements.
5. For discovery, compare physical and learned mixtures on the same clear parents. Fit transforms and mixture components on training files only. Crosswalk old and new families by member overlap and keep a table of unmatched parents. Use low likelihood or competing memberships to flag **unknown** for review, with thresholds fixed on calibration. Count abstentions against recall and review cost. Check cluster stability across recordings and leave-one-family-out rejection. A cluster name is a hypothesis for its members.
6. Use the two dolphin encounters as a separate transfer check. At half speed, the prior ear's 1,823/2,089 time-and-band matches came from a permissive scan of 10,129 events in 2.77 h. Ten examples per shape gave 46.7% balanced accuracy on six types, and unsupervised adjusted mutual information was .23. Compare both encounter directions with fit-only scaling and fixed examples. Pulses, clicks and grunts require separate front ends. [Detection workload](../20261212_signal_machine/results/dolphins_june_b.json) · [Shape results](../20261212_signal_machine/results/dolphin_shapes_june_b.json)

A generative encounter model is a later option if the two-score rule fails on clustered calls. Compare calling, repetitive interference and background states to C and G, with the same independent sound-only route, displaced times and isolated-call checks.

## 7. Implementation handoff after review

**The first implementation covers sections 2–5**, including the baseline and audit comparisons. Section 6 is a conditional follow-on. The proposed margins and pilot sizes are engineering choices for review. Record them in a run specification before scoring. The entry points below are planned. This revision used existing outputs only.

| Order | Planned entry point | Evidence to retain |
|---|---|---|
| 1 | `python run.py snapshot` then `python run.py replay` | Manifest, role map, source and model hashes, exact legacy recount, missing April and PU tables, CLI parity report |
| 2 | `python run.py rank` | Fit receipts, calibration cuts, whole-parent predictions, disagreement IDs, costs and strata |
| 3 | `python run.py partition` then `python run.py compare` | Parent–child links, controlled splits and injections, rematched backup comparison where warranted, paired date sensitivity |
| 4 | `python run.py audit` then `python run.py report` | Blind sheets and separate key, sampling frame, frozen judgments, weighted results, per-file Raven exports, verification and decision |

Start on CPU with the saved tracks and feature tables. Use the [local environment](REPRODUCE.md) and [signal-machine run instructions](../20261212_signal_machine/README.md#run-it). Use isolated imports because both projects have an `evaluate.py`. Schedule GPU work only for missing matched controls, projections, injections or the later encoder. Reuse the [job runner](../20261212_signal_machine/job.py) where available, separate accelerator-heavy stages and checkpoint by recording and fold. Keep stage inputs and outputs hash-linked for restart. Keep large arrays under ignored `artifacts/`, inspectable evidence in `results/`, and only durable findings in `learnings.md`.

Before handoff, independently recount exported tables. Exercise the ordinary file command on an opening file, a busy file and the zero-frame case. Preserve the June score digest and record a decision per operating point in `REPORT.md`. Save a short `HANDOFF.md` identifying the exact inputs, replay commands, failed controls and the next unresolved question.

**For field qualification**, freeze one model, preprocessing policy, decision unit and numerical cut on development data. On a fresh deployment use independently selected continuous windows including silent hours for missed calls, and a probability sample of alerts for expert precision. Fix sample size from expected subtype counts and encounter clustering before opening results. Report uncertainty and leave qualification unresolved when evidence is insufficient. No automatic species or abundance reporting until the joint goal is supported.
