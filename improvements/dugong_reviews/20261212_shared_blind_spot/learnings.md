# Learnings — shared blind spot review (2026-12-12)

Scientific and engineering findings only; keep entries terse and durable.

## Inherited from the three prior reviews (verified against their reports)

- Candidate generation is not the bottleneck: permissive proposals reach ~98% April recall. Rejection at field prevalence is: June needs ≤0.51 false alerts/h for 80% precision at 90% recall; the CNN emitted ~1,994 Raven-unmatched/h (~3,900× gap). Any new scorer must be judged in the high-recall tail, not only at 2/10/50 reviews/h or F2.
- ~47–57% of tight-budget waste is fragments/duplicates/near boxes of true calls (mostly pieces of long trills); ~99% of the permissive-pool burden is distant boxes. Two different failure regimes — a fix for one budget does not transfer to the other (extent assembly: +45 hits at 10/h, −1,043 of 234k unmatched at strict recall).
- Local-box morphology is largely exhausted: ridge/tabular features, two-view CNN (±56 ms local, ±2 s wide, 250 Hz–16 kHz), and the 40-feature morphology classifier each bought one step (F2 0.11→0.37; 384/1,233 at 10/h) then plateaued or regressed at broader budgets. All contexts used so far are ≤±2 s (features) to ±30 s (encounter windows).
- Encounter/bout proximity is real but small and biased: real neighbors beat shifted controls, yet gains concentrate on Apr 11 (49/52 extra) and displace isolated and trill calls. Proximity boosts noise bouts too; it cannot supply the missing orders of magnitude.
- Paired source-separation training failed on natural audio despite halving synthetic insertion error: masks carry donor background, so the model learned to recover "any added sound" (sham response rose). Synthetic-intervention gains do not imply natural specificity — always include sham/phase-scrambled controls.
- Second-harmonic support is not a species cue here: a tracked 2× path gives ≥3 dB over decoys for only 67/834 chirps and 18/240 trills, and matched pairs of true vs distant boxes differ by only +0.62 dB median (distant wins 29/73). Do not hard-require harmonics.
- "Raven-unmatched" ≠ false positive, but the burden is mostly real: blinded reads found no clear isolated contour in 22/24 random unmatched CNN boxes. Reference incompleteness cannot explain a ~1,000× gap; conversely 24-box samples cannot estimate verified precision.

## This review — probes on raw April audio (existing labels only)

Stage 1 (2,307 boxes: 834+240 refs, 371 joint + 13 time-only + 411 near + 438 distant 10/h alerts; 35 features/box; `probe_features.py`, `results/feature_auc.tsv`):

- No single local/flank/file-scale feature separates joint alerts from distant alerts at the top of the queue. Best residual AUCs: lowband/highband energy ratio ≈0.72 (flipped; group-unstable: A 0.53, D 0.82 flipped), everything else ≤0.64. Survivors at 90% joint recall retain ≥64% of distant boxes for every feature. Conditioning on a high detector score has already removed the easy separations — univariate nulls here do not imply the features are useless lower in the ranking.
- Ridge continuation/persistence into ±0.3–3 s flanks does **not** identify distant boxes (AUC ≈0.53–0.55; chirp refs actually continue *more* than distant boxes, median far-flank contrast 0.51 vs 0.26 dB — neighbours in bouts). Top distant boxes are not mostly fragments of persistent tones at the box frequency.
- File-relative absolute level is a null at the top of the queue (path_file_rel_db AUC 0.51; band excess over ±3 s flanks 0.51). Top alerts of both kinds are loud relative to their file soundscape.
- Waveform crest/kurtosis and modulation features separate the *subtypes* (trill refs: bp_crest AUC 0.73, kurtosis 0.67 vs distant; chirp refs reversed) but not target from nuisance within subtype. Path step size likewise flips sign by subtype (chirp AUC 0.79, trill 0.28) — a duration/sweep character cue, already exploited by morphology features.
- Visual: April spectrograms are dominated by dense broadband pulse stripes (shrimp-like crackle) in every view; several distant boxes contain clear short tonal hooks indistinguishable by eye from matched chirps, and several reference chirps show almost no visible contour at ±1 s. Any representation that leaves pulses intact in every channel forces the classifier to find faint ridges inside pulse noise.

Stage 2 (recurrence / ±5 min soundscape scale; `probe_recurrence.py`, `results/feature_auc_recurrence.tsv`):

- The recurrence-veto hypothesis fails in direction at the top of the queue: joint alerts' in-box patches are *closer* to far (>120 s) same-recording patches than distant alerts' (NN distance medians 0.776 vs 0.807; flipped AUC 0.62, consistent in all four date groups). True calls are the recurrent class (bouts/episodes); distant top boxes are comparatively isolated deviations. Recurrence is positive (encounter) evidence, already exploited — it cannot supply a veto.
- ±5 min soundscape-relative band excess is null for joint vs distant (AUC 0.49) and reversed for chirp refs (0.34): true chirps sit in minutes-long calling episodes that raise the 5-min median, so they deviate *less* from it than isolated distant transients. Long-window normalisation at 5 min therefore cannot replace the short-window background; the episode-locked soundscape is part of the signal.
- Alert density within ±120 s/±600 s separates joint from distant (AUC 0.77/0.78) but reversed for trills (0.46) and retains ≥80% of distant boxes at 90% joint recall — the known encounter effect, with its known isolated-trill cost.
- Context-patch recurrence to a per-file dictionary is group-unstable (AUC 0.25–0.70 by date group) — do not use.

Stage 3 (pulse-frame erasure; `probe_pulse.py`, `results/feature_auc_pulse.tsv`):

- Broadband-jump pulse frames are rare under the >6 dB-over-1 s-median rule (median 2.6% of in-box frames; dense crackle raises the rolling median itself), so pulse-excluded and pulse-cleaned contrast barely move (AUC 0.50–0.54; random-exclusion sham identical). The waveform pulse-attenuation failure of the earlier precision review replicates in spectrogram form.
- Time-median filtering (60/124 ms) *erases true chirps* (fast sweeps cross a bin briefly): after med15 retracking, chirp refs retain median contrast 4.5 dB vs 8.0 dB for distant boxes (flipped AUC 0.79). Distant boxes are slower/more stationary ridges. Time-median/HPSS-style channels would discriminate sweep speed (already a known morphology feature), not target from nuisance, and as an input representation they would destroy the chirp signal. Do not use.

Multivariate residual (all stages' features, `analyze_multivariate.py`):

- Leave-one-date-group-out gradient boosting: joint-vs-distant AUC 0.70 (distant retained at 90% joint recall: 67% LOGO, 61% recording-grouped CV), refs-vs-distant 0.81 (chirp) / 0.76 (trill) LOGO. The ref-vs-alert gap is selection: alerts that matched are the most distant-like references. No feature combination measured here approaches the ~0.999 AUC a 1,000× false-alarm cut needs at 90% recall.

Visual read (this review, by eye on ±1 s spectrograms, raw and pulse-cleaned; diagnostic only, `montage_distant.py`):

- Of 18 stride-sampled distant 10/h boxes: 4 are pulse/diffuse with no tonal contour, 3 are faint smudges, 5 are persistent lines / repeated-arch series / harmonic stacks extending well beyond the box, and 6 contain clear bounded tonal hooks indistinguishable by eye from matched chirps. All 6 joint controls show clear tonal structure. At the top of the queue the distant population is mostly *real tonal sound*, not noise fragments — the opposite mix from the permissive CNN pool (16/24 pulse-dominated in the earlier blind read). Any proposal must separate dugong hooks from other tonal sounds, or recover unannotated dugong calls; pulse removal addresses neither at this operating point.
- Pulse-cleaned views change little: flagged pulse frames are 1–13% and cleaning does not reveal hidden ridges in the no-contour boxes.

Deep tail (stage 4, `probe_tail.py`; strict-pool reproduction exact: 234,348 boxes, 751/217 hits, 233,380 unmatched):

- Duplicate/cluster accounting is **not** the missing factor. Overlap-only clustering (gap 0, band IoU ≥0.10) collapses 234,348 boxes to only 188,889 clusters (1.24/cluster — extent representatives are already grouped) while losing 158 chirp and 110 trill hits; a 2 s gap collapses to 97,728 clusters but loses most recall (bouted chirps chain into one cluster). The tail burden is distinct episodes, not duplicate boxes.
- Rank-band sampling (2/band/file-hour, 820 boxes): joint fraction falls 9% → 4% → 2% → 0.6% → 0% across rank bands [0,10)…[1000,3000) — positives are exhausted by ~rank 50/file-hour, so uniform sampling cannot estimate deep-tail AUCs (need positive-enriched sampling). Within top-50 ranks, ridge contrast still separates joint from distant (AUC ≈0.8, n_pos=21): partly captured by the extent score, not fully.

Bout-density triage (saved queues only, `analyze_bout.py`):

- Alert-count windows are a triage tool, not presence detection: 300 s windows with ≥2 alerts (50/h queue) retain ≥90% of both subtypes in 501/1,478 windows (66% review reduction) at 3.37 false windows/h and 17% window precision; 60 s windows give 90% review reduction at 4.78 false windows/h. Quote these numbers rather than implying bout screening is solved.

Engineering:

- Streaming a 1 h FLAC sequentially costs ~1.7 s decode; per-box seeks are the bottleneck. One sequential pass per file can yield block spectra, a context dictionary and a file median cheaply (`probe_recurrence.py:sequential_pass`).
- Reuse saved box identities (`harmonics_by_box.tsv`: recording + box_id + association) instead of re-running detectors; verify counts (1074 + 1233) before any raw-audio probe.
