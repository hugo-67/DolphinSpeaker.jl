# New measurements: what separates true calls from distant alerts?

All probes use existing April labels only (834 chirps + 240 trills) and saved box
identities. No detector was retrained; no new human annotation was created.
Cohorts: **joint** = 10/h alerts matched to a reference in time (IoU ≥0.30) and band (IoU ≥0.10), n=371;
**distant** = 10/h alerts >250 ms from every reference, n=438 (unknown class — may contain
unannotated calls); **refs** = the Raven boxes themselves. AUCs are joint/refs vs distant.
Because distant boxes already survived a strong local-feature ranker, these are
*residual* separations on top of everything prior models used.

## Stage 1 — local, flank, and file-scale features (35/box)

`probe_features.py` → `results/probe_features.tsv`, `results/feature_auc.tsv`.

No feature separates joint from distant at the top of the queue. Best residual
AUCs (flipped where needed): lowband/highband energy ratio 0.72 (but unstable by
date group: 0.53 in A, 0.82 flipped in D), path step size 0.64, upsweep fraction
0.61; all others ≤0.60. At a threshold retaining 90% of joint alerts, every single
feature also retains ≥64% of distant boxes. Specifically refuted at this operating point:

- **Ridge persistence/continuation** into ±0.3–3 s flanks (AUC 0.53–0.55). Chirp
  references actually continue *more* than distant boxes (far-flank median contrast
  0.51 vs 0.26 dB) because neighbours in a bout fall in the flank. Top distant boxes
  are not mostly fragments of persistent tones.
- **File-relative absolute level** (AUC 0.51) and **band excess over ±3 s flanks** (0.51):
  top alerts of both kinds are loud deviations from their file soundscape.
- **Crest/kurtosis/modulation** features separate subtypes (trill refs vs distant:
  bp-crest AUC 0.73) but not target from nuisance; path step flips sign by subtype
  (chirps 0.79, trills 0.28) — sweep character, already in the morphology feature set.

## Stage 2 — minutes-scale soundscape and recurrence

`probe_recurrence.py` → `results/probe_recurrence.tsv`, `results/feature_auc_recurrence.tsv`.

- **Recurrence veto fails in direction.** Joint alerts' in-box patches are *closer*
  to far (>120 s, same recording) patches than distant alerts' (median NN distance
  0.776 vs 0.807; flipped AUC 0.62, consistent in all four date groups). Calls are
  the recurrent class (bouts); distant top boxes are relatively isolated deviations.
  This tests — and rejects at the top of the queue — the "reject what repeats in
  the same recording" hypothesis left untested by the paired-source review.
- **±5 min soundscape-relative band excess is null** for joint vs distant (0.49) and
  reversed for chirp refs (0.34): true chirps occur in calling episodes that raise
  the 5-min median, so they deviate *less* from it than isolated distant transients.
- Context-patch recurrence to a per-file dictionary is group-unstable (AUC 0.25–0.70).
- Alert density (±120 s/±600 s) remains the strongest stage-2 signal (AUC 0.77/0.78)
  but is the known encounter effect: reversed for trills (0.46), retains ≥80% of
  distant boxes at 90% joint recall, and costs isolated trills (shown by prior replays).

## Stage 3 — pulse-frame erasure vs shams

`probe_pulse.py` → `results/probe_pulse.tsv`, `results/feature_auc_pulse.tsv`.
Montage views confirmed visually (`montage_distant.py`).

- Broadband-jump pulse frames are rare under a >6 dB-over-1 s-median rule (median
  2.6% of in-box frames — dense crackle raises the rolling median itself), so
  pulse-excluded/cleaned contrast is unchanged (AUC 0.50–0.54; random-exclusion
  sham identical). Spectrogram-domain pulse erasure replicates the earlier
  waveform-attenuation null.
- **Time-median filtering destroys chirps.** After a 60 ms time-median + retrack,
  chirp references retain median contrast 4.5 dB vs 8.0 dB for distant boxes
  (flipped AUC 0.79): fast sweeps cross a frequency bin briefly and are erased;
  distant ridges are slower/more stationary and survive. Time-median (HPSS-style)
  channels would encode sweep speed, not dugong identity, and would remove the
  target signal. Do not use.

## Visual read of the distant top population

`results/montage_distant.png` (parts 1–3). Stratified stride sample of 18 distant
10/h boxes, read by eye on ±1 s spectrograms (diagnostic only; no labels created):

| Appearance in box | Count | Examples |
|---|---:|---|
| Clear bounded tonal hook/arch, indistinguishable from chirps | 6 | #0, #1, #3, #9, #11 (+#5) |
| Persistent line / repeated-arch series / harmonic stack extending beyond box | 5 | #6, #7, #8, #10, #15 |
| Faint smudge, uncertain | 3 | #12, #14, #17 |
| No tonal contour (pulse/diffuse) | 4 | #2, #4, #13, #16 |

All 6 joint controls show clear tonal structure. Contrast with the permissive CNN
pool's blind read (16/24 pulse-dominated): **at the top of the queue the distant
population is mostly real tonal sound** — unannotated dugong calls, other species'
tonal sounds, or persistent tonal interference. Local pulse/diffuse rejection,
which would fix the permissive pool, cannot fix this population.

## Multivariate residual

All stage 1–3 features (57), gradient boosting, leave-one-date-group-out
(`analyze_multivariate.py`, `results/multivariate_logo.json`): joint-vs-distant
AUC 0.70 (per group 0.63–0.75); refs-vs-distant 0.81 chirp / 0.76 trill.
Recording-grouped CV gives 0.75 joint. The ref-vs-alert gap is selection:
matched alerts are the most distant-like references. Nothing measured here is
within orders of magnitude of the discrimination a 1,000× false-alarm reduction
at 90% recall requires (that needs AUC ≈0.999 in the tail, or equivalently
retaining ≤0.1% of distant boxes at 90% recall; the best multivariate model
retains ~61–67%).

## Stage 4 — the deep tail and duplicate accounting

`probe_tail.py`. The archived extent pool at the published retrospective strict
cutoff reproduces exactly (234,348 boxes; 751 chirps + 217 trills; 233,380
unmatched), validating the loaders and matching.

- **Duplicates are not the burden.** Clustering selected boxes by overlap
  (gap 0, band IoU ≥0.10) yields 188,889 clusters (1.24 boxes/cluster — extent
  representatives are already grouped) and exporting one box per cluster loses
  158 chirp + 110 trill hits. A 2 s gap gives 97,728 clusters but only 182/68 hits
  (bouted chirps chain into single clusters). `results/cluster_collapse.json`.
- Rank-band feature probe (bands of 10/50/200/1,000/3,000 per file-hour):
  see addendum below.

## Bout-level density (saved queues only)

`analyze_bout.py` → `results/bout_density.json`. Non-overlapping windows scored
by alert count from the saved 50/h queue: to cover ≥90% of both subtypes
(300 s windows) requires flagging 501/1,478 windows (415 false; 3.37 false
windows/h; window precision 17%), a 66% review reduction. At 60 s windows:
732/7,398 flagged, 589 false (4.78/h), 90% review reduction. Density alone is a
triage tool, not an autonomous presence detector; a learned window scorer
(score-weighted, band-diverse) is untested upside, bounded by the same
confuser bouts.

## Addendum — rank-band features (stage 4b)

`probe_tail.py --mode features` (`results/probe_tail_features.tsv`, `results/tail_band_auc.json`,
`analyze_tail.py`): extent boxes sampled 2 per within-file rank band per recording
(820 boxes; bands = ranks/file-hour [0,10) [10,50) [50,200) [200,1000) [1000,3000)),
labelled by the existing references, reduced stage-1+3 feature set.

- **Positives are exhausted early.** Joint fraction by band: 15/164 (9%), 6/164 (4%),
  3/164 (2%), 1/164 (0.6%), 0/164 (0%). The extent ranking already concentrates almost
  all matches in the top ~50 boxes/file-hour; the strict-recall burden lives in ranks
  where positives are <1% of boxes. Uniform rank sampling therefore cannot estimate
  deep-tail feature AUCs (n_pos < 5 in bands 2–4) — a positive-enriched sample
  (all joint boxes beyond rank 200/file plus matched distant controls) would be
  needed, and the better-powered refs-vs-distant multivariate estimate above
  (LOGO AUC 0.81/0.76) is the available guide.
- Within the top two bands, ridge-contrast features still separate joint from
  distant (mean AUC bands 0–1: raw contrast 0.82, frac>6 dB 0.81, non-pulse contrast
  0.79; n_pos=21, so intervals are wide). This is consistent with contrast being
  partly, not fully, captured by the extent score.
- Nothing in the reduced set separates in the deep tail by the estimable bands,
  and continuation/pulse features remain near 0.5 (cont_far 0.45–0.48, drop_med15 0.54).
