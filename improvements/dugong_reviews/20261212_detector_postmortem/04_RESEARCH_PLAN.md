# Proposed research agenda (not measured results)

## Priorities
| Rank | Direction | Rationale |
|---:|---|---|
| 1 | Verified nuisance data and separability | Highest information gain |
| 2 | Dense acoustic decomposition | Primary structure rather than box classification |
| 3 | Matched-confuser contrastive learning | Test morphology-specific embeddings |
| 4 | Separate calling-bout detector | Potentially practical presence screening |
| 5 | In-domain self-supervised pretraining | Uncertain representation benefit |
| 6 | YOLO / other box architectures | Low priority without changed supervision |
| 7 | More generic few-shot models | Low priority after negative transfer results |

## E0: Freeze and reproduce
Freeze morphology–geometry shortlist, archived extent verifier and high-recall CNN. Record splits, versions, proposal/matching settings and artifacts. Use April as development only; known June results are historical external evidence. Reserve new independent continuous data.

## E1: Test whether localized discrimination is feasible
Temporarily remove localization and assembly. Proposed initial review targets (not existing labels):

| Category | Count |
|---|---:|
| Clear chirps | 150 |
| Clear trills | 150 |
| Faint chirps | 100 |
| Faint trills | 100 |
| Water-noise confusers | 200 |
| Broadband transient confusers | 200 |
| Diffuse-noise confusers | 200 |
| Other tonal confusers | 200 |
| Ambiguous/unknown | 100 |
| Calls overlapping interference | 100 |
| Total | 1500 |

Use actual high-scoring detector mistakes, matched by duration, frequency and SNR, plus independently sampled random background. Quotas are provisional; log inclusion probabilities, avoid overconcentration in a single encounter, maintain held recording groups. Preserve uncertainty and overlapping labels. Whistles are outside the target task but not automatically generic noise.

Blinded expert review: shuffle candidates, conceal detector score, Raven annotation and recording identity; classify local sound, then ±1 s, ±10 s, ±60 s context. Counterbalance/repeat subsets to estimate context benefit and avoid recall bias; independent second reviewer when feasible. Record labels, confidence, nuisance type, boundaries, contour visibility, context used and disagreement. Do not force ambiguous sounds into negative labels.

![Context windows](figures/context_windows.svg)

Compare compact CNN, acoustic tabular model, contour model and metric-learning model on already-localized events with held encounters and nuisance sessions. Report performance on hard and random background separately and low-FPR operating points, not merely balanced accuracy. If no substantial improvement, stop full detector development and investigate what information humans use. 1,500 samples cannot establish production-level rare-event false alarms.

## E2: Dense acoustic decomposition
Small U-Net or multiresolution CNN on continuous audio with separate sigmoid masks for tonal ridge, frequency modulation, amplitude modulation, harmonics, transient interference, stationary tones and diffuse energy. Overlapping components are allowed; uncertain pixels masked out of supervised loss. Start with ~100–200 diverse corrected call contours and several hundred nuisance examples, using existing ridge algorithms to propose traces. Do not automatically label all unmarked pixels as negative.

![Decomposition concept](figures/decomposition.svg)

Trace components, associate harmonics/fragments using continuity and modulation, then classify whole calls and subtype; export Raven-compatible events and contours. Compare existing ridge, verifier, capacity-matched box CNN and same dense model without component supervision. Test oracle recall, fragmentation, merges and nuisance rejection. This differs from existing weak-trace auxiliary loss: masks are primary predictions and boxes derived after association. It can fail if true and nuisance structures are acoustically indistinguishable.

## E3: Matched-confuser contrastive learning
Use verified positives/negatives matched on frequency, duration and SNR. Compare supervised contrastive + classification loss against ordinary CE/focal loss on the same encoder and data. Do not collapse genuine subtypes into one cluster. Evaluate low-FPR region and held groups, not just visualization.

![Desired embedding separation](figures/embeddings.svg)

## E4: Continuous qualification
Initial 6–12 h exhaustively reviewed development/calibration audio, followed by a larger untouched independent exposure spanning conditions and recorders; repeated or independent human annotation on a subset. Report reference-relative vs verified precision, both class recalls, unmatched/h, duplicates, fragments, merges, F2, review budgets and group-resampled uncertainty. Freeze matching rules and operating thresholds. A few hours are insufficient to estimate <0.5 false alarms/h reliably; plan exposure based on required confidence and group diversity.

## E5: Separate calling-bout task
Use 5/15/30 s temporal windows with multiband candidate evidence and local acoustic scores. Predict bout presence, approximate boundaries and supporting events. Evaluate presence/bout sensitivity and false alarms per hour independently, include isolated calls and nuisance bouts as challenge cases. Do not use this as a substitute for event counts or silently relax original requirements.

![Bout screening](figures/bouts.svg)

## Optional: in-domain SSL
Masked spectrogram encoder or JEPA-style representation on unlabelled hydrophone recordings; preserve relevant bandwidth and temporal detail. Fine-tune on verified targets and nuisances. Compare same encoder from scratch and ensure held recordings are excluded from pretraining for clean transfer evaluation. Risk: learning recorder/environment identity instead of calls. Defer until E1 evidence.

## Deprioritize
Larger same-data CNN, more threshold sweeps, lower proposal floor, restrictive duration/frequency rules, repeated positives from the same bout, aggressive broadband removal (no selective benefit demonstrated), simple YOLO replacement, more DRASDIC prompts, indiscriminate ranking fusion and additional postprocessing alone. Revisit only with a clearly different hypothesis and falsification test.

## Advancement gates (proposed)
- [ ] Reproduce archived baselines.
- [ ] Establish reliable target/nuisance labels and uncertain category.
- [ ] Demonstrate held localized discrimination improvement.
- [ ] At least 2x reduction in unmatched alerts at matched per-type recall in continuous scans.
- [ ] Repeat gain on fresh independent recordings.
- [ ] Final qualification: >90% each subtype recall, >80% verified precision.

2x is an intermediate research gate, not sufficient for deployment. If E1 fails, stop architecture cycling. If E2/E3 fail a capacity-matched test, retain the simpler baseline. The actual feasibility of autonomous individual-call detection remains uncertain.
