# Agent handoff: resume or brainstorm

## State in one screen
- Goal: autonomous chirp/trill detection, >90% recall per class, >80% pooled precision; no qualification yet.
- April: 123.32 h, 150 recording entries, 834 chirps + 240 trills = 1,074 references. June: 82.17 h, 99 files, about 2.26 references/h.
- June CNN: 89.43% chirp recall, 92.06% trill recall, 168 matches, 163,854 unmatched, 0.1024% reference precision. Required false alarms at 90% recall and 80% precision, assuming reference prevalence: ~0.51/h, versus ~1,994 unmatched/h.
- Best April tight-budget research shortlist: morphology + direct geometry, 384/1,233 reviews; chirp 270/834, trill 114/240. Missed prespecified 396-match advancement target; worse than archived extent at 50 reviews/h, and joint oracle recall ceiling inadequate.
- Keep three frozen baselines: morphology–geometry (tight review), archived contour verifier + acoustic extent (broader review), multiscale CNN (proposal generation). Do not treat any as production detector.
- Useful evidence: acoustic reranking, actual neighboring events (small gain over local evidence), contour supervision, mining, extent reconstruction. Failed: lowering proposal floor, indiscriminate rank mixing, DRASDIC, tested OpenL3, few-shot nuisance feedback versus phase-randomized control.

## First actions
1. Read [01_HISTORY](01_HISTORY.md), [02_RESULTS](02_RESULTS.md), and the primary reports linked in [05_SOURCES](05_SOURCES.md). Check current branch for changes after snapshot; locate local data/artifacts through campaign manifests and handoff files. Do not invent missing paths or metrics.
2. Reproduce frozen baselines before changing anything. Record code/data hashes, splits, event matching definitions, proposal floors, thresholds and workload.
3. Build a verified hard-confuser dataset sampled across score, duration, frequency, noise type and independent recording groups. Include random background and overlapping calls; unknown is not negative.
4. Run blinded human separability tests with local and wider context; compare compact classifiers on already-localized events with encounter-disjoint splits.
5. Advance to dense component segmentation or contrastive morphology only if there is demonstrable signal; compare against capacity-matched controls.
6. Keep bout detection separate from event-level qualification. Reserve new untouched continuous recordings for qualification.

## Non-negotiable evaluation
- One-to-one event matching, report time-only and joint time-frequency matching separately where appropriate; report oracle proposal ceiling and duplicate/fragmentation burden.
- Report per-class recall, pooled precision, unmatched/hour, distinct matches at 2/10/50 reviews per hour, F2, and group-level uncertainty. Report reference-relative and human-verified metrics separately.
- No calibration/test leakage, no split by randomly sampled clips from the same calling encounter. Freeze thresholds before independent testing.
- A proposed research advancement gate is >=2x reduction in unmatched alerts at matched per-class recall, repeated on independent data. Final gate remains >90% both recalls and >80% verified precision. Do not claim a 2x improvement solves a ~1,000–4,000x gap.
- If localized verified discrimination cannot improve materially, stop another full detector campaign and investigate identifiability. Do not recycle a failed method without a specific changed hypothesis and a cheap falsification test.

## Brainstorming brief
Prioritize information gain over model size. Ask what observable acoustic feature distinguishes a target from a matched nuisance, whether context is necessary, whether annotations encode enough geometry, and whether the scientific objective can be served by bout screening. A proposed idea is not evidence. See [04_RESEARCH_PLAN](04_RESEARCH_PLAN.md) for details.
