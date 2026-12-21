# Dugong detector postmortem — 2026-12-12

Snapshot of dev2 at 8912c9ade63e18a0525b823f30099c6112b8333e. This is a synthesis of the preceding repository audit, not a new training run. Scope: chirps and trills; whistles are out of scope.

## Reading guide

- [AGENT_HANDOFF.md](AGENT_HANDOFF.md): compact state, constraints, next actions and stop conditions.
- [01_HISTORY.md](01_HISTORY.md): experiment chronology, outcomes and source links.
- [02_RESULTS.md](02_RESULTS.md): quantitative comparisons, plots and base-rate calculations.
- [03_ROOT_CAUSES.md](03_ROOT_CAUSES.md): interpretation, failure taxonomy and limitations.
- [04_RESEARCH_PLAN.md](04_RESEARCH_PLAN.md): proposed experiments, supervision, alternatives and gates.
- [05_SOURCES.md](05_SOURCES.md): primary repository reports and milestone commits.
- [metrics.csv](metrics.csv): machine-readable numerical plot data.
- [figures/](figures/): standalone SVG charts and conceptual illustrations.

## Executive conclusion

No tested family has qualified at >90% recall for each subtype and >80% pooled precision. Candidate generation at permissive thresholds is strong; rejecting confusers at field base rates is not. The best tight-budget retrospective April shortlist recovers 384 of 1,074 references at 1,233 reviews (31.14% reference precision, 35.75% recall; 270 chirps and 114 trills). This is useful for assisted review, not autonomous ecological inference.

![Review workload comparison](figures/review_budget.svg)

The highest-value next work is to characterize actual detector confusers, establish human and machine acoustic separability, and only then test dense acoustic decomposition or matched-confuser representation learning. A separate calling-bout detector may be valuable for presence screening.

**Evidence caveats:** Raven-unmatched is not synonymous with false positive. April has been repeatedly used for development; do not treat it as fresh independent validation. June was an independent benchmark for earlier methods, but its known results can influence subsequent decisions. Reserve genuinely untouched recordings for future qualification. Raw audio, ignored local artifacts and training runs were not independently replayed. The plots reproduce reported numbers; spectrogram-like drawings are schematics, not recordings. No detector code is changed.
