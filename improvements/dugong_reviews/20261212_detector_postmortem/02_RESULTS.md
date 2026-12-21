# Quantitative results

All results are reported repository figures from the preceding audit, not newly reproduced. Do not pool different datasets or proposal pools as if identical.

## Exposure and qualification
| Corpus | Hours | Files/entries | Chirps | Trills |
|---|---:|---:|---:|---:|
| April development | 123.32 | 150 | 834 | 240 |
| June independent benchmark | 82.17 | 99 | — | — |

April reference rate 8.71/h; June ~2.26/h. Required >90% recall per type, >80% pooled precision. No method passed.

![June qualification](figures/june_gate.svg)

## April review budgets
| Method | 2/h | 10/h | 50/h |
|---|---:|---:|---:|
| Archived extent | 83 | 330 | 702 |
| Morphology–geometry | 107 | 384 | 664 |
| Original verifier | 76 | 285 | 677 |
| DRASDIC selected | 9 | 19 | 46 |

![Review budgets](figures/review_budget.svg)

At 1,233 slots the morphology shortlist recovered 270/834 chirps (32.37%) and 114/240 trills (47.5%). Pooled 384/1074 = 35.75%; 384/1233 = 31.14% reference precision. The 396-match advancement gate was missed.

## Local acoustic evidence
![Ridge matches](figures/ridge_results.svg)
![Context reranking](figures/context.svg)

## Verifier ablation
| Held April stage | F2 |
|---|---:|
| CNN confidence | 0.1093 |
| Acoustic ranker | 0.2389 |
| Two-view event model | 0.3102 |
| Weak traces | 0.3280 |
| Hard-negative mining | 0.3607 |
| Calibration-selected | 0.3729 |

![F2 ablation](figures/f2.svg)

| Floor | Proposals | Chirp joint ceiling | Trill joint ceiling | F2 | Matches at 10/h |
|---|---:|---:|---:|---:|---:|
| .075 | 839159 | 757/834 | 223/240 | .3729 | 285 |
| .05 | 2201620 | 801/834 | 230/240 | .2771 | 162 |

| Owner review metric | Original | Reviewed |
|---|---:|---:|
| F2 | .3729 | .3363 |
| Matches | 614 | 625 |
| Unmatched | 3322 | 4371 |
| Precision % | 15.60 | 12.51 |
| 10/h matches | 285 | 268 |
| 50/h matches | 677 | 701 |
| Corrected chirp subtype | 0/6 | 3/6 |

![Assembly and fusion](figures/assembly.svg)

## Pretrained alternatives
![Full April pretrained comparison](figures/pretrained.svg)
![Chronological feedback comparison](figures/feedback.svg)

## April label concentration
| Date | Chirps | Trills |
|---|---:|---:|
| Apr 8 | 0 | 1 |
| Apr 9 | 30 | 48 |
| Apr 10 | 35 | 27 |
| Apr 11 | 326 | 59 |
| Apr 12 | 0 | 46 |
| Apr 13 | 157 | 15 |
| Apr 14 | 119 | 26 |
| Apr 15 | 167 | 18 |

![Date distribution](figures/date_counts.svg)

39% of chirps are from Apr 11. Pilot 50 min: 313 chirps and 8 trills. Correlated encounters reduce effective sample size.

## Base-rate calculation
Let r be actual calls/hour, R recall, P precision (fractions). TP/hour = r*R; FP/hour ceiling = r*R*(1-P)/P. For June r=2.26, R=.90, P=.80, ceiling=.5085/h. CNN unmatched/h = 163854/82.17 ≈1994.08; ratio ≈3922. At P=.83, ceiling ≈.4166/h. April retrospective extent high-recall setting: 968 matches and 233,380 unmatched; at strictly >80% precision, at most 241 unmatched (233380/241 ≈968x). These ratios assume unmatched are false positives and reference counts approximate true prevalence; actual verified false-positive reduction is unknown.

![Base-rate gap](figures/base_rate.svg)

The earlier interactive calculator is represented by the formula and static figure; see metrics.csv for graph values.
