# Two independent readings of the same 1,009 panels

[**Review the panels**](results/audit_route/comparison/index.html) · [Hide votes first](results/audit_route/comparison/index.html#blind) · [All ratings](results/audit_route/comparison/panels.tsv) · [Real disagreements](results/audit_route/comparison/disagreements.tsv) · [Exact statistics](results/audit_route/comparison/combined.json)

**The readers agree on the clearest examples but use very different thresholds.** Of Muse’s 93 clear votes, 91 were also clear to Codex. Of Codex’s 399 clear votes, Muse called 282 possible. Two votes leave no tie-breaker. The review preserves both judgments.

For an efficient check, choose **Changed lists · one clear** in the viewer. These 90 real panels separate the two ranking strategies and drew exactly one clear vote. For an independent reading, choose blind mode first. The 90-panel subset is targeted and cannot estimate overall precision. Export your own JSON to preserve the panel numbers and comments.

## What was read

Both readers saw identical JPEGs, with 41 matching file hashes. Codex recorded the first reading. The requested OpenCode launch reached the free-service limit. The owner arranged the completed second reading through `dugong_route_co0`. Its [method statement](results/audit_route/muse/METHOD.md) identifies Muse Ember 1.1 Free via OpenRouter. The two readers used the same six categories. Codex could use the wider context strip. Muse explicitly used only the centered close-up. Neither used the sampling key to rate individual panels. Both are AI readings of morphology.

There are four frozen comparisons. Each draws 200 real detections and adds 25 marked and 35 scrambled controls. Reusing a judgment for the same panel across draws gives **1,040 appearances, 1,009 distinct displays**. “Distinct” refers to panel IDs. Two detectors can observe the same physical call. The last 11 sheets, panels 750–1008, are a subset of the total, and include 259 displays. They had 104 exact agreements and 20 joint clear votes.

| Distinct displays | N | Same six-way label | Agree on clear vs rest | Codex clear | Muse clear | Both clear | Only one clear |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real probability sample | 787 | 332 | 526 | 329 | 72 | 70 | 261 |
| Hidden marked controls | 98 | 43 | 52 | 67 | 21 | 21 | 46 |
| Hidden scrambled controls | 124 | 65 | 121 | 3 | 0 | 0 | 3 |
| **All** | **1,009** | **440** | **699** | **399** | **93** | **91** | **310** |

Agreement is 43.6% on six labels (Cohen’s κ 0.252) and 69.3% on clear versus the rest (κ 0.259). Of 310 splits on “clear,” 283 were clear versus possible. Only six were clear versus no call. These counts describe the panels the readers saw. Sampling deliberately enriched the differences between queues.

### Real panels only

Rows are Codex, columns are Muse. Diagonal cells show exact agreement. The complete matrix including controls is in [combined.json](results/audit_route/comparison/combined.json).

| Codex ↓ / Muse → | Clear | Possible | Other tonal | Speech or handling | No call | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Clear | **70** | 239 | 12 | 0 | 3 | 5 |
| Possible | 1 | **167** | 6 | 0 | 65 | 2 |
| Other tonal | 0 | 40 | **38** | 0 | 44 | 3 |
| Speech or handling | 0 | 8 | 1 | **5** | 0 | 6 |
| No call | 0 | 5 | 1 | 0 | **44** | 2 |
| Unresolved | 1 | 8 | 0 | 0 | 3 | **8** |

**A joint clear vote misses many real calls.** The two readers agreed on clear for only 21 of 98 marked controls. Of the 124 scrambled displays, Codex called 56 possible, Muse 18. Rejecting all possible cases would lose verified calls, while crediting them all would include noise.

A later [human-vetted April 14 bout](../20261212_signal_machine/results/review/) provides a limited cross-check. Matching both endpoints to four decimals after the original 10 ms display padding connected 11 of these main-detector panels to human-confirmed calls. Codex called 3 clear, 7 possible and 1 no call. Muse called 9 possible and 2 no call. These 11 were joined after reading. No fit, selection, judgment or queue estimate was changed. They come from one calling bout. Extrapolating their miss rate to other recordings would require evidence.

## Did the switch change what reviewers would see?

The switch uses local evidence for predicted trills and nearby-call evidence for predicted chirps. The comparator uses nearby-call evidence for both. All percentages below use the actual inverse sampling probabilities, without automatic credits near labels. Each reader’s percentages are **switch / comparator**. The mean change averages the readers’ clear votes using 1 for clear, 0 otherwise. The last column requires C/C on a panel. Changes are in percentage points. The [method](JUDGES.md) and [draw](results/audit_route/freeze.json) give details.

| April comparison | Codex clear | Muse clear | Mean change [90% recording interval] | C/C change |
|---|---:|---:|---:|---:|
| Main, 1,233 | 67.2% / 66.2% | 15.3% / 15.2% | +0.57 [+0.12, +1.36] | +0.16 |
| Repeat, 1,233 | 74.7% / 73.2% | 22.8% / 22.8% | +0.75 [+0.08, +1.55] | +0.08 |
| Main, transferred 28/h | 39.8% / 39.8% | 10.7% / 10.5% | +0.13 [−0.87, +1.27] | +0.21 |
| Repeat, transferred 28/h | 43.1% / 42.7% | 6.6% / 6.8% | +0.10 [−0.45, +0.68] | −0.03 |

Changes are calculated before rounding. Each reader individually clears the planned −5 point lower-bound safeguard for all four comparisons. That supports investigating the small short-list recall gain. **There is no large gain in visual clarity.** The broad changes are within recording-to-recording uncertainty. The strict C/C changes are small, and the reader-specific absolute estimates differ substantially. None is calibrated field precision.

The short main comparison reads all 48 additions and 48 losses plus 104 shared detections. The repeat reads 50 of 52 in each direction plus 100 shared. The broad draws each read 50 changes per direction and 100 shared. Recording-block intervals use 5,000 common draws with the answers held fixed. They do not include reader training, sampling a new deployment or selecting the rule after seeing April. Codex also re-read 121 real panels from the earlier audit. The six-way label stayed the same on 96 and clear status stayed the same on 109. The [repeat table](results/audit_route/estimates.json) is a useful check on reader variability.

[First reading](results/audit_route/reading.txt) · [Second reading](results/audit_route/muse/reading.txt) · [Sampling frame](results/audit_route/private/frame.tsv.gz) · [Independent reconstruction](results/verification/readers.json)
