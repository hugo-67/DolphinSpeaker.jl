# April paired-source learning for dugong chirps and trills

The [final review](FINAL_REVIEW.md) resolves the Option 2 decision below and records the independent recount, Raven metadata correction and encounter experiment.

## Experiment and coverage

Both arms used a compact full-band two-class complex separator, the same initialization, and 1,800 updates on the same batches in each rotation. Ordinary training used the natural and augmented Raven box targets, a bounded weak absence penalty on annotation-clear beds, and same-box score ordering against controls. Paired training added three terms on complex output differences. The inserted class was asked to recover the known addition, the other class to preserve its output, and both classes to stay stable under a known control. The residual is the input minus the two recovered components. Natural inputs, exact renderer, nuisance examples, loss terms shared by both arms and update budgets were fixed before the held comparison. [Protocol](PROTOCOL.md) · [Fit recipes and checkpoints](artifacts/fit/)

Fit, calibration and evaluation used distinct whole-date groups in every rotation. The April reference comprises 123.31889 h, 150 recording entries, 834 chirps and 240 trills. The zero-frame FLAC remains an entry with zero analyzed hours. Each natural arm scored the identical 839,159 candidate boxes from the held, split-matched permissive CNN at admission .075. April has been used repeatedly for detector development. This experiment used only April recordings. [Input manifest](artifacts/reference/inventory.json) · [Proposal score arrays and recording receipts](artifacts/natural/)

The archived comparison was recounted from its saved candidates and Raven outputs. Archived extent reproduced **473 chirps and 140 trills with 2,688 unmatched** at its saved cutoff and **751/217 with 233,380 unmatched** at the retrospective strict-recall cut. The frozen geometry queue reproduced **384 matches in 1,233 reviews** and extent reproduced **330** at that budget and **702** at 50/h. Extent and geometry change proposal grouping or boundaries. The archived verifier and CNN on the exact admission pool isolate ranking. [Archive recount](artifacts/archive/)

## Source and recipient coverage

| Date group | Usable chirps / boxes | Usable trills / boxes | Usable chirp encounters | Usable trill encounters |
|---|---:|---:|---:|---:|
| A | 156 / 167 | 18 / 19 | 15 | 8 |
| B | 145 / 149 | 70 / 74 | 23 | 28 |
| C | 178 / 192 | 36 / 42 | 28 | 24 |
| D | 311 / 326 | 89 / 105 | 14 | 37 |
| Pooled | 790 / 834 | 213 / 240 | | |

The median ridge-supported fraction within usable boxes was .913 for chirps and .966 for trills. Median source energy was 11.94 and 9.94 dB above the adjacent material passed through the same mask. The tenth percentiles were 5.98 and 5.00 dB. These are bleed proxies and do not identify the purity of the estimates. The 71 rejected stems included 51 low stem-to-masked-flank ratios and 20 possible overlaps with another marked target, while the original natural Raven events remained eligible. The library preserved 70/78 faint chirps and 24/28 faint trills. Entire long natural calls were tiled for training. Rendered additions used contiguous excerpts up to 1.2 s. Each rotation retained 8–12 gap-bearing trill sources after encounter capping, using an acoustic interruption proxy. [Per-donor provenance and quality](artifacts/banks/summary.json) · [Rotation sampling receipts](artifacts/fit/)

Random beds and cross-fit detector confusers were sampled from recording groups in the outer fit. Original crop, donor, and recipient ancestry was checked on the saved fit data. The confuser generator for each fit-side recording was trained on the other fitting group. Possible unmarked calls were allowed in recipient audio. Half of the fixed subtype draws were chirps and half were trills. The capped fitted libraries had 211–292 source estimates per rotation. The most sampled encounter supplied 4.3–6.1% of interventions across rotations. Each arm saw 21,600 deterministic interventions per rotation along with the matching natural boxes, unchanged beds and sham mixtures. [Fit lineage audit](artifacts/verification/fit_lineage.json)

## Constructed interventions on held recordings

Donor and recipient recordings were disjoint within each trial and across the diagnostic cohorts. Both cohorts were excluded from the rotation's fit. The 384 trials used unseen source estimates, three levels, random beds or annotated overlap, and three matched controls. The waveform subtraction recovered the exact digital addition to within `3.0e-8` in the rendered floats. The largest source-to-control band RMS mismatch was under `1.6e-7` relative. This checks the intervention and renderer, independently of the model. [Trials and checks](artifacts/diagnostics/held_interventions.json)

| Median response | Ordinary | Ordinary real-mask diagnostic | Paired |
|---|---:|---:|---:|
| Inserted-class waveform relative L2 error | .736 | .653 | **.441** |
| Signed gain on the inserted source | .542 | .533 | **.817** |
| Other-class change divided by insertion norm | .233 | .215 | **.174** |
| Two-class change divided by sham norm | .676 | .634 | .773 |
| Waveform relative L2 error with an equal-band-level added pulse | .810 | .762 | **.566** |
| Correct subtype of the inserted call | 354 / 384 | 354 / 384 | 350 / 384 |

The paired objective improved reproduction of the estimated source, including the constructed pulse overlap, while the observed sham leakage increased. The ordinary real-mask diagnostic sets its unsupervised quadrature output to zero and leaves its ranking unchanged. Both ordinary reconstructions still had larger source errors. Sham leakage increased most for the transferred-flank mask (.813 to .881) and phase-scramble (.577 to .706). Synthetic nuisance leakage was similar (.577 to .581). Nuisance invariance remained incomplete. These interventions used estimated stems with known digital additions and offer limited evidence about the acoustics of naturally occurring overlap.

## Held natural audio

The paired objective failed the advancement gate. It matched the ordinary arm's 135 events at 10 reviews/h, exchanging two trill matches for two chirp matches. It found 25 fewer events at 50 reviews/h. At each method's transferred F2 cutoff, paired matches fell from 349 to 306 and unmatched selections rose from 4,045 to 4,197. The two learned ranks were usable for screening research on the original proposals. The archived verifier remained substantially stronger on that exact pool.

| Rank on the common candidate pool | 2/h, 247 reviews | 10/h, 1,233 reviews | 50/h, 6,166 reviews |
|---|---:|---:|---:|
| CNN confidence | 16 | 81 | 288 |
| Archived box-only verifier | 80 | 288 | 720 |
| Ordinary augmentation | 29 | 135 | 426 |
| Paired source change | 30 | 135 | 401 |

The four rows use calibration percentiles to allocate the pooled review slots across rotations. The historical extent and geometry queues retain their archived ranks and event shapes. The F2 and recall points below use raw thresholds fixed on separate calibration date groups. Chirp and trill counts use the Raven reference subtype of each one-to-one match.

| Rank and calibration profile | Chirps / 834 | Trills / 240 | Unmatched | Unmatched/h | F2 |
|---|---:|---:|---:|---:|---:|
| CNN confidence, F2 | 242 | 107 | 11,327 | 91.85 | .1093 |
| Archived box-only verifier, F2 | 474 | 140 | 3,322 | 26.94 | .3729 |
| Archived extent, saved F2 | 473 | 140 | 2,688 | 21.80 | .4034 |
| Ordinary, F2 | 227 | 122 | 4,045 | 32.80 | .2008 |
| Paired, F2 | 204 | 102 | 4,197 | 34.03 | .1739 |
| Ordinary, archived-extent recall transfer | 494 | 172 | 32,228 | 261.34 | .0895 |
| Paired, archived-extent recall transfer | 472 | 172 | 24,956 | 202.37 | .1077 |
| Ordinary, high-recall ceiling fallback | 720 | 212 | 521,519 | 4,229.03 | .0088 |
| Paired, high-recall ceiling fallback | 721 | 214 | 500,170 | 4,055.91 | .0093 |

The moderate profile reduced the ordinary arm's burden by 7,272 unmatched at the cost of 22 chirp matches. Paired missed the required chirp count by one and exceeded the 1,344 unmatched limit by more than 18-fold. Both high-recall cuts were infeasible on calibration groups B and D, corresponding to held rotations A and C. The ceiling fallback selects a permissive calibrated point for those groups and misses both full held recall targets. The moderate and ambitious targets both failed.

[Calibration receipts](artifacts/evaluation/calibration/) · [Natural event score and per-recording exposure](artifacts/evaluation/results.json) · [Saved Raven tables and match ledgers](artifacts/evaluation/profiles/)

### Localization, subtype and fragmentation

| Natural profile | Temporal IoU .30 | Temporal IoU .50 | Joint IoU .30 | Joint IoU .50 |
|---|---:|---:|---:|---:|
| Ordinary, F2 | 349 | 309 | 340 | 301 |
| Paired, F2 | 306 | 269 | 299 | 263 |
| Archived box-only, F2 | 614 | 546 | 606 | 539 |
| Ordinary, 10/h | 135 | 119 | 132 | 116 |
| Paired, 10/h | 135 | 117 | 134 | 116 |

Joint matches also require band IoU ≥.10 and are assigned independently. At transferred F2, the paired model classified 194/204 matched chirps and 101/102 matched trills correctly, versus 221/227 and 121/122 for ordinary. Pooled Raven-relative precision was 6.80% versus 7.94%. In the 10/h queues only three dates gained temporal matches. April 9 gained one and April 11 and 12 each gained two, while April 14 lost five. Removing any one date left a change between −2 and +5 matches on the fixed queues. Candidate-level AP on the 1,864 joint-eligible boxes went from .0937 to .0852, relative to .2424 for the archived verifier and .0224 for CNN confidence on the same calibration-ranked pool.

The common pool could match 780 chirps and 227 trills by time at .30, or 757/223 jointly. At .50 the joint ceiling falls to 702/194. The admission pool had 884 joint-eligible candidates unused by optimal one-to-one matching. At transferred F2, the unused eligible burden was 268 for ordinary and 231 for paired. Trills with more than one partial or whole match numbered 114 and 109, respectively. Trills with partial evidence and no joint-eligible box increased from 19 to 25. These counts are sensitive to the number of selected outputs and the original box fragmentation. [Oracle and stage losses](artifacts/evaluation/oracle.json)

With retrospective access to the held labels, ordinary achieved 473/173 with 23,531 unmatched and paired achieved 473/174 with 25,602 unmatched at the lowest-burden points meeting both moderate recall requirements. Their strict recall points were 751/220 with 480,293 unmatched and 751/223 with 592,862 unmatched. Neither model reaches both strict subtype targets at time IoU .50, where the common pool already prevents it. In four detector-selected owner-confirmed nuisance boxes, paired accepted one water sound at the transferred F2 cutoff and ordinary accepted none. That spot check gives no field false-alert estimate. [Retrospective curves and natural results](artifacts/evaluation/results.json) · [Owner spot checks](artifacts/diagnostics/held_interventions.json)

## What the misses imply for an encounter-conditioned search

Define a clustered event as one with another marked target at most 30 s away by interval gap. At transferred paired F2, 615/813 clustered chirps and 117/200 clustered trills were missed. A separate archived geometry alert lay within 30 s of 542 and 85 of those misses, respectively, with at least 350 ms clearance from the marked call. A joint-compatible box already existed for 483 and 77 of the near-seed misses. This is an opportunity for better selection or assembly inside a relatively small search area. An archived seed list placed independently of the new ranks supplies the useful evidence here.

The same rule reached only four of 36 missed isolated events. The isolated denominator was 21 chirps and 40 trills, based on visible Raven annotations. An encounter-conditioned trial needs an all-hours isolated route, particularly for trills. Only 20 chirps and 12 trills overlapped another marked target in time. At F2 both arms found three of those chirps. Ordinary found seven of the overlapping trills and paired found six. No call overlapped an explicit Raven pulse or boat label, so the constructed pulse check remains the direct interference result in this experiment. [Miss and context ledger](artifacts/evaluation/encounter_errors.json)

Recommend a small, independent Option 2 test using archived automatic seeds and the geometry-only replay as the first comparator. Require separate supporting calls, shifted seed controls, and date-level and per-subtype accounting. Compare conditional rescanning to the same audio and decoder without encounter evidence, and check leave-April-11-out behavior before further investment. The missed-call counts support testing a restricted search. They supply no measured gain from encounter conditioning itself. Option 2 is deferred for the parent decision.

## Disposition and verification

Stop Option 1 at localized scoring. Better supervised recovery of estimated waveforms did not improve screening on the full natural April exposure. Continuous three-channel source export and proposal reranking are available. The advancement rule governs decoding new events beyond the archival pool and was not met. April remains a development comparison. Unmatched selections include unknown events, duplicated calls and interference. Qualification on untouched continuous recordings still requires >90% recall for each subtype and >80% verified pooled precision.

All eight final fits completed the fixed budget. A GPU interruption and JSON receipt normalization led to a clean restart. The two finished rotations from the first attempt reproduced bitwise-identical weight tensors after the restart. The zero-frame input was confirmed by bounded FFmpeg decode. The Raven recount recovered the same F2 and 10/h counts under all four matching criteria for both arms. Standard file inference on 2,538 candidates kept every alert decision and subtype, with maximum probability drift `4.98e-5` between batch geometries. On a 13 s held excerpt, adding the chirp, trill and residual channels reproduced the waveform to `5.96e-8` maximum absolute error. [Verification receipt](artifacts/verification/receipt.json) · [Commands and artifacts](REPRODUCE.md) · [Learnings](learnings.md)
