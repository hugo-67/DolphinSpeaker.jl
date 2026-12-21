# Which dugong calls make high recall expensive?

**A two-neighbor search found 802 distinct April calls in 6,166 review slots.** The prior acoustic extent queues found 702 and 726. The time-only replay found 734. The new result is a reason to pursue encounter-assisted **broad review**. The stronger 10/h shortlist still wins at a smaller budget, and the detector remains far from autonomous use.

This was an exploratory follow-up to the [paired-source experiment](../../dugong_paired_source_20261212/FINAL_REVIEW.md). It reused archived verifier scores on 123.31889 hours with 834 chirps and 240 trills. There was no training or new annotation. The paired separator contributed no scores. All budgets are pooled across recordings. The matching rule uses one-to-one temporal IoU ≥.30 with subtype taken from the Raven reference. A joint match also requires frequency IoU ≥.10.

## Fixed workload

| Ranking or selection rule | 10/h, 1,233 slots | 50/h, 6,166 slots | 24,305 slots |
|---|---:|---:|---:|
| Archived acoustic extent | 330 | 702 | 866 |
| Earlier owner-reviewed fit with extent | 311 | 726 | 872 |
| Time-only boost | 348 | 734 | 884 |
| Two neighbors, original extent pool | 349 | **802** | 930 |
| Shifted neighbors, original pool | 271 | 676 | 856 |
| Two neighbors, wider pool | 310 | 760 | **933** |
| Shifted neighbors, wider pool | 271 | 677 | 856 |

The older morphology–geometry method found 384 at 10/h and 664 at 50/h. An earlier exploratory geometry replay reached 436 at 10/h, with 49 of its 52 extra matches on April 11. [Archive](../../dugong_contour_verifier_20261203/nuisance_rank_20261210/REPORT.md) · [Earlier replay](../20261212_low_supervision_options/EVIDENCE.md)

**How the 50/h result works.** Start from the previous time-only ranking. Keep the first 1,542 alerts, every other predicted trill in the first 6,166 and the higher-scoring half of what remains in those slots. This protects 4,707 alerts. Fill the remaining 1,459 slots by searching the original extent proposals for candidates within five seconds of two other automatic alerts. Use the original extent 50/h queue as the source of those alerts. Require at least 350 ms between every pair of intervals. Rank eligible candidates by the same time score. The shifted control moves the supporting alerts by 37% of recording duration. The wide variant also allocates slots to weak proposals with CNN confidence in [0.05, 0.075).

| At 50/h | Chirps | Trills | Time matches | Joint matches | Time IoU ≥.50 | Isolated trills / 40 |
|---|---:|---:|---:|---:|---:|---:|
| Time-only boost | 573 | 161 | 734 | 721 | 658 | 24 |
| Two neighbors, original pool | 635 | 167 | 802 | 784 | 724 | 23 |
| Shifted neighbors, original pool | 516 | 160 | 676 | 662 | 604 | 23 |

The new queue gained 74 chirps and seven trills and lost 12 chirps and one trill relative to time alone. Gains from April 8 through 15 were 0, −2, +2, +23, +1, +8, +18 and +18. **45 of the 68 extra matches were outside April 11.** These totals include changes in allocation across dates. The loss of an isolated trill violates the protection criterion, even though every previously selected *predicted* trill was protected. The 802 matches imply 13.0% Raven agreement per review, with 5,364 unmatched alerts. Unmatched alerts can include real calls, duplicates and interference.

The rule was specified for the 24,305-slot test after the coverage audit. The two smaller budgets were added as a sensitivity check after seeing that result. All are retrospective development comparisons. The 50/h gain needs confirmation on another recording period with a frozen rule. [Design and order of checks](FIXED_BUDGET.md) · [10/h](fixed_1233.json) · [50/h](fixed_6166.json) · [Large queue](fixed.json)

## Why try two neighbors?

The April research target of 751 chirps and 217 trills with at most 23,337 unmatched would occupy 24,305 slots at exactly those counts. The time-only replay found 686 and 198 there. At its retrospective strict cutoff, it spent another 122,873 slots to find a net 76 more chirps and 19 more trills.

At 24,305 slots only 13 of 148 missed chirps had a remaining sign of the event in the selected boxes. For trills this was 20 of 42. This diagnostic counts overlap of at least half the shorter interval and frequency IoU ≥.10. It cannot identify the sound source. I searched for unselected candidates near **two distinct automatic alerts** to see whether a smaller part of the recording could expose weak calls. Admitting all such candidates from the wide pool added 30,265 proposals and found 85 extra chirps and six extra trills. Shifted neighborhoods added 23,366 proposals for one extra of each. Because the costs differed, I then ran the equal-slot comparisons above. [Coverage counts](counts.json) · [Per-reference ledger](events.tsv)

The wide queue at 24,305 slots gained 46 chirps and three trills over time alone, including 30 net gains outside April 11. It preserved 33 isolated trills and lost one isolated chirp. Its 732/834 chirps, 201/240 trills and 23,372 unmatched still miss the research target. This intermediate target itself permits far more alerts than the >80% verified precision goal.

## Next experiment

Keep the existing extent proposals for a fixed 50/h comparison. Train a **whole-trill boundary estimator** on the original boxes. Of the 39 trills still missed by the large wide queue, 19 have a band-compatible piece and seven have multiple pieces. A piece can suggest a longer call even when it falls far below the IoU threshold. Have each candidate predict the start and end of its parent event from several seconds of audio. Combine compatible predictions for the same event and give explicit counterexamples from adjacent separate calls and displaced fragments. Use only fit-side box identities, mask ambiguous associations and allow isolated events anywhere. Test whether the improvement survives moving the support times, removing April 11 and holding the number of isolated trill matches at least constant. A successful repair still needs a separate reduction in distant interference.

## Reproduction and inspection

Run from this directory using the [April environment](../../dugong_paired_source_20261212/REPRODUCE.md), the original April recordings and the verifier archive. Both scripts read the [frozen seed cutoffs](../../dugong_paired_source_20261212/evidence/parent_review/encounter_replay.json).

```bash
python -B tail.py
python -B fixed.py
```

The [50/h selections](selections_50.tsv) list file-relative bounds, estimated subtype, original time score, CNN confidence and selection route. IDs are one-based within each file's extent pool. The independent matching implementation agreed on every temporal assignment. Recounting the exported rows against the original sample-clock reference also reproduced 802 time, 784 joint and 724 stricter time matches. [50/h identities](fixed_events_6166.tsv) · [10/h identities](fixed_events_1233.tsv) · [24,305-slot identities](fixed_events.tsv) · [Coverage code](tail.py) · [Fixed-count code](fixed.py)
