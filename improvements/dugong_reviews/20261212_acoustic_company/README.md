# Listening along a moving tone

**Use the synthetic-trained oscillator detector as the primary source of tracks. Measure where each track fades and restarts. Use the old detector selectively for trills the track model leaves out.** This combination reached 94.2% chirp recall and 93.3% trill recall with numerical cutoffs transferred from other April recordings. It produced 7,031 alerts in 123.32 hours. **Only 14.4% matched a Raven call**, so automated reporting still faces a large precision problem.

The experiment used zero new human annotations. It reused existing April marks to fit the ranking, the subtype classifier and the older detector. The [signal-machine agent](../20261212_signal_machine/) supplied a crucial new observation during the study. Its synthetic-trained model already followed many calls that the older pipeline missed. I used its saved grouped April trajectories and their acoustic measurements. The model was trained with 10 hours of unlabelled June background. June is therefore unsuitable for independently qualifying this combination. The main results below are exploratory on repeatedly investigated April dates.

## What changed

The animal can vary the pitch of a narrowband vibration continuously. A tracker that follows that vibration can bridge a quiet gap between separately marked sounds. A detector that scores short rectangles can make the opposite mistake and cut one trill into pieces. Both errors occurred. Of 51 trills missed by the complete 11,112-track list, **34 shared 22 longer tracks**. Of 91 missed chirps, 43 overlapped a *shorter* piece. [Track audit](results/line_check.json) · [Reference identities](results/line_cases.tsv)

I used three operations.

1. **Follow the moving tone.** Integrate the track frequency to get phase, then multiply the waveform by the opposite complex rotation. A vibration that follows the track now sits near zero frequency. Measure its energy against sidebands about 235–563 Hz away. A broadband snap can light up the reference bands too. This estimates how well the sound supports that particular track.
2. **Find event boundaries along the track.** Extend the outside edges by 16 ms on each side, with a 64 ms minimum for brief events. Split sustained tracks at pronounced valleys in a smoothed combination of relative energy, level and the original detector's support. Compare with the same number of uniformly spaced cuts. To limit overfragmentation, the conservative rule removes weak splits until one interval spans at least 40% of the parent. This last rule was chosen after inspecting the earlier misses. Each policy produces a single partition of each track. [Physics and controls](PARTITION.md) · [Demodulation](envelope.py) · [Partition code](partition.py)
3. **Let a second observation fill gaps.** Rank the segments using their shape, energy and neighboring activity. Protect the first 20 reviews/h, then allocate one in four further slots to a predicted trill from the old permissive proposal pool. Suppress overlapping time-and-band duplicates against every primary segment and stronger backups. The simpler local verifier combination worked as well as the extra context model for this role. [Rule and controls](RESCUE.md) · [Implementation](rescue.py)

![Two real tracks with the measured envelope, acoustic cuts and April reference intervals](results/partition.png)

The cyan path follows estimated frequency. The dashed lines mark energy troughs. On the left the cuts recover three intervals. On the right the conservative rule merges the last two. These two real April examples were selected for illustration after diagnosis. The audio plays them in that order with separate peak normalization. [Listen to the examples](results/examples.wav) · [Exact source samples](results/examples.json)

## Results at fixed workloads

The table counts distinct one-to-one temporal matches at IoU ≥.30, pooled over 150 entries including the empty file. The 1,074 references comprise 834 chirps and 240 trills. Reference subtype determines the recall denominator. The detectors use different candidate sets. The same source, label and matching conventions make fixed workload comparisons meaningful.

| April method | 247 slots, 2/h | 1,233 slots, 10/h | 6,166 slots, 50/h |
|---|---:|---:|---:|
| Archived acoustic extent | 83 | 330 | 702 |
| Archived morphology and geometry | 107 | 384 | 664 |
| Previous two-neighbor replay | — | 349 | 802 |
| Signal-machine oscillator score, reproduced | 161 | 549 | 923 |
| Signal-machine agent's reported named score | 194 | 652 | 928 |
| My ranker on the same whole tracks | 207 | 716 | 931 |
| Outer-edge correction only, refitted ranker | **209** | **727** | 977 |
| Conservative partition, refitted ranker | 196 | 707 | 1,005 |
| Conservative partition plus local trill fallback | 196 | 707 | **1,016** |

The previous exploratory geometry replay reached 436 at 10/h. At 50/h, the hybrid gained 214 matches over the previous 802. Of that difference, 121 were already present in the new agent's unlabelled oscillator score. The remaining 93 came with the new ranking, changed geometry and fallback. At the smaller budgets, the primary ranker alone fills all slots. For a 10/h review queue I prefer padded whole tracks. For high recall I prefer the conservative partition with the local fallback. [Older results](../20261212_recall_tail/README.md) · [Original agent metrics](../20261212_signal_machine/results/heard_june_a.json) · [Padded alerts](results/padded_alerts.tsv) · [Hybrid results](results/rescue/local.json)

### What the boundaries contribute

| Every proposed segment admitted | Segments | Chirps | Trills | Trills at time IoU ≥.50 |
|---|---:|---:|---:|---:|
| Original whole lines | 11,112 | 743 | 189 | 159 |
| Outer edges corrected | 11,112 | 786 | 192 | 159 |
| Equally spaced cuts | 11,765 | 790 | 198 | 135 |
| Measured troughs | 11,765 | 791 | 211 | 162 |
| Conservative troughs | 11,692 | 791 | 215 | 163 |

The 13-trill gain over equal cuts at identical counts, and the 27-trill difference at .50, support measuring the envelope along a moving frequency. Preserving a long segment helped several long trills and damaged some short ones. None of these line lists reached 217 trills alone. [Whole](results/partition/whole.json) · [Equal](results/partition/equal.json) · [Troughs](results/partition/valley.json) · [Conservative](results/partition/conservative.json)

## Can a cutoff transfer?

Each outer rotation trained the primary ranker on two complete date groups. A separate group supplied calibration, and the fourth group supplied held results. The fallback scoring layer used two thirds of the calibration group's files, leaving every third file reserved for numerical cutoff selection. Under the 50/h test, scores on those reserved files set two thresholds per rotation, one for each channel. This step used the nominal workload and score distribution alone. Each held file kept all qualifying events. The choice to try 50/h followed the pooled experiments, so its performance still needs independent confirmation. [Partitions](PROTOCOL.md) · [Thresholds and every date](results/operating_local.json)

| Operating rule | Chirps | Trills | Unmatched | Raven agreement | F2 |
|---|---:|---:|---:|---:|---:|
| Archived extent, saved F2 | 473 | 140 | 2,688 | 18.6% | .403 |
| Padded whole lines, transferred F2 | 666 | 153 | **900** | 47.6% | .681 |
| Conservative plus local fallback, pooled 50/h | 790 | 226 | 5,150 | 16.5% | .486 |
| Same, nominal 50/h numerical thresholds transferred | **786** | **224** | **6,021** | **14.4%** | .446 |
| Same, rate chosen to meet strict recall on reserved files | 715 | 180 | 4,236 | 17.4% | .475 |

Each April research target has a passing operating point. Padded F2 exceeded 473/140 with ≤1,344 unmatched. The nominal 50/h thresholds exceeded 751/217 with <23,338 unmatched. The second point actually emitted 57.0 alerts/h, including 48.8 unmatched/h. In hindsight, selecting a pooled cutoff from the answers gave 763/217 with 2,874 unmatched. The older time-only replay needed 146,199 unmatched at its hindsight target. These are different proposal pools and both comparisons reuse April for design. [Earlier comparison](../../dugong_paired_source_20261212/FINAL_REVIEW.md)

The strict rate learned directly from a small calibration sample failed. One partition had only seven chirps and seven trills and suggested 4.95 reviews/h. Requiring 50/h separately in each recording was worse still, retaining just 231 chirps and 149 trills. A busy hour can contain hundreds of calls. The evenly distributed quota wastes most of its allowance elsewhere. [Workload tests](results/operating_local.json) · [Hindsight and direct transfer](results/rescue/local.json)

### What still fails

- **Typed recall.** Of 1,010 temporal matches at the transferred cutoffs, 768 chirps and 207 trills were also named correctly. Correctly typed trill recall is 86.3%. The independent joint time-and-band recount found 772/219. With time IoU ≥.50 the counts fell to 732/176. Isolated-event hits were 19/21 chirps and 38/40 trills. The backup added 1,429 alerts for a net one more chirp and 12 more trills. [Readback](results/audit.json) · [Primary-only comparison](results/sensitivity.json)
- **Transfer uncertainty.** Removing any one date from the fixed outputs left both temporal recalls above 90%. Resampling the eight dates with replacement gave central 95% ranges of 91.3–96.3% for chirps and 88.8–97.6% for trills. Repeated development and the small number of dates limit inference about another deployment. [Date sensitivity](results/sensitivity.json)
- **Specificity.** Of 6,021 unmatched alerts, 2,542 occurred in files with no marked target, 2,451 were distant from all marked targets in a target-containing file, 764 were near targets and 264 were unused time-eligible detections. At 1,010 true matches, >80% precision would allow at most 252 false alerts. Unknown sounds and missed annotations make actual precision uncertain. A phase-scrambled control destroys *all* coherent tonal sources, including other animals, so low counts on it cannot establish species precision. [Alerts](results/transferred_alerts.tsv) · [Assignments](results/transferred_assignments.tsv)

## What generalizes to other sounds?

I also ran a separate experiment over **4,439,480 consecutive 100 ms tiles**. An unsupervised dictionary learned 256 acoustic words per rotation. A second representation grouped words by excess co-occurrence at 0.5–5 s versus displaced pairs in the same file. This is a way to discover sounds produced together even when they differ in pitch. It gave weak predictions for typical raw tiles. Models trained on the existing detector's neighbors were more useful in the difficult tail. The synthetic oscillator tracks supplied the strongest improvement. [Discovery tests and controls](DISCOVERY.md)

With five examples per category, clustering physical contours and naming them achieved 50.1% mean per-class recall for chirps, trills and whistles at supplied centers. Duration alone reached 64.3%. The signal-machine agent also reports 533 matches at 10/h from ten examples per dugong subtype in its separate retrieval experiment. Finding similar voices and distinguishing sound categories are different objectives. I would reuse the physical front end for other tonal sources and measure whether the gesture vocabulary transfers. I have low confidence in a universal few-shot species classifier from the current features. [Other agent's retrieval measurements](../20261212_signal_machine/results/few_heard_june_a.json)

## Recommendation

**Keep the physical tracker and two event policies.** Use padded whole tracks for a short review list. Use measured troughs and the small independent trill route for sensitive searches. The next bottleneck is the identity of coherent sounds that survive both systems. A low-supervision next test would compare repeated contour families across independent recordings against already identified non-target tones. Any small expert review should focus on high-volume families whose interpretation changes the predicted alert burden. That is an untested next experiment. The present results support assisted review and further validation.

[Reproduction and intermediate files](REPRODUCE.md) · [Scientific notes](learnings.md)
