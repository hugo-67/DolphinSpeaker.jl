# Contour identity experiment

13–14 December 2026 · [Review panels](results/audit_route/comparison/index.html) · [Two readers](TWO_READERS.md) · [Reproduction](REPRODUCE.md) · [Handoff](HANDOFF.md)

**Keep the whole contour for listening. The best new lead is a small change in ranking.** Let context help a predicted chirp. Rank a predicted trill by its own sound. At 1,233 alerts this switch found 739 versus 726 marked calls on the main detector and 760 versus 752 on the repeat. The gains include 9 and 11 additional isolated calls on net. The strategy emerged after looking at April. The size of the gain is modest, and these are two views of the same recordings.

**The agreed primary experiment failed.** The two-list union at a nominal 24 alerts/h missed the coverage goal on both detectors. It also lost total finds on the short list. Conservative splitting raised agreement with annotated trill boxes, yet often split a continuous artificial sound. The old fallback added just one net match on each detector after splitting. I would not promote either event layer.

| Decision | Finding | Recommendation |
|---|---|---|
| Short review | The exploratory switch improved both subtypes, isolation and one-to-one matches on both detectors. | Use it as the next research queue. Keep context-only as the comparator. |
| Broad review | Transferred switch at 28/h found >90% of each subtype in both pools. Actual alert reductions versus context were −0.12% and +1.97%. | No claim of 10% savings. |
| Counting | At 3,452 events even the best conservative result matched only 205 of 240 trills on either detector. | Preserve parent IDs. Treat child timestamps as experimental. |
| Fingerprint encoder | Ordered bins help relative to scrambled order in isolation. The advantage largely vanishes alongside the physical features. | Defer the large paired encoder and species-discovery extension. |
| Field goal | No new deployment, no representative expert precision sample, and no joint >90% one-to-one recall per subtype and >80% verified precision. | No automatic species or abundance reporting. |

## 1. What was compared

The [agreed proposal](../20261212_acoustic_company/PROPOSAL.md) replaced a plan to train another encoder up front. [Protocol](PROTOCOL.md) and [numeric settings](spec.json) record the initial choices. The unit for listening is a **parent**, the strongest moving line and its grouped harmonic lines. Each **child** is a distinct reporting interval attached to a parent. A long parent can hold several marked gestures.

* **Matched** uses maximum-cardinality one-to-one assignment at temporal intersection-over-union (IoU) ≥0.30, with summed IoU breaking ties. Count the reference subtype. Also rematch at 0.50, with band IoU ≥0.10, and with correct subtype required.
* **Found** adds any reference where one selected contour crosses the marked frequency range, expanded by 150 Hz, at ≥20 of 40 uniformly spaced times. Padding creates no frequency evidence. Interior decoder gaps can be interpolated. A second result excludes interpolated-only frames. A time-only match can still be in the wrong band.
* **Isolated** means no other reference midpoint less than 10 seconds away in the file (88 calls). The earlier interval-gap test >30 seconds is separate (61). Annotations are incomplete. Unmatched detections are not verified errors. Reference F2 uses 5 × matches / (4 × references + alerts).
* **Cost** is actual alerts after numerical cutoff transfer, or a stated exact pooled list size. The listening-time proxy merges overlapping windows with one second of context on each side. It excludes navigation time.

The 150 April entries have 834 chirps and 240 trills, so strict >90% requires at least **751 and 217**. The zero-frame April 15 FLAC stays in the inventory with no exposure or detections. Removing 180 seconds from the first real file in each deployment leaves 123.21889 h of 123.31889 h and removes no annotation. The old 7,031-alert hybrid included 320 alerts there. Recomputing context after masking changes 32 and 27 retained feature rows. All new naming models use the same four rotations, two whole date groups to fit, one to calibrate and one to score. The [role map](spec.json) is checked against the verifier protocol.

## 2. Baseline, lineage and replay

| April input | Raw parents | Historically settled | What ran |
|---|---:|---:|---|
| Early `june_a` | 11,112 | 10,728 | Replay on all raw rows |
| Earlier `june_b` | 11,108 | 10,700 | Replay on all raw rows |
| Main `june_b2` | 11,066 | 10,661 | Same June-background weights with faint ridge extension |
| Repeat `april_b` | 8,790 | 8,529 | April-background model, same grown decoder |

I verified every April scan against the source clock and grouped tracks, including the lineage of all 932 and 3,647 wake-library rows. The April model used an earlier June-trained model’s April detections for both its library and background exclusions. The second pool tests front-end sensitivity on the same dates. The ear itself can have seen unlabelled background. The holdout applies to naming.

The saved [manifest](results/manifest.json) covers 794 real scan entries across all six inputs, including the two 99-recording June scans. Both new sign-scrambled scans ran on all 149 nonempty April recordings. A symlink previously redirected the main null to the older decoder. The other null was missing. We generated 1,232 and 1,170 eligible surrogate parents. At 246 surrogate detections, the corresponding confidence cuts selected 4,526 and 4,231 real parents. Sign scrambling destroys other coherent sources too. This measures accidental structure under the surrogate.

[Historical replay](results/replay.json) refit all six archived S and C score vectors exactly and regenerated the missing [April-model comparison](results/heard_april_b.json). For example, the published main context ranking at 3,452 matched 758/188 and found 775/225. Historical replay keeps gross exposure, original settling order, three-group training and global weight normalization. Audit sizes 2,467 and 3,453 are separate from the historical 2,466 and 3,452 sweeps. The old padded queue independently recounted 595/132 at 1,233. Absolute counts from those different recipes do not measure the effect of a single change.

**June remained closed.** The archived score vector and subtype decisions reproduce exactly, with 923 selections at −2.6027089115259328. The published June exam reported 108/123 and 49/63 matched, 115/123 and 61/63 found. No new June labels entered fitting or comparison. The newer source tree changed seven Python files during the study. [Frozen sources](frozen_sources.py) recovers the original 33 files by hash for reproducibility and leaves live code and weights intact.

[Main replay](results/heard_june_b2.json) · [PU ablation](results/pu_ablation.json) · [CLI parity](results/cli/parity.json) · [Main null](results/null/june_b2.json) · [Repeat null](results/null/april_b.json)

## 3. Review ranking

**S** measures only the detected contour, with 32 features including pitch, duration, shape, harmonics, phase steadiness, amplitude and voice odds. **C** adds ten measurements of neighboring sounds, including counts, similarity, gaps and rhythm. **G** takes the union of S and C to the largest common depth fitting the calibration workload, including ties. **R** is the later predicted-subtype switch. Its two lists use a common depth, but a parent is eligible only through the route selected by a fit-only classifier. A local predicted trill uses S, a predicted chirp uses C. Reverse routing is a negative control. The local classifier never sees the reference type of the query.

A positive label covers at least half of a track inside a slackened target box. Rows with conflicting dispositions are masked (49 main, 52 repeat). Unlabelled rows receive positive and negative shares from an inner cross-fit. Every positive weight and marking rate is computed inside the relevant training subset. Six models, 250 iterations each, are used per primary fit. New fits disable automatic early stopping to keep the budget equal. The estimated context marking rate varies from .265 to .778 on the main detector and .244 to .821 on the repeat. The constant-marking assumption is doubtful. At 1,233, removing the PU step gained 13 finds on the main context fit and lost 15 on the repeat. Treat this correction as empirical.

### Fixed short list

Counts in pairs are chirps / trills. The rank is pooled by calibration tail rate, with a deterministic tie break. No quota is imposed per file.

| Strategy, 1,233 alerts | Main found | Main isolated | Main matched | Repeat found | Repeat isolated | Repeat matched |
|---|---:|---:|---:|---:|---:|---:|
| Local S | 552 / 157 | 53 | 541 / 133 | 553 / 162 | 50 | 543 / 139 |
| Context C | 578 / 148 | 37 | 569 / 129 | 603 / 149 | 33 | 594 / 131 |
| Union G | 559 / 155 | 51 | 550 / 134 | 588 / 155 | 48 | 579 / 134 |
| **Switch R** | **581 / 158** | **46** | **570 / 135** | **604 / 156** | **44** | **595 / 135** |
| Reverse switch | 549 / 146 | 44 | 540 / 128 | 551 / 151 | 40 | 542 / 133 |

G clears the isolation floors of 45 and 42 but loses 12 and 9 total finds. Excluding April 11 while holding the selected rows fixed reverses both comparisons. With the two opening windows included, G gains 13 and 6 over C on this short list. Exposure policy changes the answer.

The rationale for R was the displaced-context test. Moving neighbors by 37% of the file with the query fixed lost 73 and 76 chirps while gaining 21 and 28 trills. This suggested that the value of proximity varies by call type. R restores more than half the isolation gap to S and preserves C’s total finds. Leaving any one date out with selections fixed gives total-find gains of +3 to +15 main and +1 to +12 repeat. One-to-one gains are smaller, +7 and +5. The main listening-time proxy increases from 1,718 to 1,795 seconds, and the repeat from 1,670 to 1,721. These gains are for equal row cost.

### Transferred broad lists

| Strategy | Main alerts | Main found | Isolated | Repeat alerts | Repeat found | Isolated |
|---|---:|---:|---:|---:|---:|---:|
| C at 24/h | 2,754 | 749 / 207 | 66 | 2,722 | 749 / 206 | 64 |
| S at 24/h | 2,811 | 732 / 217 | 77 | 2,735 | 731 / 210 | 75 |
| G at 24/h | 2,771 | 740 / 211 | 72 | 2,760 | 753 / 209 | 73 |
| R at 24/h | 2,730 | 752 / 216 | 76 | 2,701 | 751 / 211 | 70 |
| C at 28/h | 3,236 | 765 / 214 | 74 | 3,204 | 764 / 214 | 68 |
| G at 28/h | 3,243 | 760 / 220 | 79 | 3,190 | 761 / 217 | 76 |
| **R at 28/h** | **3,240** | **767 / 221** | **78** | **3,141** | **765 / 221** | **75** |

G at 24/h saves 14.4% and 13.9% of the rows, but misses the subtype goal. R at 24/h misses by one and six trills. Even C at 28/h missed by three on each detector. Matching the observed coverage at 10% lower cost remains unproved. The exact 3,452-row C list reaches 770/217 and 765/219. Transferred cuts and pooled quotas are different decisions.

At R28 the main detector found 92.0% of chirps and 92.1% of trills. It matched **751/183** one-to-one, **743/176** with the band requirement, **673/145** at temporal .50 and **732/171** when requiring the correct subtype. The repeat matched **753/187**, **736/179**, **671/144** and **735/173**, respectively. Listening time rises from 4,149 to 4,456 seconds on main and 4,181 to 4,312 on repeat. The cuts still find only 35/47 and 34/47 high-frequency calls, 81/106 and 82/106 faint calls and 63/78 and 60/78 on April 9. For the separate 30-second isolation definition they find 53/61 and 50/61.

[Main ranks](results/rank/june_b2/summary.json) · [Repeat ranks](results/rank/april_b/summary.json) · [Main switch](results/routing/june_b2/summary.json) · [Repeat switch](results/routing/april_b/summary.json) · [Main date sensitivity](results/routing/june_b2/paired.json) · [Repeat date sensitivity](results/routing/april_b/paired.json)

## 4. Boundaries and counting

We demodulated all 19,856 raw grouped tracks along their measured frequency paths and compared the main line to nearby bands. The conservative split requires a supported trough and retains a piece covering at least 40% of the original span. It uses 16 ms outer padding and a 64 ms minimum span. Uniform cuts have exactly the same number of pieces per parent, separately for each trough policy. The core omits the faint extensions. Coverage never extends beyond observed child endpoints.

First we held parent choice fixed. For 3,452 C parents conservative splitting emitted 4,111 and 4,089 children, matching 770/204 and 769/206. To compare at equal event cost we recomputed the complex projections on 29,706 changed supports, excluded siblings from each child’s neighbors and refit the rankers. A check against 297 unchanged parents had maximum feature drift 0.000025.

| Policy | All-parent trill ceiling, main / repeat | Main matches at 3,452 | Repeat matches at 3,452 | Main / repeat trills at .50 |
|---|---:|---:|---:|---:|
| Detected core | 192 / 194 | 715 / 186 | 715 / 184 | 158 / 151 |
| Full grown | 193 / 196 | 754 / 182 | 753 / 184 | 147 / 144 |
| Padded | 193 / 196 | 762 / 182 | 760 / 184 | 143 / 142 |
| Troughs | 214 / 214 | 754 / 201 | 760 / 199 | 132 / 138 |
| Uniform, same trough count | 200 / 200 | 749 / 185 | 752 / 187 | 111 / 119 |
| Conservative | 215 / 218 | 759 / 205 | 763 / 205 | 142 / 145 |
| Uniform, same conservative count | 203 / 203 | 755 / 187 | 758 / 191 | 117 / 127 |

**The cuts help explain Raven boundaries, but fail the event gate.** The main conservative ceiling is still two trills short. At equal cost, 23 of 28 and 24 of 30 newly matched trills had already been found by the grown list. Parent chirp coverage fell from 770 to 758 and from 765 to 761. The tighter trill gain against grown was −5 and +1.

In the targeted blind comparison of 60 split parents, the reader preferred the trough position on 16 and the uniform position on 8. Both were plausible on 5, neither on 20 and 11 were unresolved. Only 3 displayed clear evidence of distinct gestures, 32 suggested continuity and 25 remained uncertain. Among 41 examples with multiple selected children, 27 suggested continuity. This is a targeted diagnosis, not a prevalence estimate.

[Ceilings](results/partition/june_b2/ceiling.json) · [Repeat ceilings](results/partition/april_b/ceiling.json) · [Main event comparison](results/events/june_b2/summary.json) · [Repeat event comparison](results/events/april_b/summary.json) · [Boundary reading](results/boundaries/results.json)

### Controlled fades and stops

Each of 400 pairs used identical recording background, carrier path, duration, pitch range and target energy. One retained an attenuated signal. The other contained a true silent interval and a phase reset. Challenges included nearby chirps, synthetic machinery, an independent overlapping band, deployment edges and busy natural audio. Edge recordings are proxies for handling and speech, not verified speech labels.

| Conservative policy on natural beds, 400 of each | Any side detected | Both sides | Two pieces | Split within 60 ms | Median split error |
|---|---:|---:|---:|---:|---:|
| Main, one continuous | 351 | 315 | 260 | 195 | 24.1 ms |
| Main, two gestures | 354 | 308 | 259 | 197 | 23.6 ms |
| Repeat, one continuous | 352 | 311 | 249 | 184 | 22.1 ms |
| Repeat, two gestures | 355 | 312 | 267 | 193 | 24.8 ms |

Separate sides require ≥30% of the injected side tracked within 175 Hz. The split diagnostic uses the best bracketing pair and reports misses unconditionally. Of the two-gesture examples, 141 and 133 lacked a split. Only 5 and 5 were classified as bridges without a separate pair. The grown decoder alone already splits 118 and 121 continuous cases. Uniform conservative cuts split 259 and 260 true pairs. Without a target, the grown decoder had 9 and 10 incidental hits but zero splits. Scrambling complete mixtures left 3–6 incidental hits per condition and zero splits. Intact targets on scrambled beds still showed 277/278 and 254/274 continuous/pair splits. There is no dependable stop-versus-fade signal in this rule.

A separate [phase diagnostic](DIAGNOSTICS.md) supplied the true trajectory and gap. With the exact trajectory, residual phase continuity had AUC .915. A fixed ±1 Hz error dropped it to .584 and half a 46.875 Hz detector bin to .499. Even the sign can reverse for a fixed offset over a long gap. In-gap coherent power had AUC .743 with the true path. These are oracle sensitivity checks on rendered signals with intentional phase resets. They do not identify animals.

[Stimuli](results/injections/stimuli.json) · [Trials](results/injections/trials.tsv.gz) · [Interventions](results/injections/summary.json) · [Phase oracle](results/injections/oracle.json)

### Old detector fallback

The primary ceiling justified testing the old trill route. We checked generator and verifier manifests, score hashes, training shards and whole-file roles. The upstream two-group models remain fixed. The extra classifier fits on the earlier independent overlay files from the calibration group. The reserved third of those dates supplies its own score calibration. No held file trained the overlay. Inner recording folds supplied PU shares. The thin overlay’s estimated marking rate ranges from .00064 to .1001, a warning about comparability.

At 6,166 rows we protected the first 2,464 slots, then one in four later slots went to a nonduplicate predicted trill. All 925 replacements were rematched against the full list. Main conservative matches changed from 784/214 to 779/220, repeat from 785/215 to 784/217. These pass the numerical .30 recall counts, with just **one extra match** on each detector and fewer parent finds. Requiring the band reduced the hybrid to 771/215 and 765/212. In the separate 260-panel main audit, the fallback changed the weighted clear estimate from 29.8% to 31.7%. The 50 added-box sample had 8 clear votes. Other tonal sounds and speech or handling accounted for 27. This is insufficient to justify a second pipeline for routine use.

[Main fallback](results/fallback/june_b2/conservative/summary.json) · [Repeat fallback](results/fallback/april_b/conservative/summary.json) · [Backup reading](results/audit_events/estimates.json)

## 5. Blind review and human evidence

The initial five comparisons used 1,122 distinct image readings, including 875 real parents. Without automatic credit near Raven marks the single reader rated 47.5% clear on G24 versus 41.3% on C28 in the corresponding draw. At 1,233 it was 66.9% on G versus 62.8% on C. Relative image clarity met the safeguard while recall and cost did not. Different probability samples give different estimates for the same incumbent. The pooled [diagnostic](results/audit/diagnostics.json) accounts for overlapping draws.

The switch warranted [a separate comparison with two readers](TWO_READERS.md). Their mean clear-vote difference was +0.57 and +0.75 percentage points at 1,233. It was +0.13 and +0.10 points at 28/h. They were far apart on absolute clarity. A later human check confirms that visible clarity can miss real calls. Keep **coverage, count agreement, visible shape and biological identity** distinct. The study required no new human labels.

## 6. Does an encoder earn a trial?

**Defer it.** The first blind sample revealed a recurrent flat family. Old atlas kind 2 contained 19 other-tonal judgments across eight files and two no-call judgments among 21 inspected members. The other tonal panels had a median pitch span of .096 octave versus .450 for clear targets. Bend rate alone ranked clear above other-tonal with weighted AUC .909. The tougher boundary was clear versus possible. The physical S model’s AUC there was .778, rising to .788 with ordered bins and .780 with permuted bins. These are retrospective image diagnostics.

The [decision probes](PILOT.md) compared eight time bins of pitch, derivative and seven log powers, permutations within each call, 24 fit-only mixture posteriors, and combinations. Each inner PU fit learned its own transforms. No embeddings from the older Perch pool were substituted.

| Features | Main matches at 1,233 | Repeat matches | Main found at 24/h | Repeat found at 24/h |
|---|---:|---:|---:|---:|
| Physical S | 674 | 682 | 732 / 217 | 731 / 210 |
| Ordered bins | 595 | 607 | 702 / 182 | 699 / 184 |
| Permuted bins | 537 | 586 | 648 / 175 | 686 / 180 |
| S plus ordered | 684 | 678 | 734 / 216 | 739 / 206 |
| S plus permuted | 676 | 677 | 726 / 209 | 739 / 205 |
| Context C | 698 | 725 | 749 / 207 | 749 / 206 |
| C plus ordered | 712 | 725 | 753 / 205 | 755 / 209 |
| C plus permuted | 711 | 722 | 752 / 206 | 749 / 206 |
| Atlas alone | 502 | 504 | 643 / 180 | 631 / 183 |

In the separate shrinkage classifier, ten marked examples per subtype averaged 521 and 482 matches with physical measurements, versus 382 and 388 with ordered bins. At 30 per type the physical measurements reached 569 and 568. The all-example figures were 618 and 632. These draws shared training examples and unknown-background samples. They address label efficiency after an ear has already heard the audio.

Order adds information, but little over the summary features on this task. The main bottlenecks are faint ambiguous events, annotation completeness and the convention for counting a fading line. No evidence here supports a large improvement from the proposed encoder. The neural paired-rendering trial, shuffled-pair network, new open-set atlas and dolphin transfer were conditional follow-ons and were not run.

[Main probes](results/pilot/june_b2/summary.json) · [Repeat probes](results/pilot/april_b/summary.json) · [Few examples, main](results/pilot/june_b2/few/summary.json) · [Few examples, repeat](results/pilot/april_b/few/summary.json)
