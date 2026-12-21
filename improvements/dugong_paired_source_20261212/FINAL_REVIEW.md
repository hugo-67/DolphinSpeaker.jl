# Dugong detection decision after paired-source learning

**Follow-up.** The [two-neighbor replay](../dugong_reviews/20261212_recall_tail/README.md) subsequently improved broad review yield while losing an isolated trill. It used a separate allocation of slots and different seed neighborhoods, outside the fourfold bound below. [Saved checkpoints and compact evidence](evidence/)

**Stop Option 1 at proposal scoring. Defer a full Option 2 detector.** The paired model learned to recover inserted waveforms, while its natural ranking worsened. A controlled encounter replay recovered more chirps at a fixed workload, but it displaced trills and missed both autonomous screening targets. The strongest reason to change direction is the number of trills that still require good local evidence outside encounter neighborhoods.

All results use April development data and existing annotations. The 150 entries cover 123.31889 hours and include one empty recording. There are 834 reference chirps and 240 trills. Counts below use distinct one-to-one temporal IoU ≥ .30 matches, labeled by the reference subtype. Unmatched selections include duplicates, interference and potentially unmarked calls. Field qualification requires independent continuous data with >90% recall per subtype and >80% verified pooled precision at one operating point.

## Option 1 on natural audio

Four whole-date rotations each separated two fit groups, a calibration group and a held group. Each ordinary and paired fit used the same initialization and 1,800 updates on the same examples. The paired loss asked the change in the correct output to reproduce a known insertion into an identical background while suppressing changes under nuisance controls. All arms below scored the same 839,159 proposals. [Experiment and loss details](REPORT.md) · [Frozen protocol](PROTOCOL.md)

| Ranker | Chirps / trills at transferred F2 | Unmatched | F2 | Matches at 10/h | Matches at 50/h |
|---|---:|---:|---:|---:|---:|
| Ordinary | 227 / 122 | 4,045 | .2008 | 135 | 426 |
| Paired | 204 / 102 | 4,197 | .1739 | 135 | 401 |
| Archived box verifier | 474 / 140 | 3,322 | .3729 | 288 | 720 |

On 384 matched interventions with distinct held donor and recipient files, median relative insertion error fell from .736 to .441, including a reduction from .810 to .566 under added pulses. Median response to sham additions rose from .676 to .773. The true biological source inside an estimated donor mask remains uncertain. Reproducing the exact digital addition can reward recovery of background structure carried by the mask. The sham and natural results are consistent with that failure mode, though they do not identify a unique cause. [Interventions](artifacts/diagnostics/held_interventions.json)

The paired rank traded two trills for two chirps at 10/h. At the transferred moderate-recall cutoff it found 472 chirps and 172 trills with 24,956 unmatched. The target was ≥473 and ≥140 with ≤1,344 unmatched. Both advancement routes failed. The implementation exports continuous chirp, trill and residual waveforms and can score candidate boxes. The experiment stopped before decoding new event boundaries from continuous waveforms. [Full metrics](artifacts/evaluation/results.json) · [Checkpoints](artifacts/fit/) · [File inference](REPRODUCE.md)

## How much opportunity survives a stronger baseline?

The paired model missed 732 clustered references, of which 560 had both a distinct nearby archived geometry alert and a joint-compatible proposal. The stronger saved acoustic extent detector missed 433 clustered references. **290 of those 433** met both conditions, including 167 outside April 11. Shifting the alerts by 37% of each file yielded 37. Just 3 of 28 isolated misses met both conditions. Here a cluster means another marked event within a 30 s interval gap. Joint matching requires temporal IoU ≥ .30 and frequency IoU ≥ .10.

Candidate competition limits the gain. Even the strong detector emitted 2,136 selections near those geometry alerts, of which 1,611 remained unmatched when the subset was rematched by itself. The ledger uses the historical 10/h geometry queue to locate missed events. The next experiment supplies its own seeds from disjoint calibration. [Independent recount](artifacts/parent_review/independent_recount.json) · [Detailed miss ledger](artifacts/evaluation/encounter_errors.json)

## Option 2 decision replay

I tested one fixed rule on the archived acoustic extent pool. Each rotation transferred a seed score cutoff targeting 10/h on its separate calibration group. It produced 1,443 held seeds in total. A different seed had to be within 30 s by midpoint with ≥350 ms between intervals. Qualifying neighbors received up to four times their original odds. The geometry variant reduced the boost with log frequency and duration differences. The control shifted seed times by 37% of the recording. All candidates could still compete for review. The [decision criteria](AUDIT_PROTOCOL.md) preceded this replay. A trained encounter model and dense conditional rescan remain untested.

| Extent rank | 2/h hits | 10/h chirps / trills | 10/h total | 50/h total | Moderate transfer chirps / trills | Unmatched at moderate |
|---|---:|---:|---:|---:|---:|---:|
| Original | 83 | 242 / 88 | 330 | 702 | 473 / 140 | 2,688 |
| Time alone | 81 | 270 / 78 | 348 | 734 | 496 / 135 | 2,661 |
| Time and geometry | 100 | 290 / 72 | 362 | 726 | 492 / 139 | 2,693 |
| Shifted time and geometry | 64 | 237 / 90 | 327 | 700 | 474 / 140 | 2,724 |

The geometry boost gained 32 matches in 1,233 slots and 24 in 6,166 slots. With April 11 removed from the fixed 10/h queues, the gain was still 24. Four dates gained, three lost and one tied. The shifted control lost three pooled matches. The evidence supports a useful temporal association on these recordings. The cost was 16 trills at 10/h, including a drop from 9 to 3 of 40 isolated trills. Isolated chirps also fell from 8 to 4 of 21. The rule failed the prespecified subtype requirement. The earlier morphology–geometry shortlist reached 384 in 1,233 slots on a different pool. [Replay results by date and setting](artifacts/parent_review/encounter_replay.json) · [Prior shortlist](../dugong_reviews/20261212_low_supervision_options/EVIDENCE.md)

No replay arm had a strict cutoff available across all calibration groups. Using held truth to choose a pooled cutoff in hindsight, the lowest unmatched counts reaching ≥751 chirps and ≥217 trills were 233,380 for original extent, 146,199 for time, 168,722 for geometry and 241,191 for shifted geometry. Even the best is over six times the research ceiling of 23,338. These are retrospective estimates of ranking headroom.

## What perfect local selection could buy

I calculated a post hoc lower bound to distinguish limitations of the chosen multiplier from limitations of the outside ranking. For these fixed extent boxes and seed neighborhoods, at most 716 chirps and **150 trills** have any time-compatible candidate inside support. The strict target therefore needs at least 35 chirps and 67 trills from outside.

Give an ideal selector every advantage inside support. Let it discard every unhelpful local alert, score each useful one at the maximum allowed boost, and choose a separate outside threshold for each held rotation using the answers. Outside scores retain their order. Allow one box to match multiple references and resolve ties favorably. For each combination of reference counts, count only outside alerts strictly above the cutoff with zero eligible reference. Those alerts must be unmatched. Minimize that count over all allocations of the required hits across rotations.

| Allowed change inside support | Lower bound at ≥473 / 140 | Lower bound at ≥751 / 217 |
|---|---:|---:|
| At most four times the original odds | 471 | **48,720** |
| Unlimited promotion | 0 | **8,286** |

The fourfold family cannot meet the strict burden goal on these inputs. The unlimited bound leaves that goal open. Neither lower bound rules out the moderate target. The bounds apply to the tested fixed neighborhoods, extent proposals and outside ordering. Changing the independent detector, finding new seeds or decoding new events changes the problem. [Bound calculation](context_bound.py) · [Per-rotation feasible counts and costs](artifacts/parent_review/context_bound.json)

**Research priority.** Test whether the all-hours detector can reject recurrent interference using other examples of the same noise from the recording. This reverses the role of context. Instead of rewarding proximity to a likely call, ask whether a candidate is predictable from background that repeats minutes away. Compare distant same-recording matches with frequency- and duration-matched examples from other recordings. Exclude the local encounter from retrieval and explicitly measure loss of true calls that also repeat. The existing boxes support a first test without new labels. Require lower unmatched burden at matched chirp and trill recall, including a separate count for isolated trills, before combining this with a calling-state model. This is an untested hypothesis.

## Independent verification and reproduction

- I verified the eight weight hashes, held file ancestry, all 150 held score arrays and the intervention medians. An independent assignment implementation reproduced 48 comparisons across two arms, six profiles and four time or joint criteria. Normal GPU file inference reproduced all decisions and subtypes on 2,538 proposals. The 13 s waveform sum agreed within 5.96 × 10⁻⁸. [Recount code](parent_audit.py) · [CLI verification](artifacts/verification/receipt.json)
- The original Raven exporter filled both subtype columns from the separator. I corrected the caller to retain the original generator subtype in `Estimated CNN Type`. This affected 1,758 of 4,503 paired F2 rows. I regenerated the calibration and held exports and verified 2,100 tables and 1,164,733 rows against the original CNN boxes and separator logits. Across overlapping profiles 312,496 rows required correction. All other exported fields, calibration thresholds, rank maps and scientific results agreed with the handoff. [Export check](artifacts/parent_review/export_verification.json) · [Original handoff](artifacts/worker_handoff/) · [Current hashes](artifacts/audit.json)

After the [experiment commands](REPRODUCE.md), run the following from this folder with the same environment. The handoff snapshot enables a field-by-field before-and-after comparison in addition to the raw prediction checks. Large artifacts are local and excluded from Git.

```bash
python -u parent_audit.py
python -u verify_exports.py
python -u encounter_replay.py
python -u context_bound.py
```
