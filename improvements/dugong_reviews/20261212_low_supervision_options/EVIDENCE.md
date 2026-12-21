# April probes, controls and reproducibility

I read the postmortem, handoff, quantitative and root-cause reviews, and the underlying CNN, verifier, owner-review, context, morphology and few-shot reports. The checkout was on dev2 at `a99f863`. Its two commits after the audited detector snapshot `8912c9a` added and merged the postmortem. The new computations below used the local April inventory, saved held-date queues, and real April waveform excerpts. I reproduced the 107 and 384 temporal matches of the 2/h and 10/h geometry queues from their exported identities. I did not retrain any detector, re-run June, or open a new evaluation set. The independent field performance of all proposed routes remains unknown.

![Window coverage and seed replay](results/april_diagnostics.png)

## Where automatic alerts locate calls

Each seed is one alert in the archived morphology–geometry queue at the given budget. No human chooses the seeds. The ± window is relative to its midpoint. Overlapping windows count once, and windows stop at recording boundaries. The target count uses the annotated event midpoint. All 150 inventory entries and all 123.31889 recorded hours are in the exposure denominator, including recordings without target labels. The shifted control moves the seed pattern by 37% of the duration within each file. It preserves file-level concentration. [Probe code](probe_context.py) · [By recording](results/context_by_recording.tsv) · [By date, totals and source hashes](results/context.json)

| Seed budget | Radius | Hours inside | Exposure | Chirps inside / 834 | Trills inside / 240 | Total inside | Total with shifted seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2/h | 10 s | 0.55 | 0.45% | 342 | 97 | 439 | 2 |
| 2/h | 30 s | 1.37 | 1.11% | 502 | 108 | 610 | 10 |
| 10/h | 10 s | 2.04 | 1.65% | 660 | 187 | 847 | 46 |
| 10/h | 30 s | 4.89 | 3.97% | 755 | 200 | 955 | 130 |

At 10/h, ±30 s, the shifted windows contained 94 chirps and 36 trills. The real windows left 79 chirps and 40 trills outside. There were 955 references inside 4.89 h and 119 in the other 118.43 h. Some windows are centered on the call being counted. Requiring a seed that was at least 350 ms clear of the annotated interval still put 725 chirps and 153 trills within range of a *separate* alert. Requiring an actual separate annotated target within 30 s gave 806/834 chirps and 179/240 trills. With a same-subtype neighbor the counts fell to 798 and 165. A hard rule requiring a second distinct annotated trill within 30 s would therefore be ill-suited to the recorded population. Some apparently isolated references may have unannotated neighbors.

The main pilot file `D1_080426/20260411_020000.flac` contributes 313 chirps and eight trills. Removing it left 450/521 chirp centers and 192/232 trill centers inside the real 10/h, ±30 s windows on 3.77% of the remaining exposure. Concentration persists, although the chirp fraction falls below 90%. Selection density, annotation effort and correlated bouts all affect these measurements. The global top-K budgets are retrospective review queues. Deployment needs disjoint calibration for a prospective cutoff or a separately specified batch quota.

## What a fixed-budget search actually recovers

This follow-up uses the **2/h seed list** and the existing **50/h pool**, with **10/h as the output budget**. The geometry experiment above also inspected neighborhoods of the 10/h seed list. Those different seed budgets answer different questions. Here, all 247 automatic seeds stay in the output. Up to 493 further slots go to candidates near a distinct seed, and the remaining slots are filled by global archive rank. The 493 are half of the 986 non-seed slots. Every arm outputs exactly 1,233 unique detections. The retained 50/h pool has 6,166 entries, of which 1,176 non-seeds were near a real distinct seed and 131 near a shifted seed. No Raven information enters list construction.

For the acoustic arms, each automatic box supplies a 24 × 48 spectrogram patch aligned to its duration and frequency center, normalized against flanking audio and broadband level. Score a candidate by its best eligible seed's nonnegative patch cosine similarity times a smooth penalty for frequency and duration differences. In the acoustic sham, keep the true anchor's time and geometry but substitute the patch of the closest other-recording seed in frequency and duration with the same estimated subtype. Donors may be reused. This deterministic swap tests one specific form of encounter dependence. It cannot rule out every form of acoustic context. [Replay code](replay_seed_search.py) · [Per-date counts and subtype-correct matches](results/seed_replay.json) · [Every output identity](results/seed_replay_outputs.tsv) · [Sham donor keys](results/seed_replacements.tsv)

| Rule | Chirps | Trills | Time IoU ≥0.30 | Joint time–band | Time IoU ≥0.50 | Time ≥0.30 outside Apr 11 |
|---|---:|---:|---:|---:|---:|---:|
| Archived geometry, global rank | 270 | 114 | 384 | 378 | 335 | 248 |
| Local allocation, original rank | 270 | 114 | 384 | 378 | 335 | 248 |
| Shifted local allocation | 259 | 112 | 371 | 366 | 320 | 240 |
| Compare to actual local patch | 324 | 110 | 434 | 425 | 382 | 245 |
| Substitute other-recording patch | 323 | 110 | 433 | 428 | 383 | 243 |
| Local frequency and duration only, post hoc | 324 | 112 | **436** | 428 | 387 | 251 |

The unchanged and local-original-rank arms selected exactly the same candidate identities. The original shortlist had already assigned the reserved local slots. The real-patch arm exchanged 236 identities and gained 50 matches, but lost four trills. The swapped-patch arm did equally well to within one match. After inspecting those results, I added the no-patch control. It exchanged 235 identities and gave 436/1,233 reference precision (35.36%) and 436/1,074 pooled reference recall (40.60%). Of its net +52 versus the archive, +49 came on April 11, and the remaining seven dates contributed a net +3. It exceeded the numerical 396-match milestone on reused development data. The earlier prespecified campaign decision stands. The new rule has no prospective threshold or high-recall qualification.

As a date-level sensitivity check, removing one date at a time left the actual-patch gain anywhere from −3 to +56 matches, and the geometry-only gain anywhere from +3 to +58. These comparisons hold the selected queues fixed and remove that date's outputs and matches from each arm. They measure concentration on these eight dates. They are not confidence intervals for another deployment.

The joint matcher independently assigns one-to-one pairs subject to time IoU ≥0.30 and band IoU ≥0.10. The per-type columns count matched references by their true subtype, the historical convention. For example, the archived baseline assigned the correct predicted subtype to 361 of its 384 temporal matches. The time-only and joint totals differ, and type prediction errors remain relevant to ecological counts.

## Does the second harmonic identify the source?

I used original 48 kHz mono audio to measure 1,074 manual target boxes and 1,233 automatic review boxes. A smooth dynamic-programming path follows the strongest supported ridge inside each box. Its doubled frequency predicts a path wholly outside the fitting band, with space for decoy paths on both sides. All five paths use the same spectral measurement. I subtracted the median decoy response frame by frame. The time-reversal control reverses the predicted trajectory while keeping the comparison audio fixed. It preserves the path's frequency distribution. Broadband pulses or other real harmonic sources may still raise several scores. A predictor can track the wrong partial, miss an intermittent harmonic, or run above Nyquist. This measures the specific estimator and threshold. [Method before computation](PROBES.md) · [Code](probe_harmonics.py) · [Per-box measurements](results/harmonics_by_box.tsv) · [Cohort and group counts](results/harmonics.json)

| Cohort | Boxes | Eligible scores | At least +3 dB | Reversed path at least +3 dB |
|---|---:|---:|---:|---:|
| Manual chirp | 834 | 800 | 67 | 19 |
| Manual trill | 240 | 237 | 18 | 2 |
| Automatic box assigned to a reference in time and compatible in band | 371 | 368 | 47 | 10 |
| Other assigned time match | 13 | 12 | 1 | 0 |
| Unmatched, overlaps or within 250 ms of a target | 411 | 400 | 79 | 9 |
| Unmatched, more than 250 ms from every target interval | 438 | 385 | 74 | 14 |

Target trajectories predicted external-band energy more often than reversed trajectories. So did distant unmatched alerts. The latter category includes unknown calls, other tonal sources and genuine noise. Calling all 74 supported distant alerts false positives would be unjustified. The 371 count classifies *already assigned temporal pairs*. The separate joint rematching in the replay found 378 and has a different definition.

For a tougher comparison, pair a jointly compatible time match and a distant unmatched alert from the same recording, within a factor of 1.5 in duration and 1.25 in center frequency. Optimize the pairing without replacement and without using the score. Of 74 pairs, 73 had eligible scores on both sides. The matched alert scored higher in **44/73** with median difference **+0.62 dB**. The chirp and trill comparisons were 25/36 and 19/37. Only ten recordings contributed, no pair came from group A, and group B's eligible pairs came from one file. A score difference of this size on that sample does not establish rare-false-alarm discrimination. [All matched pairs](results/harmonics_pairs.tsv)

## Reproduction and artifact use

Run from this folder in the original checkout. The code reads the saved verifier inventory and annotations plus the archived morphology–geometry review queues under `../../dugong_contour_verifier_20261203/artifacts/`. The waveform probes use the original April FLAC files through the repository's established audio root. The scripts accept `--audio-root` where applicable. Dependencies include NumPy, SciPy, SoundFile, Numba, Matplotlib and the local detector's scoring dependencies. Output files are small, and the numeric counts and case tables can be inspected without access to raw audio.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/dugong-probe-numba MPLCONFIGDIR=/tmp/dugong-probe-mpl
python probe_context.py
python probe_harmonics.py
python replay_seed_search.py
python plot_summary.py
python show_pair.py
```

The probes record inventory, annotation and queue digests. They check row counts, the 107 and 384 archive matches, nesting of the 2/10/50 queues, and reproduction of the original 10/h identities. Waveform readers check sample rate, channel count and frame counts where used in the probes. The constructed audio example has its own provenance. Its middle minus first waveform equals the added stem before playback quantization. Only the reviewed nuisance box has a confirmed verdict within the recipient. Material around it can contain other sources. The example uses detector-selected owner cases to illustrate an intervention and supplies no validation labels.
