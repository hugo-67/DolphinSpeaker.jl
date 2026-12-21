# Experiment history and assessment

## Timeline
| Date (2026) | Campaign | Main outcome |
|---|---|---|
| Nov 12–27 | Annotation-derived tonal presets | Engineering fixes; initial field validation absent |
| Nov 28–Dec 1 | Multiresolution tonal ridge | Better ranking; independent June failure |
| Dec 1 | Multiscale CNN | Strong proposal recall, severe specificity failure |
| Dec 2–3 | Acoustic/context reranking | Meaningful fixed-workload gains |
| Dec 3–4 | Two-view contour verifier | Better held-April F2; lower floor failed |
| Dec 9 | Owner-reviewed contours and labels | Subtype corrections, overall regression |
| Dec 10 | Assembly, nuisance morphology, fusion | Best tight-budget shortlist, no qualification |
| Dec 10–11 | DRASDIC, local feedback, OpenL3 | All failed qualification |

## 1. Tonal preset
Original annotation statistics (different corpus from the filtered April benchmark):
| Statistic | Chirp | Trill |
|---|---:|---:|
| Count | 957 | 311 |
| Median duration ms | 118 | 638 |
| P5–P95 duration ms | 69–196 | 164–2770 |
| Median peak kHz | 3.938 | 3.375 |
| P5–P95 peak kHz | 2.344–8.531 | 2.156–5.438 |
| Median drawn bandwidth kHz | 2.108 | 1.601 |

Frequency/duration/threshold tuning, FFT-bin bandwidth conversion, bandwidth-mask broadcasting and final-frame fixes were worthwhile. These statistics describe where calls occur, not their unique morphology. Keep implementation fixes; deprioritize threshold-only sweeps. [Preset documentation](../../../docs/hydromoth_dugong_tonal.md).

## 2. Multiresolution tonal ridge
[Campaign](../../tonal_ridge_20261128/REPORT.md). Follow supported frequency paths across frames; add waveform phase consistency, transient and continuity measurements, multiresolution features, decision-tree ensemble and native Julia implementation.

![Ridge schematic](figures/ridge.svg)

April original ridge score: 464 matches / 1,071 unmatched; context + local path: 668 / 1,084, 44% more matches at nearly equal unmatched burden. June review setting: recall 41.49%, precision 13.02%, unmatched/h 6.34; recall-first: 84.04%, 0.0669%, 2,871.31/h. Keep independent path evidence and efficient Julia implementation, not more threshold tuning.

## 3. Multiscale CNN
[Campaign](../../dugong_chirp_trill_20261201/JUNE_BENCHMARK.md). 48 kHz waveform, 512/2048 STFT windows, raw and adaptive background-relative spectra, 250 Hz–16 kHz, short/long heads, dilated temporal convolution, time-frequency regression, frequency-aware suppression, hard-negative mining.

```mermaid
flowchart TD
 A[48 kHz audio] --> B[512 FFT]
 A --> C[2048 FFT]
 B --> D[Multiscale CNN: raw and normalized spectra]
 C --> D
 D --> E[Short head]
 D --> F[Long dilated head]
 E --> G[Decode and suppress boxes]
 F --> G
```

April permissive proposals approached 98% recall for both types. June: 89.43% chirp recall, 92.06% trill recall, 168 matches and 163,854 unmatched. The problem is candidate discrimination, not just sensitivity.

## 4. Acoustic and context reranking
[Results](../../dugong_chirp_trill_20261201/precision_followup/CONTEXT_RESULTS.md). Frequency continuity, sideband energy, broadband interference, persistence and neighboring events. At 10/h: released mined CNN 152 matches, acoustic 330, real neighbors 345, shifted control 308. Released CNN uses separate archived proposal pool; the acoustic/context arms share a pool. Actual context matters, but +15 over acoustic alone is small and may displace isolated/high-frequency calls. Use as soft evidence.

## 5. Two-view contour verifier
[April results](../../dugong_contour_verifier_20261203/APRIL_RESULTS.md). Local detailed and wide contextual spectrograms, acoustic tabular features, optional weak traces, hard-negative mining and separate calibration. Held April F2 improved from CNN 0.1093 to selected verifier 0.3729. Selected 614 matches, 3,322 unmatched, 15.60% reference precision.

![Two-view verifier](figures/two_view.svg)

Lowering admission floor 0.075 to 0.05 increased proposals 839,159 to 2,201,620, joint oracle ceiling chirps 757 to 801 and trills 223 to 230, but F2 fell to 0.2771 and 10/h yield fell 285 to 162. More weak proposals overwhelmed verification.

## 6. Human review corrections
[Review comparison](../../dugong_contour_verifier_20261203/REVIEW_COMPARISON_20261209.md). 37 fit-eligible marks, six trill-to-chirp corrections. F2 0.3729 to 0.3363, matches 614 to 625, unmatched 3,322 to 4,371, precision 15.60% to 12.51%; 10/h matches 285 to 268, 50/h 677 to 701; corrected subtype successes 0/6 to 3/6. Of 1,049 extra unmatched, 975 were in recordings with no annotated targets. More positive supervision without adequate nuisance evidence can increase confusion; this is not evidence human annotation is useless.

## 7. Assembly and morphology
[Assembly](../../dugong_contour_verifier_20261203/assembly_20261210/REPORT.md), [nuisance ranking](../../dugong_contour_verifier_20261203/nuisance_rank_20261210/REPORT.md). Human review identified a 3.567 s trill with one 0.134 s alert and 19 other selected boxes containing marked contour points. Acoustic extent assembly raised 10/h matches 285 to 330 (original) and 268 to 311 (reviewed). At high recall removed only ~1,000 of >200,000 unmatched.

![Fragmentation schematic](figures/fragmentation.svg)

At 1,233 reviews: original verifier 285, extent 330, calibration-selected guarded fusion 337, morphology + direct geometry 384, prespecified advancement target 396. Tight-budget gain was real on April but insufficient; 50/h degraded, oracle eligibility for strict per-class recall fell, some confirmed water-noise examples ranked higher. Simple interleaving failed. Retain distinct shortlist and extent baselines.

## 8. DRASDIC and OpenL3
[Final decision](../../dugong_drasdic_20261210/REPORT.md). Five prompts per subtype; native and half-speed, separate calibration/held recordings. Full April 10/h: selected speed 19, ordinary speed 29, half speed 21, versus extent 330 and morphology 384. Chronological local feedback (41.67 h, 417 slots, 502 references): zero feedback 14, 3 real 18 vs phase-randomized 19, 5 real 20 vs randomized 21; 48 kHz OpenL3 heads 32, extent 141, morphology 175. No selective nuisance learning demonstrated. Stop these tested variants; not a proof all pretrained encoders fail.

## Overall
The research design is generally sound: held-date splits, independent June benchmark, full recordings, oracle ceilings, one-to-one matches, fixed-budget comparisons, negative controls and preserved failed experiments. The repeated strategy of proposing many boxes then adding another scorer is exhibiting diminishing returns. See [results](02_RESULTS.md) and [root causes](03_ROOT_CAUSES.md).
