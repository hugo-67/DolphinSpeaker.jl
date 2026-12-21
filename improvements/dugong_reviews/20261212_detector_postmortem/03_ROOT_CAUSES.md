# Root-cause analysis

## 1. Base-rate burden
Sparse target calls require extraordinary specificity; see [calculations](02_RESULTS.md). Incremental classifier gains cannot by themselves bridge orders of magnitude. Do not equate reference-unmatched with verified false positives.

## 2. Negative supervision is inadequately characterized
The positive corpus has detailed statistics but the actual nuisance population lacks equivalent systematic verification. Weakly labelled background is not a confirmed negative. Suspected categories include flow/water noise, broadband transients, diffuse noise, snapping shrimp, machinery/boat tones, other animals, recorder artifacts and mixtures. Only categories verified in individual cases should be called confirmed. Owner review of 12 selected alerts: eight genuine calls or parts, four non-target (two water, two diffuse). Not a representative prevalence estimate.

## 3. Box supervision versus acoustic structure
Identical bounding boxes can contain a curved ridge, broadband transient or diffuse energy. Weak trace supervision helps but still supports box-level scoring. A dense primary output might better encode component morphology, boundaries and overlapping signals.

![Identical boxes, different structures](figures/box_confusers.svg)

## 4. Duration/frequency overlap
Precision investigation: 202,372 unmatched boxes and 656 matches in 80–160 ms range; 171,411 unmatched and 661 matches in 2–4 kHz midpoint range. Tightening these ranges removes true calls along with nuisances. Do not infer the ranges are unique species cues.

## 5. Event identity and fragmentation
Long trills can be represented by many short boxes. Treat component detection, association (including harmonics), whole-call identification, and bout association as distinct tasks. Acoustic extent assembly helped, but unrestricted merging can combine separate calls. Use frequency continuity and modulation, not just proximity.

```mermaid
flowchart TD
 A[Acoustic components] --> B[Associate fragments and harmonics]
 B --> C[Whole call: boundaries and subtype]
 C --> D[Calling bout association]
```

## 6. Effective dataset diversity
Calls from the same sequence, animal or background are correlated. April 11 contains 326/834 chirps. Prioritize independent encounters, recorders, sites and acoustic conditions over more near-duplicate positives. Grouped splits already address part of this risk.

## 7. Reference incompleteness
Unmatched alerts may be real unannotated calls, fragments, duplicates, localization errors, ambiguous events or false alarms. A real chirp was reviewed in a file lacking original target annotations. Conversely, a blinded inspection of 24 randomly sampled unmatched CNN outputs found 22 without visible isolated contours, two possible and no clear isolated tonal contour. This supports real nuisance burden as well as incomplete ground truth, not a blanket correction factor.

## Assessment
Candidate localization is promising at permissive settings, not solved at practical workload. Specificity and transfer remain unresolved. Retain the strongest independent acoustic evidence, verifier and assembly; avoid another cycle of score tuning without new information. No confidence that the proposed research will necessarily meet final qualification. Assisted review is already useful; bout screening is plausible; reliable faint/overlapping/isolated event detection and generalization remain uncertain.
