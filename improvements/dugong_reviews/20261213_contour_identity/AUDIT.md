# Blind image reading protocol

Freeze the candidate IDs before sampling. Five separate April comparisons on the primary detector are planned. The first two are the original G24 vs C28 and G vs C at 1,233. Because G missed both prespecified gates, include S24 vs C28 and S vs C at 1,233. Inspect G28 vs C28 separately as exploratory because its coverage passed after seeing results at neighboring budgets. The second detector tests directional replication. Do not transfer any clear-fraction estimate between lists or ears.

For each comparison independently draw 50 gained, 50 lost and 100 shared detections. If a category is smaller, use all and move spare slots to shared, then gained, then lost. Within each category form cells by proximity to any Raven row (250 ms), priority group (deployment edge or possible speech, uncertain subtype, remainder) and score band. Use the better rank in the two queues. Short lists use a 500 rank boundary and broad lists use 1,233. Allocate one per nonempty cell then allocate the balance proportional to residual population by largest remainder. If there are too few slots, collapse score band then priority then proximity until inclusion is positive everywhere. Draw without replacement. Save the entire frame with selection probabilities. No proximity shortcut.

Include 25 additional hidden positive controls with a target mark and 35 hidden scrambled detections per comparison. Select scrambled controls from the correct decoder, matched to sampled detections in nearest log duration and pitch from its stronger half. Exclude real sample members from positive controls. Pool identical items across comparisons before shuffling, presenting each once so judgments are consistent. Never include controls in either population estimate. Keep a separate key for unlocking **after** the last image-only judgment. The reader is a single AI with general prior knowledge of these recordings, no per-panel identities. This is a morphology diagnostic, with no independent biological identification.

## Reader instructions

Judge the centered sound. The upper image shows a close-up, and the small lower image shows a wider context. A mound, arch or smooth sweep with convincing time-frequency continuity or a longer wavering tonal call, possibly with harmonically related lines, is evidence for a target-like sound. Use the following mutually exclusive codes.

| Code | Judgment |
|---|---|
| C | Clear target-like chirp or trill |
| P | Possible, faint or partial target-like contour |
| O | Other tonal source such as a fixed line or narrow ringing |
| H | Likely speech or handling, including changing dense harmonic stacks |
| N | No convincing call, impulsive or broadband only |
| U | Unresolved, including ambiguous simultaneous sources or poor display |

No score, annotation, recording, method or sample role appears. The target type is deliberately pooled. Uncertainty is an outcome, not a reason to discard a panel. Freeze answers before opening the key. A repeat audit requires a new version.

Compute Horvitz–Thompson proportions over the actual list sizes. For uncertainty use recording-block resampling with the same draws for both arms, preserving each sampled assignment and design weight. Rescale bootstrapped numerators by the corresponding bootstrapped weight total. Report the paired 5th to 95th percentiles conditional on the observed recordings and the sampled panels, plus a stratified finite-population sensitivity check. Require the clear-only lower change bound to exceed −5 percentage points. This cannot establish expert precision.

Separately inspect any changed event boundaries and duplication in linked panels, plus any backup boxes used to justify a change. Never credit the same parent as multiple verified biological calls on its appearance alone. The optional 24-panel diagnostic set and its targeted examples are outside estimation.
