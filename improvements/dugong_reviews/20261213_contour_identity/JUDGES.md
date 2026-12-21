# Reading the subtype-switch audit

The comparison uses all 1,009 numbered displays from [the four frozen draws](results/audit_route/freeze.json). Panels 750–1008 complete the last 11 sheets. The earlier union audit, backup audit and 60 boundary comparisons are separate, single-reader exercises. Do not mix them into the two-reader comparison.

## What the readers see

Each [contact sheet](results/audit_route/sheets/) has up to 25 panels in row-major order. The large spectrogram shows the centered event. The small strip supplies wider context. Neither the queue, recording name, reference status nor the source of the sound is visible. Both readers get the same JPEG bytes and the same six choices. The second reader gets an isolated copy of the sheets. It does not receive the first reader’s answers, predictions, sampling key or other results.

| Code | Meaning |
|---|---|
| C | Clear target-like chirp or trill |
| P | Faint, partial or otherwise possible target |
| O | Another tonal source, such as a steady line or ringing |
| H | Likely speech or handling |
| N | No convincing call |
| U | Unresolved, including competing sources or poor display |

A credible arch or sweep, a sustained wavering line or harmonically related moving lines support a clear vote. A vote identifies visible morphology only. It does not establish species or the number of animals.

## How to combine two readings

Freeze each answer file independently. Preserve both labels. Equal labels are agreement. Unequal labels stay disputed, including C versus P. A disagreement cannot be broken by a majority with two voters.

* **Exact agreement** requires the same one of the six labels. Also report clear versus everything else, Cohen’s kappa, and the full cross-table. Count each numbered panel once for agreement and show real and control strata separately.
* **Both clear** counts C/C. **Either clear** counts any C. The mean clear vote per panel is 1, ½ or 0. It is the average of the two readers’ clear fractions. None of these rules is ground truth. The both/either span quantifies the effect of resolving disagreements about C. It is not a confidence interval.
* The four comparisons reuse a few displays. For each draw count its 200 sampled real rows once at their original inverse inclusion probabilities. Use each list’s known denominator. Exclude all 25 annotated and 35 scrambled controls from estimates. No automatic Raven credits.
* Use the same 5,000 recording-block draws for both arms and both readers per comparison. Recompute each bootstrapped list as a ratio of weighted totals. Report the 5th and 95th percentiles of candidate minus incumbent. For the primary short list all 48 additions and all 48 losses are read, so there is no sampling uncertainty in that difference on this fixed corpus. Recording variation is a separate quantity.
* The earlier −5 percentage point safeguard remains a diagnostic for each reader. The two-reader summaries are additional descriptive checks. A new reader cannot turn the reused dates into an independent test.

## Human review

Open the local comparison page in a browser. For your own independent opinion, keep the votes and provenance hidden until you have read the image. Showing only disagreements changes the sample and gives away that readers disagree. Save your ratings with the export button. The exported JSON includes the sheet digest and never modifies either frozen input. Treat later adjudication as a versioned overlay. Do not train on these panels or use a targeted subset to estimate field precision.
