# Can the recording teach us its own categories?

## An unlabelled dictionary

A source may produce different sounds in one episode. For independent background events, the chance of encountering word B near word A should be close to the chance of finding B in a displaced interval of the same recording. A shared change in source activity can create an excess. Other causes include a change in sea state or a moving vessel. I tested how much could be learned from this excess alone.

The front end measured every 100 ms on the original 48 kHz mono clock. It used 10 ms Hann windows, half-overlap, a 30 s block spectrum and a simultaneous broadband reference. It retained the most pronounced local motion, the stability of phase advance, 12 band summaries and a small spectrogram centered on the strongest frequency. Persistent tones can disappear into the block reference and the single-peak sketch can miss simultaneous sources. [Extraction](listen.py) · [Exposure and array digests](results/exposure.json)

Each rotation learned 256 acoustic words using only two date groups. It oversampled strong and broadband tiles, counted both directions of word pairs at lags of 0.5, 0.8, 1.3, 2, 3.2 and 5 s, and took a smoothed log ratio against the same partners shifted ±90 s within the file. Spectral clustering of the positive excess produced 12 candidate communities. No annotations entered this stage. IDs are local to each rotation. The [atlas](results/atlas.tsv) gives a representative held example closest to each observed word center, its time in tenths of a second and the fit-side naming weights. [Fit and controls](company.py)

Over 4,439,480 tiles, the learned association favored the true partner over a displaced one on 50.57% of comparisons, counting a tie as half. Among salient tiles the figure was 51.24%, falling to 50.85% when both partners had to differ from the query word. The trials share tiles and recordings. Their number overstates the independent evidence. [Per-file scores](results/blind_pairs.json)

## Giving words names

The next stage used existing fit-side Raven boxes. It measured enrichment of each word in a class against its overall frequency. At each held mark, compare its center with eight moments from the same recording displaced by 45–300 s. For the company test, hold the query word fixed while changing its surroundings. The local classifier is a small supervised model trained on marked tiles and random unlabelled tiles. A randomly displaced time can itself contain another call.

| Held center | Marks | Word enrichment | Company alone | Local classifier |
|---|---:|---:|---:|---:|
| Chirp | 834 | 72.1% | 49.2% | 88.2% |
| Trill | 240 | 81.1% | 58.1% | 87.0% |
| Whistle | 34 | 69.3% | 50.7% | — |
| Harmonic | 118 | 65.0% | 55.0% | — |
| Pulse | 5 | 61.3% | 55.0% | — |

These percentages measure preference over unrelated times. They give little information about precision among convincing confusers. Harmonics can belong to the same call. Pulse marks are too sparse for a useful conclusion. [Raw rows](results/marked_centers.tsv) · [Results by group](results/naming.json)

## Few examples across three categories

Each trial drew one or five existing examples per category from fit groups, preferring different recordings. Classify an indicated time on held dates by the closest mean of the examples. The input supplies a center time only. In the line experiment a segment must intersect the center within 50 ms, and the original oscillator support resolves conflicts. A missing segment counts as a miss. Mean per-class recall gives each of 834 chirps, 240 trills and 34 whistles equal category weight. Chance under uniform guesses is about one third. The 64 draws measure sensitivity to the examples, conditional on the same recordings.

| Representation | One example each | Five examples each |
|---|---:|---:|
| Waveform tile and local context | 34.9% | 42.0% |
| Short-lag relationship representation | 38.6% | 43.1% |
| 48 learned physical contour clusters | 41.6% | 50.1% |
| Continuous physical features | 42.1% | 52.7% |
| Detected contour duration alone | **54.7%** | **64.3%** |

The 48 clusters per rotation were fitted on unlabelled line descriptors. The oscillator model has a synthetic prior for tonal sounds. It found a nearby line for 801 chirps, 230 trills and 33 whistles. This center-link test is easier than recovering whole events. Raw duration separated these label categories remarkably well, especially brief chirps. Only nine recordings supplied whistle labels. These findings favor a source-specific way of observing sound, followed by a check against simple baselines before investing in learned categories. [Tile scores](results/few_examples.json) · [Contour scores and confusion matrices](results/few_contours.json) · [All clusters](results/contour_catalog.tsv) · [Center associations](results/center_links.tsv)

## What company contributes on full recordings

The detector experiment used the archive's fixed mined-trace score for grouping. Every held model used different dates for fitting and scoring. Every third calibration recording within each date was reserved for threshold selection. On the remainder, an overlay learned from weak labels on all candidates. It could use local evidence, other detector alerts separated from the query by ≥350 ms and features of independently measured waveform tiles. The latter include both pure pair relationships and supervised local tile scores. The narrow pool had 838,019 held rows, the wide one 2,200,480. [Frozen comparisons](PROTOCOL.md) · [Features](context.py) · [Training counts and hashes](results/training.json)

| Narrow pool | Hits at 10/h | Hits at 50/h | Hits at 24,305 | Unmatched at strict recall in hindsight |
|---|---:|---:|---:|---:|
| Local model | 373 | 774 | 909 | 236,018 |
| Local and nearby alerts | 359 | 753 | 962 | 39,669 |
| Local and waveform company | 344 | 761 | 946 | 71,612 |
| Both sources of context | 384 | 737 | 953 | 30,073 |
| Both, displace only waveform context | 338 | 730 | 947 | 33,742 |
| Both, displace all context | 264 | 664 | 849 | 356,484 |

Changing the waveform context helped much less than changing the presence of neighboring detector alerts. The combined result at high recall was still above the 23,338 unmatched ceiling, and the narrow pool could not reach strict recall on every reserved partition. Excluding one date at a time moved its strict burden from 20,147 to 59,004 on the remaining exposure. Normalizing by the density of competitors in each recording further hurt the broad queue. [All arms](results/results.json) · [Background control](BACKGROUND.md) · [Date sensitivity](results/background/extent_both.json)

The main detector improvement came from the independent physical tracks, partitioning and complementary coverage. The simpler backup uses local acoustic scores and leaves the raw dictionary out. The dictionary remains available for exploratory clustering.
