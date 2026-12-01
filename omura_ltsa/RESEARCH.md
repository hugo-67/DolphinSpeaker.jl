# Acoustic research: *Balaenoptera omurai* / Bryde's whale

Literature checked: **1 December 2026**. This is a curated, source-linked review of publications most relevant to *acoustic detection and LTSA*, **not a claim that every publication ever written on either whale has been retrieved**. Values are specific to populations, call types and measurement methods. Parentheses denote author-reported variability or approximate ranges, not guaranteed biological limits.

## 1. Correct the species ambiguity

- **Omura's whale**: *Balaenoptera omurai* (the scientific name specified in the task), formally described in 2003.
- **Bryde's whale complex**: commonly *Balaenoptera edeni* and *B. brydei*, and other historically confused taxa. **These are distinct from *B. omurai*.** Their vocal repertoires should **not** be combined into one classifier without separate labels.

The code defaults to Omura's song variants. Bryde's profiles are optional and clearly labeled.

## 2. Published Omura's acoustic signatures

| Region/type | Reported relevant bandwidth | Peak frequency | Call / phrase duration | Rhythmic repetition / inter-call interval | Evidence |
|---|---:|---:|---:|---:|---|
| NW Madagascar, amplitude-modulated pulsative song | **15–50 Hz** | ~36.1 Hz (population mean in 2024 comparison) | **9.2 ± 0.92 s** | **134.4–176.8 s**; rhythmically for hours | Cerchio et al. 2015; Browne et al. 2024 |
| NW Australian earlier surveys | **20–60 Hz** | — | **12–15 s** | **160–210 s** | Browne et al. 2024 synthesis |
| Northern Australian **doublet** (most common) | **17–50 Hz** | **25.5 Hz** | **~15 s** | Repeated in song sequences | Browne et al. 2025 |
| Lower-latitude NW Australian **singlet** | **13–72 Hz** | **26.6 Hz** | **~8 s** | Rhythmic song pattern | Browne et al. 2025 |
| Chagos / Diego Garcia Croak (attribution by acoustic resemblance, not verified by visual sighting in every study) | **17–50 Hz** | — | **13.1 ± 0.6 s** | **186 ± 18 s** | Sousa & Harris 2015; Cerchio et al. 2019; Browne et al. 2024 |
| Equatorial Atlantic, São Pedro and São Paulo (acoustic attribution) | **20–47 Hz** | — | **10.42 ± 1.16 s** | **172.18 ± 32.5 s** | Moreira et al. 2020; Browne et al. 2024 |

**Shared morphology:** low-frequency, amplitude-modulated, pulsative (rumbling) first unit; Australia's doublet frequently has a more tonal second unit. Calling may continue for long periods, multiple animals can overlap (chorus), and repeating bout timing is more diagnostic than a single bright frequency band. The male-breeding-display interpretation is plausible, not independently proven for every individual. Recent work finds marked geographic and seasonal variation; 2026 Australian study reports doublets more than 98% of song units at one Timor Sea comparison. [2015 original](https://doi.org/10.1098/rsos.150301); [2024 review](https://doi.org/10.3390/ani14202944); [2025 song structure](https://doi.org/10.1121/10.0037187); [2026 temporal study](https://doi.org/10.1007/s40857-026-00390-6).

## 3. Bryde's-whale signatures — *separate species*

| Call/population | Relevant frequencies | Reported duration | Attribution/interpretation |
|---|---|---|---|
| **Be3**, eastern/central Pacific | Overall approximately **10–200 Hz**; prominent low-frequency peak **25.6–33 Hz** | ~**1.7 s**; historical range about 1–4 s | Described from visually associated Bryde's calls; regional variations. Often starts with a broadband impulse followed by near-25 Hz tonal/downswept sound. |
| **BeSA1**, South Africa | Peak **41.8 Hz**, observed peak range 35.2–74 Hz | Mean **0.34 s**, range **0.13–2.5 s** | Regional burst-tonal call (regional populations and repertoires differ). |
| **Mariana putative 500 Hz call** | Reported median frequencies **473–554 Hz** | Median **0.596 s** | NOAA 2023 suggests Bryde's whale but **source attribution unverified**. Do not count it as a confirmed Bryde's detection. |

References: [Oleson et al. 2003 original Bryde's calls](https://digitalcommons.unl.edu/usdeptcommercepub/298/); [2024 North Pacific Be3 study](https://doi.org/10.3389/fmars.2024.1305505); [2025 South African call study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12361640/); [2023 NOAA hypothetical Mariana call](https://www.fisheries.noaa.gov/resource/peer-reviewed-research/unknown-nocturnal-call-type-mariana-archipelago). Beware that sound recording devices with a 50 Hz high-pass filter may attenuate the Be3 fundamental substantially; instruments, not just algorithms, affect observable bandwidth.

These shorter signals require different STFT time resolution from Omura's 9–15 s vocalizations; hence separate profiles and recommended command lines.

## 4. Suggested LTSA configurations, grounded in call physics

The script **first** accurately resamples to **2,000 samples/s**. This preserves signals up to a 1,000 Hz Nyquist limit (subject to anti-alias roll-off), amply above Omura's 13–72 Hz and enough for the hypothesized 500 Hz call. It *discards* everything above 1,000 Hz, so retain original audio for broader ecological analyses.

| Named code profile | Scoring band | Reference/noise control | Candidate duration to look for | Initial STFT / LTSA |
|---|---|---|---|---|
| `omura_madagascar` | 15–50 Hz | 85–130 Hz | 6–14 s | 8192 FFT, 2048 hop, 5 s bins |
| `omura_australia_doublet` | 17–55 Hz | 90–140 Hz | 10–20 s | 8192 FFT, 2048 hop, 5 s bins |
| `omura_australia_singlet` | 13–72 Hz | 110–160 Hz | 5–12 s | 4096 FFT, 512 hop, 2 s bins |
| `omura_broad` | 13–72 Hz | 110–170 Hz | 5–20 s | 8192 FFT, 2048 hop, 5 s bins |
| `brydes_be3` | 18–45 Hz | 220–300 Hz | 0.8–4 s | 2048 FFT, 256 hop, 1 s bins |
| `brydes_south_africa` | 30–80 Hz | 160–260 Hz | 0.13–2.5 s | 1024–2048 FFT, short hop, 0.5–1 s bins |
| `brydes_mariana_hypothesis` | 450–580 Hz | 650–800 Hz | 0.3–1.2 s | 512 FFT, 64 hop, 0.25 s bins |

**These scoring/control bands and thresholds are our engineering choices**, derived from the literature but *not parameters validated by those authors*. Overlapping target bands do not automatically separate species. A stationary 25 Hz propeller tone may mimic a target frequency band. A 10-minute median compares a candidate against its local baseline; this is a screening convenience, not a matched filter or proven vocalization detector. The `duration_s` reference is printed in the profile listing and research guide; **the script does not require detected energy-burst duration to fall inside that interval**, deliberately avoiding false negatives from noisy/fragmentary calls. The recurrence flag is likewise heuristic.

**For scientifically robust Omura identification**, check spectrogram envelopes and repeated song phrases (often 2–3 minutes apart), and consider published matched-envelope/template detectors. Browne et al. 2024 describes: downsample to 250 Hz; fifth-order 5–100 Hz bandpass; envelope by Hilbert transform; 16.384 s windows shifted 1.636 s; normalized template fit; then adjacent-band noise verification (10–15 and 60–100 Hz versus 18–50 Hz). We do **not** claim to reproduce that detector here. See [their freely readable methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11506099/).

## 5. Recorder-specific constraints

| Device | What the cited studies establish | Consequence for 15–50 Hz calls |
|---|---|---|
| **SoundTrap 202** | Cerchio et al. 2015 report approximately **20 Hz–60 kHz ±3 dB**, 16-bit, 96 kHz sampled for their deployments. | Well-suited to much of Omura's low band, but 15–20 Hz response is **not guaranteed** by that stated passband. |
| **SoundTrap ST600** | 2026 independent HydroMoth comparison lists an approximately **20 Hz–20 kHz ±2 dB** response in its test configuration. | Good reference over 20–50 Hz, not necessarily calibrated at 13–20 Hz. Check your exact unit/gain/calibration. |
| **HydroMoth** | 2026 PLOS ONE study reports **no factory-specified frequency response**, and validates selected tones at **100, 200, 500, 1000 Hz**. Sensitivity is unit-specific; their 1 kHz offset test does not establish 15–50 Hz response. | **Critical uncertainty.** Verify low-frequency front-end / housing / firmware and underwater sensitivity experimentally. Failure to see a call does not imply whale absence. |

Sources: [Cerchio et al. (2015) recording methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC4632516/); [HydroMoth calibration (2026)](https://doi.org/10.1371/journal.pone.0352463).

Additionally, original recording metadata should record sampling rate, gain, hydrophone model, device response, depth, and actual start UTC if inference about abundance/spatial patterns is intended. This tool uses offsets from file start and does not interpret timestamps. Ship noise, waves, cable vibration, power-line frequencies, and other large whales are major confounders. No recording system can recover missing frequencies or dynamic range through software decimation.

## 6. Where to see or obtain genuine examples

1. **Curtin CMST public Omura's page**, spectrogram and linked [downloadable `LowFreqSplodge.wav`](https://cmst.curtin.edu.au/wp-content/uploads/sites/4/2017/06/t2809_171_49E7E99A_LowFreqSplodge.wav). The link is published by the research group; users should check original provenance, sample rate and permissions before using it to train models. [Source page](https://cmst.curtin.edu.au/research/marine-mammal-bioacoustics/omuras-whale/).
2. **Omura's Whale Project**: Madagascar examples in spectrogram figures including an 8–9 s call and 10-minute bouts with 170–180 s intervals. [Project's vocalizations page](https://www.omuraswhale.org/second-page).
3. **Cerchio et al. 2015, figure 7**: visual-confirmation context, the 15–50 Hz pulsative signal, and multiple simultaneous song sequences. [Full open-access paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4632516/).
4. **Browne et al. 2025**: singlet versus doublet examples for northern Australia; [open-access paper](https://doi.org/10.1121/10.0037187).
5. **Browne et al. 2024**: detector flow and spectral examples; [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11506099/).

Most published studies do **not** offer freely downloadable raw, time-stamped, hand-labeled full-archive audio. A page linking one demo WAV should not be mistaken for an openly distributed training corpus. Start by listening to an example sped up by 10–30× (the pitch is normally below human hearing); do not match speed-shifted frequencies against unspeeded originals.

## 7. Selected scientific bibliography (primary sources)

### Omura's: song, distribution, detection and measurement

1. **Cerchio et al. (2015).** *Omura's whales off northwest Madagascar: ecology, behaviour and conservation needs*. Royal Society Open Science 2, 150301. **Visual + acoustic association; baseline song.** [DOI 10.1098/rsos.150301](https://doi.org/10.1098/rsos.150301).
2. **Sousa & Harris (2015).** *Description and seasonal detection of two potential whale calls recorded in the Indian Ocean*. JASA 138, 1379–1388. **Chagos/Diego Garcia Croak; attribution revisited in later papers.** [JASA search DOI landing](https://pubmed.ncbi.nlm.nih.gov/?term=Sousa+Harris+2015+Description+and+seasonal+detection+two+potential+whale+calls).
3. **Cerchio, Yamada & Brownell (2019).** *Global distribution of Omura's whales and assessment of range-wide threats*. Frontiers in Marine Science 6, 67. **Compares Chagos song to Madagascar.** [DOI 10.3389/fmars.2019.00067](https://doi.org/10.3389/fmars.2019.00067).
4. **Madhusudhana, Murray & Erbe (2020).** *Automatic detectors for low-frequency vocalizations of Omura's whales: A performance comparison*. JASA 147, 3078–3090. **Directly relevant future detector benchmark.** [DOI 10.1121/10.0001108](https://doi.org/10.1121/10.0001108).
5. **Moreira et al. (2020).** *Occurrence of Omura's whale in the Equatorial Atlantic Ocean based on passive acoustic monitoring*. Journal of Mammalogy 101, 1727–1735. **Atlantic 20–47 Hz song.** [DOI 10.1093/jmammal/gyaa130](https://doi.org/10.1093/jmammal/gyaa130).
6. **Cerchio (2022).** *The Omura's Whale: Exploring the Enigma*. Chapter in *Ethology and Behavioral Ecology of Mysticetes*. **Contextual synthesis.** Listed in the bibliography of [Li et al. (2026)](https://doi.org/10.1111/mms.70154); publisher chapter URL not verified.
7. **Browne, Erbe & McCauley (2024).** *Distribution and Seasonality of the Omura's Whale in Australia Based on Passive Acoustic Recordings*. Animals 14, 2944. **Detailed detection methods; 41 locations.** [DOI 10.3390/ani14202944](https://doi.org/10.3390/ani14202944).
8. **Browne, Erbe & McCauley (2025).** *Omura's whale song features and structure in northern Australian waters*. JASA Express Letters 5, 071201. **Key 13–72 Hz singlet / 17–50 Hz doublet.** [DOI 10.1121/10.0037187](https://doi.org/10.1121/10.0037187).
9. **Gavrilov et al. (2025).** *Source levels of Western Australian Omura's whale sound*. JASA 157, 4196–4202. **Range/SNR planning.** [DOI 10.1121/10.0036847](https://doi.org/10.1121/10.0036847).
10. **Li et al. (2026).** *First Acoustic Evidence of Omura's Whale in the South China Sea*. Marine Mammal Science 42, e70154. **Most relevant regional evidence for SE Asian PAM.** [DOI 10.1111/mms.70154](https://doi.org/10.1111/mms.70154). Data reportedly available from corresponding author on request.
11. **Browne et al. (2026).** *Temporal Changes in Omura's Whale Song Off Northwest Australia: Investigating Diel, Lunar, and Seasonal Patterns*. Acoustics Australia. **Song temporal behavior.** [DOI 10.1007/s40857-026-00390-6](https://doi.org/10.1007/s40857-026-00390-6).
12. **Browne et al. (2026).** *Warm, Productive Waters Shape the Habitat of Vocalizing Omura's Whales in Northwest Australia*. Marine Mammal Science. **Habitat modeling and interpretation of song-only monitoring.** [DOI 10.1111/mms.70279](https://doi.org/10.1111/mms.70279).

### Bryde's acoustic background (do not mix with Omura's labels)

13. **Oleson et al. (2003).** *Low frequency calls of Bryde's whales*. **Original catalog of call types.** [University of Nebraska archive](https://digitalcommons.unl.edu/usdeptcommercepub/298/).
14. **Heimlich et al. (2005).** *Types, distribution and seasonal occurrence of sounds attributed to Bryde's whales recorded in the eastern tropical Pacific, 1999–2001*. [Publication search](https://pubmed.ncbi.nlm.nih.gov/?term=Heimlich+2005+Bryde+whale+sounds).
15. **2023 NOAA team.** *An unknown nocturnal call type in the Mariana Archipelago*. **500 Hz source only hypothesized.** [NOAA publication](https://www.fisheries.noaa.gov/resource/peer-reviewed-research/unknown-nocturnal-call-type-mariana-archipelago).
16. **2024 study.** *Swimming and acoustic calling behavior attributed to Bryde's whales in the central North Pacific*. **Be3 ~1.7 s and 10–200 Hz.** [DOI 10.3389/fmars.2024.1305505](https://doi.org/10.3389/fmars.2024.1305505).
17. **2025 study.** *Monthly and Diel Acoustic Occurrence of Four Baleen Whale Species in South African Waters*. **BeSA1 durations and peak frequency.** [Open-access study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12361640/).

### Recorder validation

18. **2026 PLOS ONE.** *HydroMoth as a tool for quantitative underwater SPL measurements in benthic ecological research*. **HydroMoth 100–1000 Hz comparisons; 15–50 Hz remains unvalidated.** [DOI 10.1371/journal.pone.0352463](https://doi.org/10.1371/journal.pone.0352463).

**Research limitation:** several studies characterize only acoustic *attribution* without concurrent whales at the recording site. Even closely matched low-frequency calls require confirmation in situ; no positive LTSA panel alone proves the animal species.
