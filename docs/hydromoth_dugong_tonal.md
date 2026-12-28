# HydroMoth dugong chirp / trill tonal detector preset

> **To find dugong calls, use the newer detector instead:** [USAGE.md](../improvements/dugong_reviews/20261212_signal_machine/USAGE.md)
> of `find_calls2.py` (December 2026). In June it found 93% of the marked chirps and 95% of the trills in 735 entries. The
> preset below is the first tone detector, from November, and finds far less. All dugong work is listed in the
> [research map](dugong_research_map.md).

`set_device__hydromoth_dugong` configures candidate tonal-frame detection
for **chirps and trills** in HydroMoth audio. Whistles are **not a target**
of this revision. Frequency filtering alone cannot exclude all whistles
because their frequency ranges overlap; this is not a call-type classifier.

This is a follow-up to the broad 800–16,000 Hz / 20 ms / +5 dB preset.
The revised default focuses on the annotated chirp/trill frequency region,
uses 10 ms frames for short chirps, and reinstates a correctly scaled
frequency-width filter to reject broad-band background frames.

## Usage

```julia
using DolphinSpeaker

# A single pass for chirps and trills (balanced false-alarm control).
set_device__hydromoth_dugong()

# To favor short chirps:
set_device__hydromoth_dugong(call_type=:chirp)

# To favor the lower-frequency, longer trills:
set_device__hydromoth_dugong(call_type=:trill)

# If recall is more important than false alarms:
set_device__hydromoth_dugong(call_type=:trill, sensitivity=:high_recall)

# Then call the existing tonal detection pipeline:
# DolphinSpeaker.detect_tonal("/path/to/recording.WAV", "/path/to/results")
```

Configuration globals are applied to subsequent detector calls. An explicit
keyword parameter in `detect_tonal` overrides the corresponding global.
The original `set_device__hydromoth()` remains unchanged.

## Proposed parameter sets

| Parameter | Chirp + trill (default) | Chirp | Trill |
|---|---:|---:|---:|
| `tonal_band_pass` (Hz) | 1,200–10,500 | 1,200–10,500 | 1,200–6,500 |
| `nfft_inS` | 0.010 s | 0.010 s | 0.020 s |
| FFT frequency resolution at 48 kHz | ~100 Hz | ~100 Hz | ~50 Hz |
| `tonal_threshold_median` balanced | +7 dB | +7 dB | +7 dB |
| `freq_width_db` | 6 dB | 6 dB | 6 dB |
| `freq_maxbandwidth` balanced | 3,000 Hz | 2,500 Hz | 2,000 Hz |
| `percent_quiet` | 0.05 | 0.05 | 0.05 |
| `threshold_tonal` | `nothing` | `nothing` | `nothing` |

Set `sensitivity=:high_recall` in any profile to use +4 dB above the
median frame score and `freq_maxbandwidth=Inf` (bandwidth veto disabled).
This will usually produce more candidates, including more false positives.
The default is `:balanced`.

## Evidence from manually drawn Raven selections

The three Raven tables contain 957 annotated chirps and 311 trills,
for 1,268 primary calls of the two current target types.

| Annotation statistic | Chirp (n=957) | Trill (n=311) |
|---|---:|---:|
| Duration median | 0.118 s | 0.638 s |
| Duration p05–p95 | 0.069–0.196 s | 0.164–2.770 s |
| Raven peak frequency median | 3.938 kHz | 3.375 kHz |
| Peak frequency p05–p95 | 2.344–8.531 kHz | 2.156–5.438 kHz |
| Drawn lower bound p05 | 1.269 kHz | 1.322 kHz |
| Drawn upper bound p95 | 9.402 kHz | 6.087 kHz |
| Drawn frequency width median | 2.108 kHz | 1.601 kHz |

Values are **Raven box metadata**, not measured instantaneous spectral
bandwidth, acoustic SNR, intra-trill pulse rates or validation results.
Some chirps are faint and trills can be shorter than 300 ms. Hard event-
duration gates would miss some genuine annotations. Long-duration trills
may require combining successive tonal frames downstream.

## Detector fixes in this branch

The old per-frame bandwidth test multiplied the number of bins by
`freqss[2]` (the absolute frequency of the second bin), which is not
the FFT-bin spacing. It also mixed a vector score with a transposed
bandwidth mask, potentially creating unintended broadcasting, and
unconditionally dropped the final detected frame. These are corrected.
A short-recording edge case in the quiet-frame baseline now uses at least
one frame instead of the entire recording. The frequency-bin indexing is
one-based and clipped at Nyquist. Returned sample indices are also
one-based for downstream array indexing.

Even with these mechanical fixes, this is an **unvalidated candidate
detector preset**. The provided Raven labels contain no matching raw WAV
samples, so no true precision, recall, false-positive rate, or optimal
threshold can be inferred. Verify on held-out labeled HydroMoth WAVs,
especially faint chirps, overlapping chirp/trill morphologies and
background sounds. Compare per-event recall and false positives/hour.

For the default 10,500 Hz upper edge, use at least a 24 kHz sampling
rate (48 kHz is a useful target). A lower sample rate causes the detector
to clip the band at Nyquist; a lower band edge above Nyquist raises an
error. `window_tonal` is set for consistency but `nfft_inS` actually
controls the spectrogram window in the current implementation.

## Tests

```bash
julia --project=. test/test_hydromoth_dugong_preset.jl
```

The test covers profile switching, invalid options, one-channel synthetic
chirp and trill signals, score/mask shapes and zero-detection behavior.
Synthetic tests are only software regression checks, not field validation.

## Experimental ridge backend

The April-trained native Julia ridge detector is an opt-in review aid.
The ordinary `detect_impulseNtonal` call continues to use the legacy preset.
The ridge model tracks time-frequency paths at two STFT resolutions and scores
acoustic support, interference and local context. Its score ranks proposed
events. The packaged model uses 1.2–10.5 kHz and runs with the project's
Julia dependencies and FFmpeg. It needs no Python, training data or feature
cache.

```julia
using DolphinSpeaker

path = "/path/to/recording.flac"
out = "/path/to/results"

review = DolphinSpeaker.detect_impulseNtonal(
    path, out; tonal_method=:ridge, tonal_only=true, ridge_operating_point=:review,
)

recall_first = DolphinSpeaker.detect_impulseNtonal(
    path, out; tonal_method=:ridge, tonal_only=true, ridge_operating_point=:recall_first,
)

DolphinSpeaker.set_device__hydromoth_dugong()
combined = DolphinSpeaker.detect_impulseNtonal(
    path, out; tonal_method=:ridge, ridge_trace=true,
)
```

The review point uses a score cutoff of **3.5** and recall-first uses **−1.5**.
Both presets are marked on the [independent June ROC and FROC](../improvements/tonal_ridge_20261128/JUNE_FINAL_TEST.md#ridge-roc-and-froc-for-chirps-and-trills).
`ridge_score_threshold` supports an explicit override in the same score units.
Pick a different result directory for independent runs with different audio
versions or impulse settings. Ridge filenames identify the model digest,
cutoff, effective channel selection and reference, trace flag, and
whether the call used the combined pipeline. The combined call uses the
existing impulse, train and boat branches. Its auxiliary files live in
a settings-specific directory.

The archived legacy comparison records interval decisions for each tested preset. A
candidate ROC requires scored proposals.

For multichannel recordings, `rx_vect` enables physical channel numbers
through its columns. A column containing NaN excludes that channel. Ridge
reads every enabled channel present in the input. If the requested
`ref_channel` is unavailable or excluded, the first enabled channel
serves as the reference. The default impulse and boat branches also
use that effective reference in a combined ridge call. With
`rx_vect=nothing`, the valid `ref_channel` selects the only analyzed
channel. A present signal with no available enabled receiver causes an
argument error. The filename streamer uses the first audio stream and
keeps its original channel numbering.

Use `tonal_only=true` to decode a filename in blocks for long recordings.
Its output contains the usual `res_tonalsegment` bounds and count plus
`res_tonal.events` with times in seconds, observed frequency bounds, a
score and support measures. Set `ridge_trace=true` to add sparse
time-frequency points with support flags. `train_start` and `train_end`
remain one-based sample indices. With `res_dir=nothing`, a tonal-only
call returns the result in memory. The full combined pipeline still
materializes audio for the existing impulse and boat routines.

On 82.17 hours of independent June audio, the review point achieved
41.49% recall and 13.02% Raven-relative raw precision. The recall-first
point achieved 84.04% recall and 0.0669% raw precision. Both missed the
>90% recall and >80% precision targets. Raven left many hours without
annotations, and the visual audit found both tonal fragments and
transient clutter among unmatched proposals. [June test and limitations](../improvements/tonal_ridge_20261128/JUNE_FINAL_TEST.md)
