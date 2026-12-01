# Omura's / Bryde's whale LTSA screening (SoundTrap + HydroMoth)

Standalone Python/`uv` tool for searching large recursive folders of PAM WAV/FLAC recordings. **The scientific name `Balaenoptera omurai` means Omura's whale, *not* Bryde's whale.** This tool prioritizes Omura's whale, while providing independent provisional Bryde's-whale screening profiles.

**Start with [RESEARCH.md](RESEARCH.md)** for measured call characteristics, annotated evidence, recorder constraints, and the bibliography. A scored time bin is only a *candidate for manual review*, not a confirmed detection or species identification.

## Setup (Linux / macOS / Windows)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), [FFmpeg/ffprobe](https://ffmpeg.org/download.html), and Python >=3.11. Ensure `ffmpeg` and `ffprobe` are on `PATH`. FFmpeg with `libsoxr` is preferred, but high-quality SWR is supported as a fallback.

```bash
cd omura_ltsa
uv sync
uv run python ltsa.py --help
uv run python -m unittest discover -s tests -v
```

The **only processing source file** is `ltsa.py` (with docstrings and profiling logic inside). The `tests/` folder is independent. `uv.lock` may be generated with `uv lock` for a reproducible dependency solve; CUDA is optional.

For NVIDIA GPU experiments (CUDA 12-compatible driver):

```bash
uv sync --extra gpu
```

GPU dependencies require a compatible driver and CUDA runtime. GPU acceleration affects FFT, **not** FFmpeg decoding, disk I/O or rendering. At just 2 kHz, many CPU workers processing different files often beat a single GPU; `--backend auto` benchmarks batched FFT and includes potential file-level CPU parallelism in its choice. Always verify actual end-to-end throughput on your recordings.

## Quick start

All commands recursively find `.wav`, `.flac`, `.aif`, `.aiff`, `.w64`, `.ogg`, `.mp3`, `.m4a` (case-insensitive); never read audio fully into RAM.

**Recommended broad Omura pass (four overlapping literature profiles):**

```bash
uv run python ltsa.py /path/to/SoundTrap /path/to/HydroMoth \
  --output /path/to/ltsa_results --backend auto
```

**Higher temporal resolution to inspect short Omura's singlets (suggested second pass):**

```bash
uv run python ltsa.py /path/to/recordings -o ./results_fine \
  --profile omura_australia_singlet --profile omura_madagascar \
  --nfft 4096 --hop 512 --time-bin 2 --fmax 140
```

**Bryde's whale Be3 (a different species and a much shorter ~1.7 s call):**

```bash
uv run python ltsa.py /path/to/recordings -o ./results_brydes \
  --profile brydes_be3 --nfft 2048 --hop 256 --time-bin 1 --fmax 350
```

**Unconfirmed 500 Hz Mariana call — exploratory, *not* a Bryde's identification:**

```bash
uv run python ltsa.py /path/to/recordings -o ./results_500hz \
  --profile brydes_mariana_hypothesis --nfft 512 --hop 64 \
  --time-bin 0.25 --fmax 850 --threshold-db 5
```

**Explicit CPU and controlled RAM:**

```bash
uv run python ltsa.py /path/to/recordings -o ./results_cpu \
  --backend cpu --workers 20 --memory-fraction 0.70 --worker-mb 512
```

**GPU experiment:**

```bash
uv run python ltsa.py /path/to/recordings -o ./results_gpu --backend gpu
```

## How it works

1. Identify audio streams and original sample rate/channels using `ffprobe`.
2. Pipe each file through FFmpeg's *proper low-pass, anti-aliased resampling* to **exactly 2000 Hz** (`libsoxr` at precision 28 if available). This operates for 44.1/48/96/192/384/500 kHz original PCM without creating giant intermediate files. **Inputs below 2000 Hz are rejected**; interpolation cannot recover lost information.
3. By default take channel 1 (`--channel first`). `--channel mix` averages the channels instead; do this only if simultaneous channels are suitable for downmixing, because phase cancellation is possible. Process independent hydrophones separately if appropriate.
4. Reuse overlapping Hann-window FFTs with correct one-sided power spectral density normalization, then average *linear* PSD across each LTSA bin before taking logarithms. Default FFT size 8192 at 2000 Hz gives **4.096 s window / 0.24414 Hz bin**; 2048-sample hop means **1.024 s between adjacent spectra**. Five seconds of spectra form each LTSA time column.
5. Compare energy in each species/call-type band with a 10-minute local median, discounting changes in a separate reference frequency band. Candidate score is relative dB contrast; use `--threshold-db` to trade recall for volume of manual review. Similar sources (ships, pumps, other whales, seismic noise) will be marked.
6. Write hourly (configurable) PNGs and NPZs, candidate time ranges, file metadata, and the combined CSV. Non-overlapping time bins and page chunks bound RAM consumption. Workers spread independent files over available CPUs subject to a configurable RAM budget. CUDA FFT is supported when available.

### Outputs

```text
results/
  all_candidates.csv                    # candidates across successful input files
  batch_summary.json                   # worker timings, settings, errors
  <source_stem>__<path_hash>/
    run-<settings_and_source_hash>/     # immutable-ish run namespace; safe to change settings
      summary.json                      # original rate, channel, FFT and elapsed time
      candidates.csv                    # time offsets in ORIGINAL file (seconds)
      page_00000.png                    # annotated LTSA review graphic
      page_00000.npz                    # PSD dB/Hz and exact frequency/time axes
      page_00001.png
      ...
```

NPZ data keys: `power_db_per_hz` (2D `[time_bin, frequency]`, **digital** dB/Hz), `frequencies_hz`, `time_bin_s`, `page_start_s`, `stft_frame_count`. A run with the same settings and unchanged source stats is skipped on rerun. Interrupted runs without `summary.json` are recomputed; already written pages in that identical run folder may be replaced. Each page is displayed with a **per-page color scale**; compare relative patterns, not identical pixel colors between pages.

The CSV `start_s` / `end_s` are seconds from the **start of the original audio file**, and can be converted to Audacity label ranges or Raven selection intervals. FFT windows mean time bounds are approximate to the selected LTSA bin width. The `repeated_roughly_on_schedule` flag checks only the immediately preceding candidate onset for the same profile. It is a weak review cue, and is not a reliable statistical detection of song structure. Profiles overlap, so the same event can appear multiple times.

### Choosing LTSA settings

| Goal | FFT / hop at 2 kHz | LTSA column | Frequency display | Reason |
|---|---|---|---|---|
| Omura long calls (default) | 8192 / 2048 | 5 s | 0–120 Hz | 0.244 Hz detail, 4 s FFT and 5 s review bins |
| Omura finer temporal view | 4096 / 512 | 2 s | 0–140 Hz | Better resolution for ~8 s singlets and doublet structure |
| Omura long-scale occurrence | 8192 / 2048 | 10–15 s | 0–120 Hz | Faster visual scanning; **can dilute 8 s calls** |
| Bryde's Be3 ~1.7 s | 2048 / 256 | 1 s | 0–350 Hz | Short calls require much shorter analysis windows |
| 500 Hz, attribution uncertain | 512 / 64 | 0.25 s | 0–850 Hz | Capture ~0.6 s signals, ~3.9 Hz frequency bins |

The `--time-bin` may not be shorter than the FFT hop; avoid an FFT window much longer than the target call. To save compute/disk when making overviews, use `--no-plots` or `--no-npz`, or increase `--page-minutes` judiciously. Excessively large pages can increase the memory cost of plotting/NPZ compression.

### Efficient huge archives and avoiding OOM

- `--backend auto` prefers CPU if available per-file parallelism is predicted to beat GPU. Check real throughput in `batch_summary.json` and repeat with `--backend gpu` / `cpu` for your hardware and recording format. A GPU won't accelerate FLAC decoding or disk seeks.
- Worker count is limited by CPU affinity, number of source files, **current available RAM** (and cgroup memory limit if present), `--memory-fraction`, and conservative `--worker-mb`. Set `--workers` explicitly if disk I/O, USB drives, or NAS are saturated. No allocation algorithm can *guarantee* no OOM under other programs' changing usage; monitor memory with `htop`/`nvtop`.
- `--chunk-seconds` defaults to 120 s of **decimated**, float32 PCM per worker, not 120 s of raw 500 kHz samples. STFT allocations scale with chunk seconds / hop and FFT size. For a 16 GiB machine, start with 8 workers and 60–120 s chunks. For a 14700K/4090 desktop, try auto first, then tune workers against actual storage throughput.
- Outputs are **not** 2 kHz WAV files. The original is resampled *in-memory through a pipe* before LTSA; only PNGs, NPZs and CSV are saved. If you need actual converted 2 kHz audio, run a separate `ffmpeg` conversion explicitly.
- Pages should normally be at least 10 minutes for the 10-minute local-median baseline to make sense; the default is 60 minutes. Calls straddling page boundaries and very short/noisy recordings can be missed by the provisional scorer. For important sites, inspect LTSA pages directly and rerun a finer pass around suspect times.
- It does not concatenate files or infer continuity, deployment gaps, timestamp time zones, different recorder clocks, calibration, or sequential recorder channels. Process each independently; the original filenames are retained in output metadata.

### Scientific and instrument caveats

`B. omurai` is mostly documented at 13–72 Hz; some recordings, including SoundTrap 202 and ST600, have documented approximately 20 Hz low-frequency response, leaving the lowest portion uncertain. **HydroMoth does not have a factory-specified low-frequency response**; a 2026 calibration study tested 100 Hz and above, so it did *not* establish the response at 15–50 Hz. Verify your actual device and any firmware/analog high-pass filtering before interpreting absence as absence of whales. LTSA data here are relative digital PSD, not calibrated underwater sound-pressure levels. Examine noise, electrical 50/60 Hz lines, anthropogenic sources, and target-call cadence in the original high-sample-rate files.

For stronger biological claims, validate a representative labeled subset and train/test a dedicated envelope/template detector: Browne et al. (2024) describe downsampling to 250 Hz, a 5–100 Hz bandpass, 16.384 s normalized envelope template comparisons, and adjacent-band rejection. That is a **different** algorithm from the intentionally straightforward LTSA candidate scorer implemented here.

## Tests

The test suite synthesizes low-frequency calls, checks antialias decimation, validates time alignment across different stream chunks, and exercises the CLI with FFmpeg. It is *functional correctness testing*, not a validated call-detection benchmark. Field validation against hand labels is still required before calculating sensitivity, false-alarm rate or processing accuracy.

```bash
uv run python -m unittest discover -s tests -v
```

For quick environment-independent preview after installing dependencies, see `uv run python ltsa.py --help`. On Windows, a shell with Python and FFmpeg available in PATH is sufficient. Avoid saving results inside the source recording folder unless you deliberately want that hierarchy (the script excludes its specified output root from recursive discovery).

