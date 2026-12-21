# Reproduction and evidence map

Run from `improvements/dugong_reviews/20261213_contour_identity/`. [Report](REPORT.md) · [Reader comparison](TWO_READERS.md) · [Handoff](HANDOFF.md)

## Read or verify the committed results

The HTML pages, JPEGs, TSVs, WAVs, ZIPs, JSON and compressed arrays are self-contained relative to this folder. Keep the directories together. Open [the viewer](results/audit_route/comparison/index.html) locally. The original [sampling key](results/audit_route/private/key.json) is separate so that a fresh reader can receive just the shuffled sheets and rubric. The directory named `private` contains unblinding metadata and is versioned.

The following commands need only NumPy and, for the Raven readback, SciPy plus the archived April annotation and inventory files. No GPU is needed.

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B run.py report
python -B verify_readers.py
python -B recount.py
```

The report command locks in the two human-readable input file hashes, checks the sheets, recomputes the weighted reader comparisons, writes the offline page and independently reconstructs 64 proportions. It expects the later human review in [the signal-machine review folder](../20261212_signal_machine/results/review/) for the 11-panel cross-check. That lookup is optional for a checkout that lacks the later notes. Results with a missing file omit the cross-check.

## Build the interactive viewer and optional playback

```bash
python -B combine.py
python -B combine.py --no-audio
```

The default command exports two clips per panel from `artifacts/audit_route/waves/`. The centered clip matches the upper spectrogram's time window and is the sound to judge. Its WAV lives in `results/audit_route/comparison/audio/centered/`. The optional wider-context clip includes one extra second on each side and lives in `results/audit_route/comparison/audio/`. Press Space to play or pause when the page has focus outside text fields and other interactive controls.

Use `--wave-dir PATH` to point to another copy of the cache. The Python entry point is `combine.generate_review(audio=True, wave_dir=Path(...))`. It checks the cached panel-manifest hash and writes 48 kHz mono, signed 16-bit PCM files named by zero-padded panel ID. The audio folder is Git-ignored and must travel with the page for offline playback. A missing cache entry or an unavailable WAV shows a message in the viewer.

Playback uses one constant gain per clip, the smallest of 1, 0.5 divided by the peak, and 0.04 divided by the RMS. Silent clips keep unit gain. This caps peak and RMS at about −6 dBFS and −28 dBFS respectively, before PCM rounding, while preserving the full wider context and the cached scrambling. Playback is supplementary. Both original readers voted from images.

`--no-audio` builds the page without the player and skips WAV export.

The browser regression test uses Node, Playwright and local Chromium. Set `NODE_PATH` if Playwright is installed outside the Node module search path. Set `CHROMIUM_PATH` for a non-default Chromium executable.

```bash
node test_review.cjs
```

It checks desktop and mobile layout geometry, outcome hiding, filters, navigation, local saving, and JSON export and reimport. The audio-enabled test uses a temporary WAV fixture to check playback, navigation, and missing clips. Run `node test_review.cjs --no-audio` after generating the image-only version. No server is required.

## Full experiment environment

[The manifest](results/manifest.json) pins versions, source hashes, roles, audio STREAMINFO, all scan files, checkpoint recipes, exact wake-library origins and June parity. Python 3.12, NumPy, SciPy, scikit-learn, joblib, Numba, SoundFile, Matplotlib, PyTorch and FFmpeg were used. The GPU steps ran on an RTX 4090. Model caches are trusted local artifacts. Do not load untrusted pickle files.

* For each of the archived 150 April files and 99 June files the data root must be available. `DUGONG_AUDIO` overrides the two historical mount points. The header inventory and FLAC PCM MD5s are checked separately from model and NPZ SHA-256 digests.
* [Signal-machine artifacts](../20261212_signal_machine/artifacts/) supply ears, wake libraries, raw scans, tables and historical naming weights. The 33 signal-machine Python sources used at experiment time are listed in [sources.json](sources.json). [The loader](frozen_sources.py) validates each hash. For changed files it recovers the original bytes with `git show ea90fa9:...`. Fetch the relevant history if using a shallow clone. A layout under ignored `artifacts/runtime/` preserves the old relative paths without editing the live project. The seven live source differences are listed in [the verification record](results/verification/all.json). Changing the nominal model loader or GPU batch alone can invalidate parity.
* The [verifier archive](../../dugong_contour_verifier_20261203/artifacts/) supplies inventory, annotations, generators, model receipts and assembly features. The [older overlay](../20261212_acoustic_company/REPRODUCE.md) supplies wide local feature caches for the backup only. No field threshold was tuned on June.
* The project’s ignored `artifacts/` holds fitting matrices, trained models, raw injection mixtures and renders, per-recording null tracks, projections, complex rides, cached waveforms, the blinded handout and job logs. They remain local. The smaller arrays, component scores, actual review frames, reader files, reports and Raven archives are in `results/`.

For CUDA JIT on the measured installation use a writable cache and make the installed CUDA 13 NVRTC builtins visible. This is unnecessary for the CPU-only report.

```bash
mkdir -p artifacts/kernel artifacts/numba
export PYTORCH_KERNEL_CACHE_PATH="$PWD/artifacts/kernel"
export NUMBA_CACHE_DIR="$PWD/artifacts/numba"
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Run order

Use a disposable copy for derivation from scratch so that the frozen readouts stay untouched. Set up the same relative paths to upstream artifacts. Use the thread settings above. The steps below are sequential. On a host with a user service manager, `python -B stage_job.py JOB STAGE [args...]` detaches a stage with a 13 GiB system memory cap and keeps per-job logs in `artifacts/jobs/`. Run accelerator stages one at a time. The wrapper logs failures to the repository error log. A power loss can prevent application logging.

```bash
python -u run.py snapshot
python -u run.py replay --workers 5
python -u run.py null june_b2
python -u run.py null april_b
python -u run.py project --workers 3
python -u run.py rank --workers 5
python -u run.py partition --part ceiling
python -u run.py partition --part rides
python -u run.py compare --workers 5
python -u run.py inject
python -u run.py fallback
python -u check_command.py
python -u run.py audit --part count
python -u run.py audit --part extra-count
python -u run.py pilot --part regular --workers 5
python -u run.py pilot --part few
python -u audit_evidence.py
python -u phase_oracle.py
python -u route.py
python -u run.py route_audit --part count
python -u raven.py
python -u run.py report
python -u run.py verify --part all
```

The original rank run split `--exposure full` and `--exposure trim`. The first surrogate scan used `--scan-only`, then the same command without the option to summarize. The backup fit and rematch ran separately. These options produce the same data products. The report is generated from fixed judgments. Counts above assume retained audit keys, sheets and judgments for exactly the original inputs. A changed prediction hash requires a separate audit version. Do not reuse ratings on new detections or overwrite a locked audit.

For a new version in an isolated directory, prepare with `run.py audit --part prepare`, `run.py audit --part extra` and `run.py route_audit --part prepare` at the corresponding stages. Each needs its inputs and matching null scan. Each image reader gets only the appropriate sheets and rubric. Record one line per sheet, first panel ID then five groups of five codes, shortening the last line. The boundary sheet uses 15 A/B timing judgments per line, each followed by a distinct/continuous/unresolved code. Use `--part lock` for ordinary audits or `--part extra-lock` for the event audit before counting. The boundary reader file is sealed in `extra-count`. The two-reader report has explicit hash pins for this study. A later owner review belongs in a different version.

## File command and deployment policy

```bash
python -B run.py detect FILE.flac --out artifacts/example --score -2.6027089115259328
```

This command runs the **historical** April ear and naming model at the frozen numerical cut, with batch 8. It does not export the four-rotation exploratory switch as a field model. Use `--masks intervals.json` for independently logged in-water intervals. The format is a mapping from exact basename to sorted, non-overlapping pairs of begin and end seconds. An empty array excludes that file. Without a mask entry the entire file remains eligible. Edge and low harmonic-stack flags are prompts to inspect. [The example mask](example_mask.json) is a synthetic test, not field metadata. The empty FLAC’s unknown-frame sentinel is checked with bounded FFmpeg decoding.

The [ordinary command check](check_command.py) exercises a deployment opener, a busy file, the empty file, independent mask intervals and the native batch of four. At batch 8, scores, subtypes and selected masks match the historical cache exactly on the measured files. The newer upstream command has a different API. These checks describe the recorded revision only.

## Reading the evidence

| Location under `results/` | Interpretation |
|---|---|
| `tracks/POOL.npz` | Parent ID combines pool, recording and harmonic members. `parent` maps raw lines to parents, `member=0` is the lead, `offset` indexes samples of each raw trace. Frame times are frame × 256 / 48,000. Core indices are half-open within observed line samples. Pre-growth inputs use full-trace cores. |
| `replay/`, `heard_*.json`, `pu_ablation.json` | Exact historical rows and score vectors, with historical exposure and normalization. |
| `rank/POOL/`, `full/POOL/` | `predictions.npz` contains row IDs, intervals, held scores, types, workload ranks, order and transferred masks. `calibration.npz` contains separate calibration scores. `fits.json` stores unrounded cuts and fold receipts. `by_date.json`, `paired.json`, `exchanges.tsv.gz` and `exchanged_alerts.tsv.gz` retain stratum and sensitivity evidence. |
| `routing/POOL/` | The later switch, reverse control, cuts, masks, held ranks, paired changes and gates. Use R for the proposed route. |
| `references.tsv`, `*/assignments.npz` | Global reference index and selection ID. Each assignment vector gives the prediction row or −1. Found is matched OR through. For example, combine `R_28__matched` and `R_28__through`. |
| `projection/`, `partition/`, `events/` | Sideband projections, segmentation boundaries, core and support indices, refits and fixed-parent versus fixed-export outcomes. `ab` indexes the interpolated grid. `ij` indexes observed points. Both use exclusive ends. The equal list section includes the explicitly named transferred C24 and C28 sensitivity rows too. |
| `injections/`, `null/` | Stimulus IDs and hashes, outcomes under both decoders and seven interventions, oracle scores, matched sign-scrambled confidence sweeps. `null` uses the same decoder and GPU batch as the corresponding real scan. |
| `fallback/`, `pilot/` | Backup lineage and full rematches, eight-bin controls, fit-only mixtures, few-label draws, rates and scores. |
| `raven/POOL.zip` | Forty profiles × 150 tables in each archive. A suffix of 1,233 or 3,452 denotes exact slots. 10, 24 and 28 denote transferred cuts. Tables are file-relative, time-sorted, include parent IDs and trace bounds. Box-only rows have −1 for trace bounds. |
| `audit/`, `audit_events/`, `boundaries/`, `audit_route/` | Separate blind sheets, draws, keys, ratings and estimates. The last includes the paired viewer and original Muse notes. `review24/` is optional and outside estimation. |
| `verification/` | Numeric receipts, tests, source drift and human-readable output checks. The independent [Raven recount](recount.py) reconstructs curves from frame data without importing the experiment scorer. |
