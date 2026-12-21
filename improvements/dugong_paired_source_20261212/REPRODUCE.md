# Run the April experiment

The [evidence snapshot](evidence/) includes the eight frozen checkpoints, fit and calibration receipts, pooled metrics and audits from the April run. Use `python scan.py --device cpu file evidence/fit/A/paired.pt input.flac components.wav` for individual 48 kHz mono audio. The commands below use the local `artifacts/` directory to reproduce the full experiment. Large per-recording score arrays, audio banks, full Raven exports and the handoff copy live there. The [later fixed-budget experiment](../dugong_reviews/20261212_recall_tail/README.md) has its own instructions.

Run from this directory with Python, NumPy, SciPy, SoundFile, Numba, scikit-learn, PyTorch, and FFmpeg. The recorded fit uses the NVIDIA RTX 4090 and PyTorch 2.11.0+cu130. April audio is under the root in `project.py`. The verifier archive, its assembly scores, and the April Raven tables must be available. Use `--audio-root` for a relocated audio tree where the command accepts it. The archived replay also reads original April records through the verifier's configured root.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/dugong-paired-numba
export PYTORCH_KERNEL_CACHE_PATH=/tmp/dugong-paired-torch
mkdir -p "$NUMBA_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
dugong_cuda_lib="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parents[1] / "nvidia/cu13/lib")')"
export LD_LIBRARY_PATH="$dugong_cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -u prepare.py --workers 8
python -u recount_archive.py
python -u fit.py
python -u scan.py april
python -u evaluate_april.py both
python -u diagnose.py
python -u verify.py
```

`fit.py` checkpoints every 100 steps and resumes both arms at the same step. `scan.py april` checks and reuses completed per-recording/role arrays. The held metric command validates the calibration freeze, and one can run `evaluate_april.py calibration` and `evaluate_april.py held` individually. Candidate probabilities use the maximum subtype logit through a sigmoid. Cross-rotation review queues use the calibration-only empirical percentile maps. The transferred F2 and recall profiles use the original per-rotation probability scale.

## Inference on an individual recording

Score your own N × 8 candidate rows in an NPZ named `boxes` or `reduced`. The columns are start and end seconds, low and high Hz, original candidate confidence, estimated class index, center seconds, and proposal head index. The new score and type are supplied on separate arrays in the output. The optional cutoff must come from a calibration receipt compatible with the checkpoint and task.

```bash
python scan.py file artifacts/fit/A/paired.pt input.flac scores.npz --pool candidates.npz
python scan.py file artifacts/fit/A/paired.pt input.flac components.wav
```

The component WAV is three-channel float at 48 kHz, ordered chirp, trill, and residual. The source input must be 48 kHz mono. These April checkpoints belong to different held rotations. Use group A's checkpoint for the corresponding held A recordings. The continuous waveform command exports components sample by sample and does not assign an event cut or call boundary outside the candidate pool.

## Saved inputs and outputs

- `artifacts/banks/` contains source, sham, natural, and bed arrays with waveform offsets and recording or acquisition ancestry. The source quality summary includes rejected donors.
- `artifacts/fit/{A,B,C,D}/` contains two weights, a recipe and data receipt, training curves and sampled batch identities.
- `artifacts/natural/{rotation}/{group}/` contains both scores, exact candidate boxes, model and candidate hashes, and recording exposure.
- `artifacts/archive/` contains an independent recount of the frozen queues and the archival extent high-recall point.
- `artifacts/evaluation/calibration/` contains the locked cutoffs, distributions and provenance. `artifacts/evaluation/profiles/` includes Raven selections with candidate IDs for both new arms, and target-to-selection match ledgers.
- `artifacts/evaluation/results.json` contains time and joint scores, per-date and per-recording exposure and results, transfer availability and decision. `oracle.json` and `encounter_errors.json` contain opportunity and miss ledgers.
- `artifacts/diagnostics/held_interventions.json` contains each exact constructed intervention, acoustic response summaries, and four detector-selected reviewed nuisance checks.
- `artifacts/verification/receipt.json` records normal entry-point parity, exported-table recount and signed waveform sum verification.
