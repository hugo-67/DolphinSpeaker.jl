# Reproduce the April review

Run from this folder in the DolphinSpeaker.jl checkout. The observed environment used Python 3.12.2, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.9.1, Numba 0.65.0, joblib 1.6.0, SoundFile 0.13.1 and PyTorch 2.11.0+cu130, plus Matplotlib and threadpoolctl. The new computations ran on CPU. The independent oscillator detector had already run on the GPU.

## Read the result without rerunning training

- [Padded review queue](results/padded_alerts.tsv) has one row per retained segment, sorted by score. Filter `review_10` for the 1,233-slot result or `f2` for the transferred moderate operating point.
- [High-recall queue](results/transferred_alerts.tsv) contains all 7,031 detections at the transferred numerical thresholds. [Audit labels](results/transferred_assignments.tsv) join by recording, channel and index. Start and end are seconds within the recording, low and high are Hz. The two channels use different scores. Compare scores within each channel and rotation only. Predicted subtype is an additional fit-side classifier on primary segments, and a predicted trill on the backup branch.
- [Comparison flags](results/queue_local.tsv) identify each offline queue. The `file` column is a quota flag. The `recording` column identifies the FLAC. The line index is zero-based within that file's conservative partition. Backup index is zero-based in the wide candidate pool. [Cutoffs and exposure](results/operating_local.json) include every date. The profiles belong to four distinct rotations.
- [Line snapshot](results/lines.npz) contains grouped oscillator tracks for April only. Its offsets index concatenated frame, frequency, slope and local score arrays. [Projection snapshot](results/envelopes.npz) stores measurements on each full interpolated line, with its own offsets. The [input record](results/line_inputs.json) pins the source predictions and model. Replaying the partition and naming experiments from these arrays avoids any dependency on later changes to the signal-machine workspace.

## Inputs

The full benchmark needs the archived April verifier [inputs](../../dugong_contour_verifier_20261203/artifacts/), including both proposal floors, all score files and assembly features. It also uses utilities in the [paired trial](../../dugong_paired_source_20261212/) and the older CNN and ridge folders. The inventory and annotation archive provide the original sample clock and whole-date splits. The empty April 15 file contributes zero exposure.

Use the default April audio root in [listen.py](listen.py) to regenerate the sketches, demodulation or illustration. The only step that imports another worker's output is `lines.py`, which calls the grouping code on the existing April real predictions in `../20261212_signal_machine/artifacts/heard/june_a/real`. Its snapshot and the envelope measurements are supplied here. Later worker variants could have different hashes. [Source frontend](../20261212_signal_machine/ear.py) · [Source training](../20261212_signal_machine/train.py)

## Run order

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/dugong-company-numba
python -u listen.py --workers 6
python -u company.py
python -u name_words.py
python -u few_examples.py
python -u context.py
python -u train_overlay.py
python -u evaluate.py
python -u background.py
```

The first five steps create the waveform tiles, codebooks, center comparisons and event features. The training step uses the label roles in [the candidate manifest](results/candidates.json). The following steps reproduce the archive-only detector and background controls. The cache uses about 3.5 GB locally. The fit models and dense score rows are saved there.

To regenerate the two supplied physical snapshots from the independent scan and original audio, use the following commands. The line check recounts the original 161, 549, 923 and 932 matches.

```bash
python -u lines.py
python -u envelope.py
```

With those two snapshots available, the primary partition comparison and the few-example contour test can run directly. The subsequent hybrid steps additionally need the overlay outputs from the first block. The figure reads two excerpts of April audio.

```bash
python -u rank_lines.py
python -u catalog.py
python -u rescue.py
python -u operate.py
python -u audit_export.py
python -u sensitivity.py
python -u figure.py
```

[Readback](audit_export.py) verifies every hybrid assignment count under three matching rules from the exported queue tables using an independent implementation. It also checks both padded profiles. [Sensitivity](sensitivity.py) rematches with and without the backup, then resamples whole dates with the scores and thresholds fixed. It omits resamples that contain zero members of a subtype. Bootstrap ranges here are conditional sensitivity estimates on eight dates.
