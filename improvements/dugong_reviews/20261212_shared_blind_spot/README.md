# Shared blind spot in the dugong detector reviews — 2026-12-12

Review of the three synthesis folders in `../` (`20261212_detector_postmortem`,
`20261212_low_supervision_options`, `20261212_recall_tail`), plus new raw-audio
measurements (existing April labels only; no retraining, no new annotation, June untouched)
to test what all of them may have been missing, and a label-free proposal.

## Reading guide

- [01_STATE_OF_EVIDENCE.md](01_STATE_OF_EVIDENCE.md): what each prior folder established,
  including the paired-source successor experiment, and the shared experimental frame they never left.
- [02_PROBE_RESULTS.md](02_PROBE_RESULTS.md): new measurements on the 2,307 saved boxes —
  local/flank/file-scale features, minutes-scale recurrence and soundscape excess, pulse
  erasure vs shams, visual reads, multivariate residual, deep-tail duplicate accounting,
  bout-density triage. Several previously proposed mechanisms are measured and ruled out.
- [03_PROPOSAL.md](03_PROPOSAL.md): the proposed label-free method (parameterized synthetic
  sources at deployment prevalence, anti-source sham negatives, PU tail training),
  with pre-registered falsification gates and an immediately available bout-triage fallback.
- [learnings.md](learnings.md): terse scientific/engineering findings for future reference.

## Executive conclusion

No tested family qualifies (>90% per-subtype recall and >80% precision); the gap in
the deciding regime is ~1,000× (233,380 unmatched at strict recall vs 241 allowed).
The three reviews share one frame — local box scoring with ≤±2 s context, weak
negatives mined as negatives, and model selection at F2/review budgets — and every
escape from that frame tried since (encounter boost, paired separation, two-neighbor
allocation, and in this review: persistence, file/±5 min level, recurrence veto,
pulse erasure, duplicate clustering) is measured to be null, reversed, or harmful
at the operating point that matters. The surviving distant alerts at the top of the
queue are mostly real tonal sounds, not noise. The proposed next step changes the
training distribution rather than the scorer: morphology-parameterized synthetic
dugong sources rendered into real backgrounds at deployment prevalence, with
anti-source negatives to block the addedness shortcut that defeated paired-source
learning, selected by deep-tail burden. It needs no new human labels for its
decisive test; final qualification still needs fresh exhaustively annotated audio.

## Reproduction

Run from this folder. Audio root defaults to the established April tree
(`/media/spin/anas2/.../DRC - dugong`); pass `--audio-root` to relocate.

```bash
python probe_features.py        # stage 1: local/flank/file features (2307 boxes)
python analyze_probe.py         # stage-1 AUC tables
python probe_recurrence.py      # stage 2: recurrence + 5-min excess
python analyze_stage.py recurrence
python probe_pulse.py           # stage 3: pulse erasure + shams
python analyze_stage.py pulse
python analyze_multivariate.py  # LOGO-CV over all stage 1-3 features
python montage.py               # cohort spectrogram strips
python montage_distant.py       # distant sample, raw vs pulse-cleaned
python probe_tail.py --mode cluster    # stage 4a: strict-pool duplicate accounting
python probe_tail.py --mode features --per-band 2   # stage 4b: rank-band features
python analyze_tail.py          # per-band AUCs
python analyze_bout.py          # bout-density triage from saved queues
```

Code was written for this review; loaders reuse the paired-source copy's archived
extent pool (`../../dugong_paired_source_20261212`) for stage 4. Intermediate tables
in `results/` are small and inspectable without raw audio.
