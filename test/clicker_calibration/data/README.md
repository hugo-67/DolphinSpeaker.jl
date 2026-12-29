# Data-dependent v2 checks

    julia --project=. test/runtests.jl data clicker_calibration/data

A check whose inputs are absent is skipped (shown as "Broken", with the missing paths logged). Source data is
read-only; output goes to `calibration_runs/test_v2_scratch/`.

| check | needs |
|---|---|
| `test_v2_data_protocols.jl` | `calibration_runs/clicker_20260209/constrained_v2/preregistration{,_v2..v6}.json` |
| `test_v2_data_intrinsics.jl` | `calibration_runs/intrinsics/A/{hs_eis,hs_boost__2025-09,off,hs_boost}/intrinsics.json` |
| `test_v2_data_iori.jl` | `calibration_runs/clicker_20260209/{20261030_v2_fit/A,20261030_v2/B}`, `calibration_runs/intrinsics/{gopro_camera_identity_all.csv,orientation/}` |
| `test_v2_data_folder_sync.jl` | `CLICKER_DATA_HEAVY=1` (about 13 min); `$CALF_ROOT/Clicktest/clicker_20260209/A/` (3 MP4, 2 WAV), `calibration_runs/clicker_20260209/20261030_v1/A/synchronization.json` |

`CALF_ROOT` defaults to `/media/spin/anas2/data/calf`, then `/media/spin/anas/data/calf`.

## Where the earlier smoke scripts (`calibration_runs/smoke/`, git-ignored) went

Promoted to synthetic tests (`../test_v2_*.jl`):

| smoke script | test |
|---|---|
| `t3_lens_roundtrip.jl`, `t3_sv2d.jl`, `t3_sv2d_python_ref.py`, image-circle part of `t3_session.jl` | `test_v2_lens.jl`, `test_v2_superview2d_reference.py` (synthetic lens in `../fixtures/`) |
| `t3_synthetic_fit.jl` | `test_v2_fit.jl` |
| `t3_eis.jl` | `test_v2_eis.jl` |
| `t3_selection_v2.jl` | `test_v2_selection.jl` |
| `t3_session.jl` | `test_v2_session.jl` |
| `t4_smoke.jl` | `test_v2_calibration.jl` |
| `t4_smoke_include.jl` | `test_v2_runner.jl` |
| `t5_synthetic.jl` | `test_v2_folder_sync.jl` |
| `t6/smoke_valid.jl`, `t6/edge_check.jl` | `test_v2_detection_pixels.jl` |

Kept as data checks (this folder): the frozen-protocol comparison of `t3_selection_v2.jl`, the coverage regions of
`t3_final_candidates.jl`, the measured lenses of `t3_sv2d.jl`, `t3_iori_coverage.jl`, `t5_real_A.jl` and the real
chapter table of `t4_smoke_include.jl`.

Obsolete (not copied):
- `t3_diag_b.jl`, `t3_diag_superview.jl`: post-hoc diagnostics of the pinhole stage.
- `t3_run_prelim.jl`, `t3_run_v2.jl`, `t3_run_final.jl`: one-off fit drivers.
- `t3_write_prereg_v3.jl` to `v6.jl`: one-off writers of frozen files.
- the candidate-profile writing half of `t3_final_candidates.jl`: superseded by the installed registry.
- `t6/diff_check.jl`, `overlay_probe.jl`, `overlay_annotations_copy.jl`, `probe_nan.jl`, `probe_load.jl`,
  `frame_origin_sim.jl`: one-off investigations of the old overlay behaviour.
- `t4b/`, `t5_A/`, `t5_tmp/`, `t3_session/`, `t3_sv2d/`, `t3_tmp/`: outputs, not scripts.
