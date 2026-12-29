# Clicker calibration v2: shared implementation contract

Working contract for the agents that implement
`reviews/plans/read-reviews-camera-calib-review-2026-11-jaunty-nova.md`.
Interfaces change only through the lead. Rules that apply to everyone:

- Never edit existing functions. Add new functions in new files. The only existing-file edits allowed are the ones listed under "Owned files".
- Agents never commit, stage, stash, reset or checkout. Report the exact paths you changed in the final `DONE:` message.
- Never modify these files, which hold others' pending work: `.CondaPkg/meta`, `src/config.jl`, `src/run_hydromoth.jl`, `src/run_syncVid.jl`, `src/click_features.jl`, `tools/clicktrain_agent_template/`. You may append entries to `docs/error.log` (long-task skill), but never rewrite it.
- Source data is read-only. Calibration and recording data come only from the calf data root (`/media/spin/anas/data/calf` or, after a remount, `/media/spin/anas2/data/calf`; tools use `$CALF_ROOT` when set), plus the repo's ignored `calibration_runs/`.
- Ask the lead before any run that takes longer than about 10 minutes, uses more than about 8 GB of RAM, or decodes whole videos.

## Schema `clicker-physical-calibration/2.0` (JSON)

v1 field names are kept wherever the existing projection code reads them (`project_tdoas`, `project_angles`, `_pf_project_direction`, `calibrated_tdoa2dir`, `calibrated_angle2px`).

| key | type | rule |
|---|---|---|
| `schema_version` | string | `"clicker-physical-calibration/2.0"` |
| `device` | string | `"A"` or `"B"` |
| `method` | string | `"agnostic"`; v2 is not tied to a TDOA estimator |
| `estimator_spec` | object | `{"method":"agnostic","sample_rate_hz":192000.0}`; `_clicker_sample_rate` reads `sample_rate_hz` |
| `physical_channels` | [3,4,5] | as v1 |
| `reference_channel` / `reference_physical_channel` | 3 / 5 | as v1 |
| `geometry_m` | 3×3 rows | must equal `clicker_geometry()` (D3, 0.18 m) |
| `relative_delay_offsets_s` | [0,0,0] | exactly zero in v2 |
| `sound_speed_m_s` | number | the value used during fitting; the runtime overrides it (see below) |
| `sound_speed_role` | string | `"runtime_environment"` |
| `rotation_array_to_camera` | 3×3 | proper SO(3) |
| `rotation_euler_xyz_rad` | [3] | same convention as v1 (`_pf_rotation`, Rz·Ry·Rx) |
| `width`, `height` | int | 2704, 1520 |
| `camera` | object | `fx, fy, cx, cy, k1, k2`: always present, the pinhole or radial view; exact for the `pinhole` family |
| `lens` | object | `{"family": "pinhole" \| "fisheye" \| "superview", "params": {...}, "source": "<intrinsics.json path + sha256>" \| "clicker_fit_only"}` |
| `lens_mode` | string or null | GPMF `VFOV` lens mode (e.g. `"W"`, `"S"`, `"L"`) from moov/udta GPMF; T1 found `"S"` (SuperView) on every A and B clip |
| `zfov_deg` | number or null | GPMF `ZFOV` of the calibration recording. It differs between recordings (A: 122.113 always; B: 138.034 on 2026-02-06/09, 122.113 on 2025-05-19 and 2026-11-13), so it is part of the lens identity |
| `eis_mode` | string or null | GPMF `EISA` of the calibration recording (T1b): `"HS Boost"` ↔ ZFOV 122.113 (all A; B 2025-05 and 2026-11), `"HS EIS"` ↔ ZFOV 138.034 (B 2026-02). EIS (`EISE=Y`) is on in every clip; it is part of the lens identity |
| `camera_identity` | object | `{"CAME": hex, "CASN": serial, "LINF": lens id}` from `tools/gpmf_lens_info.py` (A: CASN C3441325988007; B: CASN C3441327549773) |
| `camera_chain` | string | e.g. `"gamma_1265-2051"` (A) or `"beta_0059-0133"` (B) |
| `valid_from`, `valid_until` | ISO date or null | the mounting validity window; the runner warns outside it |
| `model_ladder_choice` | string | `"M0"` to `"M3"` (Step 2) |
| `metrics` | object | angular metrics (median/p80/p90 degrees, % within 5°/10°, coverage) and fold stability |
| `provenance` | object | input hashes, software, git commit |

`lens.params` per family:
- `pinhole`: `{}`; uses `camera`.
- `fisheye`: OpenCV equidistant model, `{"fx","fy","cx","cy","k1","k2","k3","k4"}`.
- `superview`: `{"inner_family": "pinhole"|"fisheye", "inner": {fx, fy, cx, cy, k1, k2} (pinhole) or {fx, fy, cx, cy, k1, k2, k3, k4} (fisheye), all in SENSOR px, "sensor_width_px": Ws (nominal 4/3·height), "output_width_px": W, "remap_coeffs": [a1, a3, a5, ...]}`.
  This is the exact definition, used identically by `tools/checkerboard_intrinsics.py` (T2, Python) and `constrained_fit.jl` (T3, Julia). Camera coordinates are x right, **y up**, z forward, with xn = X/Z and yn = Y/Z.
  - **Project:**
    1. `(xs, y) = inner_project(xn, yn)` on the 4:3 sensor frame, which shares the output's height and vertical coordinate.
    2. `s = (xs − (Ws−1)/2)/(Ws/2)`.
    3. `t = Σ_k a_(2k−1)·s^(2k−1)`.
    4. `x = (W−1)/2 + t·W/2`; `y` is unchanged.
    5. Valid only if `dt/ds > 0` at `s`; otherwise the result is invalid (NaN, status `invalid_distortion`).
  - **Unproject:**
    1. Get `t` from `x`.
    2. Solve the odd polynomial for `s` by bisection-guarded Newton.
    3. `xs = (Ws−1)/2 + s·Ws/2`.
    4. `inner_unproject(xs, y)`.
    Invalid input returns `(NaN, NaN)`.
  - **Properties:** with `a = [Ws/W]` the result is the inner model with cx shifted (a pure translation), and `Σa = 1` maps the sensor edges to the output edges. T2's default inner constraint is `fx = fy` (square sensor pixels); `fx ≠ fy` is only a compared variant.
- `superview2d` (approved by the lead 2026-11-28; owner of this bullet: T2): a 2-D dewarp, i.e. `superview` plus a vertical odd remap and a y-dependent horizontal stretch. T2's checkerboards (device A, HS Boost) showed that a model-free central camera fits the corners to ~0.6 px median while `superview` stays at ~7 px; this family closed most of that gap in ray-matching tests.
  `{"inner_family": "pinhole", "inner": {fx, fy, cx, cy, k1, k2}` (SENSOR px, `fx = fy`), `"sensor_width_px": Ws` (nominal 4/3·H), `"output_width_px": W, "output_height_px": H, "remap_coeffs": [a1, a3], "remap_y2_coeff": c, "vremap_coeffs": [b3, b5]}`.
  Fit-vector order (10 intrinsics, as in `tools/checkerboard_intrinsics.py` `variant_names("superview2d_pinhole")`): `f (= fx = fy), cx, cy, k1, k2, a1, a3, b3, b5, c`. Same camera frame as above (x right, **y up**, z forward, xn = X/Z, yn = Y/Z).
  - **Project:**
    1. `(xs, vi) = inner_project(xn, yn)`: the inner pinhole (k1, k2, no tangential terms) on the 4:3 sensor, `vi = cy − fy·yd` (pixel rows grow downwards).
    2. `s = (xs − (Ws−1)/2)/(Ws/2)` and `ty = (vi − (H−1)/2)/(H/2)`.
    3. `t = (a1 + c·ty²)·s + a3·s³`.
    4. `x = (W−1)/2 + t·W/2` and `y = (H−1)/2 + (H/2)·ty·(1 + b3·ty² + b5·ty⁴)`.
    5. Valid only if `∂t/∂s = a1 + c·ty² + 3·a3·s² > 0` and `dy/dty ∝ 1 + 3·b3·ty² + 5·b5·ty⁴ > 0`; otherwise invalid (NaN, status `invalid_distortion`).
  - **Unproject:**
    1. `ty_out = (y − (H−1)/2)/(H/2)`; solve `ty·(1 + b3·ty² + b5·ty⁴) = ty_out` for `ty` on the monotone interval `|ty| < ty_max` (where `dy/dty > 0`) by bisection-guarded Newton; `vi = (H−1)/2 + ty·H/2`.
    2. `t = (x − (W−1)/2)/(W/2)`; with `a1e = a1 + c·ty²` (must be > 0), solve `a1e·s + a3·s³ = t` on `|s| < s_max`, where `s_max = sqrt(−a1e/(3·a3))` if `a3 < 0`, else unbounded (T2 uses 4).
    3. `xs = (Ws−1)/2 + s·Ws/2`; `(xn, yn) = inner_unproject(xs, vi)`.
    Anything out of range returns `(NaN, NaN)`; it is never clamped.
  - **Properties:** `b3 = b5 = c = 0` gives exactly `superview` with `remap_coeffs = [a1, a3]`. The SuperView `fx = fy` degeneracy argument applies (the horizontal scale lives in `a1`), so `fx = fy` is required. Effective central fx/fy = `a1·W/Ws` (at `ty = 0`).
  - **Status:** a candidate family. T2 selects it only if it beats every contract family by more than 5% on held-out whole clips, and then writes the best contract family as `fallback_model` in `intrinsics.json`. T3 owns the Julia `_v2_lens_project/_v2_lens_unproject(Val(:superview2d), …)` port.
- `fisheye` (also the inner fisheye) is OpenCV equidistant with **+y up**:
  - `θ = atan(hypot(xn, yn))` and `θd = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)`;
  - `x = cx + fx·(θd/r)·xn` and `y = cy − fy·(θd/r)·yn`, with `r = hypot(xn, yn)`;
  - valid only if `dθd/dθ > 0`.
  OpenCV's own y-down camera frame must be converted when the fitted parameters are written.
- Pinhole unprojection never fails. For the other families, invalid unprojection returns `(NaN, NaN)` and the ray is invalid; it is never clamped.

## Julia types and dispatch (inside `module ClickerCalibration`)

- `struct CalibrationV2 <: AbstractDict{String,Any}` wraps `Dict{String,Any}`. It forwards `getindex`, `get`, `haskey`, `keys`, `values`, `length`, `iterate` and `setindex!`. All existing code that takes `AbstractDict` keeps working unchanged.
- `load_calibration_2(path; device=nothing) -> CalibrationV2` validates every rule in the table and throws `ErrorException` with a clear message on failure.
- Lens-aware projection is a new **method**, `_pf_project_direction(calibration::CalibrationV2, direction)`. The untyped original stays untouched. For `pinhole` it applies exactly the original formula. For `fisheye` and `superview` it calls `_v2_lens_project(Val(family), lens_params, Xc/Zc, Yc/Zc)`, which T3 implements. T4 provides a pinhole-only version and an `ArgumentError` stub for the other families. Because `project_tdoas` and `project_angles` call `_pf_project_direction(calibration, …)`, they become lens-aware with no edits.
- Inverse (for the fit and for undistorting annotations): `_v2_lens_unproject(Val(family), params, x_px, y_px) -> (xn, yn)`, owned by T3.

## Runtime sound speed

The default site value is `CLICKER_SITE_SOUND_SPEED_M_S = 1530.0` (warm seawater; overridable). Activation copies the profile and replaces `sound_speed_m_s` with the caller's `c_m_s` (1400 to 1600). It also sets the module globals `c` and `default_c` to `c_m_s` inside the scoped block, so `tdoa2dir_ls` agrees.

## Owned files and interfaces

| Task | Owns (new files) | Allowed edit to existing file |
|---|---|---|
| T3 | `src/clicker_calibration/constrained_fit.jl`; the fisheye/superview methods of `_v2_lens_project`/`_v2_lens_unproject` | `ClickerCalibration.jl`: one `include("constrained_fit.jl")` line plus exports |
| T4 | `src/clicker_calibration/calibration_v2.jl` (type, `load_calibration_2`, pinhole `_v2_lens_*`); `src/clicker_calibration/preset_bridge_2.jl` (activation, scoped block, runner); `src/run_example_2.jl` (`run_contiguous_folders_2`) | `ClickerCalibration.jl`: one `include("calibration_v2.jl")` line plus exports; `preset_bridge.jl`: one line appended at the very end, `include(joinpath(@__DIR__,"preset_bridge_2.jl"))`; `src/DolphinSpeaker.jl`: one `include("run_example_2.jl")` plus exports |
| T5 | `src/clicker_calibration/folder_sync.jl` | `ClickerCalibration.jl`: one `include("folder_sync.jl")` line plus exports |
| T6 | `src/detection_pixels_valid.jl` | `src/run_example_2.jl` is T4's, so T6 does NOT edit it. T4 includes `detection_pixels_valid.jl` from `run_example_2.jl`. |

`ClickerCalibration.jl` include order: the existing includes, then `calibration_v2.jl`, `folder_sync.jl`, `constrained_fit.jl`. Each agent appends only its own line.

### T5: `fit_folder_sync_affine`
```julia
fit_folder_sync_affine(vidlist::AbstractVector{<:AbstractString}, audlist::AbstractVector{<:AbstractString};
                       out_path=nothing, kwargs...) -> Dict{String,Any}
```
- Reuses `prep_wav_info`, `prep_video_info` and `prep_synchronize` (`prepare.jl`).
- Recorder timeline: the concatenated `audlist` (the sum of each file's samples/fs).
- Video timeline: the concatenated chapters, as `prep_synchronize` defines it (`global_video_timeline`).
- Returns `"status"` (`"valid"`, `"insufficient_anchors"` or `"failed"`), `"scale"`, `"offset_s"`, `"drift_ppm"`, `"rms_residual_s"`, `"max_residual_s"`, `"n_anchors"`, `"anchor_min_time_s"`, `"anchor_max_time_s"`, `"video_timeline"`, `"recorder_timeline"`, `"inputs"`.
- Writes JSON when `out_path` is given.

Helper: `video_time_from_recorder(t_rec_s, sync) = sync["scale"]*t_rec_s + sync["offset_s"]`. The convention is `t_video = scale·t_rec + offset`. In the existing pipeline, the constant-delay equivalent is `scale = 1` and `offset = delays` (`frame = (t + cum + delays)·fps`).

### T6: `write_valid_detection_pixels`
```julia
write_valid_detection_pixels(csv_path; out_path=replace(csv_path, ".csv"=>"_valid.csv"),
                             status_path=replace(csv_path, ".csv"=>"_status.csv"), imsize=imsize) -> NamedTuple
```
- Input header: `frame,px,py,radius,r,g,b,a,shape`.
- The valid CSV keeps only rows with finite `frame`, `px` and `py`.
- The status CSV has `row,frame,status`, where status is `ok`, `nonfinite` or `outside_image`. `outside_image` rows stay in the valid CSV, so nothing is clamped.
- T6 also reports how the existing overlay renderer treats NaN rows, and whether frame origins are consistent (I7).

### T4: `run_contiguous_folders_2` and the calibrated runner
- `run_contiguous_folders_2(folname; sync=:affine | :constant, pixel_filter=true, kwargs...)` is a NEW COPY of `run_contiguous_folders`:
  - frames come from exact detection times (`pind_good_inS` in the returned `res`) through the sync model;
  - with `sync=:affine` it calls `_clicker_call(:fit_folder_sync_affine, vidlist, audlist; out_path=joinpath(res_dir2, "sync_affine.json"))`, and falls back to the constant delay with `@warn` when the status is not `valid`;
  - the overlay reads `detection_pixels_valid.csv` when `pixel_filter=true`.
- `run_contiguous_folders_calibrated(folder, device::Symbol; res_dir, c_m_s=CLICKER_SITE_SOUND_SPEED_M_S, calibration_path=default_v2_path(device), detection=:dolphin, tdoa_estimator=nothing, sync=:affine, kwargs...)`:
  - runs `run_contiguous_folders_2` inside `with_clicker_calibration_2`;
  - asserts the calibration is active before and after;
  - checks the video resolution against the profile;
  - **Profile selection (`calibration_path=:auto`, the default):** `select_profile_v2` picks the one registry entry (`src/clicker_calibration/calibrations/registry_v2.json`) matching device, CASN, eis_mode, zfov_deg and recording date; an explicit `calibration_path` overrides it.
  - checks the GPMF lens identity against the profile. It compares `VFOV` (`lens_mode`), `ZFOV` (`zfov_deg`, tolerance 0.01°) and `EISA` (`eis_mode`) of every video chapter, read with `gopro_info` (`src/clicker_calibration/camera_identity.jl`; the Python original is `tools/gpmf_lens_info.py`). A mismatch is an error, because the intrinsics differ: B's 2026-02 profile at ZFOV 138.034 must not run on B's 2026-11 clips at ZFOV 122.113. If the lens is unknown it warns. It also records the `CASN` serial in `calibration_used.json` and errors if it differs from `camera_identity.CASN`;
  - warns outside the validity window;
  - writes `calibration_used.json` into the results folder.
- `default_v2_path(device)` is `src/clicker_calibration/calibrations/clicker_20260209_$(device)_v2.json`. That file is created by T3; until it exists, tests use a fixture under `test/clicker_calibration/fixtures/`.

### T4: `with_clicker_calibration_2`
```julia
with_clicker_calibration_2(f, device::Union{Symbol,AbstractString};
    c_m_s=CLICKER_SITE_SOUND_SPEED_M_S, detection=:dolphin, calibration_path=default_v2_path(device), tdoa_estimator=nothing)
```
- Validates before changing anything.
- Snapshots and restores globals with `_clicker_global_snapshot`/`_clicker_changed_names`.
- `detection=:dolphin` calls `set_device__ophk_acoustic_D3()`; `detection=:clicker` calls `set_device__ophk_acoustic_D3_clicker()`.
- Installs `ACTIVE_CLICKER_CALIBRATION` (a `CalibrationV2` copy carrying `c_m_s`) and `ACTIVE_CLICKER_TOKEN`, plus `imsize`, `fov_angle` (from fx/fy), `ref_channel = 3`, `FILE_device_ID = "ophk_acoustic_D3_$(device)2"`, and `c`/`default_c = c_m_s`.
- TDOA estimator: if `tdoa_estimator !== nothing`, use it. Otherwise, if `default_getTDOA_func === _clicker_tdoas` (left by a v1 activation), use `CLICKER_UNCALIBRATED_TDOA`. Otherwise keep the current one. v2 never installs `_clicker_tdoas`.
- `active_clicker_calibration()`, `tdoa2dir` and `angle2px` then apply v2 through the existing dispatch.

## image_circle (T13): the housing port's visible image circle

In stabilisation Off mode (`eis_mode` `"Off"`, ZFOV 148.277) the frame corners are black: they never see the scene.

- **Key:** top-level `image_circle` in the Off-mode `intrinsics.json`, copied unchanged to the top level of `calibration_v2.json`. Optional (absent or `null` means no mask). Written by `tools/image_circle.py <intrinsics run dir>`, which keeps `intrinsics.before_image_circle.json` as backup. Rerunning `checkerboard_intrinsics.py` rewrites `intrinsics.json` without the key, so run the tool again afterwards.
- **Fields:** `cx`, `cy`, `r`, `margin_px` in output pixels (zero-origin, x right, y down, the `width`×`height` frame); `method` (string), `n_frames`, `fit_rms_px`, `fraction_of_frame_inside` (fraction of pixel centres within `r − margin_px`). `r > 0`, `0 ≤ margin_px < r`, all numbers finite. `margin_px` is a safety margin inwards (default 1% of `r`).
- **Validity:** a projected pixel `(x, y)` is valid only if `x`, `y` are finite and `hypot(x − cx, y − cy) <= r − margin_px`. Otherwise the status is `"outside_image_circle"`, `x = y = NaN`, `valid = in_frame = false`; ray directions are kept. **Never clamp.** The circle does not replace the frame check (`outside_image`).
- **Functions** (`src/clicker_calibration/image_circle.jl`):
  - `_v2_inside_image_circle(circle::AbstractDict, x_px::Real, y_px::Real)::Bool`: the rule above; the fitter calls this one.
  - `_v2_apply_image_circle(calibration, record) -> record`: runtime projection; reads `calibration["image_circle"]`, uses `_v2_inside_image_circle`, and returns already-invalid records and calibrations without the key unchanged. `_pf_project_direction(::CalibrationV2, …)` calls it, so `project_tdoas`/`project_angles` are masked. A plain `Dict` profile (untyped v1 method) is not masked.
  - `validate_calibration_2` checks the optional key.
- **Limit of the model:** the port outline in output pixels is only approximately circular (the Off image is SuperView-warped and the outline is flatter near the bottom corners). The mask is the fitted circle; the deviations are printed by the tool.

## Generic rigs: schema 2.1 (T20, 2026-11-29)

Any camera and any acoustic array of ≥ 3 channels: the rig file `calibrate_rig/rig/1`, profile schema
`clicker-physical-calibration/2.1`, registry `clicker-profile-registry/2.1` and the generic array model, loader,
projection, selection and fit entry are specified in `docs/calibrate_rig_contract.md`. Everything in this 2.0
contract stays valid: 2.0 profiles are read by the 2.1 loader (lifted in memory) and `registry_v2.json` keeps
its 1.0 format.
