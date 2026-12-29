# calibrate_rig contract: rig file, profile schema 2.1, registry 2.1

Owner: T20 (cal2-t3-fit-1116). Status: **implemented (PHASE 2, 2026-11-29)**; spec reviewed by the lead (GO with 4 amendments, folded in). Implements the plan
`reviews/plans/calibrate-rig-turnkey-driver-2026-11-29.md` (rev 3), sections "What is D3/GoPro-specific
today", "Julia" and "Interfaces". Final function signatures: section 6.

Goals:
- any camera (GoPro metadata used when present, never required);
- any acoustic array of ≥ 3 channels, on one recorder;
- GoPro + D3 (rigs A, B) is one preset;
- every existing 2.0 profile, `registry_v2.json` and `select_profile_v2` keep working unchanged.

## 0. Conventions used everywhere

- **Array frame:** x right, y up, z forward (as now), in metres. The origin is arbitrary; only differences
  between sensor positions matter. "Forward" is the side the camera looks to; for a planar array, the array
  plane is z = const and +z is the front hemisphere.
- **Camera frame:** x right, y up, z forward; xn = X/Z, yn = Y/Z. Image pixels: zero-origin, x right,
  y down (as in the 2.0 contract).
- **Delays (TDOA):** one value per sensor, in sensor order, `dt_i = t_i − t_ref` (seconds, or samples with
  `fs`). The reference entry is 0. The far-field model is `(p_i − p_ref)·u = −c·dt_i`, with `u` the unit
  direction **from the array to the source**. This is exactly the sign of the existing
  `project_tdoas` (`uv = −(baseline \ dt)·c`).
- **Rotation:** `rotation_array_to_camera` R maps array-frame vectors to camera-frame vectors (as 2.0).
- **Units:** metres, seconds, Hz, m/s, degrees only where the key says `_deg`.

## 1. Rig file `rig.json` (`calibrate_rig/rig/1`)

Written by the app's rig wizard (or by hand), stored with the campaign, and copied verbatim (plus its
sha256) into every profile it produces.

```json
{
  "schema_version": "calibrate_rig/rig/1",
  "rig_id": "gopro_d3_A",
  "label": "GoPro A on D3 (0.18 m triangle)",
  "camera": {
    "name": "GoPro A",
    "match": {"casn": "C3441325988007"},
    "settings": [
      {"id": "hs_boost", "label": "HyperSmooth Boost",
       "match": {"eis_mode": "HS Boost", "zfov_deg": 122.113}},
      {"id": "hs_eis",   "label": "HyperSmooth On",
       "match": {"eis_mode": "HS EIS",   "zfov_deg": 138.034}},
      {"id": "off",      "label": "Stabilisation off",
       "match": {"eis_mode": "Off",      "zfov_deg": 148.277}}
    ]
  },
  "array": {
    "array_id": "d3_triangle_0p18",
    "sensors": [
      {"id": "h3", "position_m": [0.09, -0.0519615242270663, 0.0], "recorder_channel": 3},
      {"id": "h4", "position_m": [0.0, 0.103923048454133, 0.0],    "recorder_channel": 4},
      {"id": "h5", "position_m": [-0.09, -0.0519615242270663, 0.0], "recorder_channel": 5}
    ],
    "reference": "h5",
    "position_uncertainty_m": 0.001,
    "recorder": {"name": "Zoom F6", "n_channels": 5, "sample_rate_hz": 192000}
  },
  "source": {"kind": "clicker", "band_hz": null, "threshold": null, "min_spacing_s": null},
  "sync": {"method": "camera_audio"},
  "sound_speed_m_s": null,
  "mount": {"mounted_on": "2025-09-01", "remount_declared": false, "rotation_prior_euler_xyz_rad": [0, 0, 0],
            "rotation_prior_sigma_deg": 10.0},
  "frames": {"array": "x_right_y_up_z_forward", "camera": "x_right_y_up_z_forward"}
}
```

### 1.1 Keys

| key | type | rule |
|---|---|---|
| `schema_version` | string | `"calibrate_rig/rig/1"` |
| `rig_id` | string | `[A-Za-z0-9_.-]+`, unique per physical camera+array mounting family; the registry key. Presets: `gopro_d3_A`, `gopro_d3_B` |
| `label` | string | optional, shown to the user |
| `camera.name` | string | user-facing name; also the camera key of last resort (below) |
| `camera.match` | object | how a video is recognised as this camera, any subset of: `casn` (GPMF serial), `make`, `model`, `serial` (container tags via ffprobe). Empty `{}` = "any video given to this campaign" (user asserts it) |
| `camera.video_lag_s` | number, optional | T29 v4: how much later the PICTURE shows what the camera's own sound hears (picture time minus camera-audio time, s, \|x\| ≤ 5). Preparation maps a click to the frame shown at its camera-audio time + this; `video_lag_sd_s` (its sd) and `video_lag_source` (text) go with it. With the sd, a generic-4 fit estimates the lag from the clicker's training blocks and checks it against this value (preregistration_generic_v4); the profile's `timing.video_lag_s` is what the runtime then applies. Absent = 0 (as before) |
| `camera.settings` | array, ≥ 1 | one entry per recording mode that needs its own intrinsics. `id` `[a-z0-9_]+`, unique; `match` any subset of `eis_mode`, `zfov_deg` (±0.01°), `lens_mode` (GPMF), `width`, `height`, `fps` (±0.5%), `codec`. A video's setting is the unique setting whose `match` it satisfies; zero or several matches → the driver asks the user to pick |
| `array.array_id` | string | names the geometry; changes whenever positions change |
| `array.sensors` | array, ≥ 3 | `id` unique string; `position_m` 3 finite numbers; `recorder_channel` 1-based channel index in the recorder file(s); channels unique |
| `array.reference` | string | the `id` of the reference sensor (delays are relative to it) |
| `array.front_hint` | 3 numbers | optional (default `[0,0,1]`); planar arrays only: the side the sources are on (§5.1) |
| `array.position_uncertainty_m` | number | optional (default 0.001); used only for the validity tolerance (§4.2) |
| `array.recorder` | object | `name`; `n_channels` (expected; mismatch = refusal with a message); `sample_rate_hz` null = read from the file, or a number that must match the file |
| `source` | object | `kind` ∈ `clicker`, `pinger`, `tap`, `other`; `band_hz` [lo, hi]; `threshold` (detector-specific, null = the kind's default); `min_spacing_s`. The `clicker` defaults are today's preset values (T21 owns the defaults table) |
| `sync` | object | `method` ∈ `camera_audio`, `marked_event`, `offset`, `sync_tone` (T29); `offset` also needs `offset_s` (t_video = t_rec + offset_s); `marked_event` is filled by the UI (`events: [{t_video_s, t_rec_s}]`); `sync_tone` needs `recorder_channel` (the channel carrying the tone, not a sensor's) and takes `band_hz` [lo, hi] (default 2900–3100 Hz) and, T29 phase 2, `end_band_hz` [lo, hi]: a second tone near the end of each recording (the old device plays 3 kHz at the start and 2 kHz at the end), used as a second anchor so the clock drift is measured; T29 v4 `timing` ∈ `matched_filter` (default: the bursts are timed with a matched filter) or `onset` (the phase-1 envelope-onset rule). Optional `mode` ∈ `continuous` (default), `per_recording` (T29: each video file has its own recorder file; every pair is synced on its own). Details: docs/calibrate_rig_sync.md |
| `sound_speed_m_s` | number or null | 1400–1600 in water (or 300–360 in air if `medium: "air"`); null = site default `CLICKER_SITE_SOUND_SPEED_M_S`. T29: the generic fit (preregistration_generic_v1) fits at this speed (or at a speed measured for the calibration take, fit config `sound_speed_m_s`); the D3 presets keep protocol 6's 1530 m/s |
| `medium` | string | optional `"water"` (default) or `"air"` (only changes the sound-speed range check) |
| `mount` | object | optional. `mounted_on` ISO date (start of the profile validity window); `remount_declared` (relaxes acceptance's "rotation within 2° of the previous profile"); `rotation_prior_euler_xyz_rad` + `rotation_prior_sigma_deg` (rough prior for pre-check positions and as the fit's starting point; never a fit constraint) |
| `frames` | object | fixed strings, present so a reader can check the convention; any other value is refused |

### 1.2 Refinements to the plan's draft, and why

1. **`schema_version`, `label`, `frames` made explicit.** These make the file self-describing. A hand-written
   file with a y-down convention is refused instead of silently mirrored.
2. **`reference` is a sensor `id`, not a channel number.** The 2.0 profile carries two reference numbers,
   `reference_channel` 3 (index among the selected channels) and `reference_physical_channel` 5. That was a
   source of confusion. One name removes it, and the profile derives both numbers from it.
3. **`camera.settings` is a list with `match` rules, not a bare list of names.** Selection needs a
   machine-checkable "which setting is this video" rule. For GoPro it is EISA+ZFOV, exactly as
   `select_profile_v2` uses today. For a generic camera it is resolution/fps/codec plus a user-named setting.
4. **`mount` added.** Three needs: the validity window start, the acceptance rule "unless a remount is
   declared", and the rough rotation that PC2 needs for uncalibrated positions. The plan names all three; the
   draft had no home for them.
5. **One recorder per array (refusal otherwise).** A TDOA needs sample-synchronous channels. Two recorders
   would need a clock model nobody has validated. `array.recorder` is therefore one object; a multi-file
   recording (chapters) is still one recorder.
6. **`position_uncertainty_m`.** The validity test for non-planar arrays (§4.2) needs a tolerance with
   physical units. It is part of the rig, not a magic number in code.
7. **`sound_speed_m_s` nullable + `medium`.** The site default stays the single source of truth. Air is
   allowed so a lab test (microphones, tapping) is not refused by the water range check.

### 1.3 Refusals (plain language; the driver shows them as checklist FAIL items)

| condition | message (shortened) |
|---|---|
| < 3 sensors | "The array has only N sensor(s). At least 3 are needed to find a direction. Add the missing sensors in the rig settings." |
| all sensors on one line (collinear; §4.1) | "All sensors lie on one line, so a direction cannot be found (it is only known up to a cone). Check the sensor positions, or use an array whose sensors are not in a line." |
| sensors closer than 1 cm to each other | "Sensors X and Y are at the same place. Check their positions." |
| duplicate ids or channels, unknown reference, channel > n_channels | names the item to fix |
| two recorders | "Not supported yet: the channels must be sample-synchronous. Record all sensors on one recorder." |
| unknown `frames` value | "This rig file uses an unsupported axis convention." |

## 2. Profile schema 2.1 (`clicker-physical-calibration/2.1`)

A 2.1 profile is a 2.0 profile with the D3-fixed parts made explicit, plus rig and camera identity.
**All 2.0 keys keep their meaning and are still written** (so `load_calibration_2` readers of a lifted copy,
and the existing projection code, keep working for D3-shaped 2.1 profiles). The changes:

| key | 2.1 rule |
|---|---|
| `schema_version` | `"clicker-physical-calibration/2.1"` |
| `rig_id` | string; the rig file's `rig_id` |
| `rig` | object; the rig file verbatim, plus `rig_sha256` |
| `array` | object `{array_id, sensor_ids [N], recorder_channels [N], reference_sensor, reference_index (1-based in sensor order), planar (bool), normal_array (unit 3-vector or null), aperture_m}` |
| `geometry_m` | N×3 rows, N ≥ 3, in sensor order; the D3 check is **not** applied in 2.1 |
| `physical_channels` | = `array.recorder_channels` (kept for the 2.0 readers) |
| `reference_channel` | = `array.reference_index` |
| `reference_physical_channel` | = the reference sensor's recorder channel |
| `relative_delay_offsets_s` | N zeros (still exactly zero) |
| `device` | optional in 2.1 (string or null). Present ("A"/"B") only for the GoPro+D3 preset so the 2.0 runner stays usable |
| `camera_identity` | object, see 2.1 below |
| `setting_id` | string; the rig setting this profile is for |
| `lens` | `{family, params, source}`; families in 2.2 below |
| `camera` | `fx, fy, cx, cy, k1, k2` always present (the pinhole view, as 2.0) |
| `width`, `height` | from the calibration video, any size (not fixed to 2704×1520) |
| `image_circle` | optional, as 2.0 (T13 rule) |
| `lens_mode`, `zfov_deg`, `eis_mode`, `camera_chain` | kept, **nullable** (GoPro only) |
| `estimator_spec.sample_rate_hz` | the recorder's fs |
| `timing` | optional (T29 v4): `video_lag_s` (the picture lag the runtime applies: picture time minus camera-audio time, s), `video_lag_sd_s`, `status` (`estimated from the clicker training blocks`, `prior (estimate fell back)` or `declared`), `prior` (the rig's value, sd, source), `estimate_s`, `n_events`, `within_check`, `preparation_lag_s`, `frames_off`. Written only when the rig declares a lag. Runtime: this value, a warning when the rig file says otherwise; without it the rig's `camera.video_lag_s`, else 0 |
| everything else | unchanged from 2.0 (`rotation_*`, `sound_speed_*`, `valid_from/until`, `model_ladder_choice`, `metrics`, `fit_status`, `provenance`, `event_gate`, `eis_correction`, ...) |

### 2.1 `camera_identity` block

```json
{"source": "gpmf" | "container" | "user",
 "name": "GoPro A",
 "gpmf": {"CASN": "...", "CAME": null, "LINF": "...", "EISA": "HS Boost", "ZFOV": 122.113, "VFOV": "S"} | null,
 "container": {"make": "...", "model": "...", "serial": "...", "width": 2704, "height": 1520,
               "fps": 59.94, "codec": "hevc"} | null}
```
- Two programs write this record, with the same values: `identify_media` (`src/clicker_calibration/camera_identity.jl`, used
  when a recording is processed) and `tools/media_identity.py` (used by the calibration app).
  `test/calibrate_rig/prepare/test_camera_identity.jl` compares them; change both together.
- `source = "gpmf"` when GPMF was read; `gpmf` filled, `container` also filled (always available from ffprobe).
- `source = "container"` when only container tags exist.
- `source = "user"` when neither gives a serial; then `name` is the only identity.
- **Camera key** (used by selection): GPMF `CASN`, else container `serial`, else `make|model|name`.
  2.0 profiles: `CASN` at the top of `camera_identity` (2.0 layout) is read as the camera key.
- T29/I06: ONE key function everywhere: `camera_key_2_1` (Julia) = `media_identity.canonical_camera_key` (Python),
  with `name` = the rig's `camera.name`; missing parts stay as empty slots (`TestMaker|TC-1|TestCam`, `||TestCam` when
  the files carry no identifying metadata at all). The board output (intrinsics.json `camera_identity` + `camera_key`,
  generic rigs), the session (one identity per chapter, which must agree), the fit, acceptance (`_acc_camera_key`), install
  and runtime selection (`set_rig_calibration!`, `run_contiguous_folders_calibrated_2_1`: the recording's identity gets the
  rig's camera name) all use it.

### 2.2 Lens families

All in the camera frame of §0; `lens.params` per family. Invalid projection returns NaN with status
`invalid_distortion`; invalid unprojection returns `(NaN, NaN)`; nothing is clamped (as 2.0).

| family | params | definition |
|---|---|---|
| `pinhole` | `{}` | 2.0: uses `camera` (`fx, fy, cx, cy, k1, k2`, radial only). Unchanged |
| `brown_conrady` (new) | `{fx, fy, cx, cy, k1, k2, k3, p1, p2}` | OpenCV `calibrateCamera` 5-coefficient model, converted to y up: with `x' = xn`, `y' = −yn` (OpenCV y down), `r² = x'²+y'²`, `x'' = x'(1+k1r²+k2r⁴+k3r⁶) + 2p1x'y' + p2(r²+2x'²)`, `y'' = y'(...) + p1(r²+2y'²) + 2p2x'y'`, pixel `(cx + fx·x'', cy + fy·y'')`. Valid only where `1+k1r²+k2r⁴+k3r⁶ > 0` and its radial derivative `1+3k1r²+5k2r⁴+7k3r⁶ > 0`, and `Z > 0`. Unproject by Newton (from the distorted point); fails (NaN) unless it reprojects to 1e-10 inside the valid region |
| `fisheye` | `{fx, fy, cx, cy, k1, k2, k3, k4}` | 2.0 definition (OpenCV fisheye = **Kannala–Brandt**, θ-polynomial). Equidistant = KB with `k1..k4 = 0`; it is not a separate family. Like every family, projection needs `Z > 0` (the 2.0 rule; wider-than-180° lenses are not supported) |
| `superview` | 2.0 | unchanged |
| `superview2d` | 2.0 | unchanged |

`camera` for `brown_conrady` and `fisheye` holds `fx, fy, cx, cy` and `k1, k2` (a pinhole approximation) so
the 2.0 key stays filled. The lens family is chosen by S2 (checkerboard, held-out whole clips); SuperView
families are offered only for GoPro (or when the user selects them).

**Fit support.** `fit_constrained_v2_1_session` accepts lens priors of the families `pinhole` (radial k1, k2),
`brown_conrady` (T29: M1 scales fx and fy; the M2 diagnostic scales k1, k2, k3; p1, p2 are kept), `fisheye`,
`superview` and `superview2d`. The checkerboard tool reports its `pinhole_k5` variant (k1 k2 p1 p2 k3) as
`brown_conrady` (T29). Which family S2 picks: the rule of preregistration_generic_v1 (`lens_family_selection`): the
simplest family within 5% of the best held-out board RMS; every family's score is in intrinsics.json
`selection.lens_family_choice`. No camera name decides it. T29 phase 2: preregistration_generic_v2 (the default for
rigs other than the GoPro + D3 presets; the driver passes `--lens-rule generic-2`) amends only that rule: for a camera
that is not a GoPro (no GPMF CASN/ZFOV in the board clips) brown_conrady with fx ≠ fy (`pinhole_k5_fxfy`, written as
`brown_conrady` with fx and fy apart) is also a candidate, after fx = fy in the simplicity order, so it is chosen only
when the fx = fy variant is more than 5% worse than the best.

### 2.3 Lifting 2.0 → 2.1 (in memory; the file on disk is never rewritten)

`load_calibration_2_1(path)` accepts 2.0 and 2.1. A 2.0 profile is first validated by the existing
`validate_calibration_2`, then lifted:
- `schema_version` → kept as read in `"source_schema_version"`; the in-memory object reports 2.1;
- `rig_id` = `"gopro_d3_" * device`; `rig` = the A/B preset of §4 (marked `"lifted_from_2_0": true`);
- `array` = `{array_id "d3_triangle_0p18", sensor_ids ["h3","h4","h5"], recorder_channels [3,4,5], reference_sensor "h5", reference_index 3, planar true, normal_array [0,0,1], aperture_m 0.18}`;
- `camera_identity` → `{source "gpmf", name "GoPro " * device, gpmf {CASN, CAME, LINF, EISA = eis_mode, ZFOV = zfov_deg, VFOV = lens_mode}, container null}`;
- `setting_id` from `eis_mode`: `"HS Boost"` → `hs_boost`, `"HS EIS"` → `hs_eis`, `"Off"`/`"N/A"` → `off`;
- everything else unchanged. Projection of a lifted 2.0 profile through the 2.1 code must equal the 2.0 code to ≤ 1e-9 px (PHASE 2 equivalence test).

## 3. Registry 2.1 (`clicker-profile-registry/2.1`)

### 3.1 Files

- The installed `registry_v2.json` (schema 1.0) **is not changed in format**, so `select_profile_v2` and
  the 2.0 runner keep working. Only the allowed `valid_until` close (plan, Install rule) may touch it.
- New installs go into `registry_v2_1.json` in the same directory (schema 2.1).
- `select_profile_v2_1` reads both: 1.0 entries lifted (3.3), then 2.1 entries.
- `CLICKER_REGISTRY_V2` (env) overrides the location:
  - a file: only that file is read (1.0 or 2.1, detected by `schema_version`);
  - a directory: `registry_v2.json` and `registry_v2_1.json` inside it, each optional.
  - Tests set it to a temporary directory and never read the installed registry.

### 3.2 Entry

```json
{"rig_id": "gopro_d3_A", "setting_id": "hs_boost", "camera_key": "C3441325988007",
 "setting_match": {"eis_mode": "HS Boost", "zfov_deg": 122.113},
 "valid_from": "2026-11-25", "valid_until": null,
 "file": "gopro_d3_A__hs_boost__20261125.json", "sha256": "...",
 "status": "fitted" | "provisional" | "superseded", "reasons": ["..."], "note": "...", "source": "...", "installed": "ISO datetime"}
```

### 3.3 Selection

`select_profile_v2_1(; rig_id, camera_identity, setting_id=nothing, recording_date, registry_path=env/default)`:
0. Drop entries with `status` `superseded` (re-installed within the same campaign, §7.3); the error listing still
   shows them, marked `[superseded]`.
1. Keep entries with the same `rig_id` and the same camera key (an entry's `camera_key` null matches any).
2. Setting:
   - when `setting_id` is given, keep entries with that id;
   - otherwise keep entries whose `setting_match` the recording's identity satisfies (same tolerances as §1.1;
     `"Off"` ≡ `"N/A"` as now).
3. Keep entries whose `[valid_from, valid_until]` contains `recording_date`.
4. Exactly one must remain. Otherwise error with a plain message listing the installed entries for that rig,
   as `select_profile_v2` does. A sha256 mismatch of the file is an error. Warnings (provisional,
   near a window edge) are returned, not logged.

Lifting of a 1.0 entry: `rig_id = "gopro_d3_" * device`, `camera_key = CASN`,
`setting_match = {eis_mode, zfov_deg}`, `setting_id` from `eis_mode` (2.3), `reasons = []`, other keys copied.
For the same inputs, selecting a lifted entry returns the same file as `select_profile_v2`.

## 4. Presets A and B (rig.json)

Stored as `src/clicker_calibration/rigs/gopro_d3_A.json` and `gopro_d3_B.json` (new files, PHASE 2).
They differ only in `rig_id`, `label`, `camera.name`, `camera.match.casn`, `mount`. B's `hs_eis` setting
matches ZFOV 138.034 (B's 2026-02 data) and its `hs_boost` 122.113 (2026-11). B has been in use only since ~2026-02 (no 2025 data).

```json
{"schema_version": "calibrate_rig/rig/1", "rig_id": "gopro_d3_B", "label": "GoPro B on D3 (0.18 m triangle)",
 "camera": {"name": "GoPro B", "match": {"casn": "C3441327549773"},
   "settings": [{"id": "hs_boost", "match": {"eis_mode": "HS Boost", "zfov_deg": 122.113}},
                {"id": "hs_eis",   "match": {"eis_mode": "HS EIS",   "zfov_deg": 138.034}},
                {"id": "off",      "match": {"eis_mode": "Off",      "zfov_deg": 148.277}}]},
 "array": {"array_id": "d3_triangle_0p18",
   "sensors": [{"id": "h3", "position_m": [0.09, -0.0519615242270663, 0.0], "recorder_channel": 3},
               {"id": "h4", "position_m": [0.0, 0.103923048454133, 0.0], "recorder_channel": 4},
               {"id": "h5", "position_m": [-0.09, -0.0519615242270663, 0.0], "recorder_channel": 5}],
   "reference": "h5", "recorder": {"name": "Zoom F6", "n_channels": 5, "sample_rate_hz": 192000}},
 "source": {"kind": "clicker", "band_hz": null, "threshold": null, "min_spacing_s": null},
 "sync": {"method": "camera_audio"}, "sound_speed_m_s": null,
 "mount": {"mounted_on": "2026-02-01", "remount_declared": false},
 "frames": {"array": "x_right_y_up_z_forward", "camera": "x_right_y_up_z_forward"}}
```
- Positions: in the preset JSON they are written to 17 significant digits. The loader checks them
  against `clicker_geometry()` to 1e-12, so the D3 path stays bit-identical. `source` nulls mean "the clicker
  defaults of today's prepare" (T21).
- A: `casn` `C3441325988007`, `mounted_on` `2025-09-01`.
- The mount note for B: the Feb→Nov rotation differs by 3.1–3.6° (T3 gated analysis). Whether that was a
  remount is open; the preset does not declare one.

## 5. Array model (array_model.jl) — behaviour fixed here, signatures in §6

Input: delays (§0), geometry N×3, reference index, c. Baselines `B_i = p_i − p_ref` (i ≠ ref), (N−1)×3,
and `b_i = −c·dt_i`.

### 5.1 Classification (from geometry only, at load time)
SVD of the centred positions, singular values `σ1 ≥ σ2 ≥ σ3`:
- `σ2 / σ1 < 1e-3` → **collinear** → refused (§1.3).
- `σ3 / σ1 < 1e-3` → **planar**. The normal `n` is oriented towards `array.front_hint` (optional unit
  3-vector in the array frame, the half-space the sources are in; default `[0,0,1]`), i.e. `n·hint > 0`.
  Refused only when the hint lies in the array plane (`|n·hint| < 1e-3`): "The sensors lie in a plane that
  contains the forward direction, so the program cannot tell which side the sounds come from. In the rig
  settings, set 'front_hint' to a direction pointing to the side where the sounds are." The D3 (plane z = 0,
  default hint) is unchanged: n = [0,0,1].
- otherwise **non-planar**.

### 5.2 Direction
- **Planar** (N ≥ 3): least squares in the plane, giving the in-plane component `w`, with
  `|w|² = disk ≤ 1` required (status `impossible_tdoa` otherwise, never clamped). Then
  `u = w + sqrt(1 − disk)·n` (the front hemisphere). For N = 3 with the D3 geometry, this is
  **algebraically the existing formula**; the code keeps the existing operations for that case so the result is
  bit-identical.
- **Non-planar** (N ≥ 4): unconstrained least squares `v = argmin |B v − b|²` (the full sphere), then
  `u = v/|v|`. Validity: `| |v| − 1 | ≤ tol_norm`, with
  `tol_norm = 3·(σ_t·c + position_uncertainty_m)/ aperture_m` (σ_t = 1 sample by default). Status
  `impossible_tdoa` when it fails. A planar-only "front" check does not exist here: rays behind the camera
  get `behind_camera` at projection.
- Returned record: `u`, `valid`, `status`, `residual_s` (RMS of `B u/c + dt` over non-reference sensors,
  seconds), `norm` (planar: `sqrt(disk)`, the in-plane radius; non-planar: `|v|`, 1 is ideal).
- Bit-identity: for the D3 (plane z = const, default hint) the code uses the exact operations of
  `project_tdoas` (the same `B \ dt` solve, `-x*c`, `sqrt(1 − disk)`), so rays are bit-identical (tested).

### 5.3 Single-rig per-click quality (for T17's outlier study)
- `residual_s` (above) needs redundancy: it is identically 0 for N = 3 planar (exactly determined).
- For the D3 (N = 3) the single-rig metrics are:
  - `closure_samples`: the GCC triplet closure `τ12 + τ23 + τ31` from prepare (already computed there);
  - `disk` (how far inside the unit disk; near 1 = grazing, poorly conditioned);
  - `angle_gain_deg_per_sample`: the delay-to-direction error gain for that `u` (spectral norm of the
    Jacobian du/d(dt), times 1/fs), i.e. the worst angular error per sample of delay error. It is what turns
    a 1-sample error into degrees; it grows towards grazing directions.
- Exposed as one record `{residual_s, closure_samples, disk_or_norm, angle_gain_deg_per_sample, n_redundant,
  status}`, so one flag rule works for every array. `n_redundant` = N−3 (planar) or N−4 (non-planar);
  `residual_s` is informative only when it is > 0. The flag thresholds are T17's (outlier study).

### 5.3b Runtime use (many clicks; for T23)
`delays_to_direction`, `click_quality` and `project_tdoas_2_1` accept an `N_clicks × N` delay matrix (one row
per click) and return column-oriented results (vectors/matrices plus a `status::Vector{String}` per click,
§5.4). The array model (baselines, factorization, pseudo-inverse, plane basis) is precomputed once per
profile (`ArrayModel`, `ProfileProjector`); the per-click loop allocates nothing beyond the outputs (tested:
< 200 B per click including the outputs; ~2 µs per click). Vector input returns one record with the field names
of the 2.0 `project_tdoas` record.

### 5.4 Pixel status reasons (shared with T17)
`ok`, `nonfinite_tdoa`, `invalid_reference`, `impossible_tdoa`, `behind_camera`, `invalid_distortion`,
`outside_image_circle`, `outside_image` (finite but off the frame; `in_frame = false`, pixel kept, as now). "In the
frame" is zero-origin and half-open everywhere (projector, writers, gallery; `pixel_in_image_2`):
`0 <= x < width`, `0 <= y < height` (T28).
Also emitted by the code (as in 2.0): `nonfinite_projection` (the lens returned a non-finite pixel) and, for angle
input, `nonfinite_angle`, `invalid_elevation`, `back_array_branch` (planar arrays: a direction behind the array).
T17's `pixel_status_from_angles_2` adds `no_direction` (NaN angle kept by the runner, §7.4).

## 6. Function signatures (final)

All inside `module ClickerCalibration` (exported). New files only; the 2.0 functions are untouched.

### `src/clicker_calibration/array_model.jl`
```julia
ArrayModel(positions::AbstractMatrix; reference_index=N, ids=nothing, channels=nothing,
           front_hint=[0,0,1], position_uncertainty_m=0.001) -> ArrayModel      # refusals: ArgumentError, plain text
validate_rig(rig::AbstractDict) -> Dict{String,Any}         # calibrate_rig/rig/1, §1; ArgumentError on refusal
load_rig(path) -> Dict{String,Any}                           # validated; adds "rig_sha256"
rig_preset_path(name) -> String                              # "A"/"B"/"gopro_d3_A"/"gopro_d3_B" -> src/clicker_calibration/rigs/*.json
rig_array(rig) -> ArrayModel
array_from_profile(profile) -> ArrayModel                    # 2.1 array block, or the D3 for 2.0
is_d3_array(am) -> Bool
delays_to_direction(am, delays::AbstractMatrix; c, fs=nothing, units="samples", offsets_s=nothing, timing_sigma_s=nothing)
    -> (U::3×n, valid::BitVector, status::Vector{String}, residual_s, norm)
delays_to_direction(am, delays::AbstractVector; ...) -> (u, valid, status, residual_s, norm)
click_quality(am, delays::AbstractMatrix; c, fs, units="samples", closure_samples=nothing)
    -> (residual_s, closure_samples, disk_or_norm, angle_gain_deg_per_sample, n_redundant, status, U, valid)
click_quality(am, delays::AbstractVector; ...) -> same fields, scalars (u instead of U)
angle_gain_deg_per_sample(am, u; c, fs) -> Float64
```
`delays`: one row per click, N columns (sensor order, reference = 0; a non-zero reference gives
`invalid_reference`) or N−1 columns (non-reference sensors in order).

### `src/clicker_calibration/calibration_v2_1.jl`
```julia
validate_calibration_2_1(raw) -> CalibrationV2               # 2.1 checked; 2.0 validated by validate_calibration_2, then lifted
load_calibration_2_1(path) -> CalibrationV2
lift_calibration_2_0(profile) -> Dict{String,Any}           # §2.3, in memory
camera_key_2_1(camera_identity) -> String or nothing         # §2.1
profile_projector(profile; c_m_s=nothing) -> ProfileProjector  # precomputed; c_m_s = runtime sound speed
project_tdoas_2_1(profile_or_projector, delays::AbstractMatrix; fs=nothing, units="samples", c_m_s=nothing)
    -> (x, y, valid, status, in_frame, direction_array::3×n, direction_camera::3×n, residual_s, norm)
project_tdoas_2_1(profile_or_projector, delays::AbstractVector; ...) -> (x, y, valid, status, direction_array, direction_camera, in_frame)
project_angles_2_1(profile_or_projector, angles::AbstractMatrix|AbstractVector; units="radians") -> same shapes
calibration_v2_1_profile(; rig, setting_id, rotation, lens, width, height, sound_speed_m_s, model_ladder_choice,
    metrics, provenance, camera_identity, sample_rate_hz, valid_from=nothing, valid_until=nothing,
    lens_mode=nothing, zfov_deg=nothing, eis_mode=nothing, extra=Dict()) -> Dict      # validated 2.1 profile
write_calibration_v2_1(path; same kwargs) -> Dict
```
Plus the `brown_conrady` methods of `_v2_lens_project` / `_v2_lens_unproject`. Projection reuses every 2.0 lens
method and `_v2_inside_image_circle`; for lifted 2.0 profiles the pixels equal the 2.0 code (0.0 px difference on
all 8 installed profiles, 3000 random delay sets each; tested ≤ 1e-9 px).

### `src/clicker_calibration/profile_registry_v2_1.jl`
```julia
default_registry_location_v2_1() -> String                   # ENV CLICKER_REGISTRY_V2 (file or dir), else the calibrations dir
registry_files_v2_1(location) -> Vector{String}
load_registry_v2_1(location=default) -> Vector{Dict}         # 1.0 entries lifted (lift_registry_entry_1_0), 2.1 entries checked
setting_matches_2_1(match, camera_identity) -> Bool
select_profile_v2_1(; rig_id, camera_identity, recording_date, setting_id=nothing,
                    registry_location=default) -> (path, entry, warnings)
```
Install naming (T17): `<rig_id>__<setting_id>__<YYYYMMDD>.json` in the registry directory, entry appended to
`registry_v2_1.json`.

### `src/clicker_calibration/fit_v2_1.jl`
```julia
fit_constrained_v2_1_session(dir; rig, out_dir, preregistration, lens_prior, setting_id=nothing,
    transfer_profiles=String[], fit_status_label=nothing, threads=true, event_gate=:none,
    sound_speed_m_s=nothing) -> Dict   # report
```
- `rig`: rig.json path or Dict. Protocols 4–6 (same preregistrations), same model ladder, selection, gate,
  single held-out replay, deployment refit, transfer test, coverage, sound-speed sensitivity.
- T29: also the generic protocols (`calibration_records/preregistration/preregistration_generic_v1.json`,
  `constrained_v2_protocol_generic_v1()`, and its phase-2 amendment `preregistration_generic_v2.json`,
  `constrained_v2_protocol_generic_v2()`, which changes only the lens-family rule, and `preregistration_generic_v3.json`,
  `constrained_v2_protocol_generic_v3()`, the default since T29 phase 2, which also makes the closure gate a TIME,
  |closure| / fs < 0.5/192000 s = 2.6 µs, the strictness 0.5 sample has at the presets' 192 kHz, at any sample rate;
  all in `fit_generic_2.jl`): the fit speed is `sound_speed_m_s` (a speed measured
  for the calibration take), else rig.json's, else the site default (recorded in `provenance.sound_speed`); the
  c-sensitivity refits are at ±2%; the M1 focal factor is searched in [0.8, 1.25] × the checkerboard lens; the gate is
  the generic one (valid GCC direction at that speed, |GCC pair closure| < 0.5 sample, the delay misfit ≤ 1 sample where
  the array has redundancy, the partner rig's match when one recorded too); the uncalibrated baseline uses that speed.
  Under the D3 protocols a `sound_speed_m_s` other than 1530 is refused.
- T29/I03: only the estimators the session has: gcc always, srp only when estimator_review.csv has valid srp rows
  (`selection.json` `inputs.estimators_available`). T29/I05: an image circle is required only for a GoPro (GPMF / ZFOV)
  in stabilisation Off; the profile records `provenance.stabilisation_source`, `image_circle_source` and
  `image_circle_required`.
- **Session inputs** (T21's generic prepare writes them): the `prepare_v2` files with N delay columns:
  `events.csv` `minmax2_d1..d<N>` (sensor order, reference = 0, samples) and optional `gcc_closure_samples`;
  `estimator_review.csv` `d1..d<N>`; `split.json`, `session.json`, sealed annotations. `event_iori.csv` is
  optional: without it, EIS stage B is "not applicable" and the convention is `none`. `session.json` may carry
  `rig_id` (must match), `camera_identity` (§2.1) or GoPro fields / `container`, and `recording_date`
  (else the first `recorder_files[].bext_date`, else `rig.mount.mounted_on`).
- **Outputs** in `out_dir`: `selection.json`, `evaluation.json`, `calibration_v2_1.json` (schema 2.1),
  `report.json`, `comparison.md`, `predictions.csv`.
- **Uncalibrated baseline**: for the D3 array, the 2.0 D3 baseline (metrics keep the `heldout_d3_baseline` and
  `d3_baseline_in_sample` keys); otherwise identity mounting through the prior lens, rays at c = 1540 m/s.
  Always also reported as `heldout_uncalibrated_baseline` / `uncalibrated_in_sample` with `baseline_kind`.
- **Mechanism**: delays are an `ArrayDelays <: AbstractMatrix` (rows = events, columns = sensors, seconds)
  carrying the `ArrayModel`; a new method `_cf_acoustic(::ArrayDelays, c; offsets)` makes every existing fitter
  step (`_cf_with_c`, M3 offsets, `_cf_fit_angles`, `_cf_fit_pixels`) use the rig array. The M3 diagnostic's two
  offsets apply to the first two non-reference sensors.
- **Equivalence (D3)**: refitting all six 2026-11-25 gated r2 sessions (On/Boost/Off × A/B, protocol 6) through this
  entry gives the same selection, EIS convention, gate counts, R, focal and medians with max difference 0.0
  (`calibration_runs/clicker_20261125/constrained_v2_1_equiv/equivalence.json`).

### Presets and fixtures
`src/clicker_calibration/rigs/gopro_d3_A.json`, `gopro_d3_B.json` (positions bit-equal to `clicker_geometry()`);
test fixtures `test/clicker_calibration/fixtures/rig_tetra_testcam.json` (4-hydrophone tetrahedron, generic
1080p camera, container serial) and `intrinsics_pinhole_synthetic_1920x1080.json`.

### Known limits
- CSV parsing: a device/rig label such as `T` or `F` is read as a Boolean by CSV.jl; generic prepare should
  write device labels of 2+ characters.
- One recorder per array; lenses with projection only for `Z > 0`; `brown_conrady` not yet fittable.

## 7. Fit, acceptance and install (S6/S7; T17)

Owner: T17 (cal2-t17-accept-1129); pasted by T20 on 2026-11-29 from `calibration_runs/t17/contract_section_fit_install.md` (updated version: supersede rule and redo).

### 7.1 `tools/run_clicker_fit_install_v2.jl CONFIG.json`

One CONFIG per (rig, setting, session). Paths are relative to the CONFIG file's folder.

| key | type | rule |
|---|---|---|
| `schema_version` | string | `"calibrate_rig/fit_install_config/1"` (`schema` accepted too) |
| `rig_path` | path or null | rig.json; null only for the D3 presets (`gopro_d3_A/B`) |
| `rig_id` | string | required unless `rig_path` gives it; must equal the rig file's |
| `device` | `"A"`/`"B"` or null | only for the 2.0 D3 fit path; derived from `gopro_d3_X` when absent |
| `setting_id` | string | required; `[a-z0-9_]+` |
| `campaign`, `campaign_date` | string, ISO date | `campaign_date` required; the default `valid_from`. `campaign` is the campaign id recorded in every registry entry; without it a re-install cannot supersede (§7.3) |
| `sessions` | [path] | exactly ONE sealed session for now (several are refused, with a message) |
| `lens_prior` / `intrinsics_dir` | path | intrinsics.json, or `<intrinsics_dir>/intrinsics.json`; required when the fit runs |
| `fit_preregistration` | path | default `calibration_records/preregistration/preregistration_v6.json` (tracked; T28) for the GoPro + D3 presets, `preregistration_generic_v3.json` for every other rig (T29 phase 2; amends `_v2`, which amends `_v1`; both stay valid) |
| `sound_speed_m_s` | number | optional (T29): the speed of the calibration take for the generic protocol; the driver writes the rig's |
| `event_gate` | string | `"primary"` (default) or `"none"` |
| `transfer_profiles` | [path] | optional |
| `precheck_verdict` | path | optional; recorded in acceptance.json |
| `lens_coverage_verdict` | path | optional PC1/S1 verdict (`pass` or `verdict` PASS/LOW, `low_regions`); else the fit report's lens coverage |
| `clicker_coverage` | path | optional T22 coverage for this setting; its counts are used only when `position_source == "marked"`, otherwise the fit's marked, gated clicks are counted (with a warning) |
| `remount_declared` | bool | default: rig.json `mount.remount_declared`, else false |
| `out_dir` | path | writes `fit/`, `acceptance.json`, `install.json`, `fit_install_log.json` |
| `stages` | ["fit","acceptance","install"] subset | default all; `install: false` = fit + acceptance |
| `redo` | ["acceptance","install"] subset | re-run these stages although they are done (e.g. after declaring a remount); the earlier `acceptance.json`/`install.json` is kept as `<name>.<UTC stamp>.json`; `"fit"` is refused (use a new `out_dir`) |
| `registry` | path or null | file or directory (§3.1); null = `CLICKER_REGISTRY_V2`, else the installed `calibrations/` |
| `valid_from`, `note`, `dry_run` | ISO date, string, bool | `valid_from` defaults to `campaign_date`; `dry_run` writes the install plan only |

Behaviour:
- Resumable. A complete `fit/` is reused and an existing `acceptance.json` is kept (unless `redo`). The install
  is skipped only when `install.json` records the same candidate and acceptance sha256. A changed verdict installs
  again, which supersedes this campaign's earlier entry (§7.3). A half-written `fit/` is refused, with a message.
- Fit: `fit_constrained_v2_1_session(session; rig, setting_id, out_dir, preregistration, lens_prior,
  transfer_profiles, event_gate)` when a rig file is given; otherwise `fit_constrained_v2_session` (D3).
- Exit code 0 when the requested stages ran, whether the result is fitted or provisional; 1 on an error.
  The plain-language message is in `fit_install_log.json` (`status`, `message`, per-stage `status`/`message`).

### 7.2 `acceptance.json` (`clicker-acceptance/1.0`)

Written by `acceptance_v2(fit_dir; preregistration, previous_profile, remount_declared, lens_coverage_verdict,
clicker_coverage, out_path)`. Rules: `calibration_records/preregistration/acceptance_v1.json`.

Keys:
- `status` `fitted` | `provisional`;
- `summary` (plain language);
- `criteria` [`{id, title, result: pass|fail|not_applicable|missing_input, value, threshold, detail, reason, action, source, warnings}`];
- `reasons`, `actions`, `warnings`;
- `preregistration` `{id, path, sha256}`;
- `inputs` (paths + sha256);
- `rig_id`, `setting_id`, `campaign`, `precheck_verdict`.

The criterion ids are `lens_coverage`, `heldout_accuracy`, `beats_baseline`, `clicker_regions` and
`rotation_stability`. Any `fail` or `missing_input` makes the status `provisional`. Since T28 an absent or
unusable `predictions.csv` (held-out block membership unknown) makes `heldout_accuracy` `missing_input` (no
leave-block-out fallback), and a lens coverage from `report.json` must list all nine regions (an absent region is
`missing_input`).

### 7.3 Install (`install_profile_v2_1`, `install.json`)

- The profile file is new: `<rig_id>__<setting_id>__<yyyymmdd>.json`, or the next free `__r2`, `__r3`… when the
  name is taken (a same-campaign revision, or an unlisted file). Its content is the candidate plus `valid_from`,
  `valid_until = null` and an `install` block `{status, reasons, rig_id, setting_id, source {path, sha256},
  acceptance {path, sha256}, campaign, supersedes, installed_utc}`.
- The 2.1 entry has the §3.2 keys plus `source_sha256`, `acceptance_sha256`, `campaign` and `supersedes` (files).
- The only edit of an existing entry: the previous open-ended entry of the same rig + setting + camera key that
  starts before `valid_from` gets `valid_until = valid_from − 1 day`. This applies to `registry_v2.json` or
  `registry_v2_1.json`.
- **Same campaign again** (acceptance re-run after a remount declaration or a fixed bug):
  - the ACTIVE 2.1 entries of the same rig + setting + camera key whose `campaign` equals the install's get
    `status: "superseded"`, `superseded_by` (the new file) and `superseded_utc`;
  - the new profile gets the next revision file (`…__r2.json`, `__r3`, …);
  - superseded entries are never selected (`select_profile_v2_1` skips them, and so do the overlap check and the
    previous-profile lookup);
  - profile files are never overwritten or deleted;
  - entries of other campaigns, entries without a campaign, and 1.0 entries are never superseded: they follow the
    close rule above, or the install is refused.
- Any other overlap is refused before anything is written.
- The same candidate with the same verdict (source and acceptance sha256, status, reasons) installed again is a
  no-op (`already_installed`). A superseded candidate installed again comes back as a new revision.
- Each registry write is preceded by a copy in `registry_backups/<name>.<UTC stamp>.json`, and each change is
  appended to `registry_changes.log` (one JSON object per line).
- **Transaction** (T28): every install into a registry directory, from any process or checkout, holds
  `<registry dir>/registry.lock` from planning to the last write (waits up to 60 s; a lock left by a crash is named
  in the error and deleted by hand). The profile name is reserved by an exclusive create (an existing file is never
  replaced). Each registry file is changed by ONE atomic replace (temp file + rename); a close in the same 2.1 file
  is part of that replace. A close of a 1.0 entry (another file) is written after the new 2.1 entry: an interruption
  leaves an overlap that selection refuses as ambiguous, and installing the same candidate again finishes the close
  (`already_installed` with `closed_entry`), never a gap.
- Resume (`tools/run_clicker_fit_install_v2.jl`, T28): a finished fit is reused only when its recorded protocol,
  lens and session hashes (`fit/selection.json` `inputs`) match; the acceptance is redone (the old one archived) when
  its `resume_inputs` changed; an install receipt counts only when the target registry still lists its entry, active,
  with the profile's sha256.
- `install.json` keys:
  - `action` (`installed` | `already_installed` | `dry_run`), `status`, `reasons`, `message`;
  - `profile_path`, `registry_path`, `entry`;
  - `closed_entry` `{file, registry, index, valid_until_after}` or null; `superseded_entries` (files);
  - `backups`, `candidate`, `acceptance`.
- Helpers: `registry_location_v2_1`, `registry_entries_v2_1`, `registry_entry_active_v2_1`, `registry_overlaps_v2_1`
  (active entries only), `previous_profile_v2_1` (active entries only).
- Change-log actions: `close_valid_until`, `install`, `supersede`.

### 7.4 Pixel status reasons (`pixel_status_2.jl`; names of §5.4)

- `pixel_status_reasons_2(calibration, tdoas::AbstractMatrix; fs, reference_column=size(tdoas,2)) -> Vector{String}`.
  This is the per-click reason from the same delays the runtime gives `tdoa2dir`, re-referenced like
  `calibrated_tdoa2dir`. A vector input gives one String. Schema-2.1 profiles use `project_tdoas_2_1`.
  For a 2.1 profile the reference is the profile's `array.reference_index` (sensor order, §0), which need not
  be the last column; `project_tdoas_2_1` also accepts the N−1 non-reference columns.
- `pixel_status_from_records_2(records)` gives the reasons from any projection records.
- `pixel_status_from_angles_2(calibration, angles)` is used when only angles were kept. A NaN angle gives
  `no_direction`.
- `write_valid_detection_pixels_2(csv, reasons; out_path, status_path, imsize, kinds)` writes the same valid CSV as
  T6, and a status CSV `row,frame,status,projection_status[,kind]`.
- `validity_summary_2(status_csv; fps, bin_s=10)` writes `validity_summary.csv` + `.png` (time bins × status, per kind; drawn by `src/validity_plot.jl`).
- Runner wiring (for T23, or a `run_contiguous_folders_2` copy):
  1. Keep the delays next to the angles.
  2. Call `pixel_status_reasons_2(active_calibration, tdoas; fs)` right after `tdoa2dir` for every detection type.
  3. Concatenate the reasons in the order the rows of `detection_pixels.csv` are written, with tonal rows repeated
     like `PARAM_TONALSPREAD`.
  4. Replace the `write_valid_detection_pixels(detection_pixels; imsize)` call (run_example_2.jl line 215) with
     `write_valid_detection_pixels_2(detection_pixels, reasons; imsize, kinds)`.
  5. Call `validity_summary_2(status_path; fps)`.
