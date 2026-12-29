# Configuration

- `skip_recordings.txt`: folder and file names the recording runner leaves out (tap tests, earlier results). Used by default; edit it freely. See `docs/session_runner.md`.
- `runner_settings.json`: settings the recording runner reads: `chunk_s`, the block length for long sound files. See `docs/session_runner.md`.
- `analysis_settings.template.json`: the analysis settings, described below.

# Analysis settings (template)

`analysis_settings.template.json` lists every dolphin-analysis setting with the values the code uses today:
- detection of clicks and whistles, click trains and boat noise;
- the overlay: dot radius and opacity, and the colour bands `rgb_bands` / `rgb_bands_tonal`;
- the keywords of `run_contiguous_folders_multitdoa_2`.

It has one section per device (`gopro_d3_A`, `gopro_d3_B`, `calf_hk_old`), plus `default` (`config.jl` as loaded) and `runner`. `_doc` describes each setting.

**Documentation only.** Nothing reads this file yet. Today the values come from `src/config.jl`:
- the defaults;
- the device setters;
- `ANALYSIS_SETTINGS_BY_RIG`, which `set_rig_calibration!` applies for its rig.

You can also set a value yourself (`global rgb_bands = ...` after the setter), or pass a runner keyword for one run. Moving these settings into a real per-device config file is planned (KIV): `reviews/plans/rgb-bands-analysis-setting-2026-12-10.md`.

Calibration settings (array geometry, reference channel, camera, image size, sync) are not here. They stay in the rig and profile files (`rigs/`, `src/clicker_calibration/rigs/`, `src/clicker_calibration/calibrations/`).

**Regenerate after changing a setter or the table.** The script needs the TDA_06022026 recordings, or another folder with `A/`, `B/` and `Old/`:

    julia --project=. tools/analysis/make_analysis_settings_template.jl [recordings folder]
