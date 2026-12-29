# Generates config/analysis_settings.template.json: every dolphin-analysis setting with the values the code uses
# today, per device. DOCUMENTATION ONLY for now: nothing reads the template yet (moving the settings into a config
# file is planned, KIV; plan reviews/plans/rgb-bands-analysis-setting-2026-12-10.md).
#   julia --project=. tools/analysis/make_analysis_settings_template.jl [recordings folder with A/, B/, Old/]
# The device values come from a real calibrated activation (set_rig_calibration! with a recording), so the old device
# shows what the calibrated runner really uses (the D3 detection preset scaled to its 500 kHz), plus the per-rig
# analysis table. The runner keyword defaults are listed below and checked against the runner's keyword names.
const REPO_T = normpath(joinpath(@__DIR__, "..", ".."))
cd(joinpath(REPO_T, "src")); include(joinpath(REPO_T, "src", "run_example.jl"))
cd(REPO_T); include(joinpath(REPO_T, "src", "run_multitdoa_2.jl"))
using JSON, DataStructures

const DATA_T = length(ARGS) >= 1 ? ARGS[1] : "/media/spin/anas2/data/calf/upload/TT-shape/TDA_06022026"
const OUT_T = joinpath(REPO_T, "config", "analysis_settings.template.json")

# setting => (group, description). Calibration settings (array geometry, reference channel, image size, field of
# view, sound speed) are NOT here: they come from the rig and profile files.
const SETTINGS = [
    :impulsive_band_pass => ("clicks", "band-pass (Hz) of the click detector; Inf = up to half the sample rate"),
    :threshold_impulsive => ("clicks", "click threshold (amplitude); null = automatic (median x impulsive_autothreshold_median_ratio)"),
    :impulsive_autothreshold_median_ratio => ("clicks", "automatic click threshold = this x the median envelope"),
    :dist_impulsive => ("clicks", "minimum samples between two clicks"),
    :window_impulsive => ("clicks", "samples around each click used for its delays [first, last]"),
    :click_train_minlen => ("clicks", "a click train needs more than this many clicks ..."),
    :click_train_check_interval => ("clicks", "... within this many seconds"),
    :impulseNarrowBand_min_freq => ("clicks", "narrow-band click detector: lowest frequency (Hz)"),
    :nb_bandpass => ("clicks", "narrow-band click detector: band-pass (Hz)"),
    :tonal_band_pass => ("whistles", "band-pass (Hz) of the whistle (tonal) detector"),
    :threshold_tonal => ("whistles", "whistle threshold; null = automatic"),
    :tonal_threshold_median => ("whistles", "automatic whistle threshold = this x the median"),
    :tonal_segment_threshold => ("whistles", "level to start a whistle segment"),
    :tonal_segment_thresh_continue => ("whistles", "level to continue a whistle segment"),
    :window_tonal => ("whistles", "whistle analysis window (s)"),
    :nfft_inS => ("whistles", "FFT length of the whistle detector (s)"),
    :freq_maxbandwidth => ("whistles", "widest band (Hz) still counted as a whistle"),
    :freq_width_db => ("whistles", "dB below the peak that defines a whistle's bandwidth"),
    :PARAM_TONALSPREAD => ("whistles", "true: one overlay row per video frame along each whistle"),
    :butterworth_size => ("filters", "order of the Butterworth band-pass filters"),
    :percent_quiet => ("filters", "fraction of the quietest samples used as the noise level"),
    :threshold_boat => ("boat noise", "boat-noise threshold; Inf = off"),
    :band_pass_boat => ("boat noise", "band (Hz) of the boat-noise detector"),
    :DETECTION_TYPES => ("overlay", "which detections are drawn: 1 clicks, 2 whistles [first, last]"),
    :OVERLAY_RADIUS => ("overlay", "dot radius (pixels)"),
    :OVERLAY_DEFAULT_ALPHA => ("overlay", "dot opacity when a detection has none"),
    :rgb_bands => ("overlay", "click dot colours: [[low, high] red, green, blue] in Hz; the mean magnitude in each band makes that colour"),
    :rgb_bands_tonal => ("overlay", "whistle square colours, same form; null = the same as rgb_bands"),
    :MERGE_VID_AU_DYNAMIC_NORM => ("overlay", "old video+sound joiner: dynamic loudness normalisation"),
]

# keyword => (default, description) of run_contiguous_folders_multitdoa_2 (checked against the real keyword names)
const RUNNER = [
    :methods => ("all of MULTITDOA_VARIANTS", "direction methods to run (each gets its CSVs)"),
    :render => (false, "true: also the joined video, the overlay of render_method and the video with the recorder sound"),
    :render_method => ("Impulse6_srpPhat", "the method drawn in the rendered video"),
    :closure_max => (1.0, "3-hydrophone delay consistency limit (samples) for the gated methods"),
    :flag_shape => ("triangle", "shape of the dots of clicks that fail the consistency check"),
    :detection_types => ([1, 2], "1 clicks, 2 whistles"),
    :max_parallel_files => (nothing, "files processed at once; null = as many as the memory allows"),
    :adaptive_memory => (true, "choose the number of files at once from the free memory"),
    :memory_margin_gb => (nothing, "memory to keep free (GB); null = the default margin"),
    :memory_safety => (1.25, "safety factor on the memory estimate"),
    :uncalibrated => (false, "true: run without a rig calibration (directions from the old closed form)"),
    :sync_refit => (false, "true: redo the camera-recorder sync even if a cached one matches"),
    :sync_spec => (nothing, "sync settings that override the rig's sync section"),
    :allow_constant_fallback => (false, "true: use one constant delay when the sync fails"),
    :overlay_radius => (32, "dot radius in the rendered video (pixels)"),
    :chunk_s => ("auto", "block length (s); auto = a fixed rule: 180 s blocks for files longer than 225 s; null or Inf = whole files; set it in config/runner_settings.json or with --chunk-s"),
    :chunk_overlap_s => (5.0, "overlap between blocks (s)"),
    :video_lag_s => (nothing, "picture lag (s) behind the camera sound; null = from the calibration or rig"),
    :rgb_bands => (nothing, "dot colour bands for this run only; null = the global rgb_bands"),
    :rgb_bands_tonal => (nothing, "whistle colour bands for this run only; null = the global rgb_bands_tonal"),
]

"""A global as JSON: ranges as [first, last], Inf as the text "Inf", functions by name."""
jsonable(v) = v isa AbstractRange ? [first(v), last(v)] : v isa Real && isinf(v) ? (v > 0 ? "Inf" : "-Inf") :
    v isa Function ? string(nameof(v)) : v isa AbstractArray ? [jsonable(x) for x in v] : v
grab() = Dict{String,Any}(string(k) => (isdefined(Main, k) ? jsonable(getglobal(Main, k)) : nothing) for (k, _) in SETTINGS)

function device_section(rig, folder, label)
    clear_rig_calibration!()
    set_rig_calibration!(rig; recording=folder)          # the real calibrated activation (detection preset, scaling)
    d = grab()
    rid = string(current_rig_calibration().info["rig_id"])
    d["_device"] = label; d["_from"] = "set_rig_calibration!($(repr(rig)); recording=...) on $(basename(folder)), then the ANALYSIS_SETTINGS_BY_RIG entry"
    clear_rig_calibration!()
    return rid, d
end

names_runner = Set(Base.kwarg_decl(first(methods(run_contiguous_folders_multitdoa_2))))
missing_kw = setdiff(names_runner, Set(first.(RUNNER)) ∪ Set([:res_dir]))
isempty(missing_kw) || error("runner keywords not described in this template: $(collect(missing_kw)); add them to RUNNER")

out = Dict{String,Any}(
    "_about" => "Template of every dolphin-analysis setting with the values the code uses today (generated " *
        "by tools/analysis/make_analysis_settings_template.jl). DOCUMENTATION ONLY: nothing reads this " *
        "file yet. Today the values are set by config.jl (defaults, device setters, ANALYSIS_SETTINGS_BY_RIG applied by " *
        "set_rig_calibration!) or by you (`global name = value` after the setter; runner keywords for one run). " *
        "Calibration settings are not here: they live in the rig and profile files.",
    "_doc" => Dict(string(k) => "[$(g)] $(d)" for (k, (g, d)) in SETTINGS),
    "default" => merge(grab(), Dict{String,Any}("_from" => "config.jl as loaded (it applies set_device__calf_hk, its default device), before any other setter")),
    "runner" => Dict{String,Any}("_about" => "keywords of run_contiguous_folders_multitdoa_2 and their defaults",
        "defaults" => Dict(string(k) => jsonable(v) for (k, (v, _)) in RUNNER),
        "_doc" => Dict(string(k) => d for (k, (_, d)) in RUNNER)))
for (rig, sub, label) in ((:A, "A", "rig A: GoPro A + D3 hydrophone array"), (:B, "B", "rig B: GoPro B + D3 hydrophone array"),
                          (joinpath(REPO_T, "rigs", "calf_hk_old.json"), "Old", "old device: IP camera + NI recorder (500 kHz)"))
    rid, d = device_section(rig, joinpath(DATA_T, sub), label)
    out[rid] = d
end
mkpath(dirname(OUT_T))
sorted(x) = x isa AbstractDict ? OrderedDict(string(k) => sorted(x[k]) for k in sort(collect(keys(x)); by=string)) : x
open(OUT_T, "w") do io; JSON.print(io, sorted(out), 2); end
println("written $OUT_T")
