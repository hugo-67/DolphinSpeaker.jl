# Generic calibrated runtime for ANY rig (T23, calibrate_rig). Included by the last line of preset_bridge_2.jl
# (so by config.jl, many times): definitions only, guarded where state is involved. Nothing here edits
# preset_bridge.jl / preset_bridge_2.jl / run_example_2.jl: the existing calibrated_tdoa2dir / calibrated_angle2px
# methods (Dict calibrations) stay as they are; this file adds METHODS for a new calibration type,
# ClickerCalibration21, so the main pipeline's tdoa2dir/angle2px (localization.jl) dispatch to T20's 2.1 projection
# (project_tdoas_2_1 / project_angles_2_1, N channels, any lens family) when a 2.1 profile is active.
#
# run_contiguous_folders_calibrated_2_1(folder, rig; res_dir, ...) is the rig-generic counterpart of
# run_contiguous_folders_calibrated: the SAME dolphin detectors (impulse trains + tonal segments) and the same
# run_contiguous_folders_2 (exact-time frames, drift-aware sync, NaN-safe overlay), with
# - the device preset derived from rig.json (rx_vect, relevant channels, reference, sample-count parameters),
# - the profile chosen by select_profile_v2_1 (rig_id + camera key + setting + date) or given,
# - detection_pixels_status.csv naming the reason of every invalid pixel (contract §5.4, T17's
#   write_valid_detection_pixels_2) and validity_summary.csv/.png (T17's validity_summary_2),
# - calibration_used.json with the selection, estimators, channel map and the pinned ffmpeg/ffprobe.

if !isdefined(@__MODULE__, :ClickerCalibration21)
"""
    ClickerCalibration21

The ACTIVE schema-2.1 calibration of the generic runtime (set by `with_clicker_calibration_2_1`). Holds the
2.1 profile view, T20's projector at the runtime sound speed, and the map between the runtime's selected-channel
columns (ascending recorder channel, as `get_relevant_channels(rx_vect)`) and the profile's sensor order. Each
`calibrated_tdoa2dir` / `calibrated_angle2px` call logs its per-click §5.4 reasons so the runner can name the
reason of every NaN pixel afterwards.
"""
struct ClickerCalibration21
    profile::Any                      # ClickerCalibration.CalibrationV2 (2.1 view)
    projector::Any                    # ClickerCalibration.ProfileProjector at c_m_s
    rig::Dict{String,Any}
    columns::Vector{Int}              # profile sensor s -> runtime column
    runtime_channels::Vector{Int}     # recorder channel of each runtime column
    ref_column::Int                   # runtime column of the reference sensor
    geometry_runtime::Matrix{Float64} # 3×N receiver matrix the runtime passes (columns in runtime order)
    geometry_profile::Matrix{Float64} # N×3 in profile sensor order
    ref_profile::Int
    fs::Float64
    c_m_s::Float64
    angle_log::Vector{Any}            # (angles matrix, reasons) per calibrated_tdoa2dir call
    pixel_log::Vector{Any}            # (pixel matrix, reasons) per calibrated_angle2px call
    lock::ReentrantLock
end
end

Base.getindex(c::ClickerCalibration21, k) = c.profile[k]
Base.get(c::ClickerCalibration21, k, default) = get(c.profile, k, default)
Base.haskey(c::ClickerCalibration21, k) = haskey(c.profile, k)
Base.show(io::IO, c::ClickerCalibration21) = print(io, "ClickerCalibration21(", c.rig["rig_id"], ", ", get(c.profile, "setting_id", "?"),
    ", ", length(c.columns), " sensors, ", c.fs, " Hz, c=", c.c_m_s, " m/s)")

_c21_reason(raw) = _clicker_call(:pixel_status_name_2, raw)

function _c21_ensure_t17()
    _ensure_clicker_module()
    cc = getfield(@__MODULE__, :ClickerCalibration)
    Base.invokelatest(isdefined, cc, :pixel_status_name_2) || Base.include(cc, joinpath(@__DIR__, "pixel_status_2.jl"))
    return nothing
end

"""
    calibrated_tdoa2dir(tdoas, receivers, fs, calibration::ClickerCalibration21; return_residual=false)

2.1 method of the runtime hook in localization.jl's `tdoa2dir`: the same operations as the 2.0 method (delays
re-referenced to the reference column, projected, azimuth/elevation from the array-frame direction, residual), with
T20's N-channel `project_tdoas_2_1` and the columns reordered from runtime order to the profile's sensor order.
"""
function calibrated_tdoa2dir(tdoas, receivers, fs, calibration::ClickerCalibration21; return_residual=false)
    cal = calibration
    Float64(fs) == cal.fs || error("sample rate $(fs) Hz differs from the active calibration ($(cal.fs) Hz)")
    size(receivers) == size(cal.geometry_runtime) && maximum(abs.(receivers .- cal.geometry_runtime)) < 1e-12 ||
        throw(ArgumentError("Receiver geometry differs from the active calibration"))
    size(tdoas, 2) == length(cal.columns) || throw(ArgumentError("Expected $(length(cal.columns)) selected-channel delays, got $(size(tdoas, 2))"))
    relative = Float64.(tdoas) .- Float64.(tdoas[:, cal.ref_column:cal.ref_column])
    ordered = relative[:, cal.columns]
    r = _clicker_call(:project_tdoas_2_1, cal.projector, ordered; fs=fs, units="samples")
    n = size(tdoas, 1); angles = fill(NaN, n, 2); residuals = fill(NaN, n)
    G = cal.geometry_profile; B = G .- permutedims(G[cal.ref_profile, :])
    for i in 1:n
        u = r.direction_array[:, i]
        all(isfinite, u) || continue
        angles[i, :] = [atan(u[1], u[3]), asin(clamp(u[2], -1, 1))]
        expected = -B*u/cal.c_m_s
        residuals[i] = sum(abs2, expected .* fs .- ordered[i, :])
    end
    reasons = String[_c21_reason(s) for s in r.status]
    lock(cal.lock) do
        push!(cal.angle_log, (angles, reasons))
    end
    return return_residual ? (angles, residuals) : angles
end

"""
    calibrated_angle2px(angles, calibration::ClickerCalibration21, shape; degrees=false)

2.1 method of the runtime hook in `angle2px`: `project_angles_2_1`, scaled to `shape` like the 2.0 method. The
§5.4 reasons come from the `calibrated_tdoa2dir` call that produced `angles` (same object), else from the angle
projection (`no_direction` for a NaN angle).
"""
function calibrated_angle2px(angles, calibration::ClickerCalibration21, shape; degrees=false)
    cal = calibration
    size(angles, 2) == 2 || throw(ArgumentError("Expected N×2 Julia azimuth/elevation angles"))
    r = _clicker_call(:project_angles_2_1, cal.projector, angles; units=degrees ? "degrees" : "radians")
    W = Float64(cal.profile["width"]); H = Float64(cal.profile["height"])
    result = fill(NaN, size(angles, 1), 2)
    for i in axes(angles, 1)
        r.valid[i] || continue
        result[i, 1] = r.x[i]*shape[2]/W
        result[i, 2] = r.y[i]*shape[1]/H
    end
    logged = lock(() -> findlast(e -> e[1] === angles, cal.angle_log), cal.lock)
    reasons = if logged !== nothing
        # the delay-based reason (project_tdoas_2_1 already projected to pixels), unless the angle projection
        # disagrees on whether a pixel exists; then the angle projection's own reason
        base = cal.angle_log[logged][2]
        [(isfinite(result[i, 1]) == (base[i] in ("ok", "outside_image"))) ? base[i] : _c21_reason(r.status[i]) for i in axes(angles, 1)]
    else
        [all(isfinite, angles[i, :]) ? _c21_reason(r.status[i]) : "no_direction" for i in axes(angles, 1)]
    end
    lock(cal.lock) do
        push!(cal.pixel_log, (result, reasons))
    end
    return result
end

# ------------------------------------------------------------------------------------------------------------
# Rig-derived device preset

_c21_is_d3(rig) = (P = reduce(vcat, [permutedims(Float64.(s["position_m"])) for s in rig["array"]["sensors"]]);
    size(P) == (3, 3) && [Int(s["recorder_channel"]) for s in rig["array"]["sensors"]] == [3, 4, 5] &&
    rig["array"]["reference"] == rig["array"]["sensors"][3]["id"] &&
    maximum(abs.(P .- _clicker_call(:clicker_geometry))) < 1e-12)

"""Receiver matrix (3 × n_channels, NaN for channels without a sensor) and the runtime column of each sensor."""
function _c21_rx_vect(rig, n_channels)
    sensors = rig["array"]["sensors"]
    rx = fill(NaN, 3, n_channels)
    for s in sensors
        ch = Int(s["recorder_channel"])
        1 <= ch <= n_channels || error("The rig uses recorder channel $ch, but the recording has only $n_channels channel(s). Check the channel numbers in the rig settings.")
        rx[:, ch] = Float64.(s["position_m"])
    end
    relevant = sort([Int(s["recorder_channel"]) for s in sensors])
    columns = [findfirst(==(Int(s["recorder_channel"])), relevant) for s in sensors]
    ref_ch = Int(only(s for s in sensors if s["id"] == rig["array"]["reference"])["recorder_channel"])
    (; rx, relevant, columns, ref_column=findfirst(==(ref_ch), relevant))
end

"""
    _activate_clicker_calibration_2_1!(rig, cal, detection, n_channels) -> Dict (preset record)

Install the detector preset (`set_device__ophk_acoustic_D3()` for `:dolphin`, the clicker preset for `:clicker`),
then the rig: for the D3 preset rig the preset's own receiver matrix is kept (identical detections); otherwise
rx_vect/CHANNELS_RELEVANT/ref_channel come from rig.json and the sample-count detector parameters
(dist_impulsive, window_impulsive) are scaled from the preset's 192 kHz to the recording's rate, the tonal band is
clipped below Nyquist. Then imsize/fov_angle from the profile, c/default_c, and the active calibration.
"""
function _activate_clicker_calibration_2_1!(rig, cal, detection, n_channels, fs)
    keep = (rgb_bands, rgb_bands_tonal)        # 2026-12-10: the detection preset must not change the dot colour bands
    detection === :dolphin ? set_device__ophk_acoustic_D3() : set_device__ophk_acoustic_D3_clicker()
    global rgb_bands, rgb_bands_tonal = keep
    record = Dict{String,Any}("detector_preset"=>detection === :dolphin ? "set_device__ophk_acoustic_D3" : "set_device__ophk_acoustic_D3_clicker")
    m = _c21_rx_vect(rig, n_channels)
    if _c21_is_d3(rig) && n_channels == size(rx_vect, 2) && get_relevant_channels(rx_vect) == [3, 4, 5]
        record["receivers"] = "D3 preset rx_vect (equal to the rig positions to 1e-12)"
    else
        global rx_vect = m.rx
        global CHANNELS_RELEVANT = m.relevant
        record["receivers"] = "rig.json positions; channels $(m.relevant)"
    end
    global ref_channel = m.ref_column
    scale = fs / 192000
    if scale != 1
        global dist_impulsive = max(1, round(Int, dist_impulsive * scale))
        global window_impulsive = round(Int, first(window_impulsive) * scale):round(Int, last(window_impulsive) * scale)
        global tonal_band_pass = [tonal_band_pass[1], min(tonal_band_pass[2], 0.98 * fs / 2)]
        record["scaled_from_192kHz"] = Dict("dist_impulsive"=>dist_impulsive, "window_impulsive"=>[first(window_impulsive), last(window_impulsive)],
            "tonal_band_pass"=>tonal_band_pass)
    end
    # the TDOA window must hold the largest physical delay of THIS array (D3: ±25 samples at 192 kHz, inside the
    # preset's ±50, so unchanged); wider arrays get a window of 1.2 × aperture / c_min (c_min = 1400 m/s in water)
    aperture = Float64(get(cal.profile["array"], "aperture_m", maximum(norm(cal.geometry_profile[i, :] - cal.geometry_profile[j, :])
        for i in axes(cal.geometry_profile, 1) for j in axes(cal.geometry_profile, 1))))
    need = ceil(Int, 1.2 * aperture / (get(rig, "medium", "water") == "air" ? 300.0 : 1400.0) * fs)
    if -first(window_impulsive) < need || last(window_impulsive) < need
        old = [first(window_impulsive), last(window_impulsive)]
        global window_impulsive = min(first(window_impulsive), -need):max(last(window_impulsive), need)
        record["window_impulsive_widened"] = Dict("from"=>old, "to"=>[first(window_impulsive), last(window_impulsive)],
            "reason"=>"array aperture $(round(aperture; digits=3)) m needs ±$(need) samples")
    end
    global imsize = (Int(cal.profile["height"]), Int(cal.profile["width"]))
    camera = cal.profile["camera"]
    global fov_angle = [rad2deg(2atan(imsize[2]/(2camera["fx"]))), rad2deg(2atan(imsize[1]/(2camera["fy"]))), missing]
    if default_getTDOA_func === _clicker_tdoas     # left by a v1 activation: never the v1 estimator
        CLICKER_UNCALIBRATED_TDOA === nothing && error("v1 clicker estimator is active but its uncalibrated estimator is unknown")
        global default_getTDOA_func = CLICKER_UNCALIBRATED_TDOA
    end
    record["estimators"] = Dict("impulsive (detection type 1)"=>_v2_estimator_name(default_getTDOA_func),
        "tonal (detection type 2)"=>"get_tdoa_raw_flexi",
        "note"=>"both estimators handle N channels (one delay per selected channel, relative to ref_channel)")
    devid = get(cal.profile, "device", nothing)
    global FILE_device_ID = _c21_is_d3(rig) && devid !== nothing ? "ophk_acoustic_D3_$(devid)2" : "$(rig["rig_id"])_2_1"
    global c = cal.c_m_s
    global default_c = cal.c_m_s
    global ACTIVE_CLICKER_CALIBRATION = cal
    global ACTIVE_CLICKER_TOKEN = (rx_vect, fov_angle)
    record["ref_channel"] = ref_channel; record["relevant_channels"] = get_relevant_channels(rx_vect)
    record["sensor_columns"] = Dict(s["id"]=>m.columns[i] for (i, s) in enumerate(rig["array"]["sensors"]))
    return record
end

"""
    with_clicker_calibration_2_1(f, rig, profile; c_m_s, fs, n_channels, detection=:dolphin) -> (f(), preset record)

Run `f()` with a schema-2.1 profile active for `rig` (Dict), then restore every global the activation changed
(the same snapshot/restore as `with_clicker_calibration_2`).
"""
function with_clicker_calibration_2_1(f, rig, profile; c_m_s, fs, n_channels, detection=:dolphin)
    detection in (:dolphin, :clicker) || throw(ArgumentError("detection must be :dolphin or :clicker"))
    _ensure_clicker_module(); _c21_ensure_t17()
    return Base.invokelatest(_with_clicker_calibration_2_1, f, rig, profile, Float64(c_m_s), Float64(fs), Int(n_channels), detection)
end

function _with_clicker_calibration_2_1(f, rig, profile, c_m_s, fs, n_channels, detection)
    projector = _clicker_call(:profile_projector, profile; c_m_s=c_m_s)
    sr = Float64(get(get(profile, "estimator_spec", Dict()), "sample_rate_hz", fs))
    sr == fs || error("The calibration was made for recordings at $(sr) Hz, but this recording is at $(fs) Hz. Use a profile calibrated for this recorder setting.")
    arr = profile["array"]
    rch = Int.(arr["recorder_channels"]); rig_ch = [Int(s["recorder_channel"]) for s in rig["array"]["sensors"]]
    rch == rig_ch || error("The calibration's channel map $(rch) differs from the rig's $(rig_ch). Use the profile made for this rig.")
    m = _c21_rx_vect(rig, n_channels)
    G = reduce(vcat, [permutedims(Float64.(r)) for r in profile["geometry_m"]])
    Gr = permutedims(G[sortperm(m.columns), :])        # 3×N, runtime (ascending channel) order
    cal = ClickerCalibration21(profile, projector, rig, m.columns, m.relevant, m.ref_column, Gr, G, Int(arr["reference_index"]),
        fs, c_m_s, Any[], Any[], ReentrantLock())
    before = _clicker_global_snapshot()
    changed = Symbol[]
    record = nothing
    try
        try
            record = _activate_clicker_calibration_2_1!(rig, cal, detection, n_channels, fs)
            # the runtime's receivers (rx_vect columns of the relevant channels) must be the profile geometry
            rxr = rx_vect[:, get_relevant_channels(rx_vect)]
            maximum(abs.(rxr .- Gr)) < 1e-12 || error("The rig's sensor positions differ from the calibration's geometry. Use the profile made for this rig.")
            cal.geometry_runtime .= rxr
        finally
            append!(changed, _clicker_changed_names(before))
        end
        return (f(cal), record)
    finally
        for n in changed
            setglobal!(@__MODULE__, n, before[n])
        end
    end
end

# ------------------------------------------------------------------------------------------------------------
# Reasons for every row of detection_pixels.csv

# Row index of each tonal pixel row into the per-train pixel matrix when PARAM_TONALSPREAD repeats rows
# (process_detections: t[i] = train_start/fs : 1/fps : train_end/fs).
# fs = the recording's sample rate (process_detections' local fs; every file must match the calibration's).
function _c21_tonal_index(res, fps, fs)
    seg = res.res.res_tonalsegment
    reduce(vcat, [fill(i, length(seg.train_start[i] ./ fs : 1/fps : seg.train_end[i] ./ fs)) for i in eachindex(seg.train_start)]; init=Int[])
end

_c21_same(a, b) = size(a) == size(b) && all(isequal(Float64(a[i]), Float64(b[i])) for i in eachindex(a))

"""Reasons for the rows of one result's pixel_related_* entry: the logged calibrated_angle2px call whose pixels
these rows are (directly, or repeated per tonal train). `nothing` when no logged call matches."""
function _c21_rows_reasons(cal, rows, idx)
    P = Float64.(rows[:, 1:2])
    for (L, R) in Iterators.reverse(cal.pixel_log)
        if idx === nothing
            _c21_same(L, P) && return R
        else
            size(L, 1) == (isempty(idx) ? 0 : maximum(idx)) || continue
            (isempty(idx) ? size(P, 1) == 0 : _c21_same(L[idx, :], P)) && return R[idx]
        end
    end
    return nothing
end

function _c21_detection_reasons(cal, out, detection_types, fps)
    reasons = Any[]; kinds = String[]; unmatched = 0
    for dt in detection_types
        kind = dt == 1 ? "impulsive" : dt == 2 ? "tonal" : "type$dt"
        for res in out.results
            res === nothing && continue
            rows = res[dt][2]
            n = size(rows, 1); n == 0 && continue
            idx = (dt == 2 && PARAM_TONALSPREAD) ? _c21_tonal_index(res, fps, cal.fs) : nothing
            r = _c21_rows_reasons(cal, rows, idx)
            if r === nothing
                unmatched += n; append!(reasons, fill(missing, n))
            else
                append!(reasons, r)
            end
            append!(kinds, fill(kind, n))
        end
    end
    (; reasons, kinds, unmatched)
end

# ------------------------------------------------------------------------------------------------------------
# The runner

function _c21_tool_versions()
    out = Dict{String,Any}()
    for (name, env) in (("ffmpeg", "FFMPEG"), ("ffprobe", "FFPROBE"))
        p = try _clicker_call(Symbol("pg_" * name)) catch err; sprint(showerror, err) end
        out[name] = Dict("env"=>get(ENV, env, nothing), "resolved"=>p,
            "version"=>try first(split(read(`$p -version`, String), '\n')) catch; "unknown" end)
    end
    out["note"] = "pin FFMPEG/FFPROBE for reproducible runs; the main pipeline's own decoders run through FFMPEG.jl/@ffmpeg_env"
    out
end

"""
    _c21_exact_frames_2(o, detection_types, fps, warnings) -> (; filmed, n_changed, recorder_file_starts_s)

T29 (T28 leftover I10/I11 for this runner): the frames of `detection_pixels.csv` written by `run_contiguous_folders_2`
(nominal fps inside each chapter, recorder files placed by container durations) replaced by the exact ones of
`run_contiguous_folders_multitdoa_2`: recorder files placed by the sync's sample counts (`_mt2_recorder_starts`), the
frame = the last frame whose container PTS is at or before the click (`_mt2_frames_2`). A row the camera did not film
keeps its nearest frame and loses its pixel (NaN); its reason becomes `not_filmed`. The legacy mapper is unchanged.
Rewrites detection_pixels.csv and detection_pixels__color255_webui.csv; returns which rows were filmed.
"""
function _c21_exact_frames_2(o, detection_types, fps, warnings; profile=nothing, rig=nothing)
    isdefined(@__MODULE__, :_mt2_frames_2) || Base.include(@__MODULE__, joinpath(@__DIR__, "..", "run_multitdoa_2.jl"))
    info = _clicker_call(:read_json, joinpath(o.res_dir2, "sync_affine.json"))
    durations = Float64.(get_duration.(o.audlist))
    starts = Base.invokelatest(_mt2_recorder_starts, info, o.audlist, durations, warnings)
    pts = Base.invokelatest(_mt2_pts_tables, o.vidlist)
    total = sum(length, pts)
    model = Base.invokelatest(_mt2_with_pieces, o.sync_model, info)      # per-recording sync: one affine per recorder file
    lag, lag_record = Base.invokelatest(_mt2_video_lag_2, profile, rig, nothing, warnings)   # T29 v4: the picture lags the camera's sound
    model = Base.invokelatest(_mt2_with_lag_2, model, lag)
    frames = Int[]; filmed = Bool[]
    for dt in detection_types
        for (ind, res) in enumerate(o.results)
            res === nothing && continue
            rounded = res[dt][1]
            times = _rc2_detection_times(res, dt, length(rounded), fps)
            times === nothing && (times = (rounded .- 1) ./ fps)
            fm = Base.invokelatest(_mt2_frames_2, model, starts[ind] .+ times, fps, pts, total)
            append!(frames, fm.frame); append!(filmed, fm.filmed)
        end
    end
    dp = joinpath(o.res_dir2, "detection_pixels.csv")
    df = CSV.read(dp, DataFrame)
    nrow(df) == length(frames) || error("detection_pixels.csv has $(nrow(df)) rows, but $(length(frames)) detection times were found; " *
        "the exact frames cannot be assigned")
    n_changed = count(df.frame .!= frames)
    df.frame = frames
    df.px = Float64.(df.px); df.py = Float64.(df.py)
    df.px[.!filmed] .= NaN; df.py[.!filmed] .= NaN
    CSV.write(dp, df)
    web = copy(df); web.type = web.shape
    nrow(web) > 0 && (web[:, ["r", "g", "b"]] = web[:, ["r", "g", "b"]] .* 255.0)
    CSV.write(splitext(dp)[1] * "__color255_webui.csv", web)
    any(.!filmed) && push!(warnings, "$(count(.!filmed)) detection rows are from times the camera was not filming; they keep the nearest " *
        "frame number, have no pixel, and their status is not_filmed")
    return (; filmed=BitVector(filmed), n_changed, recorder_file_starts_s=starts, lag_record)
end

"""
    run_contiguous_folders_calibrated_2_1(folder, rig; res_dir, c_m_s=nothing, calibration_path=:auto,
        setting_id=nothing, detection=:dolphin, sync=:affine, registry_location=nothing, kwargs...)

Run `run_contiguous_folders_2` (the dolphin detectors, exact-time frames, drift-aware sync, NaN-safe overlay CSV
and video) on `folder` for ANY rig, with a schema-2.1 (or lifted 2.0) profile active through the new
`ClickerCalibration21` methods. `rig` is a rig.json path or Dict. With `calibration_path=:auto` the profile is
chosen by `select_profile_v2_1` from the rig id, the first chapter's camera identity (`identify_media`:
GPMF when present, else container metadata), `setting_id` (else the registry entry's setting match) and the
recording date; a refusal is written to calibration_used.json (status "refused", plain message) and rethrown.
Every chapter must have the profile's resolution; the recorder must have the profile's sample rate and channel map.
`c_m_s` defaults to the rig's sound speed, else the site default. With `sync=:affine` the folder sync is fitted
first by `fit_folder_sync_affine_2` with ffmpeg/ffprobe resolved from FFMPEG/FFPROBE, else the PATH (the D3 case
is the D3 runner's own fit; any other rig uses the generic camera-audio / marked-event / offset sync, `sync_spec`
overriding rig.json `sync`); a missing tool or a failed sync is a plain refusal, unless
`allow_constant_fallback=true` keeps the pipeline's constant delay (with a warning). After the run, detection_pixels_status.csv names
the reason of every row (§5.4; T6's original is kept as detection_pixels_status_t6.csv) and
validity_summary.csv/.png summarise validity over time. Returns what `run_contiguous_folders_2` returns
(flag_return=true) plus `calibration_used` and `status_counts`.
"""
function run_contiguous_folders_calibrated_2_1(folder::AbstractString, rig; res_dir, c_m_s=nothing, calibration_path=:auto,
        setting_id=nothing, detection=:dolphin, sync=:affine, registry_location=nothing, sync_spec=nothing,
        allow_constant_fallback=false, kwargs...)
    isempty(res_dir) && throw(ArgumentError("res_dir is required so calibration_used.json has a home"))
    _ensure_clicker_module(); _c21_ensure_t17()
    return Base.invokelatest(_run_contiguous_folders_calibrated_2_1, folder, rig, res_dir, c_m_s, calibration_path, setting_id,
        detection, sync, registry_location, sync_spec, allow_constant_fallback, kwargs)
end

function _run_contiguous_folders_calibrated_2_1(folder, rigsrc, res_dir, c_m_s, requested_path, setting_id, detection, sync, registry_location,
        sync_spec, allow_constant_fallback, kwargs)
    T0 = time()
    rig = rigsrc isa AbstractString ? _clicker_call(:load_rig, rigsrc) : Dict{String,Any}(_clicker_call(:validate_rig, rigsrc))
    results_dir = joinpath(res_dir, basename(folder))   # the same folder run_analysis_split_vidau writes to
    _clicker_call(:assert_output_outside_sources_2, results_dir, [folder])   # T28/I18: never write into the recordings
    mkpath(results_dir)
    used_path = joinpath(results_dir, "calibration_used.json")
    rig_path = joinpath(results_dir, "rig.json"); _clicker_call(:write_json, rig_path, rig)
    record = Dict{String,Any}("schema"=>"calibrate_rig/calibration_used/2.1","status"=>"started","rig_id"=>rig["rig_id"],
        "rig_sha256"=>_clicker_call(:sha256_file, rig_path),"folder"=>abspath(folder),"tools"=>_c21_tool_versions(),
        "git_commit"=>_clicker_call(:_v2_git_commit),"started_utc"=>string(_clicker_call(:_v2_now_utc)),"warnings"=>String[])
    write_used() = _clicker_call(:write_json, used_path, record)
    refuse(msg) = (record["status"] = "refused"; record["message"] = msg; write_used(); error(msg))

    isdefined(@__MODULE__, :run_contiguous_folders_2) || Base.include(@__MODULE__, joinpath(@__DIR__, "..", "run_example_2.jl"))
    vidlist, audlist = Base.invokelatest(split_vid_au, folder; readdir_func=readdir_all)
    isempty(vidlist) && refuse("No video files were found in $folder. Check that the folder holds the camera's videos.")
    isempty(audlist) && refuse("No recorder files were found in $folder. Check that the folder holds the recorder's sound files.")
    # T29/I21: this runner's pipeline finds recorder files by extension; a sound file it would skip is refused plainly
    # instead of silently shortening the take (run_contiguous_folders_multitdoa_2 decodes any format)
    probed, unreadable = _rs21_recorder_files_2(folder, vidlist)
    skipped = setdiff(abspath.(probed), abspath.(audlist))
    isempty(skipped) && isempty(unreadable) || refuse("These recorder files cannot be read by this runner: " *
        "$(join(basename.(vcat(skipped, unreadable)), ", ")). What to do: convert them to WAV or FLAC, or use " *
        "run_contiguous_folders_multitdoa_2, which reads any sound format.")
    record["n_videos"] = length(vidlist); record["n_audio"] = length(audlist)

    # camera identity of every chapter (GPMF when present, else container metadata)
    idents = _clicker_call(:identify_media, vidlist; rig=rig_path)
    _rs21_named!(idents, rig)                       # T29/I06: canonical camera key with the rig's camera name
    ident = idents[1]; record["camera_identity"] = ident["camera_identity"]
    keys_ = unique([r["camera_key"] for r in idents])
    length(keys_) == 1 || refuse("The videos of $folder come from different cameras ($(join(string.(keys_), ", "))). " *
        "What to do: put the videos of each camera in their own folder and run each with its own rig.")   # T28/I07
    creation = get(ident, "creation_time", nothing)
    date = _clicker_call(:_v2_recording_date, vidlist[1]; creation_time=creation)
    record["recording_date"] = date === nothing ? nothing : string(date)
    creation === nothing && push!(record["warnings"], "the recording date comes from the file time (no creation_time tag); it may not be the recording date")

    # profile: registry selection (2.1 rules) or the given file
    auto = requested_path === :auto
    path = requested_path
    if auto
        sel = try
            kw = registry_location === nothing ? (;) : (; registry_location=registry_location)
            _clicker_call(:select_profile_v2_1; rig_id=rig["rig_id"], camera_identity=ident["camera_identity"],
                recording_date=date, setting_id=setting_id, kw...)
        catch err
            refuse(sprint(showerror, err))
        end
        path = sel.path
        record["profile_selection"] = Dict(k=>v for (k, v) in sel.entry if k != "registry_path")
        record["profile_selection"]["registry_path"] = get(sel.entry, "registry_path", nothing)
        append!(record["warnings"], sel.warnings)
    end
    profile = try _clicker_call(:load_calibration_2_1, path) catch err; refuse("The calibration file $(path) could not be used: " * sprint(showerror, err)) end
    get(profile, "rig_id", rig["rig_id"]) == rig["rig_id"] || refuse("The calibration file is for rig $(profile["rig_id"]), not $(rig["rig_id"]). Choose the profile made for this rig.")
    W = Int(profile["width"]); H = Int(profile["height"])
    for r in idents
        co = r["camera_identity"]["container"]
        (co["width"], co["height"]) == (W, H) || refuse("Video $(r["filename"]) is $(co["width"])x$(co["height"]), but the calibration is for $(W)x$(H). Use a profile made for this video size, or record in that size.")
    end
    bad = _clicker_call(:chapter_setting_mismatches_2_1, rig, profile, idents)   # T28/I07: the setting of every chapter
    isempty(bad) || refuse(join(bad, " "))
    record["calibration_path"] = abspath(path); record["profile_sha256"] = _clicker_call(:sha256_file, path)
    record["profile_schema"] = get(profile, "source_schema_version", get(profile, "schema_version", nothing))
    record["setting_id"] = get(profile, "setting_id", nothing)
    record["fit_status"] = get(profile, "fit_status", nothing)
    record["valid_from"] = get(profile, "valid_from", nothing); record["valid_until"] = get(profile, "valid_until", nothing)

    # recorder: sample rate and channel count from the first file (the pipeline reads each file itself)
    a = _clicker_call(:pg_audio_info, audlist[1])
    fs = Float64(a["fs"]); nch = Int(a["channels"])
    record["recorder"] = Dict("fs"=>fs, "n_channels"=>nch, "codec"=>get(a, "codec", nothing))
    cms = Float64(something(c_m_s, get(rig, "sound_speed_m_s", nothing), CLICKER_SITE_SOUND_SPEED_M_S))
    record["c_m_s"] = cms; record["detection_preset"] = string(detection); record["sync"] = string(sync)
    write_used()

    # sync with explicitly resolved tools (FFMPEG/FFPROBE, else PATH); the pipeline then reuses this
    # sync_affine.json (its inputs match), so it never refits with a hard-coded ffmpeg path or falls back silently
    ff, fp = try
        (_clicker_call(:pg_ffmpeg), _clicker_call(:pg_ffprobe))
    catch err
        refuse(err isa getfield(getfield(@__MODULE__, :ClickerCalibration), :PGRefusal) ? err.message : sprint(showerror, err))
    end
    if sync === :affine
        spec = merge(Dict{String,Any}(get(rig, "sync", Dict())), Dict{String,Any}(something(sync_spec, Dict())))
        fsync = _clicker_call(:fit_folder_sync_affine_2, vidlist, audlist; out_path=joinpath(results_dir, "sync_affine.json"),
            ffmpeg=ff, ffprobe=fp, sync_spec=spec, rig=rig)
        record["sync_fit"] = Dict("status"=>fsync["status"], "method"=>get(fsync, "method_id", nothing), "path_used"=>get(fsync, "path_used", nothing),
            "scale"=>get(fsync, "scale", nothing), "offset_s"=>get(fsync, "offset_s", nothing), "drift_ppm"=>get(fsync, "drift_ppm", nothing))
        if fsync["status"] != "valid"
            msg = get(fsync, "message", "The recorder and the camera could not be lined up (sync status $(fsync["status"]): $(get(fsync, "error", ""))). " *
                getglobal(getfield(@__MODULE__, :ClickerCalibration), :PG_NEXT_TIME_SYNC_2))
            allow_constant_fallback ? push!(record["warnings"], "sync failed; the constant delay is used as requested: " * msg) : refuse(msg)
        end
        write_used()
    end

    run_kwargs = [kv for kv in kwargs if first(kv) !== :flag_return]
    detection_types = get(Dict(kwargs), :detection_types, 1:2)
    # T29: the overlay video is drawn here after the exact frames are in place (unless a spectrogram video is asked for,
    # which run_contiguous_folders_2 makes together with its overlay)
    want_overlay = get(Dict(kwargs), :flag_overlayvideo, true) === true
    own_overlay = want_overlay && get(Dict(kwargs), :flag_spectro, false) !== true
    own_overlay && (run_kwargs = vcat([kv for kv in run_kwargs if first(kv) !== :flag_overlayvideo], [:flag_overlayvideo => false]))
    out = nothing
    try
        (out, preset) = with_clicker_calibration_2_1(rig, profile; c_m_s=cms, fs=fs, n_channels=nch, detection=detection) do cal
            record["preset"] = nothing
            o = Base.invokelatest(run_contiguous_folders_2, folder; res_dir=res_dir, sync=sync, flag_return=true, run_kwargs...)
            active = active_clicker_calibration() === cal
            record["active_after_run"] = active
            active || error("The 2.1 calibration was switched off during the run (a device setter ran inside it).")
            # reasons for every row of detection_pixels.csv
            fps = get_fps(o.vidlist[1])
            rr = _c21_detection_reasons(cal, o, detection_types, fps)
            exact = _c21_exact_frames_2(o, detection_types, fps, record["warnings"]; profile=profile, rig=rig)   # T29: exact frames, sample-based starts
            exact.lag_record === nothing || (record["video_lag"] = exact.lag_record)                   # T29 v4
            record["frames"] = "exact (container PTS; recorder files placed by the sync's sample counts)"
            record["frames_changed_vs_nominal"] = exact.n_changed
            record["recorder_file_starts_s"] = exact.recorder_file_starts_s
            reasons = Any[rr.reasons...]; reasons[.!exact.filmed] .= "not_filmed"
            rr = merge(rr, (; reasons))
            dp = joinpath(o.res_dir2, "detection_pixels.csv")
            st = joinpath(o.res_dir2, "detection_pixels_status.csv")
            isfile(st) && mv(st, joinpath(o.res_dir2, "detection_pixels_status_t6.csv"); force=true)
            valid = _clicker_call(:write_valid_detection_pixels_2, dp, rr.reasons;
                out_path=joinpath(o.res_dir2, "detection_pixels_valid.csv"), status_path=st,
                imsize=(H, W), kinds=rr.kinds)
            record["status_counts"] = valid.counts; record["rows_without_logged_reason"] = rr.unmatched
            record["n_inconsistent_reasons"] = valid.n_inconsistent
            try
                _clicker_call(:validity_summary_2, st; fps=fps, title="$(rig["rig_id"]) $(basename(folder))")
            catch err
                push!(record["warnings"], "validity summary not written: " * first(sprint(showerror, err), 300))
            end
            if own_overlay
                tmp = joinpath(o.res_dir2, "tmp_overlay")
                try
                    over = overlay_annotations_on_video(valid.out_path, o.output_vidname, splitext(o.output_vidname)[1] * "_overlaid.mkv";
                        mode=:VideoIO, radius=get(Dict(kwargs), :overlay_radius, 32), tmpdir=tmp)
                    combine_vidau(over, o.audlist; vidau_syncdiff=o.delays, MERGE_VID_AU_DYNAMIC_NORM=true, rx_vect=rx_vect)
                catch err
                    push!(record["warnings"], "the overlay video could not be made: " * first(sprint(showerror, err), 300))
                finally
                    rm(tmp; recursive=true, force=true)
                end
            end
            (; o..., calibration_used=record, status_counts=valid.counts)
        end
        record["preset"] = preset
        record["status"] = "completed"
    catch err
        record["status"] == "refused" || (record["status"] = get(record, "active_after_run", true) === false ? "calibration_switched_off" : "failed")
        record["error"] = first(sprint(showerror, err), 2000)
        rethrow()
    finally
        record["finished_utc"] = string(_clicker_call(:_v2_now_utc)); record["elapsed_s"] = time() - T0
        write_used()
        out !== nothing && hasproperty(out, :res_dir2) && out.res_dir2 != results_dir && _clicker_call(:write_json, joinpath(out.res_dir2, "calibration_used.json"), record)
    end
    return out
end
