# Calibrated, drift-aware counterpart of run_multitdoa.jl (which stays untouched):
#   run_contiguous_folders_multitdoa_2(folder; res_dir=...)
# - needs an active rig calibration (set_rig_calibration! / set_rig_calibration_auto! in config.jl); ALL methods,
#   Impulse5/6 included, give directions through it, with a reason for every click that has no pixel;
# - drift-aware affine sync and exact chapter-aware frames (as run_contiguous_folders_2); no joined video and no
#   overlay video unless render=true (then the recorder sound is placed like the CSV frames: _mt2_render_2);
# - the same result folder and file names as run_contiguous_folders_multitdoa, plus <method>_status.csv with
#   per-click quality (used by tools/calibrate_rig_spotcheck.py), calibration_used.json, sync_affine.json.
# usage: include("run_example.jl"); include("run_multitdoa_2.jl")
#        set_rig_calibration_auto!(folder)        # or set_rig_calibration!(:A; recording=folder)
#        res = run_contiguous_folders_multitdoa_2(folder; res_dir=res_dir)
# plan: reviews/plans/calibrate-rig-multitdoa-spotcheck-2026-11-30.md
using CSV, DataFrames, DelimitedFiles, Statistics, LinearAlgebra, Printf, Dates, FFMPEG, WAV, DSP

isdefined(@__MODULE__, :attempt) || include(joinpath(@__DIR__, "problem_log.jl"))
isdefined(@__MODULE__, :process_detections_multitdoa) || include("run_multitdoa.jl")
isdefined(@__MODULE__, :run_contiguous_folders_2) || include("run_example_2.jl")
isdefined(@__MODULE__, :clicktrains_for_results_2) || include(joinpath(@__DIR__, "clicktrain_runner.jl"))   # 2026-12-11

const _MT2_QUALITY = (:closure_samples, :closure_ok, :residual_samples, :srp_score, :level_db, :snr_db, :train_id, :train_size,
    :angle_gain_deg_per_sample, :uncertainty_px)

_mt2_isgated(key) = occursin("gated", key)

"""The variant whose directions a method key stands for (a gated twin shares them)."""
_mt2_base_key(key) = _mt2_isgated(key) ? MULTITDOA_VARIANTS[findfirst(==(key), MULTITDOA_VARIANTS)-2] : key

"""Reasons logged by calibrated_angle2px for exactly this pixel matrix (same object)."""
function _mt2_logged_reasons(cal, px)
    i = lock(() -> findlast(e -> e[1] === px, cal.pixel_log), cal.lock)
    return i === nothing ? nothing : cal.pixel_log[i][2]
end

"""Angles (N×2) whose calibrated pixels are the rows `P`: matched against the logged calibrated_tdoa2dir calls."""
function _mt2_angles_of(cal, P)
    n = size(P, 1)
    entries = lock(() -> [e for e in cal.angle_log if size(e[1], 1) == n], cal.lock)
    for (angles, _) in Iterators.reverse(entries)
        r = _clicker_call(:project_angles_2_1, cal.projector, angles)
        same = all(1:n) do i
            r.valid[i] ? (isapprox(r.x[i], P[i, 1]; atol=1e-6) && isapprox(r.y[i], P[i, 2]; atol=1e-6)) : !isfinite(P[i, 1])
        end
        same && return angles
    end
    return nothing
end

"""
Per click: angle uncertainty for ONE sample of delay error at this direction (deg, from angle_gain_deg_per_sample)
and the same circle through the lens (pixels): the farthest of four directions that far from the click's one.
"""
function _mt2_uncertainty(cal, angles)
    n = size(angles, 1)
    gain = fill(NaN, n); radius = fill(NaN, n)
    ring = fill(NaN, 5n, 2)      # centre + 4 perturbed directions per click
    for i in 1:n
        az, el = angles[i, 1], angles[i, 2]
        (isfinite(az) && isfinite(el)) || continue
        u = [sin(az)*cos(el), sin(el), cos(az)*cos(el)]
        g = _clicker_call(:angle_gain_deg_per_sample, cal.projector.array, u; c=cal.c_m_s, fs=cal.fs)
        gain[i] = g
        isfinite(g) || continue
        θ = deg2rad(min(g, 30.0))
        e1 = normalize(cross(u, abs(u[2]) < 0.9 ? [0.0, 1, 0] : [1.0, 0, 0])); e2 = cross(u, e1)
        for (k, v) in enumerate((u, cos(θ)*u + sin(θ)*e1, cos(θ)*u - sin(θ)*e1, cos(θ)*u + sin(θ)*e2, cos(θ)*u - sin(θ)*e2))
            ring[5(i-1)+k, 1] = atan(v[1], v[3]); ring[5(i-1)+k, 2] = asin(clamp(v[2], -1, 1))
        end
    end
    r = _clicker_call(:project_angles_2_1, cal.projector, ring)
    for i in 1:n
        c0 = 5(i-1) + 1
        r.valid[c0] || continue
        d = [hypot(r.x[j] - r.x[c0], r.y[j] - r.y[c0]) for j in c0+1:c0+4 if r.valid[j]]
        isempty(d) || (radius[i] = maximum(d))
    end
    return gain, radius
end

# zero-origin, half-open bounds: the same test as ClickerCalibration.pixel_in_image_2, the projector and the gallery (T28/M03)
_mt2_in_image(x, y, imsize) = isfinite(x) && isfinite(y) && 0 <= x < imsize[2] && 0 <= y < imsize[1]

_mt2_pixel_status(x, y, reason, imsize) = if isfinite(x) && isfinite(y)
    _mt2_in_image(x, y, imsize) ? "ok" : "outside_image"
else
    (reason === nothing || reason in ("ok", "outside_image")) ? "nonfinite" : String(reason)
end

# ---- T29/I12: array-aware SRP and gate ----------------------------------------------------------------------------
# get_tdoa_srp (localization.jl) searches u = [u, v, +sqrt(1-u²-v²)] over the x-y unit disk: right for every array in
# a plane z = const (the D3, the old device), wrong for a non-planar array (half the sphere is missing) and for a
# planar array in another plane. The `_2` search below uses the array's own basis; arrays in an x-y plane keep the
# original estimator, so their results are unchanged.

"""True when every receiver lies in one plane z = const (the D3 case): the original SRP and gate apply exactly."""
_mt2_xy_planar(rx) = all(abs.(rx[3, :] .- rx[3, 1]) .< 1e-9)

"""Unit search directions (3×n) for SRP: planar arrays the in-plane unit disk lifted to the front side (`basis` =
(e1, e2, n)); non-planar arrays a Fibonacci sphere about `grid_deg` apart."""
function _mt2_srp_grid(planar, basis, grid_deg)
    if planar
        e1, e2, n = basis; h = sind(grid_deg)
        pts = [(a, b) for a in -1:h:1 for b in -1:h:1 if a^2 + b^2 <= 1]
        return reduce(hcat, [a .* e1 .+ b .* e2 .+ sqrt(max(1 - a^2 - b^2, 0.0)) .* n for (a, b) in pts])
    end
    m = max(100, ceil(Int, 4pi / deg2rad(grid_deg)^2)); golden = pi * (3 - sqrt(5))
    U = zeros(3, m)
    for k in 0:m-1
        z = 1 - 2(k + 0.5) / m; r = sqrt(1 - z^2); φ = golden * k
        U[:, k+1] = [r * cos(φ), r * sin(φ), z]
    end
    return U
end

"""
    get_tdoa_srp_2(data, peaks; window, ref_channel, fs, rx_vect, array, c, weighting=:phat, band=nothing, interp=8,
                   grid_deg=1.0, refine=10, taper=0.0, return_quality=false)

SRP-PHAT like `get_tdoa_srp` with the direction searched in the array's own geometry (`array`: the profile's
ArrayModel, same frame as `rx_vect`): the full sphere for a non-planar array, the in-plane unit disk (front side) for a
planar one, then a local grid `refine` times finer. Returns the TDOAs predicted at the best direction (relative to
`ref_channel`); quality `(; srp, u)` with `u` the 3×n directions.
"""
function get_tdoa_srp_2(data, peaks; window=default_window, ref_channel=ref_channel, fs, rx_vect=rx_vect, array, c=default_c,
        weighting=:phat, band=nothing, interp=8, grid_deg=1.0, refine=10, taper=0.0, return_quality=false)
    m = size(data, 2)
    rx = _rx_for(data, rx_vect)
    τmax = tau_max_samples(rx, fs; c=c)
    band = default_gcc_band(band, fs)
    pairs = [(j, k) for j in 1:m for k in j+1:m]
    planar = array.kind === :planar
    basis = planar ? (array.e1, array.e2, array.normal) : nothing
    arrival(u) = -(rx' * u) ./ c .* fs
    pairdelays(u) = (t = arrival(u); [t[j] - t[k] for (j, k) in pairs])
    G = _mt2_srp_grid(planar, basis, grid_deg)
    D = reduce(hcat, [pairdelays(view(G, :, g)) for g in axes(G, 2)])
    h = sind(grid_deg); fine = range(-h, h; length=2refine + 1)
    tdoa = zeros(length(peaks), m); srp = zeros(length(peaks)); U = zeros(3, length(peaks))
    Threads.@threads for i in eachindex(peaks)
        win = _clip_window(window .+ peaks[i], size(data, 1))
        snip = Float64.(data[win, :])
        taper > 0 && (snip .*= tukey(length(win), taper))
        curves = [gcc_curve(snip[:, j], snip[:, k]; fs=fs, maxlag=τmax[j, k], weighting=weighting, band=band, interp=interp) for (j, k) in pairs]
        score(d) = sum(p -> curve_at(curves[p], d[p]), eachindex(pairs))
        g = argmax(gi -> score(view(D, :, gi)), axes(G, 2))
        u0 = G[:, g]; best = score(view(D, :, g)); bu = u0
        if planar
            e1, e2, n = basis; a0 = dot(u0, e1); b0 = dot(u0, e2)
            for da in fine, db in fine
                a, b = a0 + da, b0 + db
                a^2 + b^2 <= 1 || continue
                u = a .* e1 .+ b .* e2 .+ sqrt(1 - a^2 - b^2) .* n
                sc = score(pairdelays(u)); sc > best && ((best, bu) = (sc, u))
            end
        else
            t1 = normalize(cross(u0, abs(u0[1]) < 0.9 ? [1.0, 0, 0] : [0.0, 1, 0])); t2 = cross(u0, t1)
            for da in fine, db in fine
                u = normalize(u0 .+ da .* t1 .+ db .* t2)
                sc = score(pairdelays(u)); sc > best && ((best, bu) = (sc, u))
            end
        end
        t = arrival(bu)
        tdoa[i, :] = t .- t[ref_channel]; srp[i] = best / length(pairs); U[:, i] = bu
    end
    return return_quality ? (tdoa, (; srp, u=U)) : tdoa
end

"""
Gate flags for the gated methods (T29/I12): a click is flagged when its delays give no direction for the active
calibration's array (`impossible_tdoa`, array-aware: any plane, non-planar arrays) or its GCC closure exceeds
`closure_max`. Arrays in an x-y plane use `flag_clicks` exactly (the earlier result).
"""
function _mt2_flag_clicks_2(T, closure, rx, fs, cal; closure_max=1.0)
    (cal === nothing || _mt2_xy_planar(rx)) && return flag_clicks(T, closure, rx, fs; closure_max=closure_max)[1]
    rel = (T .- T[:, cal.ref_column:cal.ref_column])[:, cal.columns]
    r = _clicker_call(:delays_to_direction, cal.projector.array, rel; c=cal.c_m_s, fs=fs, units="samples")
    infeasible = .!r.valid
    return isnothing(closure) ? infeasible : infeasible .| .!(closure .<= closure_max)
end

"""Train id (1..) and size of every click of the impulse-train detector, from its train_impulse_list."""
function _mt2_trains(res_train, pk)
    id = zeros(Int, length(pk)); len = zeros(Int, length(pk))
    at = Dict{Int,Int}(p => i for (i, p) in enumerate(pk))
    for (t, list) in enumerate(res_train.train_impulse_list), p in list
        i = get(at, p, 0)
        i == 0 || (id[i] = t; len[i] = length(list))
    end
    return id, len
end

"""Loudness of every click (peak over the hydrophones, dB in recorder units) and above the file's background."""
function _mt2_levels(d, pk, window)
    background = median(abs.(@view d[1:101:end, :]))
    level = zeros(length(pk)); snr = zeros(length(pk))
    for (i, p) in enumerate(pk)
        peak = maximum(abs, @view d[max(1, p + first(window)):min(size(d, 1), p + last(window)), :])
        level[i] = 20log10(max(peak, floatmin(Float64)))
        snr[i] = level[i] - 20log10(max(background, floatmin(Float64)))
    end
    return level, snr
end

"""
    process_detections_multitdoa_2(aufname, vidfname; res_dir, methods, closure_max=1.0, flag_shape="triangle")

`process_detections` (Impulse1-4 and tonal; calibrated when a rig calibration is active) plus Impulse5/6 whose
directions go through `tdoa2dir`, i.e. through the active calibration (an impossible delay has NO pixel, with the
reason, instead of being clamped as `tdoa2dir_ls` does; without a calibration the old closed form is used).
Returns process_detections' fields (without the filtered data) plus `variants`
`(; key, rows, flagged, status, quality)`, the click times `click_s` and `tonal_status`.
"""
function process_detections_multitdoa_2(aufname, vidfname; res_dir=nothing, methods=MULTITDOA_VARIANTS,
        closure_max=1.0, flag_shape="triangle", kwargs...)
    out = try
        process_detections(aufname, vidfname; res_dir=res_dir, flag_return=true, flag_color=true, kwargs...)
    catch err
        # 2026-12-08: process_detections (pre-2026-11-16, untouched) cannot colour a file without any click train
        # (extract_clips on an empty index list). Such a file is processed without colours; its rows get a neutral one.
        _mt2_no_click_crash_2(err) || rethrow()
        @info "$(basename(aufname)): no click train was found; processed without the frequency colours (neutral colour)"
        o = process_detections(aufname, vidfname; res_dir=res_dir, flag_return=true, flag_color=false, kwargs...)
        merge(o, NamedTuple(k => [getfield(o, k)[1], _mt2_neutral_colours_2(getfield(o, k)[2], occursin("tonal", string(k)) ? "square" : "circle")]
            for k in keys(o) if startswith(string(k), "pixel_related_")))
    end
    res = out.res
    d, pk, fs = res.res_impulse.data_filt, res.res_impulsetrain.pind_good, res.fs
    rx = rx_vect[:, get_relevant_channels(rx_vect)]
    N = size(rx, 2)
    N == 3 || !any(_mt2_isgated, methods) || error(_mt2_gate_refusal(N))
    cal = active_clicker_calibration()
    calibrated = cal !== nothing

    frames, p1 = out.pixel_related_impulsive
    colour = p1[:, 3:end]
    n = length(pk)
    @info "Impulse5/6: $n clicks of $(basename(aufname))" calibrated
    closure = fill(NaN, n); srp = fill(NaN, n); T5 = zeros(n, N); T6 = zeros(n, N)
    if n > 0
        T5, q = get_tdoa_gcc(d, pk; window=window_impulsive, ref_channel=ref_channel, fs=fs, rx_vect=rx, weighting=:phat, guide=:envelope, return_quality=true)
        N == 3 && (closure = 3 .* q.pair_rms)
        T6, q6 = calibrated && !_mt2_xy_planar(rx) ?
            get_tdoa_srp_2(d, pk; window=window_impulsive, ref_channel=ref_channel, fs=fs, rx_vect=rx, array=cal.projector.array,
                c=cal.c_m_s, return_quality=true) :
            get_tdoa_srp(d, pk; window=window_impulsive, ref_channel=ref_channel, fs=fs, rx_vect=rx, return_quality=true)
        srp = q6.srp
    end
    # T29/I12: the gate flags only when a gated method is asked for, and array-aware (any plane, non-planar arrays)
    want_flags = any(_mt2_isgated, methods)
    flags(T) = want_flags && N == 3 && n > 0 ? _mt2_flag_clicks_2(T, closure, rx, fs, calibrated ? cal : nothing; closure_max=closure_max) : falses(n)
    level, snr = n > 0 ? _mt2_levels(d, pk, window_impulsive) : (Float64[], Float64[])
    train_id, train_size = _mt2_trains(res.res_impulsetrain, pk)

    # pixels, reasons and angles of every ungated method
    pixels = Dict{String,Matrix{Float64}}(); reasons = Dict{String,Any}(); angles = Dict{String,Any}(); residual = Dict{String,Vector{Float64}}()
    four = (out.pixel_related_impulsive, out.pixel_related_impulsive2, out.pixel_related_impulsive3, out.pixel_related_impulsive4)
    for k in 1:4
        key = MULTITDOA_VARIANTS[k]
        P = n > 0 ? Float64.(four[k][2][:, 1:2]) : zeros(0, 2)
        pixels[key] = P
        reasons[key] = calibrated ? _c21_rows_reasons(cal, four[k][2], nothing) : nothing
        angles[key] = calibrated && n > 0 ? _mt2_angles_of(cal, P) : nothing
        residual[key] = fill(NaN, n)
    end
    for (key, T) in ((MULTITDOA_VARIANTS[5], T5), (MULTITDOA_VARIANTS[6], T6))
        residual[key] = fill(NaN, n)
        if n == 0
            pixels[key] = zeros(0, 2); reasons[key] = String[]; angles[key] = nothing
        elseif calibrated
            ang = tdoa2dir(T, rx, fs)
            P = angle2px(ang, fov_angle)
            pixels[key] = P; angles[key] = ang
            reasons[key] = _mt2_logged_reasons(cal, P)
            residual[key] = _clicker_call(:click_quality, cal.projector.array, (T .- T[:, cal.ref_column:cal.ref_column])[:, cal.columns];
                c=cal.c_m_s, fs=fs).residual_s .* fs
        else
            pixels[key] = angle2px(tdoa2dir_ls(T, rx, fs), fov_angle); angles[key] = nothing
            infeasible = flag_clicks(T, nothing, rx, fs)[2]
            reasons[key] = [x ? "impossible_tdoa" : "ok" for x in infeasible]
        end
    end

    flagged = Dict(MULTITDOA_VARIANTS[5] => flags(T5), MULTITDOA_VARIANTS[6] => flags(T6))
    variants = Any[]
    for key in methods
        base = _mt2_base_key(key)
        P = pixels[base]
        flag = get(flagged, base, falses(n))
        rows = impulse_variant_rows(P, colour, _mt2_isgated(key) ? falses(n) : flag; flag_shape=flag_shape)
        r = reasons[base]
        status = String[_mt2_pixel_status(P[i, 1], P[i, 2], r === nothing ? nothing : r[i], imsize) for i in 1:n]
        # clamped (uncalibrated) pixels stay finite but are not a real direction
        calibrated || r === nothing || (status = [r[i] == "impossible_tdoa" ? "impossible_tdoa" : status[i] for i in 1:n])
        gain, radius = calibrated && angles[base] !== nothing ? _mt2_uncertainty(cal, angles[base]) : (fill(NaN, n), fill(NaN, n))
        ok_closure = N == 3 ? Union{Bool,Missing}[closure[i] <= closure_max for i in 1:n] : Union{Bool,Missing}[missing for i in 1:n]
        quality = (; closure_samples=closure, closure_ok=ok_closure, residual_samples=residual[base],
            srp_score=base == MULTITDOA_VARIANTS[6] ? srp : fill(NaN, n), level_db=level, snr_db=snr,
            train_id, train_size, angle_gain_deg_per_sample=gain, uncertainty_px=radius)
        keep = _mt2_isgated(key) ? .!flag : trues(n)
        push!(variants, (; key, keep, rows=rows[keep, :], flagged=(_mt2_isgated(key) ? falses(n) : flag)[keep],
            status=status[keep], quality=map(v -> v[keep], quality)))
    end

    tonal_status = if calibrated && size(out.pixel_related_tonal[2], 1) > 0
        idx = PARAM_TONALSPREAD ? _c21_tonal_index((; res=out.res), get_fps(vidfname), fs) : nothing
        _c21_rows_reasons(cal, out.pixel_related_tonal[2], idx)
    else
        nothing
    end

    res_light = (; Base.structdiff(res, NamedTuple{(:res_impulse,)})..., res_impulse=Base.structdiff(res.res_impulse, NamedTuple{(:data_filt,)}))
    # exact times of the tonal rows, as run_contiguous_folders_2 recovers them
    n_tonal = size(out.pixel_related_tonal[2], 1)
    tonal_s = _rc2_detection_times((; res=out.res), 2, n_tonal, get_fps(vidfname))
    tonal_s === nothing && (tonal_s = (out.pixel_related_tonal[1] .- 1) ./ get_fps(vidfname))
    return merge(Base.structdiff(out, NamedTuple{(:res,)}), (; res=res_light, variants,
        click_s=Float64.(res.res_impulsetrain.pind_good_inS), tonal_s=Float64.(tonal_s),
        impulse_status=reasons[MULTITDOA_VARIANTS[1]], tonal_status))
end

# ---- long recordings in blocks -----------------------------------------------------------------------------------
# The detection pipeline holds the whole recording (measured: about 1.35 GB per minute of 5-channel 192 kHz audio
# above a 2 GB base). In blocks, only one block is held at a time. The click threshold is computed once over the
# whole file (as detect_impulse does), so the clicks are those of a whole-file run. The tonal detector's noise level
# and threshold are each block's own, so its sensitivity changes from block to block and the tonal sounds differ from a
# whole-file run (16 Dec 2026, rig A, 12 min: 558 instead of 452). snr_db also uses the block's own background.

"""Estimated peak memory (GB) of the detection pipeline for `seconds` of a recording."""
_mt2_estimated_gb(seconds, channels, fs) = 2.0 + 1.35 * seconds / 60 * (channels / 5) * (fs / 192000)

"""Where the samples of a plain RIFF WAV file are, or `nothing` (other formats are not cut into blocks)."""
function _mt2_wav_layout(path)
    lowercase(splitext(path)[2]) == ".wav" || return nothing
    open(path) do io
        (String(read(io, 4)) == "RIFF" && (skip(io, 4); String(read(io, 4)) == "WAVE")) || return nothing
        fmt = nothing
        while !eof(io)
            id = String(read(io, 4)); length(id) == 4 || break
            len = Int(ltoh(read(io, UInt32)))
            if id == "fmt "
                fmt = read(io, len); isodd(len) && skip(io, 1)
            elseif id == "data"
                fmt === nothing && return nothing
                fs = Int(reinterpret(UInt32, fmt[5:8])[1]); align = Int(reinterpret(UInt16, fmt[13:14])[1])
                offset = position(io)
                bytes = min(len, filesize(path) - offset)
                return (; fmt, offset, samples=bytes ÷ align, align, fs, channels=Int(reinterpret(UInt16, fmt[3:4])[1]))
            else
                skip(io, len + isodd(len))
            end
        end
        return nothing
    end
end

"""How a recorder file is cut into blocks: `(; samples, fs, channels, ...)` of a plain WAV or an NI recorder `.mat`
recording (both halves), `nothing` for other formats."""
function _mt2_layout_2(path)
    _clicker_call(:pg_is_mat, path) || return _mt2_wav_layout(path)
    parts = _clicker_call(:pg_mat_parts, path)
    return (; parts, samples=sum(p.samples for p in parts), fs=parts[1].fs, channels=parts[1].channels)
end

"""Samples `a:b` (1-based) of a recorder file with layout `w`, all channels, in the file's own number type."""
_mt2_read_samples_2(path, w, a, b) = haskey(w, :parts) ? _clicker_call(:pg_read_mat, path, 1:w.channels, a, b; w.parts) :
    first(wavread(path; subrange=a:b, format="native"))

"""A WAV file holding samples `a:b` (1-based) of `path`: from a WAV the same sample format, bytes copied unchanged;
from a `.mat` recording 32-bit float (more than the recorder's 16 bits)."""
function _mt2_write_block(path, w, a, b, out)
    if haskey(w, :parts)
        wavwrite(Float32.(_mt2_read_samples_2(path, w, a, b)), out; Fs=w.fs, nbits=32, compression=WAV.WAVE_FORMAT_IEEE_FLOAT)
        return out
    end
    n = (b - a + 1) * w.align
    open(out, "w") do o
        write(o, "RIFF", htol(UInt32(4 + 8 + length(w.fmt) + isodd(length(w.fmt)) + 8 + n + isodd(n))), "WAVE",
            "fmt ", htol(UInt32(length(w.fmt))), w.fmt)
        isodd(length(w.fmt)) && write(o, 0x00)
        write(o, "data", htol(UInt32(n)))
        open(path) do io
            seek(io, w.offset + (a - 1) * w.align)
            buffer = Vector{UInt8}(undef, 8 * 1024^2)
            left = n
            while left > 0
                got = readbytes!(io, buffer, min(left, length(buffer)))
                got > 0 || error("$(basename(path)) is shorter than its header says")
                write(o, view(buffer, 1:got)); left -= got
            end
        end
        isodd(n) && write(o, 0x00)
    end
    return out
end

"""Block borders (samples): `(core_start, core_end, read_start, read_end)`, 0-based half-open."""
function _mt2_blocks(samples, fs, chunk_s, overlap_s)
    len = round(Int, chunk_s * fs); over = round(Int, overlap_s * fs)
    starts = collect(0:len:samples-1)
    length(starts) > 1 && samples - last(starts) < len ÷ 4 && pop!(starts)   # no tiny last block
    return [(s, k == length(starts) ? samples : s + len, max(0, s - over),
             min(samples, (k == length(starts) ? samples : s + len) + over)) for (k, s) in enumerate(starts)]
end

"""
The automatic click threshold detect_impulse would use for the whole file (75th percentile of the envelope of
the reference hydrophone, times impulsive_autothreshold_median_ratio), computed block by block.
"""
function _mt2_file_threshold(aufname, blocks)
    w = _mt2_layout_2(aufname)
    channel = get_relevant_channels(rx_vect)[ref_channel]
    envelope = Float32[]
    for (a, b, _, _) in blocks
        x = _mt2_read_samples_2(aufname, w, a + 1, b)[:, channel:channel]
        append!(envelope, Float32.(abs.(hilbert(vec(filter_simple(x, impulsive_band_pass; fs=w.fs))))))
    end
    return quantile!(envelope, 0.75) * impulsive_autothreshold_median_ratio
end

"""The BoundsError process_detections raises when it colours a file with no click train (an empty index list)."""
_mt2_no_click_crash_2(err) = err isa BoundsError && err.a isa AbstractVector && isempty(err.a)

"""Pixel rows without colour columns (flag_color=false) as process_detections' coloured rows
[px py radius r g b a shape], in a neutral grey."""
function _mt2_neutral_colours_2(P, shape)
    P isa AbstractMatrix || return P
    size(P, 2) >= 8 && return P
    n = size(P, 1)
    return hcat(Matrix{Any}(P[:, 1:2]), fill(OVERLAY_RADIUS, n), fill(0.5, n, 3), fill(0.6, n), fill(shape, n))
end

"""Block length (samples) trimmed so the tonal detector's last frame never reaches past the end: its clips start
at a frame's centre and are a frame long (an end-of-file case process_detections does not guard)."""
function _mt2_safe_length(n, fs)
    nfft = nextfastfft(round(Int, nfft_inS * fs))
    return n > 2nfft ? (n ÷ nfft) * nfft - 1 : n
end

"""The rows of all blocks. A block without detections has no colour columns, so it is left out."""
function _mt2_join_rows(parts)
    some = filter(p -> size(p, 1) > 0, parts)
    return isempty(some) ? first(parts) : reduce(vcat, some)
end

"""The click trains among the clicks (samples of the whole recording) that the blocks found, as an uncut run groups them."""
function _mt2_trains_of_recording(samples, peaks, w, name)
    res = (; pind_good=samples, pind_good_inS=(samples .- 1) ./ w.fs, ppeak=peaks, len_data=w.samples, outfname=name)
    return Base.CoreLogging.with_logger(() -> detect_impulsetrain(res, nothing), Base.CoreLogging.NullLogger())
end

"""
`process_detections_multitdoa_2` on consecutive blocks of one WAV or `.mat` recording, merged by time: a detection belongs to
the block whose core holds its time (tonal segments: its start), so the overlaps are not counted twice. The clicks are
grouped into trains once, over the whole recording: a train across a block border stays one train.
"""
function _mt2_process_chunked(aufname, vidfname; res_dir, chunk_s, overlap_s, methods, closure_max, flag_shape, kwargs...)
    w = _mt2_layout_2(aufname)
    blocks = _mt2_blocks(w.samples, w.fs, chunk_s, overlap_s)
    stem = splitext(basename(aufname))[1]
    work = joinpath(res_dir, "chunks", stem)
    fps = get_fps(vidfname)
    click_s = Float64[]; tonal_s = Float64[]; imp_rows = Any[]; ton_rows = Any[]; imp_status = Any[]; ton_status = Any[]
    variants = nothing; labels = Dict(:impulse => Matrix{Float64}(undef, 0, 2), :train => Matrix{Float64}(undef, 0, 2), :tonal => Matrix{Float64}(undef, 0, 2))
    all_clicks = Int[]; all_peaks = Float64[]; click_samples = Int[]    # samples of the whole recording
    old_threshold = threshold_impulsive
    if old_threshold === nothing
        thr = _mt2_file_threshold(aufname, blocks)
        @info "Click threshold for all blocks of $(basename(aufname)): $thr"
        global threshold_impulsive = thr
        release_memory!()
    end
    try
    for (k, (a, b, ra, rb)) in enumerate(blocks)
        @info "Block $k of $(length(blocks)) of $(basename(aufname))" from_s = round(ra / w.fs; digits=1) to_s = round(rb / w.fs; digits=1)
        dir = joinpath(work, "block$(lpad(k, 3, '0'))"); mkpath(dir)
        n = _mt2_safe_length(rb - ra, w.fs)
        wav = _mt2_write_block(aufname, w, ra + 1, ra + n, joinpath(dir, "$(stem)__block$(lpad(k, 3, '0')).WAV"))
        # colour-band warnings go to the run's folder (the block folders are removed)
        r = process_detections_multitdoa_2(wav, vidfname; res_dir=dir, methods, closure_max, flag_shape, rgb_report_dir=res_dir, kwargs...)
        rm(wav)
        t0 = ra / w.fs; lo = a / w.fs; hi = k == length(blocks) ? Inf : b / w.fs
        inside(t) = lo <= t < hi
        clicks = inside.(r.click_s .+ t0)
        found = r.res.res_impulse; mine = inside.(found.pind_good_inS .+ t0)
        append!(all_clicks, found.pind_good[mine] .+ ra); append!(all_peaks, found.ppeak[mine])
        append!(click_samples, r.res.res_impulsetrain.pind_good[clicks] .+ ra)
        seg = r.res.res_tonalsegment
        starts = t0 .+ seg.train_start ./ w.fs      # the segment table has no fs of its own
        tonal = if size(r.pixel_related_tonal[2], 1) == 0
            falses(0)
        elseif PARAM_TONALSPREAD
            idx = _c21_tonal_index((; res=r.res), fps, w.fs)
            length(idx) == length(r.tonal_s) ? Bool[inside(starts[i]) for i in idx] : inside.(r.tonal_s .+ t0)
        else
            inside.(r.tonal_s .+ t0)
        end
        append!(click_s, r.click_s[clicks] .+ t0); append!(tonal_s, r.tonal_s[tonal] .+ t0)
        push!(imp_rows, r.pixel_related_impulsive[2][clicks, :]); push!(ton_rows, r.pixel_related_tonal[2][tonal, :])
        append!(imp_status, r.impulse_status === nothing ? fill(missing, count(clicks)) : r.impulse_status[clicks])
        append!(ton_status, r.tonal_status === nothing ? fill(missing, count(tonal)) : r.tonal_status[tonal])
        parts = map(r.variants) do v
            rows = clicks[v.keep]
            q = v.quality
            (; v.key, keep=v.keep[clicks], rows=v.rows[rows, :], flagged=v.flagged[rows], status=v.status[rows], quality=map(x -> x[rows], q))
        end
        variants = variants === nothing ? parts : [(; x.key, keep=vcat(x.keep, y.keep), rows=_mt2_join_rows([x.rows, y.rows]), flagged=vcat(x.flagged, y.flagged),
            status=vcat(x.status, y.status), quality=map(vcat, x.quality, y.quality)) for (x, y) in zip(variants, parts)]
        labels[:impulse] = vcat(labels[:impulse], [r.click_s[clicks] r.click_s[clicks]] .+ t0)
        ends = t0 .+ seg.train_end ./ w.fs
        labels[:tonal] = vcat(labels[:tonal], [starts[inside.(starts)] ends[inside.(starts)]])
        r = nothing
        release_memory!()
        rm(dir; recursive=true, force=true)
    end
    finally
        global threshold_impulsive = old_threshold
    end
    rm(joinpath(res_dir, "chunks", stem); recursive=true, force=true)
    isempty(readdir(joinpath(res_dir, "chunks"))) && rm(joinpath(res_dir, "chunks"))
    imp = stem * "__blocks_impulse"; ton = stem * "__blocks_tonal"
    trains = _mt2_trains_of_recording(all_clicks, all_peaks, w, imp)
    labels[:train] = [trains.train_start trains.train_end] ./ w.fs
    train_id, train_size = _mt2_trains(trains, click_samples)
    variants = [merge(v, (; quality=merge(v.quality, (; train_id=train_id[v.keep], train_size=train_size[v.keep])))) for v in variants]
    for (file, L) in ((imp * ".txt", labels[:impulse]), (imp * "_train-only.txt", labels[:train]), (ton * ".txt", labels[:tonal]))
        open(joinpath(res_dir, file), "w") do io
            for i in axes(L, 1)
                println(io, L[i, 1], '\t', L[i, 2], '\t', i)
            end
        end
    end
    rows_i = _mt2_join_rows(imp_rows); rows_t = _mt2_join_rows(ton_rows)
    return (; pixel_related_impulsive=[round.(Int, click_s .* fps) .+ 1, rows_i], pixel_related_tonal=[round.(Int, tonal_s .* fps) .+ 1, rows_t],
        res=(; res_impulsetrain=(; outfname=imp), res_tonalsegment=(; outfname=ton), fs=w.fs), variants, click_s, tonal_s,
        impulse_status=imp_status, tonal_status=ton_status, blocks=length(blocks))
end

"""Block length for one recorder file, or `nothing` to process it whole. `chunk_s`:
- `:auto` (the default, 2026-12-08) is NOT automatic, despite its name: it looks at neither the free memory nor the
  recording. It is a fixed rule: a plain WAV or `.mat` recording longer than 225 s (3 min 45 s = 1.25 x 180 s) is cut into
  blocks of 180 s (3 min); a shorter one is ONE block;
- a number: blocks of that many seconds for recordings longer than 1.25 x that, shorter ones whole;
- `nothing` or `Inf`: never cut.
The runner takes it from `--chunk-s` or `config/runner_settings.json`. Blocks keep the memory near
8 GB, and every block is trimmed so the old detector never reads past the end of the file (whole-file runs could crash
there: a BoundsError in its tonal clip). Files that cannot be cut (RF64, unreadable layout) run whole."""
function _mt2_chunk_for(aufname, duration, chunk_s, margin_bytes)
    chunk_s === nothing && return nothing
    w = _mt2_layout_2(aufname)
    if w === nothing
        chunk_s === :auto || @warn "Only plain WAV and .mat recorder files can be processed in blocks; $(basename(aufname)) is processed whole"
        return nothing
    end
    if chunk_s === :auto
        # a fixed rule, nothing automatic: longer than 225 s (3 min 45 s) -> blocks of 180 s (3 min)
        return duration > 1.25 * 180 ? 180.0 : duration + 1.0     # one block = the whole file, trimmed at the end
    end
    return duration > 1.25 * chunk_s ? Float64(chunk_s) : nothing
end

_mt2_gate_refusal(N) = "The \"gated\" methods drop clicks with the three-hydrophone closure check, and this rig has $N " *
    "hydrophones, so that check does not exist for it. What to do: run again without the gated methods: " *
    "methods=$(filter(!_mt2_isgated, MULTITDOA_VARIANTS))."

"""
T28/I09: what a cached sync_affine.json must match besides the media files: the effective sync settings (rig + call),
the drift prior they resolve to, and the tools. Stored as `runner_sync_key`, compared after a JSON round trip.
"""
function _mt2_sync_key(spec, rig, ff, fp)
    prior = try collect(_clicker_call(:pg_drift_prior_2, rig, spec)) catch; nothing end
    return _clicker_call(:json_normalize_2, Dict{String,Any}("sync_spec" => spec, "drift_prior" => prior,
        "runner" => "fit_folder_sync_affine_2", "ffmpeg" => ff, "ffprobe" => fp,
        "ffmpeg_version" => _clicker_call(:_pg_tool_version, ff), "ffprobe_version" => _clicker_call(:_pg_tool_version, fp)))
end

"""
Leave the recordings that could not be synced out of a per-recording session (`info` of fit_folder_sync_affine_2) when
others could: they are removed from `vidlist` and `audlist` and go to `left_out` with the reason. Each recording has its
own offset, so a missing one cannot be taken from the others. Returns whether any was removed.
"""
function _mt2_drop_unsynced_2!(vidlist, audlist, info, left_out)
    get(info, "mode", nothing) == "per_recording" && get(info, "status", "") != "valid" || return false
    failed = findall(p -> p["status"] != "valid", info["pieces"])
    (isempty(failed) || length(failed) == length(info["pieces"])) && return false
    for k in failed
        left_out[basename(audlist[k])] = "not lined up with $(basename(vidlist[k])): $(info["pieces"][k]["message"])"
    end
    deleteat!(vidlist, failed); deleteat!(audlist, failed)
    return true
end

"""The recorder and the camera cannot be lined up. The runner then saves clicks and tones without the video."""
struct NoSync <: Exception
    msg::String
end
Base.showerror(io::IO, err::NoSync) = print(io, err.msg)

"""What to tell the user about a sync `info` that is not valid: what went wrong, and what to do."""
function _mt2_no_sync_text(info)
    attempts = something(get(info, "attempts", nothing), Any[])
    message = get(info, "message", nothing)
    # only the camera's sound was tried: the reason is known. Else (sync tones, marks, no sound) `message` says it better
    camera_only = !isempty(attempts) && all(a -> a["method"] == "camera_audio" && haskey(a, "reason"), attempts)
    message === nothing || camera_only || return join(split(message), ' ')
    why = camera_only ? last(attempts)["reason"] : _clicker_call(:prep_sync_problem, info)
    return "Sound and video could not be lined up: $why. What to do: check that the video has sound, that the recorder ran " *
        "while the camera was filming, and that the recorder files are this camera's own and not copied from the other rig."
end

"""Warnings about recorder files that were not filmed and videos without recorder sound, from the `coverage` of a valid sync."""
function _mt2_not_filmed(info)
    coverage = get(info, "coverage", nothing)
    coverage isa AbstractDict || return String[]
    s(c) = "$(round(Int, c["overlap_s"])) s"
    return vcat(["$(basename(c["audio_file"])) was not filmed ($(s(c)) of it): its clicks and tones have no picture" for c in coverage["recorder_files"] if c["coverage"] == "not_filmed"],
        ["the recorder did not run during the video $(basename(c["video_file"])) ($(s(c)) of it)" for c in coverage["videos"] if c["coverage"] == "no_recorder_overlap"])
end

"""The sync of a folder (cached in `results_dir`). Removes the recordings of a per-recording session that cannot be synced
from `vidlist` and `audlist` (`_mt2_drop_unsynced_2!`), unless the constant delay is allowed. Throws `NoSync` when none can be."""
function _mt2_sync(vidlist, audlist, results_dir, rig; refit, sync_spec, allow_constant_fallback, warnings, left_out=Dict{String,String}())
    out_path = joinpath(results_dir, "sync_affine.json")
    ff, fp = try
        (_clicker_call(:pg_ffmpeg), _clicker_call(:pg_ffprobe))
    catch err
        error(sprint(showerror, err))
    end
    info = nothing
    spec = merge(Dict{String,Any}(rig === nothing ? Dict() : get(rig, "sync", Dict())), Dict{String,Any}(something(sync_spec, Dict())))
    key = _mt2_sync_key(spec, rig, ff, fp)
    if !refit && isfile(out_path)
        cached = try _clicker_call(:read_json, out_path) catch; nothing end
        if _rc2_sync_cache_ok(cached, vidlist, audlist) && get(cached, "runner_sync_key", nothing) == key
            @info "Reusing cached $out_path (inputs and sync settings unchanged; sync_refit=true forces a new fit)"
            info = cached
        end
    end
    if info === nothing
        fit() = _clicker_call(:fit_folder_sync_affine_2, vidlist, audlist; out_path=out_path, ffmpeg=ff, ffprobe=fp, sync_spec=spec, rig=rig)
        info = fit()
        !allow_constant_fallback && _mt2_drop_unsynced_2!(vidlist, audlist, info, left_out) && (info = fit())
        info["runner_sync_key"] = key
        _clicker_call(:write_json, out_path, info)
    end
    delays = 0.0
    if get(info, "status", "") != "valid"
        msg = _mt2_no_sync_text(info)
        allow_constant_fallback || throw(NoSync(msg))
        push!(warnings, "sync failed; the constant delay is used as requested: " * msg)
        delays = first(find_vid_vs_audio_syncdiff_timesegment(vidlist[1], audlist[1]; flag_verbose=false, flag_return_conf=true,
            auto_segment_len=250, flag_norm_rms=true))
    end
    return info, _mt2_with_pieces_2(_rc2_sync_from_info(info, delays, vidlist), info, vidlist), delays
end

"""T29 item 10: the sync model with the per-recording pieces of `info` (one affine per recorder file), when it has them."""
function _mt2_with_pieces(model, info)
    p = info isa AbstractDict && get(info, "status", "") == "valid" ? get(info, "pieces", nothing) : nothing
    p isa AbstractVector && !isempty(p) || return model
    pieces = [(start=Float64(q["recorder_start_s"]), offset=Float64(q["offset_s"]), scale=Float64(q["scale"])) for q in p]
    return merge(model, (; pieces))
end

"""
2026-12-09: `_mt2_with_pieces`, and each piece also knows its own video file: `chapter` = the index in `vidlist` of the
piece's `video_file` (0 when the sync names none of them). A per-recording piece is then mapped only into its own video
(`_mt2_frames_2`, `_mt2_output_map_2`): a sound recorded after its own video ended is not filmed, instead of landing on
the next recording's first frames.
"""
function _mt2_with_pieces_2(model, info, vidlist)
    m = _mt2_with_pieces(model, info)
    hasproperty(m, :pieces) || return m
    paths = [abspath(string(v)) for v in vidlist]
    own(q) = (v = get(q, "video_file", nothing); v isa AbstractString && !isempty(v) ? something(findfirst(==(abspath(v)), paths), 0) : 0)
    return merge(m, (; pieces=[merge(p, (; chapter=own(q))) for (p, q) in zip(m.pieces, info["pieces"])]))
end

"""Global video time of recorder times `t` (s): one affine, or per piece of a per-recording sync (T29 item 10).
With a video lag (T29 v4, `_mt2_with_lag_2`) the time of the PICTURE that shows the sound heard at `t`."""
function _mt2_video_time(model, t)
    lag = hasproperty(model, :video_lag_s) ? model.video_lag_s : 0.0
    hasproperty(model, :pieces) || return lag == 0 ? model.scale .* t .+ model.offset : model.scale .* t .+ model.offset .+ lag
    starts = [p.start for p in model.pieces]
    return map(t) do x
        p = model.pieces[clamp(searchsortedlast(starts, x), 1, length(model.pieces))]
        lag == 0 ? p.scale * x + p.offset : p.scale * x + p.offset + lag
    end
end

"""T29 v4: the sync model whose frames are those of the picture `video_lag_s` after the camera's sound (0: unchanged)."""
_mt2_with_lag_2(model, video_lag_s) = video_lag_s == 0 ? model : merge(model, (; video_lag_s=Float64(video_lag_s)))

"""
    _mt2_video_lag_2(profile, rig, given, warnings) -> (video_lag_s, record)

T29 v4: the picture lag to apply (picture time minus camera-audio time, s): `given` (the runner's `video_lag_s`), else
the calibration's `timing.video_lag_s` (a warning when the rig file says otherwise), else the rig's
`camera.video_lag_s`, else 0 with `record = nothing` (nothing is written; outputs as before).
"""
function _mt2_video_lag_2(profile, rig, given, warnings)
    timing = profile === nothing ? nothing : get(profile, "timing", nothing)
    pl = timing isa AbstractDict ? get(timing, "video_lag_s", nothing) : nothing
    rl = rig === nothing ? nothing : get(get(rig, "camera", Dict()), "video_lag_s", nothing)
    if given !== nothing
        return Float64(given), Dict{String,Any}("video_lag_s" => Float64(given), "source" => "given to the runner (video_lag_s)")
    elseif pl !== nothing
        rl !== nothing && abs(Float64(rl) - Float64(pl)) > 1e-3 && push!(warnings, "the rig file gives a video lag of $(rl) s, the calibration " *
            "$(pl) s; the calibration's value is used (it was measured with the clicker)")
        return Float64(pl), Dict{String,Any}("video_lag_s" => Float64(pl), "source" => "calibration timing.video_lag_s",
            "rule" => get(timing, "rule", nothing))
    elseif rl !== nothing
        return Float64(rl), Dict{String,Any}("video_lag_s" => Float64(rl), "source" => "rig camera.video_lag_s")
    end
    return 0.0, nothing
end

# ---- T28/I10, I11 (review 2026-12-01): exact frame times and sample-based file starts, for this runner only (the
# frame mapping of run_contiguous_folders_2, _rc2_frames, is unchanged)

"""The presentation time (s, chapter-local) of every frame of every chapter, from the container packets (no decode).
Packets with the same time are counted as the decoder shows them (`pg_decoded_frame_times`)."""
function _mt2_pts_tables(vidlist)
    fp = _clicker_call(:pg_ffprobe)
    return [Float64.(_clicker_call(:pg_video_info, v; ffprobe=fp, repeated_times=true)["pts"]) for v in vidlist]   # any camera; packet PTS, sorted
end

"""Chapter table of frame_map.json from the exact PTS tables: frames per chapter, first PTS, frames before it."""
function _mt2_frame_map_2(info, vidlist, fps, pts)
    timeline = _rc2_timeline(info, vidlist)
    cum = 0
    chapters = map(zip(vidlist, pts)) do (v, P)
        row = Dict{String,Any}("path" => abspath(v), "cum_frames_before" => cum, "n_frames" => length(P),
            "first_pts_s" => isempty(P) ? 0.0 : first(P), "last_pts_s" => isempty(P) ? 0.0 : last(P))
        cum += length(P); row
    end
    return Dict{String,Any}("fps" => fps, "chapters" => chapters, "mode" => timeline === nothing ? "flat" : "chapter-aware",
        "frame_times" => "exact: each row's frame is the last frame whose PTS is at or before the click (<method>_status.csv " *
            "columns chapter, frame_pts_s)")
end

"""
    _mt2_recorder_starts(info, audlist, durations, warnings) -> Vector{Float64}

Where each recorder file starts on the recorder timeline: the sync's sample-based `recorder_timeline.files[*].start_s`
(the time base of the affine fit), when it lists exactly `audlist` in the same order; else the container durations
(with a warning when there are several files).
"""
function _mt2_recorder_starts(info, audlist, durations, warnings)
    files = try info["recorder_timeline"]["files"] catch; nothing end
    if files isa AbstractVector && length(files) == length(audlist) && all(zip(files, audlist)) do (f, a)
            f isa AbstractDict && abspath(string(get(f, "path", ""))) == abspath(a) && get(f, "start_s", nothing) isa Real
        end
        return Float64[f["start_s"] for f in files]
    end
    length(audlist) > 1 && push!(warnings, "the sync result does not list the recorder files with their sample-based start; " *
        "the files are placed one after the other by their container durations")
    return cumsum([0.0; Float64.(durations[1:end-1])])
end

"""
    _mt2_frames_2(model, t_rec, fps, pts, total_frames) -> (; frame, chapter, frame_pts_s, filmed)

Frames (0-based, counted over all chapters) for recorder times `t_rec`, from the exact PTS table `pts`: the frame on
screen at chapter-local time t is the last frame with PTS <= t. A time before a chapter's first frame or after its
last frame's display time was not filmed: `filmed=false`, the nearest frame, `frame_pts_s=NaN`. `chapter` is the
1-based chapter. Without a chapter timeline (the constant-delay fallback) the flat `floor(t_video*fps)` is kept.
A per-recording piece that knows its own video file (`_mt2_with_pieces_2`) is looked up only in that file (2026-12-09).
"""
function _mt2_frames_2(model, t_rec, fps, pts, total_frames)
    n = length(t_rec)
    frame = zeros(Int, n); chapter = zeros(Int, n); fpts = fill(NaN, n); filmed = falses(n)
    tv = _mt2_video_time(model, t_rec)
    if model.timeline === nothing
        for k in 1:n
            frame[k] = floor(Int, tv[k] * fps); filmed[k] = 0 <= frame[k] < total_frames
        end
        return (; frame, chapter, frame_pts_s=fpts, filmed)
    end
    files = model.timeline; starts = [f.global_start_s for f in files]
    cum = cumsum([0; length.(pts)[1:end-1]])
    pieces = hasproperty(model, :pieces) && all(p -> hasproperty(p, :chapter), model.pieces) ? model.pieces : nothing
    pstarts = pieces === nothing ? Float64[] : [p.start for p in pieces]
    for k in 1:n
        i = searchsortedlast(starts, tv[k])
        before_first = i == 0
        if pieces !== nothing      # 2026-12-09: a per-recording piece maps only into its own video file
            own = pieces[clamp(searchsortedlast(pstarts, t_rec[k]), 1, length(pieces))].chapter
            0 < own <= length(files) && own != i && (i = own; before_first = false)
        end
        i = max(i, 1); f = files[i]; P = pts[i]
        isempty(P) && continue
        loc = tv[k] - f.global_start_s + f.audio_start_s
        j = searchsortedlast(P, loc)
        shown = length(P) > 1 ? P[end] - P[end-1] : 1 / fps     # how long the last frame stays on screen
        ok = !before_first && j >= 1 && (j < length(P) || loc < P[end] + shown)
        jj = clamp(j, 1, length(P))
        frame[k] = cum[i] + jj - 1; chapter[k] = i; filmed[k] = ok
        ok && (fpts[k] = P[jj])
    end
    return (; frame, chapter, frame_pts_s=fpts, filmed)
end

"""Rows to draw: the pixel of a detection the camera did not film is blanked (NaN); its status rows keep it."""
function _mt2_drawable(rows, filmed)
    all(filmed) && return rows
    out = Matrix{Any}(rows)
    for k in findall(!, filmed); out[k, 1] = NaN; out[k, 2] = NaN; end
    return out
end

function _mt2_audacity(res_dir2, results, audlist, before)
    valid_idx = findall(!isnothing, results)
    isempty(valid_idx) && return
    for (name, file) in (("combined_impulse__audacity.txt", i -> results[i].res.res_impulsetrain.outfname * ".txt"),
                         ("combined_tonal__audacity.txt", i -> results[i].res.res_tonalsegment.outfname * ".txt"),
                         ("combined_impulsetrain__audacity.txt", i -> results[i].res.res_impulsetrain.outfname * "_train-only.txt"))
        offset = 0; parts = DataFrame[]
        for i in valid_idx
            path = joinpath(res_dir2, file(i))
            (isfile(path) && filesize(path) > 0) || continue
            df = CSV.read(path, DataFrame; header=false)
            df[!, 1] = df[!, 1] .+ before[i]; df[!, 2] = df[!, 2] .+ before[i]
            if ncol(df) >= 3 && eltype(df[!, 3]) <: Integer
                df[!, 3] = df[!, 3] .+ offset
            end
            offset += nrow(df)
            push!(parts, df)
        end
        isempty(parts) || CSV.write(joinpath(res_dir2, name), vcat(parts...; cols=:union); writeheader=false, delim='\t')
    end
end

# ---- 2026-12-10: sync_delay.csv (compact, as the old runner's) and Audacity labels in video time ------------------

"""
    _mt2_sync_delay_csv_2(path, folder, info, model, audlist, vidlist, starts, durations, pts, fps)

`sync_delay.csv`, the compact sync, with one row per stretch of a recorder file that one video file filmed (docs/sync_delay.md):
- `foldername,delay_s,confidence`: the old runner's columns (old scripts read `delay_s` of the first row): on the joined
  timelines, video time = recorder time + `delay_s` at the start of the row; `confidence` is left empty;
- `recorder_file`, `video_file`, `recorder_from_s`, `recorder_to_s`: in that recorder file, from .. to (s, file time)
  the sound was filmed by that video file;
- `offset_s`, `drift_ppm`, `video_lag_s`: video file time (s, its own clock, first frame at its first time stamp) of
  the camera sound = `offset_s` + (1 + `drift_ppm`/1e6) x recorder file time; the picture of that moment is
  `video_lag_s` later;
- `recorder_file_start_s`, `video_file_start_s`: where the two files start on the joined timelines (for joined
  recordings and the `combined_*__audacity_video.txt` labels).
The stretches are those of `_mt2_output_map_2` (the CSV frames' and the rendered sound's own mapping).
"""
function _mt2_sync_delay_csv_2(path, folder, info, model, audlist, vidlist, starts, durations, pts, fps)
    lag = hasproperty(model, :video_lag_s) ? model.video_lag_s : 0.0
    pieces = hasproperty(model, :pieces) ? model.pieces : [(start=-Inf, offset=model.offset, scale=model.scale)]
    total = sum(length, pts)
    segs = sort(_mt2_output_map_2(model, starts, durations, pts, fps, total); by=s -> (s.file, s.from_s))
    open(path, "w") do io
        println(io, "foldername,delay_s,confidence,recorder_file,video_file,recorder_from_s,recorder_to_s,offset_s,drift_ppm," *
            "video_lag_s,recorder_file_start_s,video_file_start_s")
        for g in segs
            p = pieces[g.piece]; R = starts[g.file]
            G, A = model.timeline === nothing ? (0.0, 0.0) :
                (Float64(model.timeline[g.chapter].global_start_s), Float64(model.timeline[g.chapter].audio_start_s))
            vstart = G - A                                     # the video file's time 0 on the joined video timeline
            vname = model.timeline === nothing ? "*" : basename(vidlist[g.chapter])
            t = R + g.from_s
            println(io, join([basename(folder), repr(p.offset + (p.scale - 1) * t), "", basename(audlist[g.file]), vname,
                repr(g.from_s), repr(g.to_s), repr(p.offset + p.scale * R - vstart), repr((p.scale - 1) * 1e6), repr(lag),
                repr(R), repr(vstart)], ','))
        end
    end
    return path
end

const _MT2_AUDACITY_FILES = ("combined_impulse__audacity.txt", "combined_tonal__audacity.txt", "combined_impulsetrain__audacity.txt")

# what a run writes into its results folder; sync_affine.json is not listed, because the next run uses it again
const _MT2_OUTPUTS = (r"^(sync_delay\.csv|frame_map\.json|multitdoa_summary\.csv|validity_summary\.(csv|png))$", r"^detection_pixels.*\.csv$",
    r"^Impulse\d.*_status\.csv$", r"^combined_(impulse|tonal|impulsetrain)__audacity(_video|_rendered)?\.txt$",
    r"(___(tonal_)?t[\d.]+_|__blocks_(impulse|tonal)|__tonal-ridge-).*\.txt$",
    r"^counts\.csv$", r"_(Impulse\d?|Tonal|Tonal-short)_t[\d.]+.*\.csv$", r"__cps[\d.]+(_angles)?\.jld2$")

"""
Remove the results of an earlier run, so that none is taken for new when this run has nothing of that kind (no sync, no
tones, ...). The click trains and the video with the detections only when this run makes them again.
"""
function _mt2_remove_earlier(results_dir; render=false, click_features=false)
    outputs = [_MT2_OUTPUTS...; render ? [r"_DYnormalized-audio\.mp4$"] : []; click_features ? [r"^combined_impulse__audacity__features\.csv$"] : []]
    for name in readdir(results_dir)
        any(pattern -> occursin(pattern, name), outputs) && isfile(joinpath(results_dir, name)) && rm(joinpath(results_dir, name))
    end
    click_features && clicktrains_remove_earlier(joinpath(results_dir, "clicktrains"))
    rm(joinpath(results_dir, "no_sync"); recursive=true, force=true)
end

"""Read an Audacity label file (start, end, label; tab-separated) or `nothing`."""
_mt2_read_labels(path) = isfile(path) && filesize(path) > 0 ? CSV.read(path, DataFrame; header=false, delim='\t') : nothing

"""
    _mt2_audacity_video_2(res_dir2, model, fps, pts, total_frames) -> Dict

The combined Audacity labels (recorder time) also in VIDEO time, `combined_*__audacity_video.txt`: start and end are
the times of the pictures that show them in the camera files joined (the sync with drift, per-recording offsets and
picture lag). A label whose start or end the camera did not film is left out. Returns counts per file.
"""
function _mt2_audacity_video_2(res_dir2, model, fps, pts, total_frames)
    counts = Dict{String,Any}()
    for name in _MT2_AUDACITY_FILES
        df = _mt2_read_labels(joinpath(res_dir2, name)); df === nothing && continue
        a = Float64.(df[!, 1]); b = Float64.(df[!, 2])
        keep = _mt2_frames_2(model, a, fps, pts, total_frames).filmed .& _mt2_frames_2(model, b, fps, pts, total_frames).filmed
        lab = ncol(df) >= 3 ? df[!, 3] : collect(1:nrow(df))
        out = DataFrame(start=_mt2_video_time(model, a)[keep], stop=_mt2_video_time(model, b)[keep], label=lab[keep])
        CSV.write(joinpath(res_dir2, replace(name, "__audacity.txt" => "__audacity_video.txt")), out; writeheader=false, delim='\t')
        counts[name] = Dict("labels" => nrow(df), "in_video" => count(keep))
    end
    return counts
end

"""The combined Audacity labels in the time of the RENDERED video (`combined_*__audacity_rendered.txt`), from the
sound segments of `_mt2_output_map_2`; labels whose sound is not in the video are left out."""
function _mt2_audacity_rendered_2(res_dir2, segs, starts)
    file_of(t) = clamp(searchsortedlast(starts, t), 1, length(starts))
    out_time(t) = _mt2_out_time_2(segs, starts, file_of(t), t)
    counts = Dict{String,Any}()
    for name in _MT2_AUDACITY_FILES
        df = _mt2_read_labels(joinpath(res_dir2, name)); df === nothing && continue
        a = out_time.(Float64.(df[!, 1])); b = out_time.(Float64.(df[!, 2]))
        keep = isfinite.(a) .& isfinite.(b)
        CSV.write(joinpath(res_dir2, replace(name, "__audacity.txt" => "__audacity_rendered.txt")),
            DataFrame(start=a[keep], stop=b[keep], label=(ncol(df) >= 3 ? df[!, 3] : collect(1:nrow(df)))[keep]);
            writeheader=false, delim='\t')
        counts[name] = Dict("labels" => nrow(df), "in_rendered_video" => count(keep))
    end
    return counts
end

"""render=true: the joined video (as run_contiguous_folders_multitdoa makes) and an overlay of `render_method`."""
function _mt2_render(res_dir2, vidlist, audlist, delays, rows_by_method, method; overlay_radius)
    list = joinpath(res_dir2, "temp_filelist.txt")
    write(list, join(["file '$(abspath(v))'" for v in vidlist], "\n"))
    combined = joinpath(res_dir2, "combined__$(join(basename.(vidlist), '_')).mp4")
    run(`$(_clicker_call(:pg_ffmpeg)) -hide_banner -loglevel error -y -f concat -safe 0 -i $list -c copy $combined`)
    rm(list)
    haskey(rows_by_method, method) || return combined
    csv = joinpath(res_dir2, "overlay_$(method).csv")
    open(csv, "w") do io
        writedlm(io, ["frame" "px" "py" "radius" "r" "g" "b" "a" "shape"], ',')
        writedlm(io, rows_by_method[method], ',')
    end
    video = first(filter(s -> get(s, "codec_type", "") == "video", get_media_info(vidlist[1])["streams"]))
    valid = write_valid_detection_pixels(csv; imsize=(Int(video["height"]), Int(video["width"])))
    tmp = joinpath(res_dir2, "tmp_overlay")
    try
        over = overlay_annotations_on_video(valid.out_path, combined, splitext(combined)[1] * "_overlaid.mkv";
            mode=:VideoIO, radius=overlay_radius, tmpdir=tmp)
        combine_vidau(over, audlist; vidau_syncdiff=delays, MERGE_VID_AU_DYNAMIC_NORM=true, rx_vect=rx_vect)
    finally
        rm(tmp; recursive=true, force=true)
    end
    return combined
end

# ---- 2026-12-09: the rendered video with the recorder sound where the CSV puts the frames -------------------------
# (plan reviews/plans/render-sound-sync-drift-lag-2026-12-09.md). _mt2_render (kept) shifted
# the joined recorder files by one constant: no drift, no per-recording offsets, no picture lag, and the old device's
# join failed (its camera sound cannot be copied into MP4). Here the video keeps the camera's frames (frame k of the
# rendered video = `frame` k of the CSVs) and every stretch of recorder sound is placed with the CSVs' own mapping, so a
# click is heard on the frame where its marker is drawn.

"""Straight line `PTS ≈ a + b*j` (j = 0-based frame of the chapter) through each chapter's frame times (`b = 1/fps`
when a chapter has fewer than two frames)."""
function _mt2_chapter_lines_2(pts, fps)
    map(pts) do P
        n = length(P)
        n >= 2 || return (a=n == 1 ? Float64(P[1]) : 0.0, b=1 / Float64(fps))
        jm = (n - 1) / 2; pm = sum(P) / n
        b = sum((j - jm) * (P[j+1] - pm) for j in 0:n-1) / sum((j - jm)^2 for j in 0:n-1)
        (a=pm - b * jm, b=b)
    end
end

"""
    _mt2_output_map_2(model, starts, durations, pts, fps, total_frames; out_line=(a=0.0, b=1/fps)) -> Vector

Where the recorder sound goes in the rendered video, whose frame k is shown at `out_line.a + out_line.b*k`. Recorder
time t (on the recorder timeline: file i starts at `starts[i]` and lasts `durations[i]`) has the fractional frame
found as `_mt2_frames_2` finds its frame: sync piece (drift, offset), picture lag, chapter (a per-recording piece only
in its own video file), with a straight line through each chapter's frame times. One segment per (recorder file,
sync piece, chapter) overlap: `(; file, from_s, to_s, out_s, rate, piece, chapter)` = recorder file `file` from
`from_s` to `to_s` (s within the file) plays from `out_s` (s in the rendered video), `rate` s of video per s of
recorder. Sound from times the camera did not film is left out.
"""
function _mt2_output_map_2(model, starts, durations, pts, fps, total_frames; out_line=(a=0.0, b=1 / Float64(fps)))
    lag = hasproperty(model, :video_lag_s) ? model.video_lag_s : 0.0
    pieces = hasproperty(model, :pieces) ? model.pieces : [(start=-Inf, offset=model.offset, scale=model.scale)]
    timeline = model.timeline
    chapters = if timeline === nothing      # flat frames, floor(t_video*fps), as _mt2_frames_2
        [(G=0.0, v=0.0, b=1 / Float64(fps), n=Int(total_frames), cum=0)]
    else
        lines = _mt2_chapter_lines_2(pts, fps)
        cum = cumsum([0; length.(pts)[1:end-1]])
        # v: the video time of the chapter's frame 0 on the straight line (global time = local - audio_start + G)
        [(G=Float64(f.global_start_s), v=Float64(f.global_start_s) - Float64(f.audio_start_s) + lines[c].a, b=lines[c].b,
          n=length(pts[c]), cum=cum[c]) for (c, f) in enumerate(timeline)]
    end
    segs = NamedTuple[]
    for (i, r0) in enumerate(starts), (k, p) in enumerate(pieces)
        r1 = r0 + durations[i]
        lo = k == 1 ? r0 : max(r0, p.start)                       # times before the first piece use it (_mt2_video_time)
        hi = k < length(pieces) ? min(r1, pieces[k+1].start) : r1
        hi > lo || continue
        own = hasproperty(p, :chapter) ? p.chapter : 0
        for (c, ch) in enumerate(chapters)
            ch.n > 0 && (own == 0 || own == c) || continue
            v0 = ch.v; v1 = ch.v + ch.n * ch.b                       # video times this chapter's frames cover
            if own == 0 && timeline !== nothing                      # chapter chosen by time, as _mt2_frames_2 does
                v0 = max(v0, ch.G); c < length(chapters) && (v1 = min(v1, chapters[c+1].G))
            end
            t0 = max(lo, (v0 - p.offset - lag) / p.scale); t1 = min(hi, (v1 - p.offset - lag) / p.scale)
            t1 - t0 > 1e-3 || continue
            frame0 = ch.cum + (p.scale * t0 + p.offset + lag - ch.v) / ch.b
            push!(segs, (file=i, from_s=t0 - r0, to_s=t1 - r0, out_s=out_line.a + out_line.b * frame0,
                rate=p.scale * out_line.b / ch.b, piece=k, chapter=c))
        end
    end
    return sort!(segs; by=s -> s.out_s)
end

"""Time in the rendered video (s) of recorder time `t` (on the recorder timeline) of recorder file `file`, from the
segments of `_mt2_output_map_2`; NaN when that sound is not in the video."""
function _mt2_out_time_2(segs, starts, file, t)
    x = t - starts[file]
    for s in segs
        s.file == file && s.from_s <= x < s.to_s && return s.out_s + s.rate * (x - s.from_s)
    end
    return NaN
end

"""The sample rate (Hz) of the first sound stream of `path`, or of an NI recorder `.mat` file."""
function _mt2_audio_rate_2(path)
    _clicker_call(:pg_is_mat, path) && return Int(_clicker_call(:pg_audio_info, path)["fs"])
    a = first(filter(s -> get(s, "codec_type", "") == "audio", get_media_info(path)["streams"]))
    return parse(Int, string(a["sample_rate"]))
end

"""The duration (s) of a recorder file; a `.mat` file's includes its second half."""
_mt2_file_duration_2(path) = Float64(_clicker_call(:pg_is_mat, path) ? _clicker_call(:pg_audio_info, path)["duration_s"] : get_duration(path))

"""A sound file ffmpeg can read for `path`: `path` itself, or for a `.mat` recording the same samples (32-bit float) in a
new file in `dir`. Wave64, because an hour of recorder sound does not fit into a WAV file."""
function _mt2_ffmpeg_sound_2(path, dir)
    _clicker_call(:pg_is_mat, path) || return path
    info = _clicker_call(:pg_audio_info, path)
    parts = _clicker_call(:pg_mat_parts, path)
    out = joinpath(dir, splitext(basename(path))[1] * ".w64")
    cmd = Cmd([_clicker_call(:pg_ffmpeg), "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", string(info["fs"]),
        "-ac", string(info["channels"]), "-i", "pipe:0", "-c:a", "pcm_f32le", out])
    block = 2^20
    open(pipeline(cmd; stderr=stderr), "w") do io
        for from in 1:block:info["samples"]
            x = _clicker_call(:pg_read_mat, path, 1:info["channels"], from, from + block - 1; parts)
            write(io, permutedims(Float32.(x)))
        end
    end
    return out
end

"""
    _mt2_mux_cmd_2(ffmpeg, video, audlist, rates, segs, duration_s, out_path; out_rate, copy_video, check_wav=nothing)

The ffmpeg command that makes the final video: `video` (its picture only) with the recorder sound laid out by `segs`:
each segment is cut by samples from its recorder file, its speed set by `asetrate` (rounded to 1 Hz), resampled to
`out_rate` and placed at its exact sample (`adelay`); the segments are mixed, silence fills the rest, the track is cut
to `duration_s` and its loudness normalised as `combine_vidau` does (loudnorm). The picture is copied when
`copy_video`, else encoded as H.264 yuv420p. `check_wav` also writes the laid-out track before loudnorm (for tests).
Returns `(cmd, max_rounding_s)`: the largest timing error the 1 Hz rounding of a segment's speed gives at its end.
"""
function _mt2_mux_cmd_2(ffmpeg, video, audlist, rates, segs, duration_s, out_path; out_rate, copy_video, check_wav=nothing)
    # full ffmpeg threading (no -filter_threads 1 as combine_vidau has: the segfaults seen were a CPU fault, not ffmpeg)
    args = String[ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", video]
    chains = String[]; worst = 0.0
    n_total = round(Int, duration_s * out_rate)
    for (k, s) in enumerate(segs)
        fs = rates[s.file]
        a = round(Int, s.from_s * fs); b = round(Int, s.to_s * fs)
        R = round(Int, fs / s.rate)                                  # declared rate: the segment lasts rate x as long
        worst = max(worst, abs((b - a) / R - (b - a) / fs * s.rate))
        d = round(Int, s.out_s * out_rate)
        push!(args, "-i", audlist[s.file])
        push!(chains, "[$k:a]atrim=start_sample=$a:end_sample=$b,asetpts=PTS-STARTPTS,asetrate=$R,aresample=$out_rate," *
            "adelay=delays=$(d)S:all=1[s$k]")
    end
    tail = "apad=whole_len=$n_total,atrim=end_sample=$n_total"
    norm = "loudnorm=I=-16:LRA=11:TP=-1.5,aresample=$out_rate"
    out = isempty(segs) ? String[] : begin
        mixed = length(segs) == 1 ? "[s1]" : join("[s$k]" for k in eachindex(segs)) * "amix=inputs=$(length(segs)):normalize=0:duration=longest[m];[m]"
        check_wav === nothing ? [join(chains, ";") * ";" * mixed * tail * "," * norm * "[a]"] :
            [join(chains, ";") * ";" * mixed * tail * ",asplit=2[pre][chk];[pre]" * norm * "[a]"]
    end
    isempty(out) || push!(args, "-filter_complex", out[1])
    push!(args, "-map", "0:v:0")
    append!(args, copy_video ? ["-c:v", "copy"] : ["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    isempty(segs) ? push!(args, "-an") : append!(args, ["-map", "[a]", "-c:a", "aac"])
    push!(args, out_path)
    check_wav === nothing || isempty(segs) || append!(args, ["-map", "[chk]", "-c:a", "pcm_f32le", check_wav])
    return Cmd(args), worst
end

"""The video files joined into one, picture only (the old device's camera sound, mu-law, cannot be copied into MP4);
stops when the joined video does not have every frame of the camera files (the markers would be drawn on wrong frames)."""
function _mt2_join_video_2(res_dir2, vidlist, pts)
    list = joinpath(res_dir2, "temp_filelist.txt")
    write(list, join(["file '$(abspath(v))'" for v in vidlist], "\n"))
    combined = joinpath(res_dir2, "combined__$(join(basename.(vidlist), '_')).mp4")
    try
        run(`$(_clicker_call(:pg_ffmpeg)) -nostdin -hide_banner -loglevel error -y -f concat -safe 0 -i $list -map 0:v:0 -an -c copy $combined`)
    finally
        rm(list; force=true)
    end
    n = length(only(_mt2_pts_tables([combined]))); want = sum(length, pts)
    n == want || error("The joined video has $n frames but the camera files have $want, so the markers would be drawn on " *
        "the wrong frames. What to do: check that every video file plays to its end; the CSV files are not affected.")
    return combined
end

"""
render=true (2026-12-09): the joined video (picture only), the overlay of `method` (frames from the CSVs) and the final
video with the recorder sound placed like the CSVs' frames (sync pieces, drift, picture lag; `_mt2_output_map_2`).
Returns a record for calibration_used.json (`final_video`, `joined_video`, `overlay_video`, `render_audio`).
"""
function _mt2_render_2(res_dir2, vidlist, audlist, starts, durations, sync_model, pts, rows_by_method, method; overlay_radius, warnings)
    out = Dict{String,Any}("method" => method)
    combined = _mt2_join_video_2(res_dir2, vidlist, pts)
    out["joined_video"] = combined
    if !haskey(rows_by_method, method)
        push!(warnings, "render: $method was not among the methods run; only the joined video was made")
        out["final_video"] = nothing
        return out
    end
    csv = joinpath(res_dir2, "overlay_$(method).csv")
    open(csv, "w") do io
        writedlm(io, ["frame" "px" "py" "radius" "r" "g" "b" "a" "shape"], ',')
        writedlm(io, rows_by_method[method], ',')
    end
    video = first(filter(s -> get(s, "codec_type", "") == "video", get_media_info(vidlist[1])["streams"]))
    H, W = Int(video["height"]), Int(video["width"])
    valid = write_valid_detection_pixels(csv; imsize=(H, W))
    # only dots that can show: a direction far outside the picture projects to pixels such as 1e10, which the drawer
    # cannot round to an integer (it stopped the render of rig B on TDA 2026-02-06)
    drawn = joinpath(res_dir2, "overlay_$(method)_drawn.csv")
    dv = CSV.read(valid.out_path, DataFrame)
    r = Float64(overlay_radius)
    CSV.write(drawn, dv[[(-r <= x <= W + r) && (-r <= y <= H + r) for (x, y) in zip(dv.px, dv.py)], :])
    tmp = joinpath(res_dir2, "tmp_overlay")
    over = try
        overlay_annotations_on_video(drawn, combined, splitext(combined)[1] * "_overlaid.mkv";
            mode=:VideoIO, radius=overlay_radius, tmpdir=tmp)
    finally
        rm(tmp; recursive=true, force=true)
    end
    out["overlay_video"] = over
    merge!(out, _mt2_add_sound_2(combined, over, vidlist, audlist, starts, durations, sync_model, pts; warnings))
    return out
end

"""
    _mt2_add_sound_2(combined, over, vidlist, audlist, starts, durations, sync_model, pts; warnings) -> Dict

The last step of `_mt2_render_2`, on its own so a render can be finished from an existing overlay video: lay the
recorder sound on the overlay `over` (made from the joined video `combined`) with `_mt2_output_map_2` and write
`<over>_DYnormalized-audio.mp4`. Returns `final_video` and `render_audio` (segments, lag, rounding).
"""
function _mt2_add_sound_2(combined, over, vidlist, audlist, starts, durations, sync_model, pts; warnings)
    out = Dict{String,Any}()
    # the overlay's own frame times: the sound is laid on them, whatever rate the writer used
    P = only(_mt2_pts_tables([over])); total = sum(length, pts)
    # (rig B on TDA 2026-02-06: 2 extra frames, blank padding at the end by the overlay writer; frame k still = camera k)
    length(P) == total || push!(warnings, "render: the overlay video has $(length(P)) frames, the camera files $total. " *
        "Extra frames at the end are padding and change nothing; a frame missing or added inside the video would move the " *
        "markers and the sound after it, so check the overlay there")
    line = only(_mt2_chapter_lines_2([P], get_fps(combined)))
    fps = get_fps(vidlist[1])
    segs = _mt2_output_map_2(sync_model, starts, durations, pts, fps, total; out_line=line)
    isempty(segs) && push!(warnings, "render: no recorder sound falls inside the filmed time; the final video has no sound")
    rates = [_mt2_audio_rate_2(a) for a in audlist]
    out_rate = min(96000, maximum(rates))                            # AAC's highest rate
    vs = first(filter(s -> get(s, "codec_type", "") == "video", get_media_info(over)["streams"]))
    final = string(over, "_DYnormalized-audio.mp4")                  # the name combine_vidau gives
    part = final * ".part.mp4"
    sound_dir = mktempdir(dirname(over))                             # .mat recordings as sound files, for ffmpeg only
    worst = 0.0
    try
        used = Set(s.file for s in segs)
        sound = [i in used ? _mt2_ffmpeg_sound_2(a, sound_dir) : a for (i, a) in enumerate(audlist)]
        cmd, worst = _mt2_mux_cmd_2(_clicker_call(:pg_ffmpeg), over, sound, rates, segs, length(P) * line.b, part;
            out_rate, copy_video=get(vs, "pix_fmt", "") == "yuv420p")
        run(cmd)
        mv(part, final; force=true)
    finally
        rm(part; force=true)
        rm(sound_dir; recursive=true, force=true)
    end
    out["final_video"] = final
    out["audacity_rendered"] = _mt2_audacity_rendered_2(dirname(over), segs, starts)
    out["render_audio"] = Dict{String,Any}(
        "rule" => "the recorder sound is placed with the CSVs' frame mapping (sync pieces, drift, picture lag), so a click " *
            "is heard on the frame where its marker is drawn; sound from times the camera did not film is left out",
        "video_lag_s" => hasproperty(sync_model, :video_lag_s) ? sync_model.video_lag_s : 0.0,
        "sample_rate_hz" => out_rate, "video_frame_s" => line.b, "max_speed_rounding_s" => worst,
        "segments" => [Dict{String,Any}("recorder_file" => basename(audlist[s.file]), "from_s" => s.from_s, "to_s" => s.to_s,
            "video_from_s" => s.out_s, "speed_ppm" => (s.rate - 1) * 1e6, "sync_piece" => s.piece, "video_file" => basename(vidlist[s.chapter]))
            for s in segs])
    return out
end

"""
    run_contiguous_folders_multitdoa_2(folder; res_dir, methods=MULTITDOA_VARIANTS, render=false,
        closure_max=1.0, max_parallel_files=nothing, uncalibrated=false, ...)

`run_contiguous_folders_multitdoa` with the active rig calibration, drift-aware sync and exact frames. Writes to
`res_dir/<folder name>`: `detection_pixels*.csv` (Impulse1 + tonal), one
`detection_pixels__color255_webui__<method>.csv` per method, `<method>_status.csv`, `multitdoa_summary.csv`, the
combined audacity labels, `calibration_used.json`, `sync_affine.json`, `frame_map.json`.
`render=true` also joins the videos, draws `render_method` on them and adds the recorder sound placed like the CSVs'
frames (sync pieces, drift, picture lag): `<joined>_overlaid.mkv_DYnormalized-audio.mp4`, details in
calibration_used.json `render`. `uncalibrated=true` allows a run without a
rig calibration. When sound and video cannot be lined up, the clicks and tones are saved without the video in
`<folder name>/no_sync`: the audacity labels and `<method>_status.csv`, with the recorder's time and empty video columns. A file that cannot be used (a damaged recorder file, an old-device video without its sound file) is
left out and the others are analysed: its name and the reason go to calibration_used.json `file_errors`
(`_rs21_session_files_2`). The recordings are only read; everything is written to `res_dir`.
What went wrong is written to `error.md` (something is missing) and `warning.md` (worth a look) in `res_dir`, or in the
folder of the batch when src/runners.jl calls this; neither is made when there is nothing to say (src/problem_log.jl).
`rgb_bands` / `rgb_bands_tonal`: dot colour bands for this run only (default: the globals that config.jl, the device setters and set_rig_calibration! set; recorded in calibration_used.json `colour_bands`).

Optional click-train steps (2026-12-11, off by default; src/clicktrain_runner.jl, a failure there keeps the rest):
- `click_features=true`: `combined_impulse__audacity__features.csv`, the click feature table of the combined click
  labels (extract_click_features, as on one joined recording).
- `click_trains=true` (implies click_features): the static click-train association (the "light" method,
  src/python/clicktrain) in `clicktrains/`: `impulses_relabeled__audacity.txt` / `__raven.txt` (every click with its
  train `train_NNN` or `false <tag>`), `clicktrains__audacity.txt` / `__raven.txt` (every train), the same Raven
  tables per recorder file, `notes.md`, review lists and readings.
- `clicktrain_preset`: `:auto` (`d3_dolphin_pool` for the D3 array of rigs A and B, else `generic`, whose cue values
  are fitted to the recording), or `"d3_dolphin_pool"`, `"generic"`, `"odontocete_open_water"`.
- `clicktrain_params`: overrides of the click-train parameter file, a Dict / NamedTuple of sections (e.g.
  `(decisions=(close_copies="echo",), species=(min_train_clicks=7,))`) or a params.toml path.
- `click_features_kw`: keywords for extract_click_features (`channels`, `ref_channel`, `band_pass`, `max_tdoa_s`, ...).
- `clicktrain_python`: the Python 3.11+ with numpy, pandas and numba (default: the project's own, see `click_train_python`).
Returns `(; results, res_dir2, summary, calibration_used, sync_model, vidlist, audlist)`.
"""
function run_contiguous_folders_multitdoa_2(folder::AbstractString; res_dir, methods=MULTITDOA_VARIANTS, render=false,
        render_method="Impulse6_srpPhat", closure_max=1.0, flag_shape="triangle", detection_types=1:2,
        max_parallel_files=nothing, adaptive_memory=true, memory_margin_gb=nothing, memory_safety=1.25,
        uncalibrated=false, sync_refit=false, sync_spec=nothing, allow_constant_fallback=false, overlay_radius=32,
        chunk_s=:auto, chunk_overlap_s=5.0, video_lag_s=nothing, rgb_bands=nothing, rgb_bands_tonal=nothing,
        click_features=false, click_trains=false, clicktrain_preset=:auto, clicktrain_params=nothing,
        click_features_kw=(;), clicktrain_python=nothing)
    chunk_s === nothing || chunk_s === :auto || (chunk_s isa Real && chunk_s > 2chunk_overlap_s) ||
        throw(ArgumentError("chunk_s must be :auto, nothing (whole files) or a block length in seconds above $(2chunk_overlap_s)"))
    isempty(res_dir) && throw(ArgumentError("res_dir is required: give the folder where the results go."))
    unknown = setdiff(methods, MULTITDOA_VARIANTS)
    isempty(unknown) || throw(ArgumentError("Unknown method(s) $(join(unknown, ", ")). Choose from $(join(MULTITDOA_VARIANTS, ", "))."))
    # 2026-12-08: a rig set without a recording (set_rig_calibration!(:A)) gets this folder's calibration now
    pending = isdefined(@__MODULE__, :_rs21_pending_2) ? _rs21_pending_2() : nothing
    if pending !== nothing && !uncalibrated && active_clicker_calibration() === nothing
        return _rs21_with_folder_profile_2(pending, folder) do
            run_contiguous_folders_multitdoa_2(folder; res_dir, methods, render, render_method, closure_max, flag_shape,
                detection_types, max_parallel_files, adaptive_memory, memory_margin_gb, memory_safety, uncalibrated,
                sync_refit, sync_spec, allow_constant_fallback, overlay_radius, chunk_s, chunk_overlap_s, video_lag_s,
                rgb_bands, rgb_bands_tonal, click_features, click_trains, clicktrain_preset, clicktrain_params,
                click_features_kw, clicktrain_python)
        end
    end
    cal = active_clicker_calibration()
    cal isa ClickerCalibration21 || (cal === nothing && uncalibrated) || error(
        (cal === nothing ? "No rig calibration is active, so the dots would not be calibrated." :
                           "Another kind of clicker calibration is active; this runner needs a rig calibration.") *
        " What to do: first run set_rig_calibration!(:A) (the rig; each folder then gets its calibration), " *
        "set_rig_calibration_auto!(folder) or set_rig_calibration!(:A; setting=\"off\")." *
        (cal === nothing ? " To run without a calibration on purpose, pass uncalibrated=true." : ""))
    N = length(get_relevant_channels(rx_vect))
    N == 3 || !any(_mt2_isgated, methods) || error(_mt2_gate_refusal(N))
    _ensure_clicker_module(); _c21_ensure_t17()
    return with_problem_log(() -> Base.invokelatest(_run_multitdoa_2, String(rstrip(folder, ['/', '\\'])), res_dir, collect(String, methods), render,
        render_method, closure_max, flag_shape, detection_types, max_parallel_files, adaptive_memory, memory_margin_gb,
        memory_safety, sync_refit, sync_spec, allow_constant_fallback, overlay_radius, chunk_s, chunk_overlap_s, video_lag_s,
        rgb_bands, rgb_bands_tonal, (; click_features=click_features || click_trains, click_trains, clicktrain_preset,
        clicktrain_params, click_features_kw, clicktrain_python)), res_dir)
end

function _run_multitdoa_2(folder, res_dir, methods, render, render_method, closure_max, flag_shape, detection_types,
        max_parallel_files, adaptive_memory, memory_margin_gb, memory_safety, sync_refit, sync_spec, allow_constant_fallback, overlay_radius,
        chunk_s, chunk_overlap_s, video_lag_s=nothing, rgb_bands_kw=nothing, rgb_bands_tonal_kw=nothing, ct=nothing)
    T0 = time()
    want_ct = ct !== nothing && ct.click_features
    cal = active_clicker_calibration()
    state = current_rig_calibration()
    cal === nothing || lock(() -> (empty!(cal.angle_log); empty!(cal.pixel_log)), cal.lock)   # a persistent activation keeps them
    results_dir = joinpath(res_dir, basename(folder))
    _clicker_call(:assert_output_outside_sources_2, results_dir, [folder])   # T28/I18: never write into the recordings
    mkpath(results_dir)
    rm(joinpath(results_dir, "error.txt"); force=true)       # colour-band problems of an earlier run; now in warning.md
    isdefined(@__MODULE__, :RGB_BANDS_REPORTED) && filter!(x -> x[1] != abspath(results_dir), RGB_BANDS_REPORTED)
    used_path = joinpath(results_dir, "calibration_used.json")
    record = state === nothing ? Dict{String,Any}("schema" => "calibrate_rig/calibration_used/2.1",
        "chosen_by" => cal === nothing ? "uncalibrated=true" : "active calibration (not set by set_rig_calibration!)",
        "rig_id" => cal === nothing ? nothing : cal.rig["rig_id"], "warnings" => String[]) : deepcopy(state.info)
    warnings = String[string(w) for w in get(record, "warnings", String[])]
    record["warnings"] = warnings
    merge!(record, Dict{String,Any}("status" => "started", "runner" => "run_contiguous_folders_multitdoa_2", "folder" => abspath(folder),
        "methods" => methods, "closure_max" => closure_max, "tools" => _c21_tool_versions(), "git_commit" => _clicker_call(:_v2_git_commit),
        "started_utc" => string(_clicker_call(:_v2_now_utc))))
    write_used() = _clicker_call(:write_json, used_path, record)
    # `warnings` go to calibration_used.json and to warning.md; `noted` ones only to the first: routine, or in error.md already
    noted = Set{String}([RS21_DATE_FROM_NAME_2])
    note!(text) = (push!(noted, text); push!(warnings, text))
    say_warnings() = for w in setdiff(warnings, noted); push!(noted, w); log_warning(w); end
    try
        write_used()             # "started" from the first moment on: src/runners.jl --skip-crashed looks for it
        # T29/I21: the recorder files by content (ffprobe), any accepted format; non-WAV files are decoded below
        rig = cal === nothing ? nothing : cal.rig
        vidlist, audlist, errors = _rs21_session_files_2(folder, rig)
        names = sort!(collect(keys(errors)))
        foreach(name -> log_error("reading the files", errors[name]; file=name, skipped="this file"), names)
        isempty(errors) || note!("left out: " * join(("$name ($(errors[name]))" for name in names), "; "))
        record["n_videos"] = length(vidlist); record["n_audio"] = length(audlist)
        if state !== nothing
            check = _rs21_check_folder(state, vidlist, audlist)
            append!(warnings, setdiff(check.warnings, warnings))
            record["camera_identity"] = first(check.idents)["camera_identity"]
            record["recording_date"] = check.date === nothing ? nothing : string(check.date)
        end
        if cal === nothing
            push!(warnings, "UNCALIBRATED run (uncalibrated=true)")
        else
            rig_path = joinpath(results_dir, "rig.json"); _clicker_call(:write_json, rig_path, rig)
            record["rig_sha256"] = _clicker_call(:sha256_file, rig_path)
        end
        say_warnings()
        write_used()

        # sound files without a sync (`apart`) are analysed too, but without the video, in a folder of their own
        no_sync_dir = joinpath(results_dir, "no_sync")
        all_audio = copy(audlist); unsynced = Dict{String,String}()
        info, sync_model, _ = try
            _mt2_sync(vidlist, audlist, results_dir, rig; refit=sync_refit, sync_spec, allow_constant_fallback, warnings, left_out=unsynced)
        catch err
            err isa NoSync || rethrow()
            throw_if_drive_gone()          # then that is why, and the recording starts again when the drive is back
            merge!(unsynced, Dict(basename(a) => err.msg for a in audlist))
            log_error("lining up sound and video", err.msg; skipped="everything that needs the video. The clicks and tones are in no_sync")
            (Dict{String,Any}("status" => "no_sync"), nothing, 0.0)
        end
        isempty(unsynced) || throw_if_drive_gone()
        _mt2_remove_earlier(results_dir; render, click_features=want_ct)
        synced = sync_model !== nothing
        apart = synced ? setdiff(all_audio, audlist) : all_audio
        synced || empty!(audlist)
        if !isempty(apart)
            merge!(errors, unsynced)
            names = sort!(collect(keys(unsynced)))
            synced && foreach(name -> log_error("lining up sound and video", unsynced[name]; file=name, skipped="everything of " *
                "this sound file that needs its video. The clicks and tones are in no_sync"), names)
            note!("no sync, analysed without the video in no_sync: " * join(names, ", ") * " (reasons in file_errors)")
            record["no_sync"] = Dict{String,Any}("folder" => no_sync_dir, "recorder_files" => basename.(apart))
            record["n_videos"] = synced ? length(vidlist) : 0; record["n_audio"] = length(all_audio)
        end
        append!(warnings, _mt2_not_filmed(info))
        say_warnings()
        lag, lag_record = _mt2_video_lag_2(cal === nothing ? nothing : cal.profile, rig, video_lag_s, warnings)   # T29 v4
        lag_record === nothing || (record["video_lag"] = lag_record)
        synced && (sync_model = _mt2_with_lag_2(sync_model, lag))
        record["sync_fit"] = Dict("status" => get(info, "status", nothing), "method" => get(info, "method_id", nothing),
            "path_used" => get(info, "path_used", nothing), "scale" => get(info, "scale", nothing), "offset_s" => get(info, "offset_s", nothing),
            "drift_ppm" => get(info, "drift_ppm", nothing), "mode" => synced ? string(sync_model.mode) : "none")
        write_used()
        fps = get_fps(vidlist[1])
        pts = synced ? _mt2_pts_tables(vidlist) : Vector{Float64}[]          # T28/I10: exact frame times per chapter
        if synced
            frame_map = _mt2_frame_map_2(info, vidlist, fps, pts)
            _clicker_call(:write_json, joinpath(results_dir, "frame_map.json"), frame_map)
        end

        # T29/I21: FLAC, AIFF, ... decoded once into WAV (blocks work on them too); removed after the run
        files = vcat(audlist, apart); n_synced = length(audlist)
        isempty(apart) || mkpath(no_sync_dir)
        dir_of(i) = i <= n_synced ? results_dir : no_sync_dir
        decoded_dir = joinpath(results_dir, "decoded_audio")
        audwork = [_rs21_runtime_audio_2(a, decoded_dir) for a in files]
        any(audwork .!= files) && (record["decoded_audio"] = [basename(a) for (a, w) in zip(files, audwork) if a != w])
        # per file, as many in parallel as the memory allows
        results = Vector{Any}(nothing, length(files))
        durations = _mt2_file_duration_2.(audwork)
        margin = isnothing(memory_margin_gb) ? default_memory_margin_bytes() : round(Int, memory_margin_gb * 2^30)
        blocks = [_mt2_chunk_for(audwork[i], durations[i], chunk_s, margin) for i in eachindex(files)]
        record["block_s"] = blocks; record["block_overlap_s"] = any(!isnothing, blocks) ? chunk_overlap_s : nothing
        any(!isnothing, blocks) && note!("long recorder files were processed in blocks: the click threshold is the whole file's, " *
            "the clicks are those of a whole-file run (chunk_s=nothing); the tonal noise level and the background of snr_db are each block's own, so the tonal sounds differ from it")
        # 2026-12-10: dot colour bands: the runner keywords for this run, else the globals (config.jl, setters)
        bands = something(rgb_bands_kw, rgb_bands)
        bands_tonal = rgb_bands_tonal_kw !== nothing ? rgb_bands_tonal_kw : something(rgb_bands_tonal, bands)
        fs1 = _mt2_audio_rate_2(files[1])
        record["colour_bands"] = Dict{String,Any}("clicks" => bands, "whistles" => bands_tonal,
            "from" => rgb_bands_kw === nothing ? "global rgb_bands (config.jl / device setter / set_rig_calibration! / yours)" : "runner keyword rgb_bands",
            "whistles_from" => rgb_bands_tonal_kw !== nothing ? "runner keyword rgb_bands_tonal" :
                rgb_bands_tonal === nothing ? "same as the click bands" : "global rgb_bands_tonal",
            "problems" => vcat(last(check_rgb_bands(bands, fs1; clip_len=100, kind="clicks")),
                               last(check_rgb_bands(bands_tonal, fs1; kind="whistles"))))
        colour = (; rgb_bands=bands, rgb_bands_tonal=bands_tonal)
        stopped = nothing             # Ctrl-C, or the drive is gone: run_memory_adaptive would swallow it and start the next file
        process_one(i) = try
            stopped === nothing && (results[i] = attempt("finding clicks and tones"; file=files[i], skipped="this sound file",
                    failed=reason -> errors[basename(files[i])] = reason) do
                blocks[i] === nothing ?
                    process_detections_multitdoa_2(audwork[i], vidlist[1]; res_dir=dir_of(i), methods, closure_max, flag_shape, colour...) :
                    _mt2_process_chunked(audwork[i], vidlist[1]; res_dir=dir_of(i), chunk_s=blocks[i], overlap_s=chunk_overlap_s,
                        methods, closure_max, flag_shape, colour...)
            end)
        catch err
            stopped = err
        end
        run_memory_adaptive(process_one, length(files); weights=[blocks[i] === nothing ? durations[i] : blocks[i] for i in eachindex(durations)],
            max_parallel=any(!isnothing, blocks) ? 1 : max_parallel_files,   # a block run sets a global click threshold
            adaptive=adaptive_memory, margin_bytes=margin, safety=memory_safety)
        stopped === nothing || throw(stopped)
        isempty(errors) || (record["file_errors"] = errors)
        # the click-train step reads the audio again: decoded files stay until it has run
        want_ct || (isdir(decoded_dir) && rm(decoded_dir; recursive=true, force=true))
        all(isnothing, results) && error("No recorder file could be analysed. What to do: read the first error: " * first(values(errors)))
        cal === nothing || active_clicker_calibration() === cal || error("The rig calibration was switched off during the run (a device setter ran inside it).")

        # (folder, its files, where each starts on the recorder timeline): with the video, and apart from it
        groups = Any[]; summary = DataFrame(); rows_by_method = Dict{String,Matrix{Any}}()
        for (dir, mine) in ((results_dir, 1:n_synced), (no_sync_dir, n_synced+1:length(files)))
            all(isnothing, results[mine]) && continue
            with_video = dir == results_dir
            starts = with_video ? _mt2_recorder_starts(info, audlist, durations[mine], warnings) :   # T28/I11: the sync's sample-based time base
                cumsum([0.0; durations[mine[1:end-1]]])
            with_video ? (record["recorder_file_starts_s"] = starts) : (record["no_sync"]["recorder_file_starts_s"] = starts)
            table, rows = _mt2_write(dir, results[mine], files[mine], starts, methods, detection_types, with_video ? sync_model : nothing,
                fps, pts, sum(length, pts; init=0), cal, flag_shape, record, warnings)
            _mt2_audacity(dir, results[mine], files[mine], starts)
            with_video && (rows_by_method = rows)
            isempty(groups) && (summary = table)
            push!(groups, (; dir, mine, starts))
        end
        clicktrain_failed = false
        if want_ct    # 2026-12-11: optional click features and click trains; a failure here keeps the other results
            for (k, g) in enumerate(groups)
                attempt(ct.click_trains ? "finding the click trains" : "making the click feature table"; skipped=ct.click_trains ? "the click trains" :
                        "the click feature table", failed=reason -> (clicktrain_failed = true; record["click_trains_error"] = reason)) do
                    made = clicktrains_for_results_2(g.dir, audwork[g.mine], g.starts; click_trains=ct.click_trains,
                        preset=ct.clicktrain_preset, params=ct.clicktrain_params, features_kw=ct.click_features_kw,
                        python=ct.clicktrain_python)
                    made["recorder_files"] = basename.(files[g.mine])
                    k == 1 ? (record["click_trains"] = made) : (record["no_sync"]["click_trains"] = made)
                end
            end
            clicktrain_failed && note!("the click features or click trains could not be made (click_trains_error); the other results are complete")
            isdir(decoded_dir) && rm(decoded_dir; recursive=true, force=true)
            write_used()
        end
        with_video = !isempty(groups) && groups[1].dir == results_dir
        if with_video    # 2026-12-10: the compact sync (as the old runner's sync_delay.csv) and the labels in video time
            starts = groups[1].starts; durations = durations[1:n_synced]
            _mt2_sync_delay_csv_2(joinpath(results_dir, "sync_delay.csv"), folder, info, sync_model, audlist, vidlist, starts,
                durations, pts, fps)
            record["audacity_video"] = _mt2_audacity_video_2(results_dir, sync_model, fps, pts, sum(length, pts))
        end
        render_failed = false
        if render && with_video     # 2026-12-09: _mt2_render_2 (sound placed like the CSV frames); a failure here keeps the CSV results
            attempt("making the video with the detections drawn on it"; skipped="the rendered video",
                    failed=reason -> (render_failed = true; record["rendered_video"] = nothing; record["render_error"] = reason)) do
                r = _mt2_render_2(results_dir, vidlist, audlist, starts, durations, sync_model, pts, rows_by_method, render_method;
                    overlay_radius, warnings)
                record["rendered_video"] = r["final_video"]; record["render"] = r
            end
            render_failed && note!("the rendered video could not be made (render_error); the CSV results are complete")
        end
        record["status"] = isempty(errors) && !render_failed && !clicktrain_failed && !haskey(record, "summary_plot_error") ? "completed" : "completed_with_errors"
        record["peak_rss_gb"] = round(peak_rss_bytes() / 2^30; digits=2)
        record["finished_utc"] = string(_clicker_call(:_v2_now_utc)); record["elapsed_s"] = time() - T0
        write_used()
        show(stdout, MIME("text/plain"), summary); println()
        say_warnings()
        return (; results, res_dir2=results_dir, summary, calibration_used=record, sync_model, vidlist, audlist=files)
    catch err
        record["status"] = "failed"; record["error"] = first(sprint(showerror, err), 2000)
        record["finished_utc"] = string(_clicker_call(:_v2_now_utc)); record["elapsed_s"] = time() - T0
        try
            write_used()
        catch                 # the results drive may be gone; `err` is what matters
        end
        say_warnings()
        rethrow()
    end
end

"""All CSV outputs from the per-file results. Returns the summary table and the frame rows of every method.
`sync_model=nothing`: only the status files, with empty video columns, and the summary."""
function _mt2_write(res_dir2, results, audlist, before, methods, detection_types, sync_model, fps, pts, total_frames, cal, flag_shape, record, warnings)
    synced = sync_model !== nothing
    # frames from the exact PTS; filmed = the camera was filming at that moment (otherwise only the nearest frame)
    map_of(times, i) = synced ? _mt2_frames_2(sync_model, before[i] .+ times, fps, pts, total_frames) :
        (n = length(times); (frame=zeros(Int, n), chapter=zeros(Int, n), frame_pts_s=fill(NaN, n), filmed=trues(n)))
    not_filmed = 0
    video_time(times) = synced ? _mt2_video_time(sync_model, times) : fill(NaN, length(times))

    # frames, rows, times and reasons of one detection type (1 impulsive, 2 tonal), as run_contiguous_folders_2
    function standard(dt)
        parts = Any[]
        for (i, res) in enumerate(results)
            res === nothing && continue
            dt in (1, 2) || throw(ArgumentError("detection_types can only hold 1 (clicks) and 2 (tonal sounds)"))
            times = dt == 1 ? res.click_s : res.tonal_s
            rows = dt == 1 ? res.pixel_related_impulsive[2] : res.pixel_related_tonal[2]
            why = dt == 1 ? res.impulse_status : res.tonal_status     # not `reasons`: that name is the table below
            fm = map_of(times, i)
            push!(parts, (; i, times, frames=fm.frame, filmed=fm.filmed, chapter=fm.chapter, frame_pts_s=fm.frame_pts_s, rows, reasons=why))
        end
        return parts
    end

    if synced
    detection_pixels = joinpath(res_dir2, "detection_pixels.csv")
    all_reasons = Any[]; kinds = String[]
    open(detection_pixels, "w") do io
        writedlm(io, ["frame" "px" "py" "radius" "r" "g" "b" "a" "shape"], ',')
        for dt in detection_types
            for p in standard(dt)
                size(p.rows, 1) == 0 && continue
                writedlm(io, [p.frames _mt2_drawable(p.rows, p.filmed)], ',')
                not_filmed += count(!, p.filmed)
                why = p.reasons === nothing || cal === nothing ? Any[fill(missing, size(p.rows, 1))...] : Any[p.reasons...]
                why[.!p.filmed] .= "not_filmed"          # T28/I10: no drawable pixel, the reason says why
                append!(all_reasons, why)
                append!(kinds, fill(dt == 1 ? "impulsive" : "tonal", size(p.rows, 1)))
            end
        end
    end
    df = CSV.read(detection_pixels, DataFrame)
    df.type = df.shape
    nrow(df) > 0 && (df[:, ["r", "g", "b"]] = df[:, ["r", "g", "b"]] .* 255.0)
    CSV.write(joinpath(res_dir2, "detection_pixels__color255_webui.csv"), df)
    if nrow(df) > 0
        valid = _clicker_call(:write_valid_detection_pixels_2, detection_pixels, all_reasons;
            out_path=joinpath(res_dir2, "detection_pixels_valid.csv"), status_path=joinpath(res_dir2, "detection_pixels_status.csv"),
            imsize=imsize, kinds=kinds)
        record["status_counts"] = valid.counts
        attempt("drawing the summary plot"; skipped="the summary plot", failed=reason -> record["summary_plot_error"] = reason) do
            _clicker_call(:validity_summary_2, joinpath(res_dir2, "detection_pixels_status.csv"); fps=fps,
                title="$(something(get(record, "rig_id", nothing), "uncalibrated")) $(basename(res_dir2))")
        end
    end
    end

    tonal = 2 in detection_types ? standard(2) : Any[]
    summary = DataFrame(variant=String[], clicks=Int[], flagged=Int[], inside_frame=Int[], inside_frame_pct=Float64[], no_pixel=Int[])
    rows_by_method = Dict{String,Matrix{Any}}()
    for (m, key) in enumerate(methods)
        mats = Matrix{Any}[]; status_parts = DataFrame[]
        train_offset = 0
        if 1 in detection_types
            for (i, res) in enumerate(results)
                res === nothing && continue
                v = res.variants[m]
                times = res.click_s[v.keep]
                n = length(times)
                n == 0 && continue
                fm = map_of(times, i); frames = fm.frame
                push!(mats, Any[frames _mt2_drawable(v.rows, fm.filmed)])
                q = v.quality
                push!(status_parts, DataFrame(frame=frames, time_s=before[i] .+ times, t_video_s=video_time(before[i] .+ times),
                    in_video=fm.filmed, chapter=fm.chapter, frame_pts_s=fm.frame_pts_s, kind=fill("impulsive", n), file=fill(basename(audlist[i]), n), status=v.status,
                    closure_samples=q.closure_samples, closure_ok=q.closure_ok, residual_samples=q.residual_samples,
                    srp_score=q.srp_score, level_db=q.level_db, snr_db=q.snr_db, train_id=q.train_id .+ train_offset,
                    train_size=q.train_size, angle_gain_deg_per_sample=q.angle_gain_deg_per_sample, uncertainty_px=q.uncertainty_px,
                    px=Float64.(v.rows[:, 1]), py=Float64.(v.rows[:, 2])))
                train_offset += maximum(q.train_id; init=0)
            end
        end
        n_impulse = sum(m_ -> size(m_, 1), mats; init=0)
        for p in tonal
            n = size(p.rows, 1); n == 0 && continue
            push!(mats, Any[p.frames _mt2_drawable(p.rows, p.filmed)])
            r = p.reasons
            P = Float64.(p.rows[:, 1:2])
            st = DataFrame(frame=p.frames, time_s=before[p.i] .+ p.times, t_video_s=video_time(before[p.i] .+ p.times),
                in_video=p.filmed, chapter=p.chapter, frame_pts_s=p.frame_pts_s, kind=fill("tonal", n), file=fill(basename(audlist[p.i]), n),
                status=String[_mt2_pixel_status(P[k, 1], P[k, 2], r === nothing || ismissing(r[k]) ? nothing : r[k], imsize) for k in 1:n])
            for c in _MT2_QUALITY
                st[!, c] = fill(missing, n)
            end
            st.px = P[:, 1]; st.py = P[:, 2]
            push!(status_parts, st)
        end
        mat = isempty(mats) ? Matrix{Any}(undef, 0, length(MULTITDOA_COLUMNS)) : reduce(vcat, mats)
        rows_by_method[key] = mat
        csv = _write_webui_csv(synced ? joinpath(res_dir2, "detection_pixels__color255_webui__$(key).csv") : devnull, mat)
        status = isempty(status_parts) ? DataFrame() : vcat(status_parts...; cols=:union)
        if nrow(status) > 0
            insertcols!(status, 1, :row => collect(1:nrow(status)))
            synced || foreach(name -> status[!, name] = fill(missing, nrow(status)), ("frame", "t_video_s", "in_video", "chapter", "frame_pts_s"))
        end
        CSV.write(joinpath(res_dir2, "$(key)_status.csv"), status)
        imp = csv[1:n_impulse, :]
        inside = count(r -> _mt2_in_image(r.px, r.py, imsize), eachrow(imp))
        nopix = count(r -> !(isfinite(r.px) && isfinite(r.py)), eachrow(imp))
        push!(summary, (key, nrow(imp), count(==(flag_shape), imp.shape), inside, 100 * inside / max(nrow(imp), 1), nopix))
    end
    CSV.write(joinpath(res_dir2, "multitdoa_summary.csv"), summary)
    synced && (record["rows_outside_filmed_time"] = not_filmed)
    not_filmed > 0 && @info "$not_filmed rows of detection_pixels.csv are from times the camera was not filming (the recorder ran longer); " *
        "they carry the nearest frame number, no pixel in the drawable CSVs, and in_video=false in the status files"
    return summary, rows_by_method
end
