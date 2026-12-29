# Optional steps of the full-dataset runner (run_contiguous_folders_multitdoa_2, keywords click_features / click_trains):
#   1. the click feature table of a result folder's combined_impulse__audacity.txt (extract_click_features), and
#   2. the click-train association (the static "light" method, src/python/clicktrain), with Audacity and Raven files.
#
# Standalone, on a result folder that already has combined_impulse__audacity.txt (from src/):
#   include("click_features.jl"); include("raven.jl"); include("clicktrain_runner.jl")
#   set_device__ophk_acoustic_D3()          # or set_rig_calibration!(:A): the array the detections came from
#   clicktrains_for_results_2(res_dir2, audlist, starts)   # audlist = the recorder files, starts = their start (s) on
#                                                         # the combined labels' timeline (calibration_used.json
#                                                         # "recorder_file_starts_s")
# Outputs in res_dir2: combined_impulse__audacity__features.csv and clicktrains/ (labels, Raven tables, notes.md,
# review lists, readings; see src/python/clicktrain/README.md).

@isdefined(extract_click_features) || include(joinpath(@__DIR__, "click_features.jl"))
@isdefined(raven_label) || include(joinpath(@__DIR__, "raven.jl"))
@isdefined(click_train_python) || include(joinpath(@__DIR__, "python_environment.jl"))
using CSV, DataFrames, TOML, WAV, Printf

const CLICKTRAIN_PY_DIR = joinpath(@__DIR__, "python", "clicktrain")
const CLICKTRAIN_LABELS = "combined_impulse__audacity.txt"
# the D3 array (rigs A and B): channels 3, 4, 5 on an equilateral 0.18 m triangle (rx_vect of set_device__ophk_acoustic_D3)
const CLICKTRAIN_D3_XY = Dict(3 => (0.09, -0.0519615), 4 => (0.0, 0.103923), 5 => (-0.09, -0.0519615))

"""True when the active array is the D3 array (channels 3:5 on the 0.18 m triangle) recorded at 192 kHz."""
function clicktrain_is_d3_2(fs; rx=rx_vect)
    ch = get_relevant_channels(rx)
    ch == [3, 4, 5] && fs == 192000 || return false
    return all(abs(rx[1, c] - CLICKTRAIN_D3_XY[c][1]) < 1e-3 && abs(rx[2, c] - CLICKTRAIN_D3_XY[c][2]) < 1e-3 for c in ch)
end

"""
    clicktrain_feature_settings_2(fs; preset=:auto) -> NamedTuple(channels, ref_channel, band_pass, max_tdoa_s, preset)

Feature-extraction settings that fit the click-train preset. The D3 array (`d3_dolphin_pool`): channels 3:5,
reference 5, 5 kHz high-pass, ±0.15 ms lag search (the settings of the table light's method was built on). Other
arrays (`generic`): the channels with positions in `rx_vect`, the global `ref_channel` and `impulsive_band_pass`,
and a lag search of max(0.15 ms, 1.15 × aperture / c).
"""
function clicktrain_feature_settings_2(fs; preset=:auto)
    p = preset === :auto ? (clicktrain_is_d3_2(fs) ? "d3_dolphin_pool" : "generic") : string(preset)
    if p == "d3_dolphin_pool"
        return (; channels=[3, 4, 5], ref_channel=5, band_pass=[5000, Inf], max_tdoa_s=0.15e-3, preset=p)
    end
    ch = get_relevant_channels(rx_vect)
    length(ch) >= 2 || error("click trains need an array of 2 or more hydrophones with positions in rx_vect " *
        "(it has channels $ch); set the device or rig first, or give click_features_kw=(channels=..., ref_channel=...) " *
        "and clicktrain_params with [array] positions")
    ref_channel in ch || error("the global ref_channel $ref_channel is not one of the array's channels $ch")
    aperture = maximum(norm(rx_vect[:, a] - rx_vect[:, b]) for a in ch for b in ch)
    return (; channels=ch, ref_channel=ref_channel, band_pass=collect(impulsive_band_pass),
            max_tdoa_s=max(0.15e-3, 1.15 * aperture / c), preset=p)
end

# number of samples of a recorder file, without reading it
function _ct_nsamples(path)
    lowercase(splitext(path)[2]) == ".mat" && return Int(_clicker_call(:pg_audio_info, path)["samples"])
    lowercase(splitext(path)[2]) == ".wav" && try
        return Int(first(wavread(path; format="size")))
    catch
    end
    data, _, _ = read_audio_for_features(path)
    return size(data, 1)
end

# native samples a:b of a recorder file (all channels)
function _ct_read_range(path, a, b)
    lowercase(splitext(path)[2]) == ".mat" &&
        return _clicker_call(:pg_read_mat, path, 1:_clicker_call(:pg_audio_info, path)["channels"], a, b)
    lowercase(splitext(path)[2]) == ".wav" && try
        return first(wavread(path; subrange=a:b, format="native"))
    catch
    end
    data, _, _ = read_audio_for_features(path)
    return data[a:b, :]
end

# bout_id, ici_prev_ms, ici_next_ms over the whole table, exactly as extract_click_features computes (and rounds) them
function _ct_bouts!(df, bout_gap_s)
    t = df.t_start; n = length(t); order = sortperm(t)
    ici_prev = fill(NaN, n); ici_next = fill(NaN, n); bout = zeros(Int, n); b = 1
    for (j, i) in enumerate(order)
        if j > 1
            ici_prev[i] = (t[i] - t[order[j-1]]) * 1e3
            ici_prev[i] > bout_gap_s * 1e3 && (b += 1)
        end
        j < n && (ici_next[i] = (t[order[j+1]] - t[i]) * 1e3)
        bout[i] = b
    end
    df.bout_id = bout; df.ici_prev_ms = round.(ici_prev; digits=3); df.ici_next_ms = round.(ici_next; digits=3)
    return df
end

"""
    clicktrain_features_2(res_dir2, audlist, starts; labels_file=$(repr(CLICKTRAIN_LABELS)), out_csv=<labels>__features.csv,
                          channels, ref_channel, band_pass, max_tdoa_s, noise_block_s=1.0, bout_gap_s=1.0, kwargs...)

The click feature table of the combined label file of a result folder, one row per label (`extract_click_features`
columns). Each label belongs to the recorder file `audlist[i]` it falls in (`starts[i]` = the file's start on the
labels' timeline). Each file is read once, with a block-aligned margin of its neighbours when the files are
contiguous (up to 2 s before and 1 s after), so every value equals what `extract_click_features` gives on the
joined recording, noise level included, without holding the joined recording in memory. Writes the CSV and
returns the DataFrame.
"""
function clicktrain_features_2(res_dir2, audlist, starts; labels_file=CLICKTRAIN_LABELS,
        out_csv=joinpath(res_dir2, splitext(labels_file)[1] * "__features.csv"), channels, ref_channel, band_pass,
        max_tdoa_s=0.15e-3, noise_block_s=1.0, bout_gap_s=1.0, pre_s=0.25e-3, post_s=0.25e-3, search_s=0.1e-3,
        pad_s=2e-3, kwargs...)
    t0 = time()
    starts = Float64.(starts)
    L = read_audacity_labels(joinpath(res_dir2, labels_file))
    nrow(L) > 0 || error("$(joinpath(res_dir2, labels_file)) has no labels")
    issorted(starts) || error("the recorder file starts must be ascending: $starts")
    fs = Int(round(_mt2_or_wav_rate(first(audlist))))
    n = _ct_nsamples.(audlist)
    S = round.(Int, starts .* fs)
    file_of = clamp.(searchsortedlast.(Ref(starts), L.t_start), 1, length(audlist))
    contiguous(i, j) = 1 <= i < j <= length(audlist) && S[j] == S[i] + n[i]
    npre, npost = round(Int, pre_s * fs), round(Int, post_s * fs)
    nwin = npre + npost + 1
    blocklen = max(round(Int, noise_block_s * fs), nwin)
    half = round(Int, search_s * fs) + max(npre, npost) + ceil(Int, max_tdoa_s * fs) + round(Int, pad_s * fs)
    parts = DataFrame[]
    for i in eachindex(audlist)
        rows = findall(==(i), file_of)
        isempty(rows) && continue
        data, fsi, scale = read_audio_for_features(audlist[i])
        round(Int, fsi) == fs || error("$(audlist[i]) is at $fsi Hz, the first file at $fs Hz")
        size(data, 1) == n[i] || (n[i] = size(data, 1))
        # margins: block-aligned with the joined timeline before, to the end of the last noise block after
        P = contiguous(i - 1, i) ? min(mod(S[i], blocklen) + blocklen, n[i-1]) : 0
        endS = S[i] + n[i]
        Q = contiguous(i, i + 1) ? min(max(cld(endS, blocklen) * blocklen - endS, 0) + round(Int, pad_s * fs) + half + 1, n[i+1]) : 0
        pre = P > 0 ? _ct_read_range(audlist[i-1], n[i-1] - P + 1, n[i-1]) : zeros(eltype(data), 0, size(data, 2))
        post = Q > 0 ? _ct_read_range(audlist[i+1], 1, Q) : zeros(eltype(data), 0, size(data, 2))
        D = vcat(convert.(eltype(data), pre), data, convert.(eltype(data), post))
        data = nothing; pre = nothing; post = nothing
        labs = L[rows, :]
        shift = (S[i] - P) / fs                           # local time = joined time - shift
        labs.t_start = L.t_start[rows] .- shift; labs.t_end = L.t_end[rows] .- shift
        @info "click features: $(basename(audlist[i])): $(length(rows)) labels (margins $P / $Q samples)"
        f = extract_click_features(D, fs, labs; scale=scale, channels, ref_channel, band_pass, max_tdoa_s,
                                   noise_block_s, bout_gap_s, pre_s, post_s, search_s, pad_s, kwargs...)
        D = nothing
        f.idx = rows
        f.t_start = L.t_start[rows]; f.t_end = L.t_end[rows]; f.label = L.label[rows]
        # as extract_click_features: t + (ip - ic) / fs on the joined timeline, rounded to 7 digits
        f.peak_time_s = round.(L.t_start[rows] .+ round.(Int, f.dt_peak_us .* (fs / 1e6)) ./ fs; digits=7)
        push!(parts, f)
        GC.gc()
    end
    df = vcat(parts...)
    sort!(df, :idx)
    _ct_bouts!(df, bout_gap_s)
    CSV.write(out_csv, df)
    @info "click features: $(nrow(df)) rows to $out_csv in $(round(time() - t0; digits=1)) s"
    return df
end

"Remove what an earlier run wrote into the folder with the click trains."
function clicktrains_remove_earlier(out_dir)
    isdir(out_dir) || return nothing
    for name in readdir(out_dir)
        occursin(r"^(notes\.md|review|reading_.*|.*__(audacity|raven)\.txt)$", name) && rm(joinpath(out_dir, name); recursive=true)
    end
end

"The label file of a recording without click trains: empty."
function _ct_no_trains(out_dir)
    clicktrains_remove_earlier(out_dir); mkpath(out_dir)
    write(joinpath(out_dir, "clicktrains__audacity.txt"), "")
end

_ct_any_label(path) = isfile(path) && nrow(read_audacity_labels(path)) > 0

# the sample rate of a recorder file
_mt2_or_wav_rate(path) = Float64(isdefined(@__MODULE__, :_mt2_audio_rate_2) ? _mt2_audio_rate_2(path) :
    (lowercase(splitext(path)[2]) == ".wav" ? wavread(path; subrange=1:1)[2] : read_audio_for_features(path)[2]))

_ct_dict(x::AbstractDict) = Dict{String,Any}(string(k) => (v isa AbstractDict || v isa NamedTuple ? _ct_dict(v) : v) for (k, v) in x)
_ct_dict(x::NamedTuple) = _ct_dict(Dict(pairs(x)))
_ct_dict(::Nothing) = Dict{String,Any}()

"""
    clicktrain_params_2(out_dir; features_csv, labels_txt, fs, settings, overrides=nothing) -> params.toml path

Writes `out_dir/params.toml` for the click-train scripts. `d3_dolphin_pool` (the D3 array): only the inputs.
`generic`: the array (sample rate, sound speed `c`, reference channel, sensor positions from `rx_vect`) and the lag
search of the feature table. `overrides` (Dict or NamedTuple of sections, e.g. `(decisions=(close_copies="echo",),
species=(min_train_clicks=7,))`, or a path to a params.toml whose sections are merged) win over everything.
"""
function clicktrain_params_2(out_dir; features_csv, labels_txt, fs, settings, overrides=nothing)
    mkpath(out_dir)
    P = Dict{String,Any}("preset" => settings.preset,
        "inputs" => Dict{String,Any}("features_csv" => relpath(features_csv, out_dir), "labels_txt" => relpath(labels_txt, out_dir),
                                     "out_dir" => "."))
    if settings.preset != "d3_dolphin_pool"
        P["array"] = Dict{String,Any}("sample_rate_hz" => float(fs), "sound_speed_m_s" => float(c),
            "ref_channel" => settings.ref_channel,
            "sensors" => [Dict{String,Any}("channel" => ch, "position_m" => Float64.(rx_vect[:, ch])) for ch in settings.channels])
        P["features"] = Dict{String,Any}("max_tdoa_ms" => settings.max_tdoa_s * 1e3)
    end
    ov = overrides isa AbstractString ? TOML.parsefile(overrides) : _ct_dict(overrides)
    for (k, v) in ov
        if v isa AbstractDict && haskey(P, k) && P[k] isa AbstractDict
            merge!(P[k], v)
        else
            P[k] = v
        end
    end
    path = joinpath(out_dir, "params.toml")
    open(path, "w") do io
        println(io, "# written by clicktrain_params_2 (src/clicktrain_runner.jl); every key: src/python/clicktrain/README.md")
        TOML.print(io, P; sorted=true, by=k -> k == "preset" ? "" : k)
    end
    return path
end

"""
    run_clicktrains_2(params; python=nothing) -> NamedTuple(trains, clicks_in_trains, detections, log)

Runs `src/python/clicktrain/scripts/run_pipeline.sh params` (input check, calibration, tracker, null test, labels,
validation, review lists, readings, notes). Throws with the end of the log when a step fails. With fewer
clicks than the scripts need (`inputs.min_detections`) there are 0 trains, and `too_few` is that number. `python`: see
`click_train_python`.
"""
function run_clicktrains_2(params; python=nothing)
    python = click_train_python(python)
    script = joinpath(CLICKTRAIN_PY_DIR, "scripts", "run_pipeline.sh")
    out_dir = dirname(params)
    log = joinpath(out_dir, "clicktrains_run.log")
    ok = mktempdir() do tmp
        Sys.iswindows() && ((script, params) = replace.((script, params), '\\' => '/'); python = python_without_carriage_returns(python, tmp))
        cmd = setenv(`$(find_bash()) $script $params`, merge(ENV, Dict("PYTHON" => python)))
        open(io -> success(pipeline(ignorestatus(cmd); stdout=io, stderr=io)), log, "w")
    end
    if !ok
        few = match(r"INPUT FAIL: only \d+ detections \(inputs\.min_detections = (\d+)\)", read(log, String))
        few === nothing || return (; trains=0, clicks_in_trains=0, too_few=parse(Int, few[1]), log)
        tail = join(last(readlines(log), 30), "\n")
        error("the click-train pipeline failed (log $log):\n$tail")
    end
    trains = countlines(joinpath(out_dir, "clicktrains__audacity.txt"))
    labs = read_audacity_labels(joinpath(out_dir, "impulses_relabeled__audacity.txt"))
    return (; trains, clicks_in_trains=count(startswith("train_"), labs.label), detections=nrow(labs), too_few=nothing, log)
end

"""
    clicktrain_raven_2(out_dir, audlist, starts) -> Vector of written paths

Raven selection tables of the click-train labels in `out_dir`:
- `impulses_relabeled__raven.txt` (every detection: `train_NNN` or `false <tag>` in Notes) and
  `clicktrains__raven.txt` (every train), on the combined timeline like the Audacity files;
- the same per recorder file with that file's own times, `<file>__impulses_relabeled__raven.txt` and
  `<file>__clicktrains__raven.txt`, to open on one recorder file in Raven.
"""
function clicktrain_raven_2(out_dir, audlist, starts)
    starts = Float64.(starts)
    written = String[]
    for stem in ("impulses_relabeled", "clicktrains")
        src = joinpath(out_dir, stem * "__audacity.txt")
        isfile(src) || continue
        L = read_audacity_labels(src)
        p = joinpath(out_dir, stem * "__raven.txt")
        raven_label([L.t_start L.t_end], p; label_list=L.label); push!(written, p)
        file_of = clamp.(searchsortedlast.(Ref(starts), L.t_start), 1, length(audlist))
        for (i, a) in enumerate(audlist)
            r = findall(==(i), file_of)
            isempty(r) && continue
            p = joinpath(out_dir, splitext(basename(a))[1] * "__" * stem * "__raven.txt")
            raven_label([L.t_start[r] L.t_end[r]] .- starts[i], p; label_list=L.label[r]); push!(written, p)
        end
    end
    return written
end

"""
    clicktrains_for_results_2(res_dir2, audlist, starts; click_trains=true, preset=:auto, params=nothing,
                              features_kw=(;), python=nothing, labels_file=$(repr(CLICKTRAIN_LABELS)),
                              out_dir=joinpath(res_dir2, "clicktrains")) -> Dict (for calibration_used.json)

The optional steps of the runner on one result folder: the feature table of `labels_file`, then (with
`click_trains=true`) the click-train association and its Raven tables. `preset`: `:auto` (`d3_dolphin_pool` for the
D3 array, else `generic`), or a preset name. `params`: overrides merged into params.toml (see `clicktrain_params_2`).
`features_kw`: keywords for `extract_click_features` (e.g. `channels`, `ref_channel`, `band_pass`, `max_tdoa_s`).
A recording without any click, or with too few to look for trains, gets 0 trains and an empty label file.
"""
function clicktrains_for_results_2(res_dir2, audlist, starts; click_trains=true, preset=:auto, params=nothing,
        features_kw=(;), python=nothing, labels_file=CLICKTRAIN_LABELS, out_dir=joinpath(res_dir2, "clicktrains"))
    t0 = time()
    fs = _mt2_or_wav_rate(first(audlist))
    st = clicktrain_feature_settings_2(fs; preset)
    fk = merge((; channels=st.channels, ref_channel=st.ref_channel, band_pass=st.band_pass, max_tdoa_s=st.max_tdoa_s), features_kw)
    st = merge(st, (; channels=collect(fk.channels), ref_channel=fk.ref_channel, max_tdoa_s=fk.max_tdoa_s))
    feat_csv = joinpath(res_dir2, splitext(labels_file)[1] * "__features.csv")
    if !_ct_any_label(joinpath(res_dir2, labels_file))
        write(feat_csv, "idx,t_start,t_end,label\n")
        rec = Dict{String,Any}("features_csv" => feat_csv, "rows" => 0)
        click_trains || return rec
        _ct_no_trains(out_dir)
        @info "click trains: no click was found, so there is no train"
        return merge!(rec, Dict{String,Any}("out_dir" => out_dir, "trains" => 0, "clicks_in_trains" => 0, "detections" => 0))
    end
    df = clicktrain_features_2(res_dir2, audlist, starts; labels_file, out_csv=feat_csv, fk...)
    rec = Dict{String,Any}("features_csv" => feat_csv, "rows" => nrow(df), "preset" => st.preset,
        "channels" => st.channels, "ref_channel" => st.ref_channel, "band_pass" => collect(fk.band_pass),
        "max_tdoa_s" => st.max_tdoa_s, "features_s" => round(time() - t0; digits=1))
    click_trains || return rec
    t1 = time()
    prm = clicktrain_params_2(out_dir; features_csv=feat_csv, labels_txt=joinpath(res_dir2, labels_file), fs, settings=st,
                              overrides=params)
    r = run_clicktrains_2(prm; python)
    if r.too_few !== nothing
        @warn "Click trains were not looked for: the recording has fewer than $(r.too_few) clicks"
        _ct_no_trains(out_dir)
        return merge!(rec, Dict{String,Any}("out_dir" => out_dir, "params" => prm, "trains" => 0, "clicks_in_trains" => 0,
            "detections" => nrow(df), "not_looked_for" => "fewer than $(r.too_few) clicks", "log" => r.log))
    end
    raven = clicktrain_raven_2(out_dir, audlist, starts)
    merge!(rec, Dict{String,Any}("out_dir" => out_dir, "params" => prm, "trains" => r.trains,
        "clicks_in_trains" => r.clicks_in_trains, "detections" => r.detections, "raven" => basename.(raven),
        "log" => r.log, "trains_s" => round(time() - t1; digits=1)))
    @info "click trains: $(r.trains) trains, $(r.clicks_in_trains) of $(r.detections) detections in trains -> $out_dir"
    return rec
end
