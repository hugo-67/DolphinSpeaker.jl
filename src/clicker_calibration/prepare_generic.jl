# Generic session preparation for any camera + acoustic-array rig (T21, calibrate_rig).
# Definitions only: including this file performs no I/O and starts no work.
#
# Generalises prepare_v2.jl (which stays unchanged) along the axes of the plan
# reviews/plans/calibrate-rig-turnkey-driver-2026-11-29.md and the rig contract
# docs/calibrate_rig_contract.md:
# - audio: any ffmpeg-decodable file (FLAC, float or integer WAV, BWF, RF64, other containers);
#   integer RIFF WAV keeps the exact prepare_v2 fast path (Int32 PCM, x/(2^(bits-1)-1)).
#   Channels come from rig.json (recorder_channel per sensor), fs from the file, several files
#   in the given order form ONE continuous take (sample-concatenated).
# - detection: band, threshold ratio and minimum spacing from rig.json `source` (clicker
#   defaults = today's preset), evaluated on the REFERENCE sensor's channel.
# - delays: the exact D3 estimators (prep_minmax, prep_gcc, SRP) when the array is the D3
#   triangle; otherwise minmax + GCC-PHAT of every sensor against the reference.
# - sync, chosen automatically in this order: camera audio <-> recorder correlation (the
#   prepare_v2 method), a marked sync event (clap/flash, times marked once in the UI), a
#   user-entered offset. Without any of them the session is refused with a plain message.
# - camera identity: tools/media_identity.py (ffprobe container metadata; GPMF when present).
# - modes: "light" (pre-check: detection + sync + event frames + rough positions, writes
#   precheck_events.csv for T22) and "full" (everything prepare_v2 writes).
# Reused unchanged: prepare.jl, prepare_v2.jl and srp_review.jl helpers named at each call.

const PG_SCHEMA = "calibrate-rig-prepare-generic/1"

"""Detection defaults per source kind. `clicker` reproduces prepare_v2 exactly at 192 kHz:
HP 1 kHz Butterworth-4 filtfilt, Q75 x 12, 15000-sample spacing, window -300:700, 0.25 s
filter context. Times are in seconds so every sample rate gets the same physical setting."""
const PG_SOURCE_DEFAULTS = Dict{String,Dict{String,Any}}(
    "clicker"=>Dict("band_hz"=>[1000.0,nothing],"threshold"=>12.0,"min_spacing_s"=>15000/192000,
        "window_s"=>[-300/192000, 700/192000],"context_s"=>0.25),
    "pinger"=>Dict("band_hz"=>[1000.0,nothing],"threshold"=>12.0,"min_spacing_s"=>0.2,
        "window_s"=>[-300/192000, 700/192000],"context_s"=>0.25),
    "tap"=>Dict("band_hz"=>[200.0,nothing],"threshold"=>8.0,"min_spacing_s"=>0.1,
        "window_s"=>[-0.002, 0.006],"context_s"=>0.25),
    "other"=>Dict("band_hz"=>[1000.0,nothing],"threshold"=>12.0,"min_spacing_s"=>15000/192000,
        "window_s"=>[-300/192000, 700/192000],"context_s"=>0.25))

_pg_get(spec, k, default=nothing) = spec isa AbstractDict ? get(spec, string(k), get(spec, Symbol(k), default)) :
    (hasproperty(spec, Symbol(k)) ? getproperty(spec, Symbol(k)) : default)
_pg_media_tool() = joinpath(_p2_repo_root(),"tools","media_identity.py")

"""Path of an external tool: env override (FFMPEG / FFPROBE), else the PATH (any OS), else a
plain error saying what to install."""
function _pg_tool_path(name, env)
    p = get(ENV, env, "")
    isempty(p) || (isfile(p) || Sys.which(p) !== nothing) || throw(PGRefusal("missing_tool","$env is set to '$p', but no program is there. Fix or remove the $env setting."))
    isempty(p) || return something(Sys.which(p), p)
    q = Sys.which(name)
    q === nothing && throw(PGRefusal("missing_tool","The program '$name' (part of FFmpeg) is not installed or not on the PATH. Install FFmpeg (https://ffmpeg.org/download.html), or set $env to the full path of $name."))
    q
end
pg_ffmpeg() = _pg_tool_path("ffmpeg", "FFMPEG")
"""First line of `tool -version` (provenance: decoders differ between FFmpeg versions)."""
_pg_tool_version(tool) = try first(split(read(`$tool -version`, String), '\n')) catch; "unknown" end
pg_ffprobe() = _pg_tool_path("ffprobe", "FFPROBE")
"""fsync where the OS has it (POSIX); on Windows flush only (the file is still renamed atomically)."""
_pg_fsync(io) = Sys.iswindows() ? nothing : (ccall(:fsync,Cint,(Cint,),Base.fd(io)); nothing)

"""A refusal the user can act on: `message` is plain language and says what to do next."""
struct PGRefusal <: Exception
    code::String
    message::String
end
Base.showerror(io::IO, e::PGRefusal) = print(io, e.message)

# ------------------------------------------------------------------------------------------
# Rig

"""Read and check a rig file (contract §1). Uses T20's `validate_rig` when it is loaded;
otherwise the checks the preparation itself needs (≥3 sensors, unique channels, reference)."""
function pg_load_rig(rig)
    r = rig isa AbstractString ? read_json(rig) : rig
    r = Dict{String,Any}(r)
    try
        validate_rig(r)
    catch e
        e isa ArgumentError && throw(PGRefusal("rig_invalid", e.msg))
        rethrow()
    end
    get(r,"schema_version","") == "calibrate_rig/rig/1" || throw(PGRefusal("rig_schema","This rig file is not a calibrate_rig rig file (schema_version must be calibrate_rig/rig/1)."))
    sensors = get(get(r,"array",Dict()),"sensors",Any[])
    length(sensors) >= 3 || throw(PGRefusal("too_few_sensors","The array has only $(length(sensors)) sensor(s). At least 3 are needed to find a direction. Add the missing sensors in the rig settings."))
    ch = [Int(s["recorder_channel"]) for s in sensors]
    allunique(ch) || throw(PGRefusal("duplicate_channel","Two sensors use the same recorder channel. Give each sensor its own channel in the rig settings."))
    ids = [String(s["id"]) for s in sensors]
    allunique(ids) || throw(PGRefusal("duplicate_sensor","Two sensors have the same name. Rename one in the rig settings."))
    String(r["array"]["reference"]) in ids || throw(PGRefusal("unknown_reference","The reference sensor '$(r["array"]["reference"])' is not one of the sensors. Pick one of: $(join(ids, ", "))."))
    r
end

"""Array description used by preparation: positions (N×3, sensor order), recorder channels,
reference index, planarity, normal and aperture."""
function pg_array(rig)
    a = rig["array"]; sensors = a["sensors"]
    P = reduce(vcat, [permutedims(Float64.(s["position_m"])) for s in sensors])
    ids = [String(s["id"]) for s in sensors]
    ref = findfirst(==(String(a["reference"])), ids)
    C = P .- sum(P; dims=1) ./ size(P,1)
    F = svd(C); σ = F.S
    planar = length(σ) < 3 || σ[3]/σ[1] < 1e-3
    hint = Float64.(get(a,"front_hint",[0.0,0.0,1.0])); hint ./= norm(hint)
    n = F.V[:,3]; dot(n,hint) < 0 && (n = -n)
    aperture = maximum(norm(P[i,:]-P[j,:]) for i in axes(P,1) for j in axes(P,1))
    (; P, ids, ref, channels=[Int(s["recorder_channel"]) for s in sensors], N=size(P,1), planar,
       collinear=σ[2]/σ[1] < 1e-3, normal=planar ? n : nothing, basis=F.V[:,1:2], hint, aperture,
       position_uncertainty_m=Float64(get(a,"position_uncertainty_m",0.001)))
end

"""True for the D3 triangle (positions = clicker_geometry() to 1e-12, reference third):
then the exact prepare_v2 estimators (prep_gcc, SRP) are used."""
pg_is_d3(am) = am.N == 3 && am.ref == 3 && maximum(abs.(am.P .- clicker_geometry())) < 1e-12

"""Detection setting for `source` (rig.json) at sample rate `fs`."""
function pg_source_config(rig, fs)
    s = Dict{String,Any}(get(rig,"source",Dict()))
    kind = String(something(get(s,"kind",nothing),"clicker"))
    haskey(PG_SOURCE_DEFAULTS, kind) || throw(PGRefusal("source_kind","Unknown calibration sound '$kind'. Use clicker, pinger, tap or other."))
    d = PG_SOURCE_DEFAULTS[kind]
    band = something(get(s,"band_hz",nothing), d["band_hz"])
    lo = Float64(something(band[1], d["band_hz"][1])); hi = length(band) > 1 && band[2] !== nothing ? Float64(band[2]) : nothing
    hi === nothing || hi < 0.49fs || throw(PGRefusal("band","The upper band edge $(hi) Hz is above what this recording can hold ($(fs/2) Hz). Lower it in the rig settings."))
    0 < lo < 0.49fs || throw(PGRefusal("band","The lower band edge $(lo) Hz does not fit this recording's sample rate ($(fs) Hz)."))
    ratio = Float64(something(get(s,"threshold",nothing), d["threshold"]))
    spacing = Float64(something(get(s,"min_spacing_s",nothing), d["min_spacing_s"]))
    w = d["window_s"]
    filt = hi === nothing ? digitalfilter(Highpass(lo;fs=fs),Butterworth(4)) : digitalfilter(Bandpass(lo,hi;fs=fs),Butterworth(4))
    (; kind, lo, hi, ratio, distance=round(Int, spacing*fs), spacing_s=spacing,
       window=round(Int, w[1]*fs):round(Int, w[2]*fs), context=round(Int, d["context_s"]*fs), filt,
       description=hi === nothing ? "highpass $(lo) Hz Butterworth-4 filtfilt" : "bandpass $(lo)-$(hi) Hz Butterworth-4 filtfilt")
end

pg_sound_speed(rig) = Float64(something(get(rig,"sound_speed_m_s",nothing), CLICKER_SITE_SOUND_SPEED_M_S))
pg_c_min(rig) = get(rig,"medium","water") == "air" ? 300.0 : 1400.0

# ------------------------------------------------------------------------------------------
# Audio: integer WAV fast path, ffmpeg for everything else

function _pg_wav_subformat(path)
    open(path,"r") do io
        read(io,12); sz = filesize(path)
        while !eof(io) && position(io)+8 <= sz
            id = String(read(io,4)); n = Int(ltoh(read(io,UInt32))); at = position(io)
            if id == "fmt "
                b = read(io, n)
                return n >= 26 ? Int(b[25]) | (Int(b[26]) << 8) : nothing
            end
            seek(io, min(at+n+isodd(n), sz))
        end
        nothing
    end
end

# ---- NI recorder .mat files (MATLAB v7.3 = HDF5): dataset `data`, samples x channels. ffmpeg cannot read them.
# A long recording is split into `<name>_1.mat` and `<name>_2.mat`; as in readAudio, `_1` stands for both.

const PG_MAT_SAMPLE_RATE = 500_000      # the NI recorder's rate, for files that store no `fs` (as readAudio)

pg_is_mat(path) = lowercase(splitext(path)[2]) == ".mat"

"""Path of the `_2.mat` half of a `_1.mat` file, or `nothing` when `path` is no first half or has no second one."""
function pg_mat_second_half(path)
    m = match(r"^(.*_)1(\.mat)$"i, path)
    m === nothing && return nothing
    second = m[1] * "2" * m[2]
    return isfile(second) ? second : nothing
end

"""`(; path, samples, channels, fs)` of one `.mat` file, from its header (the samples are not read)."""
function pg_mat_header(path)
    try
        return h5open(path, "r") do file
            samples, channels = size(file["data"])
            fs = haskey(file, "fs") ? round(Int, only(read(file["fs"]))) : PG_MAT_SAMPLE_RATE
            (; path, samples, channels, fs)
        end
    catch err
        throw(PGRefusal("mat_unreadable", "The file $(basename(path)) could not be read as an NI recorder .mat file " *
            "($(first(split(sprint(showerror, err), '\n')))). Check that it is complete (copy it again from the recorder)."))
    end
end

"""The headers of the file(s) of a `.mat` recording, in order. A second half that cannot be read is left out, as
readAudio does."""
function pg_mat_parts(path)
    parts = [pg_mat_header(path)]
    second = pg_mat_second_half(path)
    second === nothing && return parts
    try
        push!(parts, pg_mat_header(second))
    catch err
        err isa PGRefusal || rethrow()
        @warn "Only the first half of $(basename(path)) is used" reason=err.message
    end
    return parts
end

"""Samples `from:to` (1-based, cut to the recording) of the 1-based `channels` of a `.mat` recording: samples x channels."""
function pg_read_mat(path, channels, from=1, to=typemax(Int); parts=pg_mat_parts(path))
    to = min(to, sum(part.samples for part in parts))
    from = max(from, 1)
    out = Matrix{Float64}(undef, max(to - from + 1, 0), length(channels))
    before = 0                                                   # samples in the parts before this one
    for part in parts
        rows = max(from - before, 1):min(to - before, part.samples)
        isempty(rows) || h5open(part.path, "r") do file
            # all channels at once: they share the compressed chunks, so one by one would unpack each chunk again
            out[rows .+ (before - from + 1), :] = file["data"][rows, :][:, channels]
        end
        before += part.samples
    end
    return out
end

"""Audio file description. Integer RIFF/BWF WAV (16/24/32-bit) → `reader="wav_pcm"` with the
prep_wav_info keys (exact sample count); NI recorder `.mat` → `reader="mat"` (exact sample count of both
halves); anything else → `reader="ffmpeg"` with an estimated count that the decode replaces by the exact one."""
function pg_audio_info(path; ffprobe=pg_ffprobe())
    path = abspath(path)
    if pg_is_mat(path)
        parts = pg_mat_parts(path); fs = parts[1].fs; samples = sum(part.samples for part in parts)
        return Dict{String,Any}("path"=>path,"reader"=>"mat","fs"=>fs,"channels"=>parts[1].channels,"codec"=>"mat",
            "samples"=>samples,"samples_exact"=>true,"duration_s"=>samples/fs,"bits"=>nothing,
            "bext_time_reference"=>nothing,"stream_index"=>nothing)
    end
    info = try
        prep_wav_info(path)
    catch
        nothing
    end
    if info !== nothing
        fmt = info["format"]; sub = fmt == 65534 ? _pg_wav_subformat(path) : fmt
        if sub == 1 && info["bits"] in (16,24,32) && info["block_align"] == info["bits"]÷8*info["channels"]
            info["reader"] = "wav_pcm"; info["samples_exact"] = true; info["codec"] = "pcm_s$(info["bits"])le"
            return info
        end
    end
    p = _prep_probe(path; ffprobe=ffprobe)
    a = filter(s->get(s,"codec_type","")=="audio", get(p,"streams",Any[]))
    isempty(a) && throw(PGRefusal("no_audio","The file $(basename(path)) has no sound track that could be read. Check that it is the recorder's file."))
    s = a[1]; fs = parse(Int, s["sample_rate"])
    est = if haskey(s,"duration_ts") && get(s,"time_base","") == "1/$fs"
        Int(s["duration_ts"])
    else
        round(Int, parse(Float64, string(something(get(s,"duration",nothing), get(get(p,"format",Dict()),"duration","0"))))*fs)
    end
    Dict{String,Any}("path"=>path,"reader"=>"ffmpeg","fs"=>fs,"channels"=>Int(s["channels"]),"codec"=>get(s,"codec_name",nothing),
        "samples"=>est,"samples_exact"=>false,"duration_s"=>est/fs,"bits"=>nothing,"bext_time_reference"=>nothing,
        "stream_index"=>get(s,"index",nothing))
end

"""Decode `channels` (1-based recorder channels) of one file with ffmpeg into Float32
samples×channels, streamed (no temporary file). The channel copy uses ffmpeg `pan` with a
pure channel mapping (no gain change)."""
function pg_decode_audio(info, channels; ffmpeg=pg_ffmpeg(), chunk_frames=1<<18)
    C = length(channels); fs = info["fs"]
    all(ch->1 <= ch <= info["channels"], channels) || throw(PGRefusal("channel","The rig uses recorder channel $(maximum(channels)), but $(basename(info["path"])) has only $(info["channels"]) channel(s). Check the channel numbers in the rig settings."))
    if pg_is_mat(info["path"])
        parts = pg_mat_parts(info["path"]); n = sum(part.samples for part in parts)
        out = Matrix{Float32}(undef, n, C)
        for from in 1:chunk_frames:n
            rows = from:min(from + chunk_frames - 1, n)
            out[rows, :] = pg_read_mat(info["path"], channels, first(rows), last(rows); parts)
        end
        return out
    end
    pan = "pan=$(C)c|" * join(["c$(k-1)=c$(ch-1)" for (k,ch) in enumerate(channels)], "|")
    cmd = Cmd([ffmpeg,"-v","error","-nostdin","-i",info["path"],"-map","0:a:0","-af",pan,"-f","f32le","-acodec","pcm_f32le","pipe:1"])
    out = Matrix{Float32}(undef, max(info["samples"],0) + fs, C)
    buf = Vector{UInt8}(undef, chunk_frames*4C); n = 0
    err = IOBuffer()
    proc = open(pipeline(cmd; stderr=err), "r")
    while true
        m = readbytes!(proc, buf, length(buf))
        m == 0 && break
        m % (4C) == 0 || (eof(proc) ? error("ffmpeg returned a partial sample frame: $(info["path"])") : error("unaligned ffmpeg read"))
        k = m ÷ (4C); v = reinterpret(Float32, view(buf, 1:m))
        if n + k > size(out,1)
            out = vcat(out, Matrix{Float32}(undef, max(k, size(out,1)÷2), C))
        end
        @inbounds for i in 1:k, c in 1:C
            out[n+i, c] = ltoh(v[(i-1)*C + c])
        end
        n += k
    end
    wait(proc)
    success(proc) || error("ffmpeg could not decode $(info["path"]): " * String(take!(err))[1:min(end,300)])
    n == size(out,1) ? out : out[1:n, :]
end

"""Read the selected channels of all files of one take, sample-concatenated in the given
order. Returns (pcm, scale): Int32 + 2^(bits-1)-1 on the WAV fast path (prepare_v2 exactly),
Float32 + 1.0 otherwise. Updates every info's `samples`, `duration_s`, `start_sample`."""
function pg_read_take(infos, channels; ffmpeg=pg_ffmpeg())
    if all(q->q["reader"]=="wav_pcm", infos)
        start = 0
        for q in infos; q["start_sample"] = start; start += q["samples"]; end
        pcm = Matrix{Int32}(undef, start, length(channels))
        for q in infos
            r = q["start_sample"]+1:q["start_sample"]+q["samples"]
            lock(()->p2_read_pcm(q; channels=channels, out=view(pcm, r, :)), _P2_IO_LOCK)
        end
        return pcm, p2_pcm_scale(infos[1]["bits"])
    end
    mats = Matrix{Float32}[]
    start = 0
    for q in infos
        x = lock(()->pg_decode_audio(q, channels; ffmpeg=ffmpeg), _P2_IO_LOCK)
        q["samples"] = size(x,1); q["duration_s"] = size(x,1)/q["fs"]; q["samples_exact"] = true
        q["start_sample"] = start; start += size(x,1); push!(mats, x)
    end
    (length(mats) == 1 ? mats[1] : reduce(vcat, mats)), 1.0
end

"""Check that the files of one take can be concatenated and fit the rig (plain refusals)."""
function pg_check_take(infos, rig, am)
    fs = infos[1]["fs"]; nch = infos[1]["channels"]
    all(q->q["fs"]==fs, infos) || throw(PGRefusal("mixed_fs","The recorder files of this session have different sample rates. Give only the files of one recording."))
    all(q->q["channels"]==nch, infos) || throw(PGRefusal("mixed_channels","The recorder files of this session have different channel counts. Give only the files of one recording."))
    rec = get(rig["array"],"recorder",Dict())
    want = get(rec,"n_channels",nothing)
    want === nothing || Int(want) == nch || throw(PGRefusal("n_channels","The rig says the recorder has $(want) channels, but $(basename(infos[1]["path"])) has $(nch). Check that this is the right recorder, or correct the rig settings."))
    sr = get(rec,"sample_rate_hz",nothing)
    sr === nothing || Int(sr) == fs || throw(PGRefusal("sample_rate","The rig says the recorder records at $(sr) Hz, but $(basename(infos[1]["path"])) is at $(fs) Hz. Correct the rig settings or check the files."))
    maximum(am.channels) <= nch || throw(PGRefusal("channel","The rig uses recorder channel $(maximum(am.channels)), but the files have only $(nch) channel(s). Check the channel numbers in the rig settings."))
    if any(q->q["reader"]=="wav_pcm", infos) && !all(q->q["reader"]=="wav_pcm", infos)
        for q in infos; q["reader"] = "ffmpeg"; end      # one scale per take: decode all with ffmpeg
    end
    if all(q->q["reader"]=="wav_pcm", infos)
        all(q->q["bits"]==infos[1]["bits"], infos) || (for q in infos; q["reader"] = "ffmpeg"; end)
    end
    fs
end

# ------------------------------------------------------------------------------------------
# Detection (the prep_detect definition, on any channel and band)

"""|analytic| envelope of column `col` after `filt` filtfilt, on blocks with margin, in
parallel threads (Float32). With col=3 and HP1 kHz it is `p2_envelope_blocks` exactly."""
function pg_envelope_blocks(pcm::AbstractMatrix; fs, scale, col, filt, block_s=10.0, margin_s=0.25,
        ntasks=min(Threads.nthreads(),16))
    n = size(pcm,1); B = round(Int,block_s*fs); M = round(Int,margin_s*fs)
    env = Vector{Float32}(undef, n)
    sem = Base.Semaphore(max(ntasks,1))
    @sync for (a,b) in [((k-1)*B+1, min(k*B,n)) for k in 1:cld(n,B)]
        Threads.@spawn Base.acquire(sem) do
            lo = max(1,a-M); hi = min(n,b+M)
            x = Float64.(view(pcm,lo:hi,col)) ./ scale
            e = p2_envelope(filtfilt(filt,x))
            @inbounds for i in a:b; env[i] = Float32(e[i-lo+1]); end
        end
    end
    env
end

"""`p2_detect_take` on any column/band: per-file Q75×ratio threshold, peaks on the continuous
envelope with `distance` spacing, endpoint rule at the take's ends."""
function pg_detect_take(pcm::AbstractMatrix, ranges; fs, scale, col, filt, ratio=12.0, distance=15000, kwargs...)
    n = size(pcm,1)
    env = pg_envelope_blocks(pcm; fs=fs, scale=scale, col=col, filt=filt, kwargs...)
    inds, vals = Peaks.findmaxima(env, distance)
    inds = collect(Int, inds); vals = collect(Float64, vals)
    winmax(k) = Float64(maximum(@view env[max(1,k-distance+1):min(n,k+distance-1)]))
    endpoints = [(k, Float64(env[k]), winmax(k)) for k in unique([1,n])]
    limits = Float64[Float64(quantile!(view(env, r), 0.75))*ratio for r in ranges]
    env = nothing
    fileof(k) = findfirst(r->k in r, ranges)
    keep = [i for i in eachindex(inds) if vals[i] > limits[fileof(inds[i])]]
    peaks = inds[keep]; heights = vals[keep]
    for (k,v,w) in endpoints
        if v > limits[fileof(k)] && all(i->abs(i-k) >= distance, peaks) && v >= w
            push!(peaks,k); push!(heights,v)
        end
    end
    order = sortperm(peaks)
    (; peaks=peaks[order], heights=heights[order], thresholds=limits, file=[fileof(k) for k in peaks[order]])
end

"""Filtered samples×N snippet for global zero-origin sample `g` (`p2_snippet` for N channels)."""
function pg_snippet(pcm, g, infos, file_index; scale, window, context, filt)
    total = size(pcm,1)
    lo = g + first(window); hi = g + last(window)
    clo = max(0, lo); chi = min(total-1, hi)
    rlo = max(0, clo-context); rhi = min(total-1, chi+context)
    x = Float64.(view(pcm, rlo+1:rhi+1, :)) ./ scale
    y = hcat([filtfilt(filt, x[:,j]) for j in 1:size(x,2)]...)
    snip = y[(clo-rlo+1):(chi-rlo+1), :]
    q = infos[file_index]; fstart = q["start_sample"]; fend = fstart + q["samples"] - 1
    status = (lo < 0 || hi > total-1) ? "recording_edge_clipped" : (lo < fstart || hi > fend) ? "cross_file_context" : "complete"
    snip, status, g - clo
end

"""Delays of every sensor relative to the reference (samples, positive = later) by GCC-PHAT,
each guided by the envelope correlation, bounded by that pair's physical lag (`c_min`)."""
function pg_gcc(snip, am; fs, c_min, band)
    d = zeros(am.N); r = am.ref
    er = abs.(hilbert(snip[:,r])); er .-= mean(er)
    for i in 1:am.N
        i == r && continue
        bound = norm(am.P[i,:] - am.P[r,:])*fs/c_min
        ei = abs.(hilbert(snip[:,i])); ei .-= mean(ei)
        guide = prep_gcc_delay(ei, er; fs=fs, maxlag=bound, phat=false)[1]
        d[i] = prep_gcc_delay(snip[:,i], snip[:,r]; fs=fs, maxlag=bound, guide=guide, band=band)[1]
    end
    d
end

"""Per-event estimates. D3 triangle: prep_minmax (both), prep_gcc (+ triplet closure) and
SRP-PHAT exactly as prepare_v2. Other arrays: minmax, `pg_gcc` and the generic pair closure
(`pg_gcc_closure_2`, T29); SRP is not available."""
function pg_estimates(snip, am; fs, c_min, band, plan=nothing, srp=true)
    t2m = prep_minmax(snip; reference=am.ref); t1m = prep_minmax(snip; corrected=false, reference=am.ref)
    if pg_is_d3(am)
        tg, closure = prep_gcc(snip; fs=fs)
        s = srp ? review_srp_phat(snip; fs=fs, plan=plan) : nothing
        return (; t2m, t1m, tg, closure, srp=s)
    end
    tg = pg_gcc(snip, am; fs=fs, c_min=c_min, band=band)
    (; t2m, t1m, tg, closure=pg_gcc_closure_2(snip, am, tg; fs=fs, c_min=c_min, band=band), srp=nothing)
end

"""
T29/I03: GCC pair closure for any array (generic preregistration, event gate (b)): for every pair (i, j) of
non-reference sensors the direct GCC delay τ_ij (guided like `pg_gcc`) against `d[i] - d[j]` from the reference
delays; returns the signed value of the largest |τ_ij - (d_i - d_j)| (samples). For three sensors this is the
triplet closure τ_12 + τ_23 + τ_31 of the D3 preparation. NaN when there is no pair (cannot happen for N >= 3).
"""
function pg_gcc_closure_2(snip, am, d; fs, c_min, band)
    others = [i for i in 1:am.N if i != am.ref]
    worst = NaN
    env = Dict{Int,Vector{Float64}}()
    envelope(i) = get!(env, i) do
        e = abs.(hilbert(snip[:,i])); e .-= mean(e); e
    end
    for a in eachindex(others), b in a+1:length(others)
        i = others[a]; j = others[b]
        bound = norm(am.P[i,:] - am.P[j,:])*fs/c_min
        guide = prep_gcc_delay(envelope(i), envelope(j); fs=fs, maxlag=bound, phat=false)[1]
        τ = prep_gcc_delay(snip[:,i], snip[:,j]; fs=fs, maxlag=bound, guide=guide, band=band)[1]
        r = τ - (d[i] - d[j])
        (isnan(worst) || abs(r) > abs(worst)) && (worst = r)
    end
    worst
end

function _pg_event_columns(N)
    d3 = [:minmax2_d1,:minmax2_d2,:minmax2_d3,:minmax_d1,:minmax_d2,:minmax_d3,:gcc_d1,:gcc_d2,:gcc_d3]
    N == 3 && return vcat(PREPARE_COLUMNS, PREPARE2_EXTRA_COLUMNS)
    cols = Symbol[]
    for c in PREPARE_COLUMNS
        c in d3 && continue
        push!(cols, c)
        c == :sync_status && append!(cols, [Symbol("$(m)_d$j") for m in ("minmax2","minmax","gcc") for j in 1:N])
    end
    vcat(cols, PREPARE2_EXTRA_COLUMNS)
end

function _pg_audio_stage(dir, infos, ids, am, src, device, session; mode, c_min, ffmpeg)
    fs = infos[1]["fs"]
    t0 = time()
    pcm, scale = pg_read_take(infos, am.channels; ffmpeg=ffmpeg)
    ranges = [q["start_sample"]+1:q["start_sample"]+q["samples"] for q in infos]
    read_s = time()-t0
    t1 = time()
    d = pg_detect_take(pcm, ranges; fs=fs, scale=scale, col=am.ref, filt=src.filt, ratio=src.ratio, distance=src.distance)
    detector = [Dict{String,Any}("audio_file"=>q["path"],"audio_file_uid"=>get(ids[i],"file_uid",nothing),"analyzed_samples"=>q["samples"],
        "threshold"=>d.thresholds[i],"candidate_count"=>count(==(i), d.file),"reader"=>q["reader"]) for (i,q) in enumerate(infos)]
    detect_s = time()-t1
    full = mode == "full"
    plan = pg_is_d3(am) && full ? _srv_plan(fs) : nothing
    band = (src.lo, src.hi === nothing ? 0.98fs/2 : min(src.hi, 0.98fs/2))
    results = Vector{Any}(undef, length(d.peaks))
    t2 = time()
    Threads.@threads :dynamic for k in eachindex(d.peaks)
        i = d.file[k]; q = infos[i]; g = d.peaks[k]-1; sample = g - q["start_sample"]
        snip, status, peak_index = pg_snippet(pcm, g, infos, i; scale=scale, window=src.window, context=src.context, filt=src.filt)
        e = pg_estimates(snip, am; fs=fs, c_min=c_min, band=band, plan=plan, srp=full)
        payload = full ? _prep_snippet_bytes(snip) : UInt8[]
        results[k] = (; i, k, sample, g, status, peak_index, n=size(snip,1), payload, e, height=d.heights[k], threshold=d.thresholds[i])
    end
    estimate_s = time()-t2
    pcm = nothing
    N = am.N; cols = _pg_event_columns(N)
    events = DataFrame([c => Any[] for c in cols]); estimates = NamedTuple[]
    cachepath = joinpath(dir,"event_snippets.f64")
    io = full ? open(cachepath*".tmp-$(getpid())","w") : nothing
    try
        for r in results
            q = infos[r.i]
            offset = full ? position(io) : missing
            full && write(io, r.payload)
            id = "$(device)-$(splitext(basename(q["path"]))[1])-s$(r.sample)"
            sha = full ? bytes2hex(SHA.sha256(r.payload)) : missing
            row = Dict{Symbol,Any}(c=>missing for c in cols)
            merge!(row, Dict(:event_id=>id,:device=>string(device),:audio_file=>q["path"],:sample_index=>r.sample,
                :audio_time_s=>r.sample/fs,:recording_time_s=>r.g/fs,:fs=>fs,:sync_status=>"sync_failed",
                :peak_envelope=>r.height,:threshold=>r.threshold,:window_status=>r.status,
                :window_source_segments=>JSON.json(_prep_window_sources(infos,r.g,src.window)),
                :snippet_file=>full ? "event_snippets.f64" : missing,:snippet_byte_offset=>offset,:snippet_samples=>full ? r.n : missing,
                :snippet_channels=>full ? N : missing,:snippet_peak_index=>full ? r.peak_index : missing,:snippet_sha256=>sha,
                :gcc_closure_samples=>r.e.closure,:session=>string(session),:audio_file_uid=>something(get(ids[r.i],"file_uid",nothing),"")))
            for j in 1:N
                row[Symbol("minmax2_d$j")] = r.e.t2m[j]; row[Symbol("minmax_d$j")] = r.e.t1m[j]; row[Symbol("gcc_d$j")] = r.e.tg[j]
            end
            push!(events, row)
            s = r.e.srp
            push!(estimates, s === nothing ?
                (event_id=id, snippet_sha256=sha, srp_d1=NaN, srp_d2=NaN, srp_d3=NaN, srp_valid=false,
                 srp_status=pg_is_d3(am) ? "not_computed_in_light_mode" : "not_available_for_this_array", srp_score=NaN,
                 srp_u=NaN, srp_v=NaN, srp_grid_boundary=false, gcc_closure_samples=r.e.closure) :
                (event_id=id, snippet_sha256=sha, srp_d1=s.tdoas_samples[1], srp_d2=s.tdoas_samples[2],
                 srp_d3=s.tdoas_samples[3], srp_valid=s.valid, srp_status=s.status, srp_score=s.score,
                 srp_u=s.uv[1], srp_v=s.uv[2], srp_grid_boundary=s.grid_boundary, gcc_closure_samples=r.e.closure))
        end
        if full
            flush(io); _pg_fsync(io); close(io)
            mv(cachepath*".tmp-$(getpid())", cachepath; force=true)
        end
    catch
        full && (isopen(io) && close(io); rm(cachepath*".tmp-$(getpid())"; force=true))
        rethrow()
    end
    rejected = DataFrame([c => Any[] for c in cols]); accepted = Int[]
    for i in sortperm(events.peak_envelope; rev=true)
        if any(j->abs(events.recording_time_s[i]-events.recording_time_s[j])*events.fs[i] < src.distance, accepted)
            push!(rejected, events[i,:]); events.window_status[i] = string(events.window_status[i], ";cross_boundary_spacing_rejected")
        else
            push!(accepted, i)
        end
    end
    paths = [joinpath(dir,"events_audio.csv"), joinpath(dir,"event_estimates_v2.csv"), joinpath(dir,"rejected_candidates.csv")]
    _prep_atomic_csv(paths[1], events); _prep_atomic_csv(paths[2], DataFrame(estimates)); _prep_atomic_csv(paths[3], rejected)
    full && pushfirst!(paths, cachepath)
    res = Dict{String,Any}("detector"=>detector,"event_count"=>nrow(events),"read_s"=>read_s,"detect_s"=>detect_s,"estimate_s"=>estimate_s,
        "files"=>[Dict("path"=>q["path"],"samples"=>q["samples"],"start_sample"=>q["start_sample"],"fs"=>q["fs"],"reader"=>q["reader"]) for q in infos],
        "detector_definition"=>"prep_detect on the continuous take, reference-sensor channel: $(src.description), per-file Q75 x $(src.ratio), spacing $(src.distance) samples",
        "estimators"=>pg_is_d3(am) ? "D3: prep_minmax, prep_gcc, SRP-PHAT (full mode)" : "minmax + GCC-PHAT of every sensor against the reference")
    full && (res["snippet_cache"] = Dict("path"=>cachepath,"sha256"=>p2_sha256(cachepath),"bytes"=>filesize(cachepath),
        "dtype"=>"Float64","endianness"=>"little","layout"=>"column-major"))
    res, paths
end

# ------------------------------------------------------------------------------------------
# Video (any camera; audio track optional)

# Some muxers repeat a tag ("2026-11-29T10:00:00.000000Z;2026-11-29T10:00:00Z"): keep the first value.
_pg_first_tag(x) = x === nothing ? nothing : String(strip(first(split(string(x), ';'))))

"""
Frame times `pts` (sorted, one per packet) where several packets have the same time, as the old device's camera sometimes
writes: the decoder makes one frame of them or several, so their number is taken from decoding the seconds around that
time. The frames after it then keep the number a player gives them.
"""
function pg_decoded_frame_times(path, pts; ffprobe=pg_ffprobe(), before_s=10.0, after_s=0.5)
    out = unique(pts)
    for t in unique(pts[i] for i in 2:length(pts) if pts[i] == pts[i-1])
        raw = _prep_run(`$ffprobe -v quiet -threads 0 -read_intervals $(max(t - before_s, 0))%$(t + after_s) -select_streams v:0
            -show_entries frame=pts_time -of csv=p=0 $path`; operation="repeated frame times $(basename(path))", capture=true)
        times = [tryparse(Float64, first(split(line, ','))) for line in split(String(raw), '\n')]
        frames = count(x -> x !== nothing && abs(x - t) < 1e-6, times)
        frames > 1 && append!(out, fill(t, frames - 1))
    end
    return sort!(out)
end

"""Start of the last packet of a stream in seconds (0.0 if it has none): the length of a file whose recording was
cut off, so that its header holds no duration. The last packet itself may be incomplete and is not counted."""
function _pg_last_packet_s(path, stream; ffprobe=pg_ffprobe())
    raw = _prep_run(`$ffprobe -v error -select_streams $stream -show_entries packet=pts_time -of csv=p=0 $path`;
        operation="length of $(basename(path))", capture=true)
    times = [tryparse(Float64, strip(first(split(line, ',')))) for line in split(String(raw), '\n')]
    return maximum(filter(!isnothing, times); init=0.0)
end

"""Chapter metadata with packet PTS (no decode). Unlike p2_video_info there is no fixed size
and the camera audio track is optional (`has_audio`). Without audio the chapter's timeline
length is its video duration. Packets with the same time are an error, or with `repeated_times=true` are counted
as the decoder shows them (`pg_decoded_frame_times`). A file without a duration in its header (recording cut off) gets
its length from its last packets."""
function pg_video_info(path; ffprobe=pg_ffprobe(), repeated_times=false)
    p = _prep_probe(path; ffprobe=ffprobe)
    vs = filter(s->get(s,"codec_type","")=="video" && get(get(s,"disposition",Dict()),"attached_pic",0)==0, p["streams"])
    isempty(vs) && throw(PGRefusal("no_video","$(basename(path)) has no video picture stream."))
    v = vs[1]
    as = filter(s->get(s,"codec_type","")=="audio", p["streams"])
    raw = _prep_run(`$ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 $path`;
        operation="packet PTS $(basename(path))", capture=true)
    pts = Float64[]
    for line in split(String(raw), '\n')
        x = tryparse(Float64, strip(first(split(line, ','))))
        isnothing(x) || push!(pts, x)
    end
    isempty(pts) && error("No packet timestamps: $path")
    sort!(pts)
    if !allunique(pts)
        repeated_times || error("Duplicate packet PTS: $path")
        pts = pg_decoded_frame_times(path, pts; ffprobe)
    end
    fmt = get(p,"format",Dict()); tags = get(fmt,"tags",Dict())
    vdur = parse(Float64, string(something(get(v,"duration",nothing), get(fmt,"duration","0"))))
    vstart = parse(Float64, string(get(v,"start_time","0")))
    has_audio = !isempty(as)
    a = has_audio ? as[1] : nothing
    adur = has_audio ? parse(Float64, string(something(get(a,"duration",nothing), vdur))) : vdur
    cut_off = vdur <= 0
    if cut_off
        vdur = last(pts)
        adur <= 0 && (adur = has_audio ? _pg_last_packet_s(path, "a:0"; ffprobe) : vdur)
        @warn "$(basename(path)) has no duration in its header (recording cut off?): using its $(round(vdur; digits=2)) s of pictures"
    end
    Dict{String,Any}("path"=>abspath(path),"width"=>v["width"],"height"=>v["height"],"pts"=>pts,"duration_s"=>vdur,
        "has_audio"=>has_audio,
        "audio_duration_s"=>adur,
        "audio_start_s"=>has_audio ? parse(Float64,string(get(a,"start_time","0"))) : vstart,
        "audio_sample_rate_hz"=>has_audio ? parse(Int, a["sample_rate"]) : nothing,
        "video_start_s"=>vstart,"codec"=>get(v,"codec_name",nothing),"avg_frame_rate"=>get(v,"avg_frame_rate",nothing),
        "fps"=>(r = split(string(get(v,"avg_frame_rate","0/1")),'/'); length(r)==2 && parse(Float64,r[2]) > 0 ? parse(Float64,r[1])/parse(Float64,r[2]) : nothing),
        "nb_frames"=>tryparse(Int, string(get(v,"nb_frames",""))),"creation_time"=>_pg_first_tag(get(tags,"creation_time",get(get(v,"tags",Dict()),"creation_time",nothing))),
        "timeline_duration_source"=>cut_off ? "last packets (no duration in the header)" : has_audio ? "camera audio track duration" : "video stream duration (no camera audio)",
        "pts_source"=>"container packet pts_time, sorted; no picture decode")
end

# ------------------------------------------------------------------------------------------
# Synchronization: (a) camera audio, (b) marked event, (c) entered offset

"""`prep_synchronize` with the recorder waveform taken from `segment(t_s, duration_s, target_fs)`
instead of WAV.jl reads, so any audio format and any sync channel can be used. Same anchors,
filters, refinement and fit as prep_synchronize (prepare.jl), which stays the D3 fast path."""
function pg_synchronize(infos, videos, segment; ffmpeg=pg_ffmpeg(), sync_fs=2000, anchor_window_s=6.0,
        sync_min_score=0.08, sync_min_ambiguity=1.15, sync_residual_limit_s=0.015, recorder_channel=1)
    camera = Float64[]
    for v in videos
        v["global_start_s"] = length(camera)/sync_fs
        y = _prep_decode_audio(v["path"], sync_fs; ffmpeg=ffmpeg)
        expected = round(Int, get(v,"audio_duration_s",v["duration_s"])*sync_fs)
        length(y) >= expected || error("Camera decoder returned shorter than declared track duration")
        resize!(y, expected); append!(camera, y)
        v["decoded_audio_duration_s"] = length(y)/sync_fs
    end
    bp = digitalfilter(Bandpass(200,800;fs=sync_fs),Butterworth(3))
    camera = filtfilt(bp, camera)
    anchors = Dict{String,Any}[]
    starts = Float64[]
    for q in infos
        base = q["start_sample"]/q["fs"]; dur = q["duration_s"]
        append!(starts, base .+ [max(0.0,min(dur-anchor_window_s,f*dur)) for f in (0.1,0.35,0.65,0.9)])
    end
    coarse = Dict{String,Any}[]
    for t in starts
        x = segment(t, anchor_window_s, sync_fs)
        length(x) >= sync_fs || continue
        x = filtfilt(bp, x)
        hit = prep_wave_match(camera, x; fs=sync_fs)
        accepted = hit.score >= sync_min_score && hit.ambiguity_ratio >= sync_min_ambiguity
        push!(coarse, Dict("recording_time_s"=>t,"video_global_time_s"=>hit.time_s,"score"=>hit.score,"ambiguity_ratio"=>hit.ambiguity_ratio,
            "alternate_time_s"=>hit.alternate_time_s,"alternate_score"=>hit.alternate_score,"waveform_polarity"=>hit.polarity,"accepted"=>accepted))
    end
    provisional = prep_fit_sync(coarse; residual_limit_s=max(0.1,sync_residual_limit_s), min_anchors=3)
    haskey(provisional,"offset_s") || return Dict{String,Any}("status"=>"coarse_sync_failed","coarse_anchors"=>coarse,"anchors"=>anchors)
    a = provisional["offset_s"]; b = provisional["scale"]
    total = sum(q["duration_s"] for q in infos)
    for v in videos
        dur = v["decoded_audio_duration_s"]
        for f in (0.15,0.5,0.85)
            t = (v["global_start_s"]+f*dur-a)/b
            0 <= t <= total-anchor_window_s && push!(starts, t)
        end
    end
    abs(b-1) <= 0.01 || return Dict{String,Any}("status"=>"coarse_clock_scale_failed","coarse_anchors"=>coarse,"anchors"=>anchors)
    cache = Dict{Any,Any}(); history = Any[]; result = Dict{String,Any}(); applied = b
    finebp = digitalfilter(Bandpass(200,10000;fs=48000),Butterworth(3))
    for pass in 1:2          # the second only when a file needs more windows, as in prep_synchronize
    for iteration in 1:2
        applied = b; anchors = Dict{String,Any}[]
        for t in sort(unique(starts))
            expected = a+b*t
            vid = findlast(v->v["global_start_s"] <= expected, videos)
            isnothing(vid) && continue
            v = videos[vid]; localtime = expected-v["global_start_s"]
            margin = 0.3; begin_s = localtime-margin
            begin_s >= 0 && begin_s+anchor_window_s+2margin <= v["decoded_audio_duration_s"] || continue
            c = get!(cache, (t,vid)) do
                cam = _prep_decode_audio(v["path"], 48000; ffmpeg=ffmpeg, start=begin_s, duration=anchor_window_s+2margin)
                (; cam=filtfilt(finebp,cam), rec=segment(t, anchor_window_s, 48000), begin_s=begin_s)
            end
            warped = prep_warp_template(c.rec, applied)
            length(c.cam) >= length(warped) || continue
            hit = prep_wave_match(c.cam, filtfilt(finebp,warped); fs=48000, min_separation_s=0.05)
            qidx = findlast(q->q["start_sample"]/q["fs"] <= t, infos)
            accepted = hit.score >= sync_min_score && hit.ambiguity_ratio >= sync_min_ambiguity && isfinite(hit.time_s)
            push!(anchors, Dict("recording_time_s"=>t,"video_global_time_s"=>v["global_start_s"]+c.begin_s+hit.time_s,
                "audio_file"=>infos[qidx]["path"],"video_file"=>v["path"],"window_s"=>anchor_window_s,"score"=>hit.score,
                "ambiguity_ratio"=>hit.ambiguity_ratio,"alternate_time_s"=>hit.alternate_time_s,"alternate_score"=>hit.alternate_score,
                "waveform_polarity"=>hit.polarity,"accepted"=>accepted,"coarse_expected_video_s"=>expected,"sample_precision_s"=>1/48000,
                "template_clock_scale"=>applied,"refinement_iteration"=>iteration))
        end
        result = prep_fit_sync(anchors; residual_limit_s=sync_residual_limit_s)
        push!(history, Dict("iteration"=>iteration,"template_clock_scale"=>applied,"fit_status"=>result["status"],
            "offset_s"=>get(result,"offset_s",nothing),"scale"=>get(result,"scale",nothing)))
        haskey(result,"scale") || break
        a = result["offset_s"]; b = result["scale"]
        abs(b-1) <= 0.01 || break
    end
        pass == 1 && haskey(result,"scale") && abs(b-1) <= 0.01 || break
        more = prep_more_starts(prep_coverage(infos, videos, anchors, a, b; video_durations=[v["decoded_audio_duration_s"] for v in videos],
            window_s=anchor_window_s); window_s=anchor_window_s)
        isempty(more) && break
        append!(starts, more)
    end
    result["refinement_history"] = history
    if haskey(result,"scale")
        span = max(result["anchor_max_time_s"]-result["anchor_min_time_s"],1.0)
        e = max(abs(result["scale"]-applied), 2*(result["max_residual_s"]+1/48000)/span)
        result["clock_scale_uncertainty"] = e; result["template_scale_bias_bound_s"] = anchor_window_s*e/2
    end
    result["segment_diagnostics"] = prep_sync_diagnostics(anchors)
    result["status"] == "valid" && result["segment_diagnostics"]["coherent_segment_mismatch"] && (result["status"] = "coherent_segment_mismatch")
    result["coarse_anchors"] = coarse; result["method"] = "multi-window normalized waveform correlation, robust affine recorder-to-camera fit"
    result["camera_rate_hz"] = 48000; result["recorder_sync_physical_channel"] = recorder_channel
    result
end

"""Recorder waveform source for `pg_synchronize`: one channel of the whole take decoded once
(Float32), resampled exactly per window like `_prep_recorder_segment`."""
function pg_recorder_segments(infos, channel; ffmpeg=pg_ffmpeg())
    fs = infos[1]["fs"]
    x = if all(q->q["reader"]=="wav_pcm", infos)
        reduce(vcat, [Float32.(prep_read_selected(q["path"], q; channels=[channel])[:,1]) for q in infos])
    else
        reduce(vcat, [vec(pg_decode_audio(q, [channel]; ffmpeg=ffmpeg)) for q in infos])
    end
    function segment(t, dur, target_fs)
        lo = clamp(round(Int,t*fs), 0, length(x)); hi = clamp(lo+round(Int,dur*fs), 0, length(x))
        hi > lo || return Float64[]
        target_fs == fs && return Float64.(x[lo+1:hi])
        prep_resample_exact(Float64.(x[lo+1:hi]), target_fs, fs)
    end
    segment
end

_pg_bases(videos) = (b = zeros(length(videos)); t = 0.0; for (i,v) in enumerate(videos); b[i] = t; t += Float64(v["audio_duration_s"]); end; b)

function _pg_manual_sync(method, pairs, infos, videos; uncertainty_s, assumed_drift_ppm, extra=Dict{String,Any}())
    bases = _pg_bases(videos)
    tr = [p[1] for p in pairs]; tv = [p[2] for p in pairs]
    span = isempty(tr) ? 0.0 : maximum(tr)-minimum(tr)
    if length(pairs) >= 2 && span >= 10.0
        b = sum((tr.-mean(tr)).*(tv.-mean(tv)))/sum(abs2,tr.-mean(tr)); a = mean(tv)-b*mean(tr)
    else
        b = 1.0; a = mean(tv .- tr)
    end
    res = tv .- (a .+ b .* tr)
    maxres = max(maximum(abs, res; init=0.0), uncertainty_s)
    scale_unc = length(pairs) >= 2 && span >= 10.0 ? max(2maxres/span, 1e-6) : assumed_drift_ppm*1e-6
    rec_total = sum(q["duration_s"] for q in infos)
    vlo = a; vhi = a + b*rec_total
    chapters = Any[]
    for (i,v) in enumerate(videos)
        overlap = min(vhi, bases[i]+v["audio_duration_s"]) - max(vlo, bases[i])
        push!(chapters, Dict("video_file"=>v["path"],"inlier_anchors"=>count(t->bases[i] <= t < bases[i]+v["audio_duration_s"], tv),
            "recorder_overlap_s"=>overlap,"audio_duration_s"=>v["audio_duration_s"],"coverage"=>overlap > 0 ? "covered" : "no_recorder_overlap"))
    end
    status = abs(b-1)*1e6 > 2000 ? "drift_or_residual_failed" : any(c->c["coverage"]=="covered", chapters) ? "valid" : "no_covered_chapter"
    out = Dict{String,Any}("method_id"=>method,"status"=>status,"offset_s"=>a,"scale"=>b,"drift_ppm"=>(b-1)*1e6,
        "max_residual_s"=>maxres,"rms_residual_s"=>sqrt(mean(abs2, vcat(res, [uncertainty_s]))),
        "anchor_min_time_s"=>isempty(tr) ? 0.0 : minimum(tr),"anchor_max_time_s"=>isempty(tr) ? 0.0 : maximum(tr),
        "clock_scale_uncertainty"=>scale_unc,"template_scale_bias_bound_s"=>0.0,"chapters"=>chapters,
        "chapter_bases"=>[Dict("video_file"=>v["path"],"stored_start_s"=>bases[i],"exact_start_s"=>bases[i],
            "declared_audio_duration_s"=>v["audio_duration_s"]) for (i,v) in enumerate(videos)],
        "uncertainty_model"=>"max(|fit residual|, $(uncertainty_s) s) + distance outside the marked span x clock-scale uncertainty ($(round(scale_unc*1e6; digits=1)) ppm)",
        "global_video_timeline"=>"chapters placed end to end by their timeline durations (camera audio, else video duration)",
        "convention"=>"t_video_global = scale * t_recorder + offset_s","n_anchors"=>length(pairs))
    merge!(out, extra)
    status == "no_covered_chapter" && (out["message"] = "With this sync the recording does not overlap any video. Check the marked times or the sign of the offset (video time = recorder time + offset).")
    out
end

"""Sync from marked events (clap or flash, marked once in the UI). `marks` = [{t_video_s,
t_rec_s, video_file?}]: `t_video_s` is the time inside `video_file` (or on the session's
global video timeline when absent), `t_rec_s` the time on the recorder take. One mark gives
an offset (drift assumed ≤ `assumed_drift_ppm`); marks ≥ 10 s apart also fit the drift."""
function pg_sync_from_marks(marks, infos, videos; uncertainty_s=nothing, assumed_drift_ppm=100.0)
    isempty(marks) && throw(PGRefusal("no_marks","No sync mark was given."))
    bases = _pg_bases(videos); idx = Dict(v["path"]=>i for (i,v) in enumerate(videos))
    pairs = Tuple{Float64,Float64}[]
    for m in marks
        tv = Float64(m["t_video_s"]); vf = get(m,"video_file",nothing)
        if vf !== nothing
            haskey(idx, abspath(vf)) || throw(PGRefusal("mark_video","A sync mark names a video ($(basename(vf))) that is not part of this session."))
            tv += bases[idx[abspath(vf)]]
        end
        push!(pairs, (Float64(m["t_rec_s"]), tv))
    end
    fps = something(get(videos[1],"fps",nothing), 30.0)
    _pg_manual_sync("marked_event", pairs, infos, videos; uncertainty_s=something(uncertainty_s, 1/fps),
        assumed_drift_ppm=assumed_drift_ppm, extra=Dict{String,Any}("marks"=>marks,
        "method"=>"user-marked sync event(s); mark uncertainty one video frame unless given"))
end

"""Sync from a user-entered offset (t_video_global = t_recorder + offset_s)."""
function pg_sync_from_offset(offset_s, infos, videos; uncertainty_s=0.02, assumed_drift_ppm=100.0)
    _pg_manual_sync("offset", [(0.0, Float64(offset_s))], infos, videos; uncertainty_s=uncertainty_s,
        assumed_drift_ppm=assumed_drift_ppm, extra=Dict{String,Any}("entered_offset_s"=>Float64(offset_s),
        "method"=>"user-entered offset; drift unknown (assumed ≤ $(assumed_drift_ppm) ppm)"))
end

"""Event-time uncertainty for a sync of any method (prep_sync_uncertainty for camera audio)."""
function pg_sync_uncertainty(sync, t)
    get(sync,"method_id","camera_audio") == "camera_audio" && return prep_sync_uncertainty(sync, t)
    outside = max(sync["anchor_min_time_s"]-t, t-sync["anchor_max_time_s"], 0.0)
    sync["max_residual_s"] + outside*sync["clock_scale_uncertainty"]
end

const PG_NEXT_TIME_SYNC = "Next time: clap once, clearly, in view of the camera and close to the recorder at the start (and again at the end) of every recording, with the camera microphone uncovered."

"""Choose and run the sync: camera audio when every chapter has sound, else (or when it fails)
the marked event(s), else the entered offset. Returns the sync Dict; its status is
`needs_sync` (with a plain `message`) when nothing worked."""
function pg_sync_session(infos, videos, sync_spec; ffmpeg=pg_ffmpeg(), sync_min_score=0.08, sync_min_ambiguity=1.15,
        sync_residual_limit_s=0.015, assumed_drift_ppm=100.0)
    spec = Dict{String,Any}(something(sync_spec, Dict()))
    only = get(spec,"only",nothing)
    allowed(m) = only === nothing || only == m
    attempts = Any[]
    ch = Int(get(spec,"recorder_channel",1))
    if allowed("camera_audio") && all(v->v["has_audio"], videos)
        vs = [Dict{String,Any}(v) for v in videos]
        approx = if all(q->q["reader"]=="wav_pcm", infos) && ch == 1
            prep_synchronize(infos, vs; ffmpeg=ffmpeg, sync_min_score=sync_min_score, sync_min_ambiguity=sync_min_ambiguity,
                sync_residual_limit_s=sync_residual_limit_s)
        else
            pg_synchronize(infos, vs, pg_recorder_segments(infos, ch; ffmpeg=ffmpeg); ffmpeg=ffmpeg, sync_min_score=sync_min_score,
                sync_min_ambiguity=sync_min_ambiguity, sync_residual_limit_s=sync_residual_limit_s, recorder_channel=ch)
        end
        exact = p2_exact_sync(approx, infos, vs; residual_limit_s=sync_residual_limit_s)
        exact["method_id"] = "camera_audio"; exact["approximate"] = approx
        exact["status"] == "valid" && return exact, attempts
        push!(attempts, Dict("method"=>"camera_audio","status"=>exact["status"],"result"=>exact))
    elseif allowed("camera_audio")
        push!(attempts, Dict("method"=>"camera_audio","status"=>"no_camera_audio",
            "videos_without_audio"=>[basename(v["path"]) for v in videos if !v["has_audio"]]))
    end
    marks = get(spec,"events",nothing)
    if allowed("marked_event") && marks !== nothing && !isempty(marks)
        s = pg_sync_from_marks(marks, infos, videos; uncertainty_s=get(spec,"mark_uncertainty_s",nothing), assumed_drift_ppm=assumed_drift_ppm)
        s["status"] == "valid" && return s, attempts
        push!(attempts, Dict("method"=>"marked_event","status"=>s["status"],"result"=>s))
    end
    off = get(spec,"offset_s",nothing)
    if allowed("offset") && off !== nothing
        s = pg_sync_from_offset(off, infos, videos; uncertainty_s=Float64(get(spec,"offset_uncertainty_s",0.02)), assumed_drift_ppm=assumed_drift_ppm)
        s["status"] == "valid" && return s, attempts
        push!(attempts, Dict("method"=>"offset","status"=>s["status"],"result"=>s))
    end
    noaudio = any(a->a["status"]=="no_camera_audio", attempts)
    msg = noaudio ?
        "The videos have no sound track, so the recorder and the camera cannot be lined up automatically. In the app, mark one clap (or a light flash) in the video and in the recording, or type the time offset, then run this step again. " :
        "The camera's sound could not be matched to the recorder's sound, so the recorder and the camera cannot be lined up automatically. In the app, mark one clap (or a light flash) in the video and in the recording, or type the time offset, then run this step again. "
    any(a->a["method"] in ("marked_event","offset"), attempts) && (msg = "The sync you gave does not line the recorder up with the videos ($(join([a["status"] for a in attempts if a["method"] != "camera_audio"], ", "))). Check the marked times or the offset, then run this step again. ")
    Dict{String,Any}("status"=>"needs_sync","method_id"=>nothing,"message"=>msg*PG_NEXT_TIME_SYNC,"attempts"=>attempts), attempts
end

# ------------------------------------------------------------------------------------------
# Event → frame mapping for any sync method

function pg_map_stage(dir, events, videos, sync, inputs, device; video_lag_s=0.0)
    # T29 v4: the picture lags the camera's own sound by the rig's camera.video_lag_s, so a click heard at camera-audio
    # time t is SEEN in the frame shown at t + video_lag_s (video_global_time_s is that picture time; 0 = as before)
    frames = _prep_table(PREPARE_FRAME_COLUMNS)
    if sync["status"] != "valid"
        events.sync_status .= (occursin("inconsistent",sync["status"]) || occursin("coherent",sync["status"])) ? "ambiguous" : "sync_failed"
        return frames
    end
    vs = _p2_exact_videos(videos, sync)
    coverage = Dict(c["video_file"]=>c["coverage"] for c in sync["chapters"])
    framekeys = Dict{Tuple{String,Int},String}()
    for i in 1:nrow(events)
        t = pg_video_time_2(sync, events.recording_time_s[i])     # T29: the piece of a per-recording sync, else the one affine
        video_lag_s == 0 || (t += video_lag_s)
        hit = prep_match_frame(vs, t)
        isnothing(hit) && (events.sync_status[i] = "outside_video"; continue)
        v = hit.video
        startswith(coverage[v["path"]], "covered") || (events.sync_status[i] = "uncovered_chapter"; continue)
        id = get!(framekeys, (v["path"],hit.index)) do
            vidsha = only(q["sha256"] for q in inputs if q["path"]==v["path"])
            fid = "$(device)-$(vidsha[1:12])-f$(hit.index)"
            push!(frames, (fid, v["path"], hit.index, hit.pts, hit.global_pts, joinpath(dir,"frames",fid*".png"), v["width"], v["height"]))
            fid
        end
        events.video_file[i] = v["path"]; events.video_time_s[i] = hit.localtime; events.video_global_time_s[i] = t
        events.frame_index[i] = hit.index; events.frame_pts_s[i] = hit.pts; events.frame_id[i] = id
        events.image_path[i] = joinpath(dir,"frames",id*".png"); events.width[i] = v["width"]; events.height[i] = v["height"]
        err = pg_sync_uncertainty_2(sync, events.recording_time_s[i])
        events.sync_error_s[i] = err; events.sync_status[i] = prep_frame_ambiguous(vs, t, err) ? "ambiguous" : "mapped"
    end
    frames
end

"""
    pg_video_lag_2(rig) -> (; video_lag_s, declared, record)

T29 v4: the rig's camera.video_lag_s (picture time minus camera-audio time, s), its sd and source; 0 and
`declared=false` when the rig does not give it. `record` is what session.json and the profile store.
"""
function pg_video_lag_2(rig)
    cam = rig === nothing ? Dict() : get(rig, "camera", Dict())
    v = get(cam, "video_lag_s", nothing)
    v === nothing && return (video_lag_s=0.0, declared=false, record=nothing)
    rec = Dict{String,Any}("video_lag_s" => Float64(v), "video_lag_sd_s" => get(cam, "video_lag_sd_s", nothing),
        "source" => get(cam, "video_lag_source", nothing), "definition" => "picture time minus camera-audio time (s); rig camera.video_lag_s")
    return (video_lag_s=Float64(v), declared=true, record=rec)
end

# ------------------------------------------------------------------------------------------
# Rough (uncalibrated) positions for the pre-check

"""Unit direction from the array to the source for reference-relative delays (samples), by
T20's array model (`rig_array` + `delays_to_direction`, contract §5.2). Returns (u, status,
residual_s)."""
function pg_direction(model, delays_samples; fs, c)
    r = delays_to_direction(model, Float64.(delays_samples); c=c, fs=fs, units="samples")
    (u=r.u, status=r.status, residual_s=r.residual_s)
end

_pg_rotx(a) = [1 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
_pg_roty(a) = [cos(a) 0 sin(a); 0 1 0; -sin(a) 0 cos(a)]
_pg_rotz(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]

"""Array→camera rotation for rough positions: a profile's `rotation_array_to_camera` (prior
profile path or Dict), else rig.mount.rotation_prior_euler_xyz_rad as Rz*Ry*Rx, else identity."""
function pg_rotation_prior(rig; rotation_prior=nothing)
    if rotation_prior !== nothing
        p = rotation_prior isa AbstractString ? read_json(rotation_prior) : rotation_prior
        R = get(p,"rotation_array_to_camera",nothing)
        R === nothing || return (R=_pf_matrix(R), source="profile $(rotation_prior isa AbstractString ? basename(rotation_prior) : "given")")
    end
    e = get(get(rig,"mount",Dict()),"rotation_prior_euler_xyz_rad",nothing)
    e === nothing && return (R=Matrix{Float64}(I,3,3), source="identity (array axes = camera axes)")
    e = Float64.(e)
    (R=_pg_rotz(e[3])*_pg_roty(e[2])*_pg_rotx(e[1]), source="rig mount prior Rz*Ry*Rx")
end

"""Nominal camera for rough positions: `lens_prior` (Dict with fx,fy,cx,cy, or a profile path
whose `camera` block is used) → pinhole; else a GoPro ZFOV → equidistant fisheye with that
diagonal field of view; else a pinhole with `nominal_hfov_deg`."""
function pg_nominal_camera(width, height; lens_prior=nothing, zfov_deg=nothing, nominal_hfov_deg=90.0)
    if lens_prior !== nothing
        p = lens_prior isa AbstractString ? read_json(lens_prior) : lens_prior
        c = haskey(p,"camera") ? p["camera"] : p
        sx = Float64(width)/Float64(get(p,"width",width)); sy = Float64(height)/Float64(get(p,"height",height))
        return (model="pinhole", fx=Float64(c["fx"])*sx, fy=Float64(c["fy"])*sy, cx=Float64(c["cx"])*sx, cy=Float64(c["cy"])*sy,
            width=width, height=height, source="lens prior $(lens_prior isa AbstractString ? basename(lens_prior) : "given") (pinhole part)")
    end
    if zfov_deg !== nothing && isfinite(Float64(zfov_deg))
        f = hypot(width,height)/2/deg2rad(Float64(zfov_deg)/2)
        return (model="equidistant", fx=f, fy=f, cx=(width-1)/2, cy=(height-1)/2, width=width, height=height,
            source="nominal: equidistant fisheye, diagonal field of view = GPMF ZFOV $(zfov_deg) deg")
    end
    f = (width/2)/tan(deg2rad(nominal_hfov_deg)/2)
    (model="pinhole", fx=f, fy=f, cx=(width-1)/2, cy=(height-1)/2, width=width, height=height,
        source="nominal: pinhole, horizontal field of view $(nominal_hfov_deg) deg (no lens information)")
end

"""
    pg_nominal_camera_2(width, height; lens_prior=nothing, zfov_deg=nothing, nominal_hfov_deg=90.0)

`pg_nominal_camera` that never stops a preparation over a lens prior (it only feeds rough positions):
- a checkerboard `intrinsics.json` (tools/checkerboard_intrinsics.py: `selection.selected_variant` +
  `variants_central_focal_px`) → pinhole with the selected model's central focal lengths and the image centre
  (not its `pinhole` block, a poor OpenCV fit), scaled to `width`x`height` from its `resolution`;
- a profile or {fx, fy, cx, cy} Dict → as `pg_nominal_camera`;
- anything unreadable → the GPMF ZFOV / nominal camera, with the reason in `source`.
"""
function pg_nominal_camera_2(width, height; lens_prior=nothing, zfov_deg=nothing, nominal_hfov_deg=90.0)
    lens_prior === nothing && return pg_nominal_camera(width, height; zfov_deg=zfov_deg, nominal_hfov_deg=nominal_hfov_deg)
    name = lens_prior isa AbstractString ? basename(lens_prior) : "given"
    try
        p = lens_prior isa AbstractString ? read_json(lens_prior) : lens_prior
        sel = get(p, "selection", nothing)
        if sel isa AbstractDict && haskey(sel, "variants_central_focal_px") && haskey(sel, "selected_variant")
            v = sel["selected_variant"]; f = sel["variants_central_focal_px"][v]
            res = get(p, "resolution", [width, height])
            rw, rh = res isa AbstractDict ? (res["width"], res["height"]) : (res[1], res[2])
            sx = Float64(width)/Float64(rw); sy = Float64(height)/Float64(rh)
            return (model="pinhole", fx=Float64(f["horizontal"])*sx, fy=Float64(f["vertical"])*sy, cx=(width-1)/2, cy=(height-1)/2,
                width=width, height=height, source="checkerboard intrinsics $(name): central focal length of the selected model $(v) (pinhole approximation, image centre)")
        end
        return pg_nominal_camera(width, height; lens_prior=p, zfov_deg=zfov_deg, nominal_hfov_deg=nominal_hfov_deg)
    catch err
        cam = pg_nominal_camera(width, height; zfov_deg=zfov_deg, nominal_hfov_deg=nominal_hfov_deg)
        why = first(sprint(showerror, err), 200)
        @warn "lens prior $(name) not usable for rough positions; using the nominal camera" why
        return merge(cam, (source=cam.source * " (lens prior $(name) not usable: $(why))",))
    end
end

"""Pixel (x right, y down, zero-origin) of a unit array-frame direction through `cam`."""
function pg_project(cam, R, u)
    all(isfinite, u) || return (x=NaN, y=NaN, status="nonfinite_tdoa")
    X = R*u
    if cam.model == "equidistant"
        θ = acos(clamp(X[3]/norm(X), -1.0, 1.0)); θ >= π/2 && return (x=NaN, y=NaN, status="behind_camera")
        ρ = hypot(X[1],X[2]); r = cam.fx*θ
        x = ρ > 0 ? cam.cx + r*X[1]/ρ : cam.cx; y = ρ > 0 ? cam.cy - r*X[2]/ρ : cam.cy
    else
        X[3] <= 0 && return (x=NaN, y=NaN, status="behind_camera")
        x = cam.cx + cam.fx*X[1]/X[3]; y = cam.cy - cam.fy*X[2]/X[3]
    end
    inside = -0.5 <= x <= cam.width-0.5 && -0.5 <= y <= cam.height-0.5
    (x=x, y=y, status=inside ? "ok" : "outside_image")
end

# T30b: search window (s) for the clock offset between two rigs' cameras in the cross-check. The chapter creation
# times are whole seconds from unsynchronised camera clocks: on 2026-12-03 they differed by 2.19 s, outside the
# former 2 s, and only 5% of the clicks matched (86% with this window; the 2026-11-25 offsets are unchanged).
const PG_CROSS_PRIOR_S_2 = 60.0
const PG_GATE_RULE = "gate_pass = rough_status ok AND single-rig quality (|GCC pair closure| < {closure} samples, non-finite fails (preregistration protocol 5; generic arrays: preregistration_generic_v1); arrays with redundancy (planar N >= 4, non-planar): also the delay-fit residual <= {residual} samples) AND, when another rig recorded the same session, heard by both rigs (cross-device match)"

"""The closure threshold of the pre-registered event gate (protocol 5: |closure| < 0.5 samples)."""
pg_gate_closure_samples() = try
    Float64(constrained_v2_protocol_v5()["event_gate"]["closure_threshold_samples"])
catch
    0.5
end

"""The rig's previous installed profile for rough pre-check positions: `select_profile_v2_1` with the rig id, the
first chapter's camera identity (camera_identity.json) and its recording date. Returns (profile, path, note), or
(nothing, nothing, why) when none applies. `previous_profile` may also be a path (used as given) or `false`."""
function pg_previous_profile(dir, rig; previous_profile=:auto, setting_id=nothing)
    previous_profile === false && return (nothing, nothing, "previous profile not requested")
    try
        if previous_profile isa AbstractString
            return (load_calibration_2_1(previous_profile), abspath(previous_profile), "given previous profile")
        end
        idents = read_json(joinpath(dir,"camera_identity.json"))
        ident = idents[1]; ci = get(ident,"camera_identity",nothing)
        ci === nothing && return (nothing, nothing, "no camera identity")
        ci = merge(Dict{String,Any}(string(k)=>v for (k,v) in ci), Dict{String,Any}("name"=>something(get(ci,"name",nothing), get(rig["camera"],"name",nothing))))   # T29/I06
        date = _v2_recording_date(ident["path"]; creation_time=get(ident,"creation_time",nothing))
        sel = select_profile_v2_1(; rig_id=rig["rig_id"], camera_identity=ci, recording_date=date, setting_id=setting_id)
        return (load_calibration_2_1(sel.path), sel.path, "installed profile selected for rig $(rig["rig_id"]) on $(date)")
    catch err
        return (nothing, nothing, "no installed profile applies: " * first(sprint(showerror, err), 300))
    end
end

"""Write `precheck_events.csv` + `precheck_session.json` (T22 contract) for a prepared
session directory. Rough positions: the rig's previous installed profile when one applies
(`pg_previous_profile`; T20's project_tdoas_2_1 with its lens and rotation), else the
uncalibrated direction through the nominal camera and the mount prior; `rough_source` says
which. Gate as PG_GATE_RULE (closure threshold of preregistration protocol 5 unless given);
screening from review_work/screening.csv."""
function pg_write_precheck(dir; rig, am, camera_info, session, setting_id=nothing, lens_prior=nothing, rotation_prior=nothing,
        nominal_hfov_deg=90.0, gate_closure_samples=nothing, gate_residual_samples=1.0, cross=nothing, cross_side=nothing,
        previous_profile=:auto, gate_closure_s=nothing)
    gate_closure_samples = Float64(something(gate_closure_samples, pg_gate_closure_samples()))
    prof, prof_path, prof_note = (lens_prior === nothing && rotation_prior === nothing) ?
        pg_previous_profile(dir, rig; previous_profile=previous_profile, setting_id=setting_id) :
        (nothing, nothing, "lens/rotation prior given")
    projector = nothing
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    videos = read_json(joinpath(dir,"videos.json"))
    fs = Float64(events.fs[1]); c = pg_sound_speed(rig)
    # T29 phase 2 (preregistration_generic_v3): the closure threshold given as a TIME (the driver passes it for generic
    # rigs as the session's gate_closure_s); in samples at this recording's rate
    gate_closure_s === nothing || (gate_closure_samples = Float64(gate_closure_s) * fs)
    rot = pg_rotation_prior(rig; rotation_prior=rotation_prior)
    zfov = get(camera_info,"zfov_deg",nothing)
    scr = Dict{String,Any}()
    sp = joinpath(dir,"review_work","screening.csv")
    if isfile(sp)
        for r in eachrow(CSV.read(sp, DataFrame; stringtype=String))
            scr[string(r.frame_id)] = r
        end
    end
    matched = nothing
    if cross !== nothing && isfile(get(cross,"matches_csv",""))
        m = CSV.read(cross["matches_csv"], DataFrame; stringtype=String)
        matched = Set(String.(cross_side == "a" ? m.event_id_a : m.event_id_b))
    end
    cams = Dict{String,Any}(); model = rig_array(rig)
    if prof !== nothing
        W0 = Int(videos[1]["width"]); H0 = Int(videos[1]["height"])
        if (Int(prof["width"]), Int(prof["height"])) == (W0, H0)
            projector = profile_projector(prof; c_m_s=c)
        else
            prof_note = "previous profile $(basename(prof_path)) is $(prof["width"])x$(prof["height"]), the videos are $(W0)x$(H0): not used"
        end
    end
    rows = NamedTuple[]
    for r in eachrow(events)
        d = [Float64(coalesce(r[Symbol("gcc_d$j")], NaN)) for j in 1:am.N]
        dir_ = pg_direction(model, d; fs=fs, c=c)
        mapped = !ismissing(r.frame_id)
        W = mapped ? Int(r.width) : Int(videos[1]["width"]); H = mapped ? Int(r.height) : Int(videos[1]["height"])
        cam = get!(cams, "$W×$H") do
            pg_nominal_camera_2(W, H; lens_prior=lens_prior, zfov_deg=zfov, nominal_hfov_deg=nominal_hfov_deg)
        end
        px = if projector !== nothing && (!mapped || (W, H) == (Int(prof["width"]), Int(prof["height"])))
            pr = project_tdoas_2_1(projector, d; fs=fs, units="samples")
            (x=pr.x, y=pr.y, status=pr.status)
        else
            dir_.status == "ok" ? pg_project(cam, rot.R, dir_.u) : (x=NaN, y=NaN, status=dir_.status)
        end
        # T29: the generic gate of preregistration_generic_v1 (GCC pair closure for every array; the delay misfit where
        # the array has redundancy). The D3 (N = 3) rule is unchanged: |triplet closure| < threshold.
        q = Float64(coalesce(r.gcc_closure_samples, NaN)); closure_ok = isfinite(q) && abs(q) < gate_closure_samples
        if am.N == 3 && am.planar
            single = closure_ok
        else
            res = dir_.status == "ok" ? dir_.residual_s*fs : Inf
            single = closure_ok && dir_.status == "ok" && res <= gate_residual_samples
        end
        gate = px.status == "ok" && single && (matched === nothing || String(r.event_id) in matched)
        s = mapped ? get(scr, String(r.frame_id), nothing) : nothing
        screening = s === nothing ? "unknown" : string(s.auto_absent_candidate) == "true" ? "absent_candidate" :
            (tryparse(Int, string(s.chapter_frames)) !== nothing && parse(Int, string(s.chapter_frames)) >= 5) ? "visible_candidate" : "unknown"
        level = Float64(r.peak_envelope)
        push!(rows, (event_id=String(r.event_id), video=mapped ? String(r.video_file) : "", frame=mapped ? Int(r.frame_index) : missing,
            t_s=mapped ? Float64(r.video_time_s) : missing, rough_x=px.x, rough_y=px.y, rough_status=px.status, gate_pass=gate,
            screening=screening, image=s !== nothing ? string(s.preview) : (mapped && isfile(String(r.image_path))) ? String(r.image_path) : "",
            level_db=level > 0 ? 20log10(level) : NaN, width=W, height=H,
            frame_id=mapped ? String(r.frame_id) : "", sync_status=String(r.sync_status), recording_time_s=Float64(r.recording_time_s),
            single_rig_ok=single, heard_by_other_rig=matched === nothing ? missing : String(r.event_id) in matched,
            direction_x=dir_.u[1], direction_y=dir_.u[2], direction_z=dir_.u[3]))
    end
    path = joinpath(dir,"precheck_events.csv"); _prep_atomic_csv(path, DataFrame(rows))
    cam1 = first(values(cams))
    rule = replace(PG_GATE_RULE, "{closure}"=>string(gate_closure_samples), "{residual}"=>string(gate_residual_samples))
    gate_closure_s === nothing || (rule *= "; closure threshold given as $(gate_closure_s) s (preregistration_generic_v3) = $(gate_closure_samples) samples at $(fs) Hz")
    sess = Dict{String,Any}("schema"=>"calibrate_rig/precheck_session/1","rig_id"=>rig["rig_id"],"setting_id"=>setting_id,
        "setting_label"=>(sid = setting_id; s = [x for x in get(rig["camera"],"settings",Any[]) if get(x,"id",nothing)==sid];
            isempty(s) ? setting_id : get(s[1],"label",setting_id)),
        "camera"=>get(rig["camera"],"name",nothing),"session"=>session,"width"=>cam1.width,"height"=>cam1.height,
        "rough_source"=>projector !== nothing ?
            "previous calibration profile $(prof_path) ($(prof_note); fit status $(get(prof,"fit_status","?"))); sound speed $(c) m/s" :
            "uncalibrated array direction ($(am.planar ? "planar, front hemisphere" : "non-planar")) through $(cam1.source); rotation: $(rot.source); sound speed $(c) m/s ($(prof_note))",
        "rough_profile"=>projector !== nothing ? Dict("path"=>prof_path,"sha256"=>sha256_file(prof_path),"note"=>prof_note) : nothing,
        "gate_rule"=>rule,"cross_device"=>cross === nothing ? nothing : Dict("summary"=>get(cross,"status",nothing),"n_matched"=>get(cross,"n_matched",nothing)),
        "events"=>length(rows),"mapped"=>count(r->r.video != "", rows),"gate_pass"=>count(r->r.gate_pass, rows),
        "created_utc"=>_p2_now())
    write_json(joinpath(dir,"precheck_session.json"), sess)
    sess
end

# ------------------------------------------------------------------------------------------
# Session driver

"""
    prepare_session_generic(spec; output_dir, mode="full", resume=true, ...) -> Dict (manifest)

Prepare ONE rig/session of any rig. `spec` keys: `rig` (Dict) or `rig_path`; `session` (label);
`audio` (recorder files of one take, in order; `wavs` accepted); `videos` (camera chapters in
order); optional `device` (event/frame id prefix; default rig_id), `setting_id`, `sync`
({only?, recorder_channel?, events?: [{t_video_s, t_rec_s, video_file?}], offset_s?,
offset_uncertainty_s?, mark_uncertainty_s?}; overrides rig.sync), `lens_prior`, `rotation_prior`.
`mode="light"`: detection, sync, event frames, screening and precheck_events.csv (no snippet
cache, no SRP, no split, no lens). `mode="full"`: the prepare_v2 layout. Refusals (plain
`message`) are returned as manifest status `refused` or `needs_sync`, not thrown.
"""
function prepare_session_generic(spec; output_dir, mode="full", kwargs...)
    # T28/I18: an output inside a recordings folder is refused before anything (even a refusal manifest) is written
    srcs = String[string(p) for k in (:audio, :wavs, :videos) for p in something(_pg_get(spec, k), String[])]
    assert_output_outside_sources_2(output_dir, srcs)
    try
        _prepare_session_generic(spec; output_dir=output_dir, mode=mode, kwargs...)
    catch e
        if e isa PGRefusal
            dir = abspath(output_dir); mkpath(dir)
            status = e.code == "needs_sync" ? "needs_sync" : "refused"
            m = Dict{String,Any}("schema"=>PG_SCHEMA,"status"=>status,"code"=>e.code,"message"=>e.message,"mode"=>mode,"completed_utc"=>_p2_now())
            write_json(joinpath(dir,"prepare_generic_manifest.json"), m)
            return m
        end
        log_failure("prepare_session_generic session=$(_pg_get(spec,:session)) output=$output_dir", e, catch_backtrace())
        rethrow()
    end
end

function _prepare_session_generic(spec; output_dir, mode="full", resume=true, verify=false, ffmpeg=pg_ffmpeg(),
        ffprobe=pg_ffprobe(), sync_min_score=0.08, sync_min_ambiguity=1.15, sync_residual_limit_s=0.015,
        assumed_drift_ppm=100.0, extract_frames=true, frame_tasks=6, lens=:auto, previews=true,
        nominal_hfov_deg=90.0, gate_closure_samples=nothing, gate_residual_samples=1.0, previous_profile=:auto)
    mode in ("light","full") || error("mode must be light or full")
    T0 = time()
    rigsrc = something(_pg_get(spec,:rig), _pg_get(spec,:rig_path), nothing)
    rigsrc === nothing && throw(PGRefusal("no_rig","No rig settings were given for this session. Pick or create the rig in the app first."))
    rig = pg_load_rig(rigsrc); am = pg_array(rig)
    am.collinear && throw(PGRefusal("collinear","All sensors lie on one line, so a direction cannot be found (it is only known up to a cone). Check the sensor positions, or use an array whose sensors are not in a line."))
    session = string(something(_pg_get(spec,:session), "session"))
    device = string(something(_pg_get(spec,:device), rig["rig_id"]))
    audio = abspath.(collect(String, something(_pg_get(spec,:audio), _pg_get(spec,:wavs), String[])))
    vids = abspath.(collect(String, something(_pg_get(spec,:videos), String[])))
    isempty(audio) && throw(PGRefusal("no_audio","No recorder files were given for session $session. Add the recorder's files for this session."))
    isempty(vids) && throw(PGRefusal("no_video","No videos were given for session $session. Add the camera's videos for this session."))
    dir = abspath(output_dir)
    assert_output_outside_sources_2(dir, vcat(audio, vids))   # T28/I18: refused before anything is created
    mkpath(dir); islink(dir) && error("Output directory must not be a symlink")
    for p in vcat(audio, vids)
        isfile(p) || throw(PGRefusal("missing_file","The file $p cannot be found. Check that the drive is connected."))
        startswith(dir*Base.Filesystem.path_separator, dirname(p)*Base.Filesystem.path_separator) && error("Output must be outside the read-only source folder")
    end
    mkpath(joinpath(dir,"stages"))
    write_json(joinpath(dir,"rig.json"), rig)
    cachefile = joinpath(dir,"stages","hash_cache.json"); cache = _p2_load_cache(cachefile)
    sources = Dict(name=>sha256_file(joinpath(@__DIR__,name)) for name in ("prepare_generic.jl","prepare_v2.jl","prepare.jl","srp_review.jl","support.jl"))
    environment = Dict("julia_version"=>string(VERSION),"DSP_version"=>string(Base.pkgversion(DSP)),
        "FFTW_version"=>string(Base.pkgversion(FFTW)),"Peaks_version"=>string(Base.pkgversion(Peaks)),"threads"=>Threads.nthreads(),
        "ffmpeg"=>ffmpeg,"ffmpeg_version"=>_pg_tool_version(ffmpeg),"ffprobe"=>ffprobe,"ffprobe_version"=>_pg_tool_version(ffprobe))
    timings = Dict{String,Any}()

    # 1. inputs: exact SHA-256 of every source
    r_inputs = _p2_stage(dir, "inputs", Dict("audio"=>audio,"videos"=>vids,"fingerprints"=>[collect(_p2_fingerprint(stat(p))) for p in vcat(audio,vids)]);
            resume=resume, verify=verify, cache=cache) do
        ids = [try p2_wav_ids(p) catch; Dict{String,Any}("path"=>p,"file_uid"=>nothing) end for p in audio]
        identities = asyncmap(p->p2_identity(p; cache=cache, verify=verify), vcat(audio,vids); ntasks=2)
        path = joinpath(dir,"inputs.json"); write_json(path, Dict("audio"=>ids,"identities"=>identities))
        Dict("identities"=>identities,"audio_ids"=>ids), [path]
    end
    write_json(cachefile, cache); timings["inputs_s"] = r_inputs["elapsed_s"]
    inputs = r_inputs["result"]["identities"]; ids = r_inputs["result"]["audio_ids"]

    infos = [pg_audio_info(p; ffprobe=ffprobe) for p in audio]
    fs = pg_check_take(infos, rig, am)
    src = pg_source_config(rig, fs); c_min = pg_c_min(rig)
    config = Dict("mode"=>mode,"device"=>device,"session"=>session,"rig_id"=>rig["rig_id"],"array"=>Dict("positions_m"=>[collect(r) for r in eachrow(am.P)],
        "channels"=>am.channels,"reference_index"=>am.ref,"planar"=>am.planar),"source"=>Dict("kind"=>src.kind,"lo_hz"=>src.lo,"hi_hz"=>src.hi,
        "ratio"=>src.ratio,"distance_samples"=>src.distance,"window"=>[first(src.window),last(src.window)],"context_samples"=>src.context),
        "c_min_m_s"=>c_min,"block_s"=>10.0,"margin_s"=>0.25,"readers"=>[q["reader"] for q in infos],
        "sync_min_score"=>sync_min_score,"sync_min_ambiguity"=>sync_min_ambiguity,"sync_residual_limit_s"=>sync_residual_limit_s)

    # 2. audio: detection + delays (+ snippets and SRP in full mode)
    r_audio = _p2_stage(dir, "audio", Dict("inputs"=>[q["sha256"] for q in inputs if q["path"] in audio],"config"=>config,
            "sources"=>sources,"environment"=>environment); resume=resume, verify=verify, cache=cache) do
        _pg_audio_stage(dir, infos, ids, am, src, device, session; mode=mode, c_min=c_min, ffmpeg=ffmpeg)
    end
    timings["audio_s"] = r_audio["elapsed_s"]
    for (q,f) in zip(infos, r_audio["result"]["files"])
        q["samples"] = f["samples"]; q["start_sample"] = f["start_sample"]; q["duration_s"] = f["samples"]/q["fs"]; q["reader"] = f["reader"]
    end

    # 3. video PTS and camera identity
    r_video = _p2_stage(dir, "video", Dict("inputs"=>[q["sha256"] for q in inputs if q["path"] in vids],"sources"=>sources,"environment"=>environment,
            "tool_sha256"=>sha256_file(_pg_media_tool())); resume=resume, verify=verify, cache=cache) do
        videos = asyncmap(p->pg_video_info(p; ffprobe=ffprobe), vids; ntasks=4)
        path = joinpath(dir,"videos.json"); write_json(path, videos)
        ident = joinpath(dir,"camera_identity.json")
        _pg_tool(_pg_media_tool(), "identify", "--rig", joinpath(dir,"rig.json"), "--out", ident, vids...; operation="media identity $session")
        Dict("chapters"=>length(videos),"with_audio"=>count(v->v["has_audio"], videos)), [path, ident]
    end
    timings["video_s"] = r_video["elapsed_s"]
    videos = [Dict{String,Any}(v) for v in read_json(joinpath(dir,"videos.json"))]
    for v in videos; v["pts"] = Float64.(v["pts"]); end
    idents = read_json(joinpath(dir,"camera_identity.json"))
    setting_id = _pg_get(spec,:setting_id)
    setting_note = nothing
    if setting_id === nothing
        sids = unique([get(get(r,"rig_match",Dict()),"setting_id",nothing) for r in idents])
        setting_id = length(sids)==1 ? sids[1] : nothing
        setting_id === nothing && (setting_note = something([get(get(r,"rig_match",Dict()),"message",nothing) for r in idents if get(get(r,"rig_match",Dict()),"message",nothing) !== nothing]..., "The videos of this session do not all match one rig setting; pick the setting by hand."))
    end
    gp = [get(something(get(r,"camera_identity",nothing),Dict()),"gpmf",nothing) for r in idents]
    has_gpmf = all(g->g !== nothing && get(g,"CASN",nothing) !== nothing, gp)
    camera_info = Dict{String,Any}("camera_key"=>unique([r["camera_key"] for r in idents]),
        "zfov_deg"=>has_gpmf ? (z = unique([g["ZFOV"] for g in gp]); length(z)==1 ? z[1] : nothing) : nothing,
        "eis_mode"=>unique([get(get(r,"stabilisation",Dict()),"eis_mode",nothing) for r in idents]),"gpmf"=>has_gpmf)

    # 4. sync (camera audio → marked event → offset)
    sync_spec = merge(Dict{String,Any}(get(rig,"sync",Dict())), Dict{String,Any}(something(_pg_get(spec,:sync), Dict())))
    haskey(sync_spec,"method") && !haskey(sync_spec,"only") && sync_spec["method"] != "camera_audio" && get(sync_spec,"force",false) && (sync_spec["only"] = sync_spec["method"])
    r_sync = _p2_stage(dir, "sync", Dict("audio_inputs"=>[q["sha256"] for q in inputs if q["path"] in audio],"video"=>_p2_receipt_ref(r_video),
            "config"=>config,"sync_spec"=>sync_spec,"sources"=>sources,"environment"=>environment); resume=resume, verify=verify, cache=cache) do
        vs = [Dict{String,Any}(v) for v in videos]
        sync, _ = pg_sync_session_2(infos, vs, sync_spec; rig=rig, ffmpeg=ffmpeg, sync_min_score=sync_min_score, sync_min_ambiguity=sync_min_ambiguity,
            sync_residual_limit_s=sync_residual_limit_s, assumed_drift_ppm=assumed_drift_ppm)
        sync["recorder_timeline"] = Dict("files"=>[Dict("path"=>q["path"],"start_sample"=>q["start_sample"],"samples"=>q["samples"],
            "fs"=>q["fs"],"reader"=>q["reader"]) for q in infos],"definition"=>"sample-concatenated recorder files in the given order")
        sync["convention"] = "t_video_global = scale * t_recorder + offset_s"; sync["inputs"] = inputs
        p2 = joinpath(dir,"sync_affine.json"); p3 = joinpath(dir,"synchronization.json")
        write_json(p2, sync); write_json(p3, sync)
        Dict("status"=>sync["status"],"method"=>sync["method_id"]), [p2,p3]
    end
    timings["sync_s"] = r_sync["elapsed_s"]
    sync = read_json(joinpath(dir,"sync_affine.json"))
    if sync["status"] == "needs_sync"
        m = Dict{String,Any}("schema"=>PG_SCHEMA,"status"=>"needs_sync","code"=>"needs_sync","message"=>sync["message"],"mode"=>mode,
            "sync_attempts"=>[Dict("method"=>a["method"],"status"=>a["status"]) for a in sync["attempts"]],
            "event_count"=>r_audio["result"]["event_count"],"completed_utc"=>_p2_now(),"elapsed_s"=>time()-T0)
        write_json(joinpath(dir,"prepare_generic_manifest.json"), m)
        return m
    end

    # 5. event→frame mapping
    lag = pg_video_lag_2(rig)
    mapkey = Dict{String,Any}("audio"=>_p2_receipt_ref(r_audio),"sync"=>_p2_receipt_ref(r_sync),"video"=>_p2_receipt_ref(r_video),"sources"=>sources)
    lag.video_lag_s == 0 || (mapkey["video_lag_s"] = lag.video_lag_s)          # T29 v4 (no key when 0: receipts unchanged)
    r_map = _p2_stage(dir, "map", mapkey; resume=resume, verify=verify, cache=cache) do
        events = CSV.read(joinpath(dir,"events_audio.csv"), DataFrame; stringtype=String)
        events = DataFrame([c => Vector{Any}(events[!,c]) for c in names(events)])
        frames = pg_map_stage(dir, events, videos, sync, inputs, device; video_lag_s=lag.video_lag_s)
        q = joinpath(dir,"events.csv"); f = joinpath(dir,"frames.csv")
        _prep_atomic_csv(q, events); _prep_atomic_csv(f, frames)
        Dict("mapped"=>count(==("mapped"),events.sync_status),"status_counts"=>Dict(s=>count(==(s),events.sync_status) for s in unique(events.sync_status)),
            "frames"=>nrow(frames)), [q,f]
    end
    timings["map_s"] = r_map["elapsed_s"]
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    frames = CSV.read(joinpath(dir,"frames.csv"), DataFrame; stringtype=String)

    # 6. split (full mode; label-free, fixed before sealing)
    split = mode == "full" ? p2_write_split(dir, events) : nothing

    # 7. lens identity/orientation (GoPro GPMF only; full mode)
    uselens = mode == "full" && (lens === :auto ? has_gpmf : lens === true)
    if uselens
        r_lens = _p2_stage(dir, "lens", Dict("videos"=>[q["sha256"] for q in inputs if q["path"] in vids],
                "tool_sha256"=>sha256_file(_p2_session_tool()),"gpmf_sha256"=>sha256_file(joinpath(_p2_repo_root(),"tools","gpmf_lens_info.py")));
                resume=resume, verify=verify, cache=cache) do
            out = joinpath(dir,"lens_chapters.json"); odir = joinpath(dir,"orientation")
            res = _pg_tool(_p2_session_tool(), "lens", "--out", out, "--orientation-dir", odir, vids...; operation="lens/orientation $device $session")
            res, vcat([out], [joinpath(odir, splitext(basename(v))[1]*"_orientation.csv") for v in vids if isfile(joinpath(odir, splitext(basename(v))[1]*"_orientation.csv"))])
        end
        r_iori = _p2_stage(dir, "iori", Dict("map"=>_p2_receipt_ref(r_map),"lens"=>_p2_receipt_ref(r_lens),
                "tool_sha256"=>sha256_file(_p2_session_tool())); resume=resume, verify=verify, cache=cache) do
            out = joinpath(dir,"event_iori.csv")
            res = _pg_tool(_p2_session_tool(), "iori", "--events", joinpath(dir,"events.csv"), "--orientation-dir", joinpath(dir,"orientation"), "--out", out;
                operation="event IORI $device $session")
            res, [out]
        end
        timings["lens_s"] = r_lens["elapsed_s"] + r_iori["elapsed_s"]
    end

    # 8. event frames, previews and visual screening
    did_frames = extract_frames && nrow(frames) > 0
    if did_frames
        r_frames = _p2_stage(dir, "frames", Dict("map"=>_p2_receipt_ref(r_map),"sources"=>sources); resume=resume, verify=verify, cache=cache) do
            r = p2_extract_frames(frames; ffmpeg=ffmpeg, ntasks=frame_tasks)
            Dict("extracted"=>r.extracted,"frames"=>nrow(frames),"groups"=>r.groups,"retried_groups"=>r.retried_groups,
                "max_attempts"=>r.max_attempts), String.(frames.image_path)
        end
        timings["frames_s"] = r_frames["elapsed_s"]
        if previews
            r_prev = _p2_stage(dir, "previews", Dict("frames"=>_p2_receipt_ref(r_frames),"tool_sha256"=>sha256_file(_p2_session_tool()));
                    resume=resume, verify=verify, cache=cache) do
                res = _pg_tool(_p2_session_tool(), "previews", dir; operation="previews/screening $device $session")
                res, [joinpath(dir,"review_work","screening.csv")]
            end
            timings["previews_s"] = r_prev["elapsed_s"]
        end
    end
    write_json(cachefile, cache)

    # 9. pre-check table (light mode; full mode writes it too, it is cheap)
    pre = pg_write_precheck(dir; rig=rig, am=am, camera_info=camera_info, session=session, setting_id=setting_id,
        lens_prior=_pg_get(spec,:lens_prior), rotation_prior=_pg_get(spec,:rotation_prior), nominal_hfov_deg=nominal_hfov_deg,
        gate_closure_samples=gate_closure_samples, gate_residual_samples=gate_residual_samples,
        previous_profile=something(_pg_get(spec,:previous_profile), previous_profile), gate_closure_s=_pg_get(spec,:gate_closure_s))

    # 10. session.json, prepare_metadata.json, manifest
    lensinfo = uselens ? read_json(joinpath(dir,"lens_chapters.json")) : Dict{String,Any}()
    chapters = get(lensinfo,"chapters",Any[])
    single(key) = (v = unique([get(c,key,nothing) for c in chapters]); length(v)==1 ? v[1] : v)
    sessionjson = Dict{String,Any}("schema"=>"clicker-session-v2","generic_schema"=>PG_SCHEMA,"mode"=>mode,"device"=>device,"session"=>session,
        "rig_id"=>rig["rig_id"],"rig_sha256"=>sha256_file(joinpath(dir,"rig.json")),"setting_id"=>setting_id,"setting_note"=>setting_note,
        "camera_identity"=>[get(r,"camera_identity",nothing) for r in idents],"camera_key"=>camera_info["camera_key"],
        "stabilisation_source"=>unique([string(get(get(r,"stabilisation",Dict()),"source","unknown")) for r in idents]),   # T29/I05
        "eis_mode"=>uselens ? single("EISA") : (length(camera_info["eis_mode"])==1 ? camera_info["eis_mode"][1] : camera_info["eis_mode"]),
        "zfov_deg"=>uselens ? single("ZFOV") : camera_info["zfov_deg"],"lens_mode"=>uselens ? single("VFOV") : nothing,
        "CASN"=>uselens ? single("CASN") : nothing,"chapters"=>chapters,
        "array"=>config["array"],"source"=>config["source"],"sample_rate_hz"=>fs,
        "sync_model"=>Dict("path"=>joinpath(dir,"sync_affine.json"),"sha256"=>sha256_file(joinpath(dir,"sync_affine.json")),
            "method"=>sync["method_id"],"status"=>sync["status"],"scale"=>get(sync,"scale",nothing),"offset_s"=>get(sync,"offset_s",nothing),
            "drift_ppm"=>get(sync,"drift_ppm",nothing)),
        "iori"=>uselens ? Dict("path"=>joinpath(dir,"event_iori.csv"),"sha256"=>sha256_file(joinpath(dir,"event_iori.csv")),
            "orientation_dir"=>joinpath(dir,"orientation")) : nothing,
        "split"=>split === nothing ? nothing : Dict("path"=>joinpath(dir,"split.json"),"sha256"=>sha256_file(joinpath(dir,"split.json")),
            "rule_sha256"=>split["rule_sha256"],"created_utc"=>split["created_utc"]),
        "recording_date"=>(c = get(videos[1],"creation_time",nothing); c isa AbstractString && length(c) >= 10 ? c[1:10] : nothing),
        "recorder_files"=>ids,"inputs"=>inputs,"timings_s"=>timings)
    lag.declared && (sessionjson["video_lag"] = lag.record)       # T29 v4: the lag the frames were chosen with
    write_json(joinpath(dir,"session.json"), sessionjson)
    meta = Dict("audio_files"=>infos,"detector"=>r_audio["result"]["detector"],"videos"=>videos,
        "time_origin"=>"zero; recorder files sample-concatenated in the given order",
        "tdoa_units"=>"recorder samples; positive=later; relative to the reference sensor (index $(am.ref) in sensor order)",
        "snippet_cache_encoding"=>mode == "full" ? "Float64 little-endian, column-major (samples x $(am.N)), zero-origin byte offsets; local zero-phase filtering with $(src.context)-sample context on the concatenated take; no header" : nothing,
        "image_coordinates"=>"original video pixels, zero-origin x right y down","preparation"=>PG_SCHEMA)
    write_json(joinpath(dir,"prepare_metadata.json"), meta)
    outs = [joinpath(dir,n) for n in ("events.csv","frames.csv","rejected_candidates.csv","synchronization.json","prepare_metadata.json",
        "sync_affine.json","event_estimates_v2.csv","session.json","precheck_events.csv","precheck_session.json")]
    mode == "full" && append!(outs, [joinpath(dir,"event_snippets.f64"), joinpath(dir,"split.json")])
    did_frames && append!(outs, String.(frames.image_path))
    for q in inputs
        _p2_fingerprint(stat(q["path"])) == (q["bytes"],q["mtime"],q["ctime"],q["inode"]) || error("Input changed during preparation: $(q["path"])")
    end
    inventory = asyncmap(p->p2_identity(p; cache=cache, io_lock=false), outs; ntasks=8)
    write_json(cachefile, cache)
    status = sync["status"] != "valid" ? "sync_failed" : mode == "light" ? "light_complete" : did_frames ? "complete" : "bounded_or_unmapped"
    message = status == "sync_failed" ? "The recorder and the camera could not be lined up ($(sync["status"])). " * PG_NEXT_TIME_SYNC :
        count(==("mapped"), events.sync_status) == 0 ? "No sound event falls inside a video. Check that the recorder files and the videos are from the same session." : nothing
    manifest = Dict{String,Any}("status"=>status,"schema"=>PREPARE2_SCHEMA,"generic_schema"=>PG_SCHEMA,"mode"=>mode,"message"=>message,
        "request"=>Dict("inputs"=>inputs,"config"=>config,"environment"=>environment,"sources"=>sources),
        "completed_utc"=>_p2_now(),"events_csv"=>joinpath(dir,"events.csv"),"frames_csv"=>joinpath(dir,"frames.csv"),
        "precheck_events_csv"=>joinpath(dir,"precheck_events.csv"),"event_count"=>nrow(events),"frame_count"=>nrow(frames),
        "mapped_count"=>count(==("mapped"),events.sync_status),"gate_pass_count"=>pre["gate_pass"],"sync_status"=>sync["status"],
        "sync_method"=>sync["method_id"],"setting_id"=>setting_id,"setting_note"=>setting_note,
        "snippet_cache"=>get(r_audio["result"],"snippet_cache",nothing),"outputs"=>inventory,
        "elapsed_s"=>time()-T0,"timings_s"=>timings)
    write_json(joinpath(dir,"prepare_manifest.json"), manifest)
    write_json(joinpath(dir,"prepare_generic_manifest.json"), manifest)
    manifest
end

"""The repo's Python: CLICKER_V2_PYTHON, else .venv (bin/python or Scripts/python.exe), else PATH."""
function _pg_python()
    p = get(ENV,"CLICKER_V2_PYTHON",""); isempty(p) || return p
    for q in (joinpath(_p2_repo_root(),".venv","bin","python"), joinpath(_p2_repo_root(),".venv","Scripts","python.exe"))
        isfile(q) && return q
    end
    q = something(Sys.which("python3"), Sys.which("python"), nothing)
    q === nothing && throw(PGRefusal("missing_python","Python 3 is not installed (or the project's .venv is missing). Install Python 3 and the project's environment, then try again."))
    q
end

function _pg_tool(tool, args...; operation)
    py = _pg_python()
    JSON.parse(String(run_logged(Cmd([py, "-I", tool, string.(args)...]); operation=operation, capture=true)))
end

"""Prepare several sessions (any rigs); sessions sharing a `session` label and recorded by two
rigs are cross-checked (p2_cross_device_match), and their pre-check gates then also require
"heard by both rigs". `specs[i]["session_dir"]` (or output_root/<session>/<device>) is the
output. Returns Dict label => manifest."""
function prepare_sessions_generic(specs; output_root=nothing, cross_check=true, mode="full", kwargs...)
    results = Dict{String,Any}(); dirs = Dict{String,Vector{Tuple{String,Any}}}()
    for spec in specs
        ses = string(something(_pg_get(spec,:session),"session"))
        rig = pg_load_rig(something(_pg_get(spec,:rig), _pg_get(spec,:rig_path)))
        dev = string(something(_pg_get(spec,:device), rig["rig_id"]))
        out = something(_pg_get(spec,:session_dir), output_root === nothing ? nothing : joinpath(output_root, ses, dev))
        out === nothing && error("session_dir or output_root is required")
        m = prepare_session_generic(spec; output_dir=out, mode=string(something(_pg_get(spec,:mode), mode)), kwargs...)
        results["$ses/$dev"] = m
        get(m,"status","") in ("complete","light_complete","bounded_or_unmapped") && push!(get!(dirs, ses, Tuple{String,Any}[]), (abspath(out), spec))
    end
    if cross_check
        for (ses, ds) in dirs
            length(ds) == 2 || continue
            # T30c: side a = the alphabetically first rig folder (gopro_d3_A), whatever the spec order: the D3 gate reads
            # A's matches from event_id_a and B's from event_id_b
            (a, sa), (b, sb) = sort(ds; by=d -> basename(d[1]))
            cross = try
                p2_cross_device_match(a, b; out_dir=dirname(a) == dirname(b) ? dirname(a) : a, prior_s=PG_CROSS_PRIOR_S_2)
            catch e
                Dict{String,Any}("status"=>"unavailable","reason"=>sprint(showerror, e)[1:min(end,300)])
            end
            results["$ses/cross"] = cross
            get(cross,"status","") == "matched" || continue
            for (d, spec, side) in ((a, sa, "a"), (b, sb, "b"))
                s = read_json(joinpath(d,"session.json")); rig = read_json(joinpath(d,"rig.json")); am = pg_array(rig)
                ci = Dict{String,Any}("zfov_deg"=>s["zfov_deg"] isa Number ? s["zfov_deg"] : nothing)
                pg_write_precheck(d; rig=rig, am=am, camera_info=ci, session=ses, setting_id=s["setting_id"],
                    lens_prior=_pg_get(spec,:lens_prior), rotation_prior=_pg_get(spec,:rotation_prior),
                    cross=cross, cross_side=side, previous_profile=something(_pg_get(spec,:previous_profile), :auto),
                    gate_closure_s=_pg_get(spec,:gate_closure_s),
                    (k=>v for (k,v) in kwargs if k in (:nominal_hfov_deg,:gate_closure_samples,:gate_residual_samples))...)
            end
        end
    end
    results
end

"""`estimator_review.csv` after sealing, for any array: the exact p2_write_estimator_review
for 3-sensor sessions; otherwise minmax2 and GCC rows with d1..dN (no SRP)."""
function pg_write_estimator_review(dir)
    dir = abspath(dir)
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    N = count(c->occursin(r"^gcc_d\d+$", c), names(events))
    N == 3 && return p2_write_estimator_review(dir)
    complete = joinpath(dir,"annotations.complete.json"); isfile(complete) || error("Seal annotations first: $complete")
    split = read_json(joinpath(dir,"split.json"))
    split["events_sha256"] == sha256_file(joinpath(dir,"events.csv")) || error("split.json does not bind the current events.csv")
    assigned = Dict{String,String}()
    for id in split["train_event_ids"]; assigned[id] = "train"; end
    for id in split["heldout_event_ids"]; assigned[id] = "heldout"; end
    rows = Dict{Symbol,Any}[]
    for r in eachrow(events)
        id = String(r.event_id); haskey(assigned,id) || continue
        ismissing(r.frame_id) && continue
        for method in ("minmax2","gcc")
            d = [_pf_number(r[Symbol("$(method)_d$j")]) for j in 1:N]
            row = Dict{Symbol,Any}(:event_id=>id,:frame_id=>String(r.frame_id),:method=>method,:fs=>r.fs,:split=>assigned[id],
                :estimator_valid=>all(isfinite, d),:estimator_status=>all(isfinite, d) ? "stored_preparation_estimate" : "invalid_stored_delays",
                :srp_score=>NaN,:snippet_sha256=>String(r.snippet_sha256),:sync_status=>String(r.sync_status))
            for j in 1:N; row[Symbol("d$j")] = d[j]; end
            push!(rows, row)
        end
    end
    cols = vcat([:event_id,:frame_id,:method,:fs,:split], [Symbol("d$j") for j in 1:N], [:estimator_valid,:estimator_status,:srp_score,:snippet_sha256,:sync_status])
    df = DataFrame([c => Any[get(r,c,missing) for r in rows] for c in cols])
    path = joinpath(dir,"estimator_review.csv"); _prep_atomic_csv(path, df)
    receipt = Dict("schema"=>"clicker-estimator-review-v2","n_channels"=>N,"path"=>path,"sha256"=>sha256_file(path),
        "events_sha256"=>split["events_sha256"],"split_sha256"=>sha256_file(joinpath(dir,"split.json")),
        "annotations_complete_sha256"=>sha256_file(complete),"created_utc"=>_p2_now())
    write_json(joinpath(dir,"estimator_review_v2.json"), receipt)
    receipt
end

# ------------------------------------------------------------------------------------------
# Runtime sync for the generic calibrated runner (T23): the folder-sync JSON of fit_folder_sync_affine for any rig

"""True when `fit_folder_sync_affine` (prep_wav_info + prep_video_info: integer WAV recorder, 2704x1520 video with
48 kHz camera audio, recorder channel 1) can fit this folder exactly as the D3 runner does."""
function pg_folder_sync_is_d3(infos, videos; recorder_channel=1)
    recorder_channel == 1 && all(q->q["reader"]=="wav_pcm", infos) &&
        all(v->v["has_audio"] && (v["width"],v["height"]) == (2704,1520) && v["audio_sample_rate_hz"] == 48000, videos)
end

"""
    fit_folder_sync_affine_2(vidlist, audlist; out_path=nothing, ffmpeg=pg_ffmpeg(), ffprobe=pg_ffprobe(),
                             sync_spec=nothing, assumed_drift_ppm=100.0) -> Dict

Folder sync (`clicker-folder-sync-v1`, the JSON `run_contiguous_folders_2` reads and caches) for ANY rig, with the
ffmpeg/ffprobe given explicitly (a missing tool is a plain error before any work, never a silent fallback):
- the D3 case (`pg_folder_sync_is_d3`) is `fit_folder_sync_affine` itself, so the result equals the D3 runner's;
- otherwise the generic sync of `pg_sync_session` (camera audio of any format/resolution/sync channel, then marked
  events, then an entered offset; `sync_spec` as in rig.json `sync`), assembled with the same timeline blocks.
Status `valid`, else the method's status (`needs_sync` with a plain `message` when nothing could line them up).
"""
function fit_folder_sync_affine_2(vidlist::AbstractVector{<:AbstractString}, audlist::AbstractVector{<:AbstractString};
        out_path=nothing, ffmpeg=pg_ffmpeg(), ffprobe=pg_ffprobe(), sync_spec=nothing, assumed_drift_ppm=100.0, rig=nothing)
    spec = Dict{String,Any}(something(sync_spec, Dict()))
    ch = Int(get(spec,"recorder_channel",1))
    infos = [pg_audio_info(p; ffprobe=ffprobe) for p in audlist]
    videos = [pg_video_info(p; ffprobe=ffprobe, repeated_times=true) for p in vidlist]
    settings = Dict{String,Any}("ffmpeg"=>ffmpeg,"ffmpeg_version"=>_pg_tool_version(ffmpeg),"ffprobe"=>ffprobe,
        "ffprobe_version"=>_pg_tool_version(ffprobe),"sync_spec"=>spec)
    d3_attempt = nothing
    if pg_folder_sync_is_d3(infos, videos; recorder_channel=ch) && get(spec,"only","camera_audio") == "camera_audio"
        r = fit_folder_sync_affine_packets(vidlist, audlist; out_path=out_path, ffprobe=ffprobe, ffmpeg=ffmpeg)
        r["method_id"] = "camera_audio"; r["path_used"] = "fit_folder_sync_affine_packets (D3: integer WAV, 2704x1520, 48 kHz camera audio)"
        r["tools"] = settings
        # T28/I09: when the camera audio fails and the person gave marks or an offset (and did not ask for camera audio
        # only), those are tried next by the generic path instead of returning the failure
        manual = !isempty(something(get(spec,"events",nothing), get(spec,"claps",nothing), Any[])) || get(spec,"offset_s",nothing) !== nothing
        if r["status"] == "valid" || haskey(spec, "only") || !manual
            out_path === nothing || write_json(string(out_path), r)
            return r
        end
        d3_attempt = Dict("method"=>"camera_audio (D3 packets)","status"=>r["status"])
        spec = merge(spec, Dict{String,Any}("_skip_camera_audio"=>true))
    end
    # exact recorder sample counts (ffmpeg-decoded formats only know an estimate until decoded)
    start = 0
    for q in infos
        if !q["samples_exact"]
            x = pg_decode_audio(q, [min(ch, q["channels"])]; ffmpeg=ffmpeg)
            q["samples"] = size(x,1); q["duration_s"] = size(x,1)/q["fs"]; q["samples_exact"] = true
        end
        q["start_sample"] = start; start += q["samples"]
    end
    length(unique(q["fs"] for q in infos)) == 1 || throw(PGRefusal("mixed_fs","The recorder files of this folder have different sample rates. Give only the files of one recording."))
    sync, attempts = pg_sync_session_2(infos, [Dict{String,Any}(v) for v in videos], spec; rig=rig, ffmpeg=ffmpeg, assumed_drift_ppm=assumed_drift_ppm)
    bases = haskey(sync,"chapter_bases") ? [b["exact_start_s"] for b in sync["chapter_bases"]] : _pg_bases(videos)
    vs = [merge(Dict{String,Any}(v), Dict{String,Any}("global_start_s"=>b)) for (v,b) in zip(videos, bases)]
    s = Dict{String,Any}(sync); s["status"] = sync["status"]
    result = _fsync_assemble(infos, vs, Any[], merge(s, Dict{String,Any}("anchors"=>get(sync,"anchors",Any[])));
        vidlist=vidlist, audlist=audlist, settings=settings)
    result["status"] = sync["status"] == "valid" && get(sync,"offset_s",nothing) isa Real ? "valid" : sync["status"]
    result["method_id"] = sync["method_id"]; result["path_used"] = "generic (pg_sync_session)"
    result["recorder_timeline"]["sync_physical_channel"] = ch; result["recorder_sync_physical_channel"] = ch
    result["generic_sync"] = Dict(k=>v for (k,v) in sync if !(k in ("anchors","approximate","coarse_anchors","inputs")))
    haskey(sync,"pieces") && (result["pieces"] = sync["pieces"]; result["mode"] = "per_recording")   # T29 item 10
    haskey(sync,"message") && (result["message"] = sync["message"])
    result["attempts"] = [Dict{String,Any}("method"=>a["method"],"status"=>a["status"]) for a in attempts]
    for (out, a) in zip(result["attempts"], attempts)
        a["status"] != "valid" && haskey(a,"result") && (out["reason"] = prep_sync_problem(a["result"]))
    end
    d3_attempt === nothing || pushfirst!(result["attempts"], d3_attempt)
    out_path === nothing || write_json(string(out_path), result)
    result
end

# ------------------------------------------------------------------------------------------
# Speed (T25): video timestamps without decoding, and several sessions at once

"""`prep_video_info` with the frame PTS read from the container packets (`p2_video_info`: no picture decode,
sorted, checked against `nb_frames`) instead of decoding every frame; the same keys and checks (2704x1520 video,
48 kHz camera audio). For H.264/HEVC camera files the sorted packet PTS are the decoded frames' timestamps."""
function prep_video_info_packets(path; ffprobe="/usr/bin/ffprobe")
    v = p2_video_info(path; ffprobe=ffprobe)
    Dict{String,Any}(k=>v[k] for k in ("path","width","height","pts","duration_s","audio_duration_s","audio_start_s","video_start_s"))
end

"""`fit_folder_sync_affine` with `prep_video_info_packets` (no frame decode; a 2.7K video took about 5 min of one
core for its timestamps). Same arguments, result and failure handling."""
function fit_folder_sync_affine_packets(vidlist::AbstractVector{<:AbstractString}, audlist::AbstractVector{<:AbstractString};
        out_path=nothing, ffprobe="/usr/bin/ffprobe", kwargs...)
    settings = Dict{String,Any}(string(k)=>v for (k,v) in kwargs); settings["ffprobe"] = ffprobe
    settings["video_pts"] = "container packet pts (prep_video_info_packets)"
    local result
    try
        unknown = [k for k in keys(kwargs) if !(k in FOLDER_SYNC_SYNC_KEYS)]
        isempty(unknown) || throw(ArgumentError("unknown keywords $(unknown); allowed: $(FOLDER_SYNC_SYNC_KEYS)"))
        isempty(vidlist) && throw(ArgumentError("empty vidlist"))
        isempty(audlist) && throw(ArgumentError("empty audlist"))
        for p in vcat(collect(vidlist), collect(audlist))
            isfile(p) || throw(ArgumentError("missing input file: $p"))
        end
        infos = prep_wav_info.(audlist)
        length(unique(q["fs"] for q in infos)) == 1 || throw(ErrorException("recorder files differ in sample rate: $(unique(q["fs"] for q in infos))"))
        all(q["channels"] >= FOLDER_SYNC_RECORDER_CHANNEL for q in infos) || throw(ErrorException("recorder WAV without channel $(FOLDER_SYNC_RECORDER_CHANNEL)"))
        boundaries = prep_boundaries(infos)
        videos = asyncmap(p->prep_video_info_packets(p; ffprobe=ffprobe), vidlist; ntasks=4)
        sync = prep_synchronize(infos, videos; (k=>v for (k,v) in kwargs)...)
        result = _fsync_assemble(infos, videos, boundaries, sync; vidlist=vidlist, audlist=audlist, settings=settings)
    catch exception
        result = _fsync_failed(vidlist, audlist, exception, catch_backtrace(), settings)
    end
    if out_path !== nothing
        try
            write_json(string(out_path), result)
            result["out_path"] = abspath(string(out_path))
        catch exception
            log_failure("fit_folder_sync_affine_packets write $(out_path)", exception, catch_backtrace())
            result["status"] == "failed" || (result["write_error"] = sprint(showerror, exception))
        end
    end
    result
end

"""`prepare_sessions_generic` with up to `session_tasks` sessions prepared at the same time (threads; each session
writes only its own directory), then the same cross-checks. A failed session still stops the whole call."""
function prepare_sessions_generic_2(specs; output_root=nothing, cross_check=true, mode="full", session_tasks=1, kwargs...)
    jobs = map(specs) do spec
        ses = string(something(_pg_get(spec,:session),"session"))
        rig = pg_load_rig(something(_pg_get(spec,:rig), _pg_get(spec,:rig_path)))
        dev = string(something(_pg_get(spec,:device), rig["rig_id"]))
        out = something(_pg_get(spec,:session_dir), output_root === nothing ? nothing : joinpath(output_root, ses, dev))
        out === nothing && error("session_dir or output_root is required")
        (; spec, ses, dev, out)
    end
    sem = Base.Semaphore(max(1, Int(session_tasks)))
    tasks = [Threads.@spawn Base.acquire(sem) do
                 prepare_session_generic(j.spec; output_dir=j.out, mode=string(something(_pg_get(j.spec,:mode), mode)), kwargs...)
             end for j in jobs]
    results = Dict{String,Any}(); dirs = Dict{String,Vector{Tuple{String,Any}}}()
    for (j, t) in zip(jobs, tasks)
        m = try fetch(t) catch e; throw(e isa TaskFailedException ? t.result : e) end
        results["$(j.ses)/$(j.dev)"] = m
        get(m,"status","") in ("complete","light_complete","bounded_or_unmapped") && push!(get!(dirs, j.ses, Tuple{String,Any}[]), (abspath(j.out), j.spec))
    end
    if cross_check
        for (ses, ds) in dirs
            length(ds) == 2 || continue
            # T30c: side a = the alphabetically first rig folder (gopro_d3_A), whatever the spec order: the D3 gate reads
            # A's matches from event_id_a and B's from event_id_b
            (a, sa), (b, sb) = sort(ds; by=d -> basename(d[1]))
            cross = try
                p2_cross_device_match(a, b; out_dir=dirname(a) == dirname(b) ? dirname(a) : a, prior_s=PG_CROSS_PRIOR_S_2)
            catch e
                Dict{String,Any}("status"=>"unavailable","reason"=>sprint(showerror, e)[1:min(end,300)])
            end
            results["$ses/cross"] = cross
            get(cross,"status","") == "matched" || continue
            for (d, spec, side) in ((a, sa, "a"), (b, sb, "b"))
                s = read_json(joinpath(d,"session.json")); rig = read_json(joinpath(d,"rig.json")); am = pg_array(rig)
                ci = Dict{String,Any}("zfov_deg"=>s["zfov_deg"] isa Number ? s["zfov_deg"] : nothing)
                pg_write_precheck(d; rig=rig, am=am, camera_info=ci, session=ses, setting_id=s["setting_id"],
                    lens_prior=_pg_get(spec,:lens_prior), rotation_prior=_pg_get(spec,:rotation_prior),
                    cross=cross, cross_side=side, previous_profile=something(_pg_get(spec,:previous_profile), :auto),
                    gate_closure_s=_pg_get(spec,:gate_closure_s),
                    (k=>v for (k,v) in kwargs if k in (:nominal_hfov_deg,:gate_closure_samples,:gate_residual_samples))...)
            end
        end
    end
    results
end

# ------------------------------------------------------------------------------------------
# Marked-event / typed-offset sync with a drift prior (single clap, double clap, offset)

"""Clock-drift priors per rig preset (ppm, bound ppm, source). The drift is a camera+recorder property measured
per recording by the waveform sync; reviews/sync_drift_study_2026-11-30.md found it stable per rig (A: 12 recordings
60.2–64.0 ppm, B: 10 recordings 64.2–66.7 ppm). The bound (3 ppm) covers every recording of the study."""
const PG_DRIFT_PRIORS_2 = Dict{String,Tuple{Float64,Float64,String}}(
    "gopro_d3_A"=>(61.7, 3.0, "sync drift study 2026-11-30: rig A, 12 recordings, 60.2–64.0 ppm (median 61.7)"),
    "gopro_d3_B"=>(65.1, 3.0, "sync drift study 2026-11-30: rig B, 10 recordings, 64.2–66.7 ppm (median 65.1)"))

"""
    pg_drift_prior_2(rig, spec) -> (ppm, bound_ppm, source)

The clock-drift prior for marked-event and typed-offset sync, first found of: `spec` (`drift_ppm`, `drift_ppm_bound`),
rig.json `sync` (same keys), the preset table `PG_DRIFT_PRIORS_2` by rig_id, else unknown: 0 ± 100 ppm.
A bound is a ±range treated as one standard deviation in the fit.
"""
function pg_drift_prior_2(rig, spec)
    for src in (spec, rig === nothing ? nothing : get(rig, "sync", nothing))
        src isa AbstractDict && get(src, "drift_ppm", nothing) !== nothing &&
            return (Float64(src["drift_ppm"]), Float64(something(get(src, "drift_ppm_bound", nothing), 5.0)),
                    src === spec ? string(get(spec, "drift_ppm_source", "given drift_ppm")) : "rig.json sync.drift_ppm")
    end
    rig !== nothing && haskey(PG_DRIFT_PRIORS_2, get(rig, "rig_id", "")) && return PG_DRIFT_PRIORS_2[rig["rig_id"]]
    (0.0, 100.0, "unknown camera/recorder drift: 0 ± 100 ppm (measure it once with a camera-audio sync or two claps)")
end

"""
    _pg_marked_fit_2(pairs, sigma_s, prior) -> NamedTuple

Least squares of `t_video = a + b t_rec` over the marked pairs (each with timing sd `sigma_s`) with a Gaussian prior on
the drift (b - 1 = ppm·1e-6 ± bound·1e-6). One mark: the drift is the prior. Two or more marks: the prior and the
marks are combined by their precision, so two claps close together keep the prior and two claps far apart measure the
drift. Returns a, b, their covariance, the drift the marks alone imply, and the consistency z-score.
"""
function _pg_marked_fit_2(pairs, sigma_s, prior)
    tr = Float64[p[1] for p in pairs]; tv = Float64[p[2] for p in pairs]; n = length(tr)
    t0 = sum(tr)/n                                   # centre for numerical stability
    x = tr .- t0; b0 = 1 + prior[1]*1e-6; sb = prior[2]*1e-6; wm = 1/sigma_s^2; wp = 1/sb^2
    # normal equations in (a_c, b): a_c = intercept at t0
    A = [n*wm  wm*sum(x); wm*sum(x)  wm*sum(abs2, x) + wp]
    r = [wm*sum(tv); wm*sum(x .* tv) + wp*b0]
    cov = inv(A); sol = cov*r; ac, b = sol
    a = ac - b*t0
    va = cov[1,1] + t0^2*cov[2,2] - 2t0*cov[1,2]; cab = cov[1,2] - t0*cov[2,2]
    res = tv .- (a .+ b .* tr)
    marks_drift = n >= 2 && sum(abs2, x) > 0 ? (sum(x .* (tv .- sum(tv)/n))/sum(abs2, x) - 1)*1e6 : NaN
    marks_sd = n >= 2 && sum(abs2, x) > 0 ? sigma_s/sqrt(sum(abs2, x))*1e6 : Inf
    z = isfinite(marks_drift) ? abs(marks_drift - prior[1])/sqrt(marks_sd^2 + prior[2]^2) : 0.0
    (; a, b, var_a=va, var_b=cov[2,2], cov_ab=cab, residuals=res, marks_drift_ppm=marks_drift, marks_drift_sd_ppm=marks_sd, z,
       span_s=n >= 2 ? maximum(tr)-minimum(tr) : 0.0, n)
end

function _pg_manual_sync_2(method, pairs, infos, videos; sigma_s, prior, extra=Dict{String,Any}(), z_limit=4.0)
    f = _pg_marked_fit_2(pairs, sigma_s, prior)
    bases = _pg_bases(videos)
    tr = [p[1] for p in pairs]
    rec_total = sum(q["duration_s"] for q in infos)
    vlo = f.a; vhi = f.a + f.b*rec_total
    chapters = Any[]
    for (i,v) in enumerate(videos)
        overlap = min(vhi, bases[i]+v["audio_duration_s"]) - max(vlo, bases[i])
        push!(chapters, Dict("video_file"=>v["path"],"inlier_anchors"=>0,"recorder_overlap_s"=>overlap,
            "audio_duration_s"=>v["audio_duration_s"],"coverage"=>overlap > 0 ? "covered" : "no_recorder_overlap"))
    end
    sd_at(t) = sqrt(max(f.var_a + 2t*f.cov_ab + t^2*f.var_b, 0.0))
    # event-time bound used by pg_sync_uncertainty: 2 sd at the marks, growing by 2 sd(drift) per second outside them
    edge = maximum(sd_at.(isempty(tr) ? [0.0] : [minimum(tr), maximum(tr)]))
    maxres = max(2edge, maximum(abs, f.residuals; init=0.0))
    status = abs(f.b - 1)*1e6 > 2000 ? "drift_or_residual_failed" :
             (f.n >= 2 && f.z > z_limit) ? "marks_inconsistent" :
             (f.n >= 3 && maximum(abs, f.residuals) > 4sigma_s) ? "marks_inconsistent" :
             any(c->c["coverage"]=="covered", chapters) ? "valid" : "no_covered_chapter"
    out = Dict{String,Any}("method_id"=>method,"status"=>status,"offset_s"=>f.a,"scale"=>f.b,"drift_ppm"=>(f.b-1)*1e6,
        "max_residual_s"=>maxres,"rms_residual_s"=>sqrt(sum(abs2, f.residuals; init=0.0)/max(f.n,1)),
        "anchor_min_time_s"=>isempty(tr) ? 0.0 : minimum(tr),"anchor_max_time_s"=>isempty(tr) ? 0.0 : maximum(tr),
        "clock_scale_uncertainty"=>2sqrt(f.var_b),"template_scale_bias_bound_s"=>0.0,"chapters"=>chapters,
        "chapter_bases"=>[Dict("video_file"=>v["path"],"stored_start_s"=>bases[i],"exact_start_s"=>bases[i],
            "declared_audio_duration_s"=>v["audio_duration_s"]) for (i,v) in enumerate(videos)],
        "drift_prior"=>Dict("ppm"=>prior[1],"bound_ppm"=>prior[2],"source"=>prior[3]),
        "drift_from_marks_ppm"=>isfinite(f.marks_drift_ppm) ? f.marks_drift_ppm : nothing,
        "drift_from_marks_sd_ppm"=>isfinite(f.marks_drift_sd_ppm) ? f.marks_drift_sd_ppm : nothing,
        "marks_vs_prior_z"=>f.z,"mark_sigma_s"=>sigma_s,"mark_span_s"=>f.span_s,"n_anchors"=>f.n,
        "uncertainty_model"=>"weighted least squares with a drift prior; max_residual_s = 2 sd at the marks, clock_scale_uncertainty = 2 sd of the drift",
        "global_video_timeline"=>"chapters placed end to end by their timeline durations (camera audio, else video duration)",
        "convention"=>"t_video_global = scale * t_recorder + offset_s")
    merge!(out, extra)
    if status == "marks_inconsistent"
        out["message"] = f.n == 2 ?
            "The two marked claps imply a clock drift of $(round(f.marks_drift_ppm; digits=1)) ppm, but this rig drifts about $(prior[1]) ppm. One of the claps is probably marked on a different clap in the video than in the recording. Check both marks and run this step again." :
            "The marked claps do not lie on one straight time line (largest misfit $(round(1e3*maximum(abs, f.residuals); digits=1)) ms). One mark is probably on a different clap in the video than in the recording. Check the marks and run this step again."
    elseif status == "no_covered_chapter"
        out["message"] = "With this sync the recording does not overlap any video. Check the marked times or the sign of the offset (video time = recorder time + offset)."
    end
    out
end

"""
    pg_sync_from_marks_2(marks, infos, videos; prior, mark_uncertainty_s=nothing) -> Dict

Sync from one or more marked events (claps or flashes; `marks` = [{t_video_s, t_rec_s, video_file?}], `claps` is the
same list). One clap gives the offset, with the drift from `prior` (`pg_drift_prior_2`). A DOUBLE clap (one at the
start, one at the end) or more also measures the drift; marks and prior are combined by their precision, so the
result is never worse than either. Mark timing sd: `mark_uncertainty_s`, else half a video frame. Two marks that
disagree with the prior by more than 4 sd, or three or more marks off a straight line, give `marks_inconsistent`
with a plain message.
"""
function pg_sync_from_marks_2(marks, infos, videos; prior, mark_uncertainty_s=nothing)
    isempty(marks) && throw(PGRefusal("no_marks","No sync mark was given."))
    bases = _pg_bases(videos); idx = Dict(v["path"]=>i for (i,v) in enumerate(videos))
    pairs = Tuple{Float64,Float64}[]
    for m in marks
        tv = Float64(m["t_video_s"]); vf = get(m,"video_file",nothing)
        if vf !== nothing
            haskey(idx, abspath(vf)) || throw(PGRefusal("mark_video","A sync mark names a video ($(basename(vf))) that is not part of this session."))
            tv += bases[idx[abspath(vf)]]
        end
        push!(pairs, (Float64(m["t_rec_s"]), tv))
    end
    fps = something(get(videos[1],"fps",nothing), 30.0)
    kind = length(pairs) == 1 ? "single clap" : length(pairs) == 2 ? "double clap" : "$(length(pairs)) claps"
    _pg_manual_sync_2("marked_event", pairs, infos, videos; sigma_s=Float64(something(mark_uncertainty_s, 0.5/fps)), prior=prior,
        extra=Dict{String,Any}("marks"=>marks,"mark_kind"=>kind,"method"=>"user-marked sync events ($kind) with a drift prior"))
end

"""
    pg_sync_from_offset_2(offset_s, infos, videos; prior, offset_uncertainty_s=0.02, at_recorder_s=0.0) -> Dict

Sync from a typed offset: `t_video = t_recorder + offset_s` holds at recorder time `at_recorder_s` (default the start
of the recording); the clock runs at the drift `prior` from there.
"""
function pg_sync_from_offset_2(offset_s, infos, videos; prior, offset_uncertainty_s=0.02, at_recorder_s=0.0)
    t = Float64(at_recorder_s)
    _pg_manual_sync_2("offset", [(t, t + Float64(offset_s))], infos, videos; sigma_s=Float64(offset_uncertainty_s), prior=prior,
        extra=Dict{String,Any}("entered_offset_s"=>Float64(offset_s),"offset_at_recorder_s"=>t,
        "method"=>"user-entered offset with a drift prior"))
end

const PG_NEXT_TIME_SYNC_2 = "Next time: clap twice, clearly, in view of the camera and close to the recorder: once at the start and once at the end of every recording, with the camera microphone uncovered. Two claps far apart also measure the clock drift."

"""
    pg_sync_session_2(infos, videos, sync_spec; rig=nothing, ffmpeg=pg_ffmpeg(), kwargs...) -> (sync, attempts)

`pg_sync_session` with the improved fallbacks: camera audio first (unchanged), then the marked events (`events` or
`claps`: single, double or more claps) and then the typed offset (`offset_s`, `offset_at_recorder_s`), both with the
drift prior of `pg_drift_prior_2(rig, sync_spec)`; refusal messages ask for two claps.
"""
function pg_sync_session_2(infos, videos, sync_spec; rig=nothing, ffmpeg=pg_ffmpeg(), sync_min_score=0.08, sync_min_ambiguity=1.15,
        sync_residual_limit_s=0.015, assumed_drift_ppm=100.0)
    spec = Dict{String,Any}(something(sync_spec, Dict()))
    # T29 item 10: several video files, each with its own recorder file: every pair synced on its own (piecewise result)
    get(spec,"mode",nothing) == "per_recording" && return pg_sync_per_recording_2(infos, videos, spec; rig=rig, ffmpeg=ffmpeg,
        sync_min_score=sync_min_score, sync_min_ambiguity=sync_min_ambiguity, sync_residual_limit_s=sync_residual_limit_s,
        assumed_drift_ppm=assumed_drift_ppm), Any[]
    only = get(spec,"only",nothing); allowed(m) = only === nothing || only == m
    attempts = Any[]
    # T29 item 11: the rig's sync tone first (the camera's sound is a tone, not the recorder's sound: no waveform match)
    if get(spec,"method",nothing) == "sync_tone"
        if allowed("sync_tone")
            s = pg_sync_from_tone_2(infos, videos, spec; prior=pg_drift_prior_2(rig, spec), ffmpeg=ffmpeg)
            s["status"] == "valid" && return s, attempts
            push!(attempts, Dict("method"=>"sync_tone","status"=>s["status"],"result"=>s))
        end
        spec = merge(spec, Dict{String,Any}("_skip_camera_audio"=>true))
    end
    if allowed("camera_audio") && get(spec,"_skip_camera_audio",false) !== true   # T28/I09: already tried (D3 packets)
        s, att = pg_sync_session(infos, videos, merge(spec, Dict{String,Any}("only"=>"camera_audio")); ffmpeg=ffmpeg,
            sync_min_score=sync_min_score, sync_min_ambiguity=sync_min_ambiguity, sync_residual_limit_s=sync_residual_limit_s,
            assumed_drift_ppm=assumed_drift_ppm)
        s["status"] == "valid" && return s, att
        append!(attempts, att)
    end
    prior = pg_drift_prior_2(rig, spec)
    marks = something(get(spec,"events",nothing), get(spec,"claps",nothing), Any[])
    if allowed("marked_event") && !isempty(marks)
        s = pg_sync_from_marks_2(marks, infos, videos; prior=prior, mark_uncertainty_s=get(spec,"mark_uncertainty_s",nothing))
        s["status"] == "valid" && return s, attempts
        push!(attempts, Dict("method"=>"marked_event","status"=>s["status"],"result"=>s))
    end
    off = get(spec,"offset_s",nothing)
    if allowed("offset") && off !== nothing
        s = pg_sync_from_offset_2(off, infos, videos; prior=prior, offset_uncertainty_s=Float64(get(spec,"offset_uncertainty_s",0.02)),
            at_recorder_s=Float64(get(spec,"offset_at_recorder_s",0.0)))
        s["status"] == "valid" && return s, attempts
        push!(attempts, Dict("method"=>"offset","status"=>s["status"],"result"=>s))
    end
    manual = [a for a in attempts if a["method"] in ("sync_tone","marked_event","offset")]
    msg = if !isempty(manual)
        m = get(manual[1]["result"], "message", nothing)
        something(m, "The sync you gave does not line the recorder up with the videos ($(join([a["status"] for a in manual], ", "))). Check the marked times or the offset, then run this step again.") * " "
    elseif any(a->a["status"]=="no_camera_audio", attempts)
        "The videos have no sound track, so the recorder and the camera cannot be lined up automatically. In the app, mark the claps (or light flashes) in the video and in the recording, or type the time offset, then run this step again. "
    else
        "The camera's sound could not be matched to the recorder's sound, so the recorder and the camera cannot be lined up automatically. In the app, mark the claps (or light flashes) in the video and in the recording, or type the time offset, then run this step again. "
    end
    Dict{String,Any}("status"=>"needs_sync","method_id"=>nothing,"message"=>msg*PG_NEXT_TIME_SYNC_2,"attempts"=>attempts,
        "drift_prior"=>Dict("ppm"=>prior[1],"bound_ppm"=>prior[2],"source"=>prior[3])), attempts
end
