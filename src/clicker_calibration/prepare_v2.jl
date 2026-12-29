# Streamlined, resumable clicker preparation (T12, "prepare v2"). Definitions only:
# including this file performs no I/O and starts no work.
#
# The output directory is the `_pf_load` format consumed by the fitters (events.csv,
# frames.csv, prepare_manifest.json, event_snippets.f64, frames/*.png; annotations.csv and
# annotations.complete.json come later from the human confirmation step). Sidecars added by
# v2: inputs.json, videos.json, sync_affine.json, synchronization.json, event_estimates_v2.csv,
# split.json, lens_chapters.json, orientation/<clip>_orientation.csv, event_iori.csv,
# session.json, stages/<stage>.json and, after sealing, estimator_review.csv.
#
# Reused unchanged from prepare.jl: prep_wav_info, prep_boundaries, prep_minmax, prep_gcc,
# prep_synchronize, prep_fit_sync, prep_sync_diagnostics, prep_match_frame,
# prep_sync_uncertainty, prep_frame_ambiguous, prep_extract_frames, prep_png_dimensions,
# _prep_window_sources, _prep_snippet_bytes, _prep_atomic_csv, _prep_probe, _prep_run;
# from srp_review.jl: review_srp_phat, _srv_plan. Nothing in those files is edited.
#
# What differs from prepare_device (see reviews/clicker_prep_workflow_audit_2026-11-28.md):
# - PCM is decoded directly from the RIFF data chunk into Int32 (selected channels only),
#   with one sequential read per WAV, instead of WAV.jl chunked Float64 reads of all channels.
# - Detection runs on 10 s blocks with 0.25 s filter context, in parallel threads, with the
#   same detector definition (HP 1 kHz Butterworth-4 filtfilt, |analytic| of physical ch5,
#   Q75 x ratio per WAV, Peaks.findmaxima spacing). No whole-file Float64/complex arrays.
# - Snippets are filtered locally with 0.25 s context on the CONCATENATED recording, so a
#   split take (_0001/_0002) is filtered as the continuous signal it is.
# - Frame PTS come from container packet timestamps (no picture decode).
# - Camera chapter bases are the exact sums of declared audio durations (the 2 kHz rounding
#   of prep_synchronize is removed by re-basing its anchors and refitting).
# - Chapters the recorder does not cover (A On GH022080) no longer invalidate the session.
# - Large reads are serialized on one lock (the source is one USB HDD); compute is parallel.
# - Every stage writes a receipt with exact input/output SHA-256 and is skipped on resume
#   when the request and the output fingerprints still match.

const PREPARE2_SCHEMA = "clicker-prepare-v2"
const PREPARE2_EXTRA_COLUMNS = [:session,:audio_file_uid]
const _P2_IO_LOCK = ReentrantLock()
const _P2_CACHE_LOCK = ReentrantLock()
const P2_SPLIT_RULE = Dict{String,Any}("time_column"=>"recording_time_s","block_seconds"=>30,
    "heldout_rule"=>"floor(t/30)%5==4","boundary_purge_seconds"=>2,"purge_rule"=>"mod(t,30)<2 or mod(t,30)>=28",
    "assignment"=>"every event, from recording time only; no annotation, sync or acoustic quality enters")

_p2_repo_root() = abspath(joinpath(@__DIR__,"..",".."))
_p2_python() = get(ENV,"CLICKER_V2_PYTHON",joinpath(_p2_repo_root(),".venv","bin","python"))
_p2_session_tool() = joinpath(_p2_repo_root(),"tools","clicker_session_v2.py")
_p2_digest(value) = bytes2hex(SHA.sha256(JSON.json(json_safe(value))))
_p2_now() = string(Dates.now(Dates.UTC))*"Z"

# ------------------------------------------------------------------------------------------
# Identity and hashing

"""SHA-256 of a file; uses coreutils `sha256sum` when present (much faster than SHA.jl)."""
function p2_sha256(path)
    exe = Sys.which("sha256sum")
    if exe !== nothing
        out = read(`$exe -b $path`, String)
        digest = first(split(out))
        length(digest)==64 && return String(digest)
    end
    sha256_file(path)
end

_p2_fingerprint(s) = (s.size, s.mtime, s.ctime, s.inode)

"""Exact identity of a source file. `cache` maps stat fingerprints to digests, so a resumed
run does not re-read gigabytes; `verify=true` always re-hashes."""
function p2_identity(path; cache=Dict{String,Any}(), verify=false, io_lock=true)
    path = abspath(path); before = stat(path)
    key = join(string.((path, _p2_fingerprint(before)...)), "|")
    digest = verify ? nothing : lock(()->get(cache,key,nothing), _P2_CACHE_LOCK)
    if digest === nothing
        digest = io_lock ? lock(()->p2_sha256(path), _P2_IO_LOCK) : p2_sha256(path)
        _p2_fingerprint(stat(path)) == _p2_fingerprint(before) || error("File changed while hashing: $path")
        lock(()->(cache[key]=digest), _P2_CACHE_LOCK)
    end
    Dict{String,Any}("path"=>path,"bytes"=>before.size,"sha256"=>digest,
        "mtime"=>before.mtime,"ctime"=>before.ctime,"inode"=>before.inode)
end

function _p2_load_cache(path)
    isfile(path) || return Dict{String,Any}()
    try
        return Dict{String,Any}(read_json(path))
    catch
        return Dict{String,Any}()
    end
end

"""Recorder identity from RIFF bext and iXML (FILE_UID/FAMILY_UID). Names repeat between
rigs, so path + FILE_UID is the identity."""
function p2_wav_ids(path)
    d = Dict{String,Any}("path"=>abspath(path),"file_uid"=>nothing,"family_uid"=>nothing,
        "bext_date"=>nothing,"bext_time"=>nothing,"bext_time_reference"=>nothing,"take"=>nothing)
    open(path,"r") do io
        String(read(io,4))=="RIFF" || error("Only RIFF WAV supported: $path"); read(io,UInt32)
        String(read(io,4))=="WAVE" || error("Not WAVE: $path")
        size = filesize(path)
        while !eof(io) && position(io)+8 <= size
            id = String(read(io,4)); n = Int(ltoh(read(io,UInt32))); at = position(io)
            if id == "bext" && n >= 346
                b = read(io,n)
                d["bext_date"] = strip(String(b[321:330]),'\0'); d["bext_time"] = strip(String(b[331:338]),'\0')
                d["bext_time_reference"] = Int(reinterpret(UInt64,b[339:346])[1])
                m = match(r"zTAKE=([^\r\n]*)", String(copy(b[1:256])))
                m === nothing || (d["take"] = strip(m.captures[1]))
            elseif id == "iXML"
                x = String(read(io,n))
                for (key,tag) in (("file_uid","FILE_UID"),("family_uid","FAMILY_UID"))
                    m = match(Regex("<$tag>(.*?)</$tag>"), x)
                    m === nothing || (d[key] = strip(m.captures[1]))
                end
            elseif id == "data"
                break
            end
            seek(io, min(at+n+isodd(n), size))
        end
    end
    d
end

# ------------------------------------------------------------------------------------------
# PCM: one sequential read, selected channels, exact integers

"""Decode selected channels of integer PCM into Int32 (samples × channels) with one
sequential read. Scale to WAV.jl's Float64 with `x / (2^(bits-1)-1)` (`p2_pcm_scale`)."""
function p2_read_pcm(info; channels=[3,4,5], first_sample=0, samples=info["samples"]-first_sample, chunk_frames=1<<20,
        out=Matrix{Int32}(undef, samples, length(channels)))
    info["format"] in (1,65534) || error("Only integer PCM supported: $(info["path"])")
    bits = info["bits"]; bits in (16,24,32) || error("Unsupported PCM width $bits")
    0 <= first_sample && first_sample+samples <= info["samples"] || error("PCM range outside data chunk")
    ba = info["block_align"]; bps = bits ÷ 8; nch = info["channels"]
    ba == bps*nch || error("Unexpected block alignment")
    size(out) == (samples, length(channels)) || error("PCM output buffer has the wrong shape")
    buf = Vector{UInt8}(undef, min(chunk_frames,max(samples,1))*ba)
    open(info["path"],"r") do io
        seek(io, info["data_offset"] + first_sample*ba)
        s = 0
        while s < samples
            m = min(chunk_frames, samples-s); nb = m*ba
            readbytes!(io, buf, nb) == nb || error("Short PCM read: $(info["path"])")
            @inbounds for (c,ch) in enumerate(channels), i in 1:m
                o = (i-1)*ba + (ch-1)*bps
                if bps == 3
                    v = Int32(buf[o+1]) | (Int32(buf[o+2]) << 8) | (Int32(buf[o+3]) << 16)
                    out[s+i,c] = (v << 8) >> 8
                elseif bps == 2
                    out[s+i,c] = Int32(reinterpret(Int16, UInt16(buf[o+1]) | (UInt16(buf[o+2]) << 8)))
                else
                    out[s+i,c] = reinterpret(Int32, UInt32(buf[o+1]) | (UInt32(buf[o+2]) << 8) | (UInt32(buf[o+3]) << 16) | (UInt32(buf[o+4]) << 24))
                end
            end
            s += m
        end
    end
    out
end
p2_pcm_scale(bits) = 2.0^(bits-1) - 1

# ------------------------------------------------------------------------------------------
# Detection: the prep_detect definition, evaluated blockwise

const _P2_FFT_LOCK = ReentrantLock()

"""|analytic signal| of a real vector, zero-padded to a fast FFT length (no slow primes)."""
function p2_envelope(y::AbstractVector{Float64})
    L = length(y); N = DSP.nextfastfft(L)
    z = zeros(ComplexF64, N); @inbounds for i in 1:L; z[i] = y[i]; end
    P = lock(()->FFTW.plan_fft!(z; flags=FFTW.ESTIMATE), _P2_FFT_LOCK)
    Q = lock(()->FFTW.plan_ifft!(z; flags=FFTW.ESTIMATE), _P2_FFT_LOCK)
    P * z
    h = N ÷ 2
    @inbounds for k in 2:(iseven(N) ? h : h+1); z[k] *= 2; end
    @inbounds for k in (iseven(N) ? h+2 : h+2):N; z[k] = 0; end
    Q * z
    Float64[abs(z[i]) for i in 1:L]
end

"""|analytic| envelope of selected channel 3 after HP1 kHz filtfilt, computed on blocks of
`block_s` with `margin_s` filter/Hilbert context in parallel threads (Float32 result)."""
function p2_envelope_blocks(pcm::AbstractMatrix{Int32}; fs=192000, scale, block_s=10.0, margin_s=0.25,
        ntasks=min(Threads.nthreads(),16))
    n = size(pcm,1); B = round(Int,block_s*fs); M = round(Int,margin_s*fs)
    env = Vector{Float32}(undef, n)
    f = digitalfilter(Highpass(1000;fs=fs),Butterworth(4))
    sem = Base.Semaphore(max(ntasks,1))
    @sync for (a,b) in [((k-1)*B+1, min(k*B,n)) for k in 1:cld(n,B)]
        Threads.@spawn Base.acquire(sem) do
            lo = max(1,a-M); hi = min(n,b+M)
            x = Float64.(view(pcm,lo:hi,3)) ./ scale
            e = p2_envelope(filtfilt(f,x))
            @inbounds for i in a:b; env[i] = Float32(e[i-lo+1]); end
        end
    end
    env
end

"""Detector of `prep_detect` (HP1 kHz filtfilt, |analytic| of selected channel 3, Q75×ratio,
`Peaks.findmaxima` spacing, endpoint rule) on a CONTINUOUS take of one or more WAVs.
`ranges` are the 1-origin sample ranges of the files inside `pcm`; each file keeps its own
Q75 threshold (as prepare_device), but peaks are found on the continuous envelope, so clicks
within `distance` of a split boundary are no longer lost (Peaks.findmaxima ignores maxima
closer than its window to an array end). Endpoint rule applies at the take's two ends."""
function p2_detect_take(pcm::AbstractMatrix{Int32}, ranges; fs=192000, scale, ratio=12.0, distance=15000,
        thresholds=nothing, kwargs...)
    size(pcm,2)==3 || error("Expected selected physical channels 3–5")
    n = size(pcm,1)
    env = p2_envelope_blocks(pcm; fs=fs, scale=scale, kwargs...)
    inds, vals = Peaks.findmaxima(env, distance)
    inds = collect(Int, inds); vals = collect(Float64, vals)
    winmax(k) = Float64(maximum(@view env[max(1,k-distance+1):min(n,k+distance-1)]))
    endpoints = [(k, Float64(env[k]), winmax(k)) for k in unique([1,n])]
    limits = Float64[]
    for (i,r) in enumerate(ranges)
        push!(limits, isnothing(thresholds) ? Float64(quantile!(view(env, r), 0.75))*ratio : Float64(thresholds[i]))
    end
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

"""Single-file form of `p2_detect_take` (the exact `prep_detect` setting for one WAV)."""
function p2_detect(pcm::AbstractMatrix{Int32}; threshold=nothing, kwargs...)
    d = p2_detect_take(pcm, [1:size(pcm,1)]; thresholds=isnothing(threshold) ? nothing : [threshold], kwargs...)
    (; peaks=d.peaks, heights=d.heights, threshold=only(d.thresholds))
end

# ------------------------------------------------------------------------------------------
# Snippets and per-event delay estimates

"""Filtered samples×3 snippet for global zero-origin sample `g` from the concatenated
recording `pcm` (Int32), window -300:700, local filtfilt with `context` samples."""
function p2_snippet(pcm, g, infos, file_index; fs=192000, scale, window=-300:700, context=48000, filt=digitalfilter(Highpass(1000;fs=fs),Butterworth(4)))
    total = size(pcm,1)
    lo = g + first(window); hi = g + last(window)               # zero-origin, inclusive
    clo = max(0, lo); chi = min(total-1, hi)
    rlo = max(0, clo-context); rhi = min(total-1, chi+context)
    x = Float64.(view(pcm, rlo+1:rhi+1, :)) ./ scale
    y = hcat([filtfilt(filt, x[:,j]) for j in 1:3]...)
    snip = y[(clo-rlo+1):(chi-rlo+1), :]
    q = infos[file_index]; fstart = q["start_sample"]; fend = fstart + q["samples"] - 1
    status = (lo < 0 || hi > total-1) ? "recording_edge_clipped" : (lo < fstart || hi > fend) ? "cross_file_context" : "complete"
    snip, status, g - clo
end

# ------------------------------------------------------------------------------------------
# Video: container PTS without decoding pictures

"""Chapter metadata in the `prep_video_info` key set, with frame PTS from container packet
timestamps (`ffprobe -show_entries packet=pts_time`, no decode), sorted, checked against
`nb_frames`."""
function p2_video_info(path; ffprobe="/usr/bin/ffprobe", expect_size=(2704,1520), audio_rate=48000)
    p = _prep_probe(path; ffprobe=ffprobe)
    v = only(filter(s->s["codec_type"]=="video", p["streams"]))
    isnothing(expect_size) || (v["width"],v["height"]) == Tuple(expect_size) || error("Expected $(expect_size) video: $path")
    a = only(filter(s->s["codec_type"]=="audio", p["streams"]))
    parse(Int,a["sample_rate"]) == audio_rate || error("Camera audio must be $(audio_rate) Hz: $path")
    raw = _prep_run(`$ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 $path`;
        operation="packet PTS $(basename(path))", capture=true)
    pts = Float64[]
    for line in split(String(raw), '\n')
        x = tryparse(Float64, strip(first(split(line, ','))))
        isnothing(x) || push!(pts, x)
    end
    isempty(pts) && error("No packet timestamps: $path")
    sort!(pts); allunique(pts) || error("Duplicate packet PTS: $path")
    nb = tryparse(Int, string(get(v,"nb_frames","")))
    nb === nothing || nb == length(pts) || error("Packet count $(length(pts)) differs from nb_frames $nb: $path")
    tags = get(get(p,"format",Dict()),"tags",Dict())
    Dict{String,Any}("path"=>abspath(path),"width"=>v["width"],"height"=>v["height"],"pts"=>pts,
        "duration_s"=>parse(Float64,v["duration"]),"audio_duration_s"=>parse(Float64,a["duration"]),
        "audio_start_s"=>parse(Float64,get(a,"start_time","0")),"video_start_s"=>parse(Float64,get(v,"start_time","0")),
        "codec"=>get(v,"codec_name",nothing),"avg_frame_rate"=>get(v,"avg_frame_rate",nothing),"nb_frames"=>nb,
        "creation_time"=>get(tags,"creation_time",nothing),"pts_source"=>"container packet pts_time, sorted; no picture decode")
end

# ------------------------------------------------------------------------------------------
# Synchronization: prep_synchronize, then exact chapter bases and per-chapter coverage

"""Re-base prep_synchronize anchors on exact declared camera-audio chapter starts, refit
with prep_fit_sync, and judge the coverage of every chapter and recorder file (`prep_coverage`). A chapter with no
recorder overlap is `no_recorder_overlap`, a recorder file that was not filmed `not_filmed`; neither invalidates the
session, their events stay unmapped."""
function p2_exact_sync(sync, infos, videos; residual_limit_s=0.015, min_overlap_s=8.0)
    stored = Float64[get(v,"global_start_s",NaN) for v in videos]
    exact = zeros(length(videos)); total = 0.0
    for (i,v) in enumerate(videos); exact[i] = total; total += Float64(v["audio_duration_s"]); end
    out = Dict{String,Any}("method"=>"prep_synchronize anchors re-based on exact declared camera-audio chapter starts; prep_fit_sync refit",
        "approximate_status"=>get(sync,"status",nothing),"chapter_bases"=>[Dict("video_file"=>v["path"],"stored_start_s"=>stored[i],
        "exact_start_s"=>exact[i],"declared_audio_duration_s"=>v["audio_duration_s"]) for (i,v) in enumerate(videos)])
    raw = get(sync,"anchors",Any[])
    if isempty(raw) || any(!isfinite, stored)
        out["status"] = "approximate_sync_failed"; return out
    end
    index = Dict(v["path"]=>i for (i,v) in enumerate(videos))
    anchors = Dict{String,Any}[]
    for a in raw
        q = Dict{String,Any}(k=>v for (k,v) in a if !(k in ("fit_residual_s","fit_inlier")))
        haskey(q,"video_file") && (q["video_global_time_s"] = q["video_global_time_s"] - stored[index[q["video_file"]]] + exact[index[q["video_file"]]])
        push!(anchors, q)
    end
    fit = prep_fit_sync(anchors; residual_limit_s=residual_limit_s)
    merge!(out, fit)
    haskey(fit,"scale") || (out["status"] = fit["status"]; return out)
    applied = Float64[a["template_clock_scale"] for a in anchors if get(a,"fit_inlier",false)]
    span = max(fit["anchor_max_time_s"]-fit["anchor_min_time_s"], 1.0)
    scale_error = max(maximum(abs.(fit["scale"] .- applied); init=0.0), 2*(fit["max_residual_s"]+1/48000)/span)
    window = maximum(Float64[get(a,"window_s",6.0) for a in anchors])
    out["clock_scale_uncertainty"] = scale_error; out["template_scale_bias_bound_s"] = window*scale_error/2
    out["segment_diagnostics"] = prep_sync_diagnostics(anchors)
    good = [a for a in anchors if get(a,"fit_inlier",false)]
    coverage = prep_coverage(infos, videos, anchors, fit["offset_s"], fit["scale"]; video_starts=exact, min_overlap_s, window_s=window)
    chapters = [Dict("video_file"=>c["video_file"],"inlier_anchors"=>c["inlier_anchors"],"recorder_overlap_s"=>c["overlap_s"],
        "audio_duration_s"=>c["duration_s"],"coverage"=>c["coverage"]) for c in coverage.videos]
    out["coverage"] = Dict("recorder_files"=>coverage.recorder_files,"videos"=>coverage.videos)
    audio_ok = all(c->c["coverage"]!="uncovered", coverage.recorder_files)
    out["chapters"] = chapters; out["minimum_inlier_anchors_per_source"] = 2
    status = fit["status"]
    status == "valid" && out["segment_diagnostics"]["coherent_segment_mismatch"] && (status = "coherent_segment_mismatch")
    status == "valid" && !audio_ok && (status = "incomplete_audio_coverage")
    status == "valid" && any(c->c["coverage"]=="uncovered", chapters) && (status = "incomplete_source_coverage")
    status == "valid" && !any(c->startswith(c["coverage"],"covered"), chapters) && (status = "no_covered_chapter")
    out["status"] = status
    out["n_anchors"] = length(good)
    out["global_video_timeline"] = "exact sum of declared camera audio-track durations; each chapter keeps its local PTS"
    out
end

function _p2_exact_videos(videos, sync)
    vs = [Dict{String,Any}(k=>v for (k,v) in w) for w in videos]
    for (v,b) in zip(vs, sync["chapter_bases"]); v["global_start_s"] = b["exact_start_s"]; end
    vs
end

# ------------------------------------------------------------------------------------------
# Stage receipts (resume with exact provenance)

function _p2_outputs(paths; cache)
    asyncmap(p->p2_identity(p; cache=cache, io_lock=false), paths; ntasks=8)
end
function _p2_outputs_current(outputs; verify=false)
    for q in outputs
        p = q["path"]; isfile(p) || return false
        s = stat(p)
        if verify
            p2_sha256(p) == q["sha256"] || return false
        else
            _p2_fingerprint(s) == (q["bytes"],q["mtime"],q["ctime"],q["inode"]) || return false
        end
    end
    true
end

"""Run `f() -> (result::Dict, output_paths)` unless `stages/<name>.json` records the same
request digest and every output still has its recorded identity."""
function _p2_stage(f, dir, name, request; resume=true, verify=false, cache)
    path = joinpath(dir,"stages",name*".json"); digest = _p2_digest(request)
    if resume && isfile(path)
        r = read_json(path)
        if get(r,"status","")=="complete" && get(r,"request_sha256","")==digest && _p2_outputs_current(r["outputs"]; verify=verify)
            return r
        end
    end
    t0 = time()
    result, paths = f()
    receipt = Dict{String,Any}("schema"=>PREPARE2_SCHEMA,"stage"=>name,"status"=>"complete","request"=>request,
        "request_sha256"=>digest,"result"=>result,"outputs"=>_p2_outputs(paths; cache=cache),
        "elapsed_s"=>time()-t0,"completed_utc"=>_p2_now())
    write_json(path, receipt)
    receipt
end
_p2_receipt_ref(r) = Dict("stage"=>r["stage"],"request_sha256"=>r["request_sha256"],"outputs"=>[q["sha256"] for q in r["outputs"]])

function _p2_source_hashes()
    Dict(name=>sha256_file(joinpath(@__DIR__,name)) for name in ("prepare_v2.jl","prepare.jl","srp_review.jl","support.jl"))
end

# ------------------------------------------------------------------------------------------
# Stages

function _p2_audio_stage(dir, infos, ids, device, session; ratio, distance, cache)
    fs = infos[1]["fs"]; bits = infos[1]["bits"]; scale = p2_pcm_scale(bits)
    all(q->q["fs"]==fs && q["bits"]==bits && q["channels"]==5, infos) || error("All WAVs must be 5-channel, same fs and width")
    total = sum(q["samples"] for q in infos)
    pcm = Matrix{Int32}(undef, total, 3)
    detector = Any[]; ranges = UnitRange{Int}[]
    t0 = time()
    for (i,q) in enumerate(infos)
        r = q["start_sample"]+1:q["start_sample"]+q["samples"]; push!(ranges, r)
        t1 = time()
        lock(()->p2_read_pcm(q; out=view(pcm, r, :)), _P2_IO_LOCK)
        push!(detector, Dict{String,Any}("audio_file"=>q["path"],"audio_file_uid"=>ids[i]["file_uid"],"analyzed_samples"=>q["samples"],"read_s"=>time()-t1))
    end
    t1 = time()
    d = p2_detect_take(pcm, ranges; fs=fs, scale=scale, ratio=ratio, distance=distance)
    for (i,q) in enumerate(infos)
        detector[i]["threshold"] = d.thresholds[i]; detector[i]["candidate_count"] = count(==(i), d.file)
    end
    detect_s = time()-t1
    plan = _srv_plan(fs); filt = digitalfilter(Highpass(1000;fs=fs),Butterworth(4))
    results = Vector{Any}(undef, length(d.peaks))
    t2 = time()
    Threads.@threads :dynamic for k in eachindex(d.peaks)
        i = d.file[k]; q = infos[i]; g = d.peaks[k]-1; sample = g - q["start_sample"]
        snip, status, peak_index = p2_snippet(pcm, g, infos, i; fs=fs, scale=scale, filt=filt)
        t2m = prep_minmax(snip); t1m = prep_minmax(snip; corrected=false); tg, closure = prep_gcc(snip; fs=fs)
        srp = review_srp_phat(snip; fs=fs, plan=plan)
        payload = _prep_snippet_bytes(snip)
        results[k] = (; i, k, sample, g, status, peak_index, n=size(snip,1), payload, t2m, t1m, tg, closure, srp,
            height=d.heights[k], threshold=d.thresholds[i])
    end
    estimate_s = time()-t2
    pcm = nothing
    cols = vcat(PREPARE_COLUMNS, PREPARE2_EXTRA_COLUMNS)
    events = DataFrame([c => Any[] for c in cols])
    estimates = NamedTuple[]
    cachepath = joinpath(dir,"event_snippets.f64"); tmp = cachepath*".tmp-$(getpid())"
    open(tmp,"w") do io
        for r in results
            q = infos[r.i]
            offset = position(io); write(io, r.payload)
            id = "$(device)-$(splitext(basename(q["path"]))[1])-s$(r.sample)"
            sha = bytes2hex(SHA.sha256(r.payload))
            row = Dict{Symbol,Any}(c=>missing for c in cols)
            merge!(row, Dict(:event_id=>id,:device=>string(device),:audio_file=>q["path"],:sample_index=>r.sample,
                :audio_time_s=>r.sample/fs,:recording_time_s=>r.g/fs,:fs=>fs,:sync_status=>"sync_failed",
                :peak_envelope=>r.height,:threshold=>r.threshold,:window_status=>r.status,
                :window_source_segments=>JSON.json(_prep_window_sources(infos,r.g,-300:700)),
                :snippet_file=>"event_snippets.f64",:snippet_byte_offset=>offset,:snippet_samples=>r.n,:snippet_channels=>3,
                :snippet_peak_index=>r.peak_index,:snippet_sha256=>sha,
                :minmax2_d1=>r.t2m[1],:minmax2_d2=>r.t2m[2],:minmax2_d3=>r.t2m[3],
                :minmax_d1=>r.t1m[1],:minmax_d2=>r.t1m[2],:minmax_d3=>r.t1m[3],
                :gcc_d1=>r.tg[1],:gcc_d2=>r.tg[2],:gcc_d3=>r.tg[3],:gcc_closure_samples=>r.closure,
                :session=>string(session),:audio_file_uid=>something(ids[r.i]["file_uid"],"")))
            push!(events, row)
            push!(estimates, (event_id=id, snippet_sha256=sha, srp_d1=r.srp.tdoas_samples[1], srp_d2=r.srp.tdoas_samples[2],
                srp_d3=r.srp.tdoas_samples[3], srp_valid=r.srp.valid, srp_status=r.srp.status, srp_score=r.srp.score,
                srp_u=r.srp.uv[1], srp_v=r.srp.uv[2], srp_grid_boundary=r.srp.grid_boundary, gcc_closure_samples=r.closure))
        end
        flush(io); ccall(:fsync,Cint,(Cint,),Base.fd(io))
    end
    mv(tmp, cachepath; force=true)
    # Cross-boundary spacing (prepare_device rule): every candidate stays, conflicts labelled.
    rejected = DataFrame([c => Any[] for c in cols]); accepted = Int[]
    for i in sortperm(events.peak_envelope; rev=true)
        if any(j->abs(events.recording_time_s[i]-events.recording_time_s[j])*events.fs[i] < distance, accepted)
            push!(rejected, events[i,:]); events.window_status[i] = string(events.window_status[i], ";cross_boundary_spacing_rejected")
        else
            push!(accepted, i)
        end
    end
    paths = [cachepath, joinpath(dir,"events_audio.csv"), joinpath(dir,"event_estimates_v2.csv"), joinpath(dir,"rejected_candidates.csv")]
    _prep_atomic_csv(paths[2], events); _prep_atomic_csv(paths[3], DataFrame(estimates)); _prep_atomic_csv(paths[4], rejected)
    Dict("detector"=>detector,"event_count"=>nrow(events),"read_s"=>t1-t0,"detect_s"=>detect_s,"estimate_s"=>estimate_s,
        "detector_definition"=>"prep_detect on the continuous take: per-WAV Q75 threshold, peaks on the concatenated envelope",
        "snippet_cache"=>Dict("path"=>cachepath,"sha256"=>p2_sha256(cachepath),"bytes"=>filesize(cachepath),
            "dtype"=>"Float64","endianness"=>"little","layout"=>"column-major")), paths
end

function _p2_map_stage(dir, events, videos, sync, inputs, device)
    frames = _prep_table(PREPARE_FRAME_COLUMNS)
    if sync["status"] != "valid"
        events.sync_status .= (occursin("inconsistent",sync["status"]) || occursin("coherent",sync["status"])) ? "ambiguous" : "sync_failed"
        return frames
    end
    vs = _p2_exact_videos(videos, sync)
    coverage = Dict(c["video_file"]=>c["coverage"] for c in sync["chapters"])
    framekeys = Dict{Tuple{String,Int},String}()
    for i in 1:nrow(events)
        t = sync["offset_s"] + sync["scale"]*events.recording_time_s[i]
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
        err = prep_sync_uncertainty(sync, events.recording_time_s[i])
        events.sync_error_s[i] = err; events.sync_status[i] = prep_frame_ambiguous(vs, t, err) ? "ambiguous" : "mapped"
    end
    frames
end

"""Extract event frames with prep_extract_frames on contiguous groups, `ntasks` ffmpeg
processes at once. Frames whose PNG already exists with the right size are kept."""
function p2_extract_frames(frames; ffmpeg="/usr/bin/ffmpeg", group_size=24, ntasks=6)
    todo = [i for i in 1:nrow(frames) if !(isfile(frames.image_path[i]) && prep_png_dimensions(frames.image_path[i])==(frames.width[i],frames.height[i]))]
    groups = Vector{Int}[]
    for video in unique(frames.video_file[todo])
        rows = sort([i for i in todo if frames.video_file[i]==video]; by=i->frames.frame_index[i])
        append!(groups, [rows[k:min(k+group_size-1,end)] for k in 1:group_size:length(rows)])
    end
    attempts = asyncmap(g->_p2_extract_group(frames[g,:]; ffmpeg=ffmpeg, batch_size=group_size), groups; ntasks=ntasks)
    (extracted=length(todo), groups=length(groups), retried_groups=count(>(1), attempts), max_attempts=maximum(attempts; init=0))
end

"""prep_extract_frames on one group with bounded retries. ffmpeg 9.0.2 crashed once with
SIGSEGV on a batch that decodes cleanly when rerun alone (2026-11-28, A On GH022080), so a
failed group is retried; every failure is still logged by run_logged. Partial temporaries
of a failed attempt are removed by exact name."""
function _p2_extract_group(df; ffmpeg, batch_size, retries=2)
    for attempt in 1:retries+1
        try
            prep_extract_frames(df; ffmpeg=ffmpeg, batch_size=batch_size)
            return attempt
        catch e
            dir = dirname(df.image_path[1]); stems = [".batch-$(getpid())-$(fid)-" for fid in df.frame_id]
            for name in readdir(dir)
                any(st->startswith(name, st), stems) && endswith(name, ".png") && rm(joinpath(dir, name))
            end
            attempt > retries && rethrow()
            @warn "frame group failed; retrying" attempt first_frame=df.frame_id[1] exception=sprint(showerror, e)[1:min(end,300)]
        end
    end
end

function _p2_tool(args...; operation)
    py = _p2_python(); tool = _p2_session_tool()
    isfile(py) || error("Python environment missing: $py")
    JSON.parse(String(run_logged(Cmd([py, "-I", tool, string.(args)...]); operation=operation, capture=true)))
end

"""Fix the outer split from recording time only, before any annotation is sealed."""
function p2_write_split(dir, events; force=false)
    path = joinpath(dir,"split.json")
    sealed = isfile(joinpath(dir,"annotations.complete.json"))
    train = String[]; heldout = String[]; purged = String[]; blocks = Set{Int}()
    for row in eachrow(events)
        t = Float64(row.recording_time_s); within = mod(t,30.0); id = String(row.event_id)
        if within < 2.0 || within >= 28.0
            push!(purged, id); continue
        end
        b = floor(Int, t/30.0); push!(blocks, b)
        mod(b,5) == 4 ? push!(heldout, id) : push!(train, id)
    end
    split = Dict{String,Any}("schema"=>"clicker-split-v2","rule"=>P2_SPLIT_RULE,"rule_sha256"=>_p2_digest(P2_SPLIT_RULE),
        "train_event_ids"=>train,"heldout_event_ids"=>heldout,"purged_event_ids"=>purged,
        "train_blocks"=>sort([b for b in blocks if mod(b,5)!=4]),"heldout_blocks"=>sort([b for b in blocks if mod(b,5)==4]),
        "events_sha256"=>sha256_file(joinpath(dir,"events.csv")),"annotations_sealed_at_creation"=>sealed,
        "created_utc"=>_p2_now())
    if isfile(path)
        old = read_json(path)
        same = all(k->get(old,k,nothing)==split[k], ("rule_sha256","events_sha256","train_event_ids","heldout_event_ids","purged_event_ids"))
        same && return old
        (sealed && !force) && error("split.json would change after annotations were sealed; refusing")
    end
    sealed && !force && error("Split must be fixed before annotation sealing (annotations.complete.json exists)")
    write_json(path, split)
    split
end

"""
    prepare_session_v2(spec; output_dir, resume=true, verify=false, ...) -> Dict

Streamlined preparation of ONE rig/session. `spec` is a Dict/NamedTuple with `device` ("A"/"B"),
`session` (e.g. "Off"), `wavs` (ordered recorder files of one take) and `videos` (ordered
chapters). Writes the `_pf_load` directory plus v2 sidecars into `output_dir`; every stage is
resumable with exact SHA-256 provenance. `extract_frames=false` stops before PNG decoding.
`audio_limit_s` is not supported: bounded smoke runs pass short excerpt files instead.
"""
function prepare_session_v2(spec; output_dir, resume=true, verify=false, ffmpeg="/usr/bin/ffmpeg", ffprobe="/usr/bin/ffprobe",
        ratio=12.0, distance=15000, sync_min_score=0.08, sync_min_ambiguity=1.15, sync_residual_limit_s=0.015,
        extract_frames=true, frame_tasks=6, expect_size=(2704,1520), lens=true)
    try
        _prepare_session_v2(spec; output_dir, resume, verify, ffmpeg, ffprobe, ratio, distance, sync_min_score,
            sync_min_ambiguity, sync_residual_limit_s, extract_frames, frame_tasks, expect_size, lens)
    catch e
        log_failure("prepare_session_v2 device=$(_p2_get(spec,:device)) session=$(_p2_get(spec,:session)) output=$output_dir", e, catch_backtrace())
        rethrow()
    end
end
_p2_get(spec,k) = spec isa AbstractDict ? get(spec,string(k),get(spec,k,nothing)) : getproperty(spec,k)

function _prepare_session_v2(spec; output_dir, resume, verify, ffmpeg, ffprobe, ratio, distance, sync_min_score,
        sync_min_ambiguity, sync_residual_limit_s, extract_frames, frame_tasks, expect_size, lens)
    T0 = time()
    device = string(_p2_get(spec,:device)); session = string(_p2_get(spec,:session))
    device in ("A","B") || error("device must be A or B")
    wavs = abspath.(collect(String, _p2_get(spec,:wavs))); vids = abspath.(collect(String, _p2_get(spec,:videos)))
    isempty(wavs) && error("No recorder WAVs"); isempty(vids) && error("No camera chapters")
    dir = abspath(output_dir); mkpath(dir); islink(dir) && error("Output directory must not be a symlink")
    for p in vcat(wavs,vids)
        startswith(dir, dirname(p)*"/") && error("Output must be outside the read-only source folder")
    end
    mkpath(joinpath(dir,"stages"))
    cachefile = joinpath(dir,"stages","hash_cache.json"); cache = _p2_load_cache(cachefile)
    sources = _p2_source_hashes()
    config = Dict("device"=>device,"session"=>session,"ratio"=>ratio,"distance"=>distance,"highpass_hz"=>1000,
        "window"=>[-300,700],"physical_channels"=>[3,4,5],"reference_physical_channel"=>5,"c_min_m_s"=>1400,
        "block_s"=>10.0,"margin_s"=>0.25,"snippet_context_samples"=>48000,
        "sync_min_score"=>sync_min_score,"sync_min_ambiguity"=>sync_min_ambiguity,"sync_residual_limit_s"=>sync_residual_limit_s,
        "expect_size"=>collect(expect_size))
    environment = Dict("julia_version"=>string(VERSION),"DSP_version"=>string(Base.pkgversion(DSP)),
        "FFTW_version"=>string(Base.pkgversion(FFTW)),"Peaks_version"=>string(Base.pkgversion(Peaks)),"threads"=>Threads.nthreads())
    timings = Dict{String,Any}()

    # 1. inputs: exact SHA-256 of every source, one serialized sequential read per file; the
    # PCM read and the camera-audio decode that follow then come from the page cache.
    r_inputs = _p2_stage(dir, "inputs", Dict("wavs"=>wavs,"videos"=>vids,"fingerprints"=>[collect(_p2_fingerprint(stat(p))) for p in vcat(wavs,vids)]);
            resume=resume, verify=verify, cache=cache) do
        ids = [p2_wav_ids(p) for p in wavs]
        identities = asyncmap(p->p2_identity(p; cache=cache, verify=verify), vcat(wavs,vids); ntasks=2)
        path = joinpath(dir,"inputs.json")
        write_json(path, Dict("wavs"=>ids,"identities"=>identities))
        Dict("identities"=>identities,"wav_ids"=>ids), [path]
    end
    write_json(cachefile, cache); timings["inputs_s"] = r_inputs["elapsed_s"]
    inputs = r_inputs["result"]["identities"]; ids = r_inputs["result"]["wav_ids"]
    infos = prep_wav_info.(wavs)
    all(q->q["channels"]==5 && q["fs"]==192000, infos) || error("D3 requires five channels at 192 kHz")
    boundaries = prep_boundaries(infos)

    # 2. audio: detection, snippets, minmax/GCC/SRP
    r_audio = _p2_stage(dir, "audio", Dict("inputs"=>[q["sha256"] for q in inputs if q["path"] in wavs],"config"=>config,
            "sources"=>sources,"environment"=>environment); resume=resume, verify=verify, cache=cache) do
        _p2_audio_stage(dir, infos, ids, device, session; ratio=ratio, distance=distance, cache=cache)
    end
    timings["audio_s"] = r_audio["elapsed_s"]

    # 3. video PTS (parallel ffprobe; packet index, no decode)
    r_video = _p2_stage(dir, "video", Dict("inputs"=>[q["sha256"] for q in inputs if q["path"] in vids],"sources"=>sources,
            "expect_size"=>collect(expect_size)); resume=resume, verify=verify, cache=cache) do
        videos = asyncmap(p->p2_video_info(p; ffprobe=ffprobe, expect_size=expect_size), vids; ntasks=4)
        path = joinpath(dir,"videos.json"); write_json(path, videos)
        Dict("chapters"=>length(videos)), [path]
    end
    timings["video_s"] = r_video["elapsed_s"]
    videos = [Dict{String,Any}(v) for v in read_json(joinpath(dir,"videos.json"))]
    for v in videos; v["pts"] = Float64.(v["pts"]); end

    # 4. sync: existing waveform method, exact bases, per-chapter coverage
    r_sync = _p2_stage(dir, "sync", Dict("audio_inputs"=>[q["sha256"] for q in inputs if q["path"] in wavs],
            "video"=>_p2_receipt_ref(r_video),"config"=>config,"sources"=>sources); resume=resume, verify=verify, cache=cache) do
        vs = [Dict{String,Any}(v) for v in videos]
        approx = prep_synchronize(infos, vs; ffmpeg=ffmpeg, sync_min_score=sync_min_score,
            sync_min_ambiguity=sync_min_ambiguity, sync_residual_limit_s=sync_residual_limit_s)
        exact = p2_exact_sync(approx, infos, vs; residual_limit_s=sync_residual_limit_s)
        exact["recorder_timeline"] = Dict("files"=>[Dict("path"=>q["path"],"start_sample"=>q["start_sample"],"samples"=>q["samples"],
            "fs"=>q["fs"],"file_uid"=>ids[i]["file_uid"]) for (i,q) in enumerate(infos)],"boundaries"=>boundaries,
            "definition"=>"sample-concatenated WAVs in the given order; BEXT is diagnostic only")
        exact["convention"] = "t_video_global = scale * t_recorder + offset_s"
        exact["inputs"] = [q for q in inputs]
        p1 = joinpath(dir,"synchronization_approx.json"); p2 = joinpath(dir,"sync_affine.json"); p3 = joinpath(dir,"synchronization.json")
        write_json(p1, approx); write_json(p2, exact); write_json(p3, exact)
        Dict("status"=>exact["status"],"approximate_status"=>approx["status"]), [p1,p2,p3]
    end
    timings["sync_s"] = r_sync["elapsed_s"]
    sync = read_json(joinpath(dir,"sync_affine.json"))

    # 5. event→frame mapping
    r_map = _p2_stage(dir, "map", Dict("audio"=>_p2_receipt_ref(r_audio),"sync"=>_p2_receipt_ref(r_sync),"video"=>_p2_receipt_ref(r_video),
            "sources"=>sources); resume=resume, verify=verify, cache=cache) do
        events = CSV.read(joinpath(dir,"events_audio.csv"), DataFrame; stringtype=String)
        events = DataFrame([c => Vector{Any}(events[!,c]) for c in names(events)])
        frames = _p2_map_stage(dir, events, videos, sync, inputs, device)
        q = joinpath(dir,"events.csv"); f = joinpath(dir,"frames.csv")
        _prep_atomic_csv(q, events); _prep_atomic_csv(f, frames)
        Dict("mapped"=>count(==("mapped"),events.sync_status),"ambiguous"=>count(==("ambiguous"),events.sync_status),
            "status_counts"=>Dict(s=>count(==(s),events.sync_status) for s in unique(events.sync_status)),"frames"=>nrow(frames)), [q,f]
    end
    timings["map_s"] = r_map["elapsed_s"]
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    frames = CSV.read(joinpath(dir,"frames.csv"), DataFrame; stringtype=String)

    # 6. split (label-free, fixed before sealing)
    split = p2_write_split(dir, events)

    # 7. lens identity and orientation per chapter; IORI at each event frame
    r_lens = nothing
    if lens
        r_lens = _p2_stage(dir, "lens", Dict("videos"=>[q["sha256"] for q in inputs if q["path"] in vids],
                "tool_sha256"=>sha256_file(_p2_session_tool()),"gpmf_sha256"=>sha256_file(joinpath(_p2_repo_root(),"tools","gpmf_lens_info.py")));
                resume=resume, verify=verify, cache=cache) do
            out = joinpath(dir,"lens_chapters.json"); odir = joinpath(dir,"orientation")
            res = _p2_tool("lens", "--out", out, "--orientation-dir", odir, vids...; operation="lens/orientation $device $session")
            res, vcat([out], [joinpath(odir, splitext(basename(v))[1]*"_orientation.csv") for v in vids if isfile(joinpath(odir, splitext(basename(v))[1]*"_orientation.csv"))])
        end
        r_iori = _p2_stage(dir, "iori", Dict("map"=>_p2_receipt_ref(r_map),"lens"=>_p2_receipt_ref(r_lens),
                "tool_sha256"=>sha256_file(_p2_session_tool())); resume=resume, verify=verify, cache=cache) do
            out = joinpath(dir,"event_iori.csv")
            res = _p2_tool("iori", "--events", joinpath(dir,"events.csv"), "--orientation-dir", joinpath(dir,"orientation"), "--out", out;
                operation="event IORI $device $session")
            res, [out]
        end
        timings["lens_s"] = r_lens["elapsed_s"] + r_iori["elapsed_s"]
    end

    # 8. frames for events only (parallel ffmpeg)
    r_frames = nothing
    if extract_frames && nrow(frames) > 0
        r_frames = _p2_stage(dir, "frames", Dict("map"=>_p2_receipt_ref(r_map),"sources"=>sources); resume=resume, verify=verify, cache=cache) do
            r = p2_extract_frames(frames; ffmpeg=ffmpeg, ntasks=frame_tasks)
            Dict("extracted"=>r.extracted,"frames"=>nrow(frames),"groups"=>r.groups,"retried_groups"=>r.retried_groups,
                "max_attempts"=>r.max_attempts), String.(frames.image_path)
        end
        timings["frames_s"] = r_frames["elapsed_s"]
    end
    write_json(cachefile, cache)

    # 9. session.json, prepare_metadata.json, prepare_manifest.json (read_event_snippet-compatible)
    lensinfo = lens ? read_json(joinpath(dir,"lens_chapters.json")) : Dict{String,Any}()
    chapters = get(lensinfo,"chapters",Any[])
    single(key) = (v = unique([get(c,key,nothing) for c in chapters]); length(v)==1 ? v[1] : v)
    sessionjson = Dict{String,Any}("schema"=>"clicker-session-v2","device"=>device,"session"=>session,
        "eis_mode"=>single("EISA"),"eis_enabled"=>single("EISE"),"zfov_deg"=>single("ZFOV"),"lens_mode"=>single("VFOV"),
        "CASN"=>single("CASN"),"chapters"=>chapters,
        "sync_model"=>Dict("path"=>joinpath(dir,"sync_affine.json"),"sha256"=>sha256_file(joinpath(dir,"sync_affine.json")),
            "status"=>sync["status"],"scale"=>get(sync,"scale",nothing),"offset_s"=>get(sync,"offset_s",nothing),"drift_ppm"=>get(sync,"drift_ppm",nothing)),
        "iori"=>lens ? Dict("path"=>joinpath(dir,"event_iori.csv"),"sha256"=>sha256_file(joinpath(dir,"event_iori.csv")),
            "orientation_dir"=>joinpath(dir,"orientation"),"time_basis"=>"frame_pts_s (chapter-local PTS of the event frame); slerp of bracketing IORI samples") : nothing,
        "split"=>Dict("path"=>joinpath(dir,"split.json"),"sha256"=>sha256_file(joinpath(dir,"split.json")),"rule_sha256"=>split["rule_sha256"],"created_utc"=>split["created_utc"]),
        "recorder_files"=>ids,"inputs"=>inputs,"timings_s"=>timings)
    write_json(joinpath(dir,"session.json"), sessionjson)
    meta = Dict("wav_files"=>infos,"boundaries"=>boundaries,"detector"=>r_audio["result"]["detector"],"videos"=>videos,
        "time_origin"=>"zero; PCM concatenated by exact byte count",
        "tdoa_units"=>"recorder samples; positive=later; relative selected3 physical5",
        "snippet_cache_encoding"=>"Float64 little-endian, column-major, zero-origin byte offsets; local zero-phase filtering with 48000-sample context on the concatenated take; no header",
        "image_coordinates"=>"original 2704x1520, zero-origin x right y down","preparation"=>PREPARE2_SCHEMA)
    write_json(joinpath(dir,"prepare_metadata.json"), meta)
    outputs = [joinpath(dir,n) for n in ("event_snippets.f64","events.csv","frames.csv","rejected_candidates.csv","synchronization.json",
        "prepare_metadata.json","sync_affine.json","event_estimates_v2.csv","split.json","session.json")]
    extract_frames && append!(outputs, String.(frames.image_path))
    for q in inputs
        _p2_fingerprint(stat(q["path"])) == (q["bytes"],q["mtime"],q["ctime"],q["inode"]) || error("Input changed during preparation: $(q["path"])")
    end
    complete = extract_frames && sync["status"]=="valid"
    inventory = asyncmap(p->p2_identity(p; cache=cache, io_lock=false), outputs; ntasks=8)
    write_json(cachefile, cache)
    manifest = Dict{String,Any}("status"=>complete ? "complete" : "bounded_or_unmapped","schema"=>PREPARE2_SCHEMA,
        "request"=>Dict("schema"=>PREPARE2_SCHEMA,"inputs"=>inputs,"config"=>config,"environment"=>environment,"sources"=>sources),
        "completed_utc"=>_p2_now(),"events_csv"=>joinpath(dir,"events.csv"),"frames_csv"=>joinpath(dir,"frames.csv"),
        "event_count"=>nrow(events),"frame_count"=>nrow(frames),"mapped_count"=>count(==("mapped"),events.sync_status),
        "sync_status"=>sync["status"],"snippet_cache"=>r_audio["result"]["snippet_cache"],"outputs"=>inventory,
        "stage_receipts"=>[joinpath(dir,"stages",n*".json") for n in ("inputs","audio","video","sync","map","lens","iori","frames") if isfile(joinpath(dir,"stages",n*".json"))],
        "elapsed_s"=>time()-T0,"timings_s"=>timings)
    write_json(joinpath(dir,"prepare_manifest.json"), manifest)
    manifest
end

"""Prepare several sessions in one process (large reads serialized, compute parallel), then
cross-check A/B pairs of the same session. `specs` is a vector of session specs; outputs go
to `output_root/<session>/<device>`."""
function prepare_sessions_v2(specs; output_root, cross_check=true, kwargs...)
    results = Dict{String,Any}()
    for spec in specs
        dev = string(_p2_get(spec,:device)); ses = string(_p2_get(spec,:session))
        results["$ses/$dev"] = prepare_session_v2(spec; output_dir=joinpath(output_root,ses,dev), kwargs...)
    end
    if cross_check
        for ses in unique(string(_p2_get(s,:session)) for s in specs)
            a = joinpath(output_root,ses,"A"); b = joinpath(output_root,ses,"B")
            isfile(joinpath(a,"events.csv")) && isfile(joinpath(b,"events.csv")) || continue
            results["$ses/cross"] = p2_cross_device_match(a, b; out_dir=joinpath(output_root,ses))
        end
    end
    results
end

# ------------------------------------------------------------------------------------------
# A/B cross-check: the same click heard by both rigs

function _p2_absolute_video_times(dir)
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    videos = read_json(joinpath(dir,"videos.json"))
    c = get(first(videos),"creation_time",nothing); c === nothing && error("First chapter lacks creation_time: $dir")
    t0 = Dates.datetime2unix(DateTime(replace(c, r"\.\d+Z?$"=>"", "Z"=>"")))
    keep = findall(s->s in ("mapped","ambiguous"), events.sync_status)
    (ids=String.(events.event_id[keep]), t=t0 .+ Float64.(events.video_global_time_s[keep]), creation=c)
end

"""Match events heard by both rigs. Prior: chapter-1 creation times (±`prior_s`). The offset
is the mode of pairwise differences (1 ms bins), refined by a linear fit on pairs within
`coarse_tol_s` and re-matched within `tol_s` (acoustic path differences are a few ms).
Writes cross_device_matches.csv and cross_device_summary.json. Advisory only: nothing here
changes events, frames or the split."""
function p2_cross_device_match(dir_a, dir_b; out_dir, prior_s=2.0, coarse_tol_s=0.02, tol_s=0.005)
    A = _p2_absolute_video_times(dir_a); B = _p2_absolute_video_times(dir_b)
    diffs = Float64[]
    for ta in A.t
        lo = searchsortedfirst(B.t, ta-prior_s); hi = searchsortedlast(B.t, ta+prior_s)
        for k in lo:hi; push!(diffs, B.t[k]-ta); end
    end
    summary = Dict{String,Any}("dir_a"=>abspath(dir_a),"dir_b"=>abspath(dir_b),"n_a"=>length(A.t),"n_b"=>length(B.t),
        "creation_a"=>A.creation,"creation_b"=>B.creation,"prior_s"=>prior_s)
    rows = NamedTuple[]
    if isempty(diffs)
        summary["status"] = "no_candidate_pairs"
    else
        edges = -prior_s:0.001:prior_s
        counts = zeros(Int, length(edges))
        for d in diffs; counts[clamp(round(Int,(d+prior_s)/0.001)+1,1,length(edges))] += 1; end
        smooth = [sum(@view counts[max(1,i-10):min(end,i+10)]) for i in eachindex(counts)]   # 21 ms window
        k = argmax(smooth); delta = edges[k]
        second = maximum([smooth[i] for i in eachindex(smooth) if abs(i-k) > 40]; init=0)
        pairs = Tuple{Int,Int}[]
        for (i,ta) in enumerate(A.t)
            j = searchsortedfirst(B.t, ta+delta-coarse_tol_s)
            j <= length(B.t) && abs(B.t[j]-ta-delta) <= coarse_tol_s && push!(pairs,(i,j))
        end
        if length(pairs) >= 3
            x = [A.t[i] for (i,_) in pairs] .- A.t[1]; y = [B.t[j]-A.t[i] for (i,j) in pairs]
            b = length(unique(x)) > 1 ? cov(x,y)/var(x) : 0.0; a = mean(y) - b*mean(x)
        else
            a = delta; b = 0.0
        end
        used = Set{Int}()
        for (i,ta) in enumerate(A.t)
            pred = ta + a + b*(ta-A.t[1])
            j = searchsortedfirst(B.t, pred-tol_s)
            if j <= length(B.t) && abs(B.t[j]-pred) <= tol_s && !(j in used)
                push!(used, j); push!(rows, (event_id_a=A.ids[i], event_id_b=B.ids[j], residual_s=B.t[j]-pred))
            end
        end
        summary["status"] = isempty(rows) ? "no_matches" : "matched"
        summary["mode_offset_s"] = delta; summary["mode_count_21ms"] = smooth[k]; summary["second_mode_count_21ms"] = second
        summary["mode_ambiguity_ratio"] = smooth[k]/max(second,1)
        summary["offset_s"] = a; summary["relative_drift_ppm"] = b*1e6
        summary["n_matched"] = length(rows); summary["fraction_a_matched"] = length(rows)/max(length(A.t),1)
        summary["fraction_b_matched"] = length(rows)/max(length(B.t),1)
        summary["residual_rms_ms"] = isempty(rows) ? nothing : 1e3*sqrt(mean(abs2,[r.residual_s for r in rows]))
        summary["interpretation"] = "advisory: events heard by one rig only may be echoes/noise or out of the other rig's video; nothing is excluded automatically"
    end
    mkpath(out_dir)
    csv = joinpath(out_dir,"cross_device_matches.csv")
    _prep_atomic_csv(csv, isempty(rows) ? DataFrame(event_id_a=String[],event_id_b=String[],residual_s=Float64[]) : DataFrame(rows))
    summary["matches_csv"] = csv; summary["matches_sha256"] = sha256_file(csv)
    write_json(joinpath(out_dir,"cross_device_summary.json"), summary)
    summary
end

# ------------------------------------------------------------------------------------------
# After sealing: estimator_review.csv for the v2 fitters (gcc + srp, plus minmax2)

"""Write `estimator_review.csv` (columns _mr_load reads: event_id, frame_id, method, fs,
split, d1, d2, d3, estimator_valid, snippet_sha256, plus status/score) for every event with
a frame and a train/heldout split. Requires sealed annotations so that the review binds the
exact annotation hashes; the split itself comes from split.json (fixed before sealing)."""
function p2_write_estimator_review(dir)
    dir = abspath(dir)
    complete = joinpath(dir,"annotations.complete.json"); isfile(complete) || error("Seal annotations first: $complete")
    split = read_json(joinpath(dir,"split.json"))
    split["events_sha256"] == sha256_file(joinpath(dir,"events.csv")) || error("split.json does not bind the current events.csv")
    assigned = Dict{String,String}()
    for id in split["train_event_ids"]; assigned[id] = "train"; end
    for id in split["heldout_event_ids"]; assigned[id] = "heldout"; end
    events = CSV.read(joinpath(dir,"events.csv"), DataFrame; stringtype=String)
    est = CSV.read(joinpath(dir,"event_estimates_v2.csv"), DataFrame; stringtype=String)
    lookup = Dict(String(r.event_id)=>r for r in eachrow(est))
    rows = NamedTuple[]
    for r in eachrow(events)
        id = String(r.event_id); haskey(assigned,id) || continue
        ismissing(r.frame_id) && continue
        e = lookup[id]; String(e.snippet_sha256) == String(r.snippet_sha256) || error("estimate/snippet identity mismatch: $id")
        for method in ("minmax2","gcc","srp")
            d = method == "srp" ? [e.srp_d1,e.srp_d2,e.srp_d3] : [r[Symbol(method*"_d$j")] for j in 1:3]
            valid = method == "srp" ? (e.srp_valid === true || string(e.srp_valid)=="true") : all(x->!ismissing(x) && isfinite(x), d) && abs(d[3]) <= 1e-12
            push!(rows, (event_id=id, frame_id=String(r.frame_id), method=method, fs=r.fs, split=assigned[id],
                d1=_pf_number(d[1]), d2=_pf_number(d[2]), d3=_pf_number(d[3]), estimator_valid=valid,
                estimator_status=method=="srp" ? String(e.srp_status) : valid ? "stored_preparation_estimate" : "invalid_stored_delays",
                srp_score=method=="srp" ? _pf_number(e.srp_score) : NaN, snippet_sha256=String(r.snippet_sha256), sync_status=String(r.sync_status)))
        end
    end
    path = joinpath(dir,"estimator_review.csv"); _prep_atomic_csv(path, DataFrame(rows))
    receipt = Dict("schema"=>"clicker-estimator-review-v2","path"=>path,"sha256"=>sha256_file(path),
        "events_sha256"=>split["events_sha256"],"split_sha256"=>sha256_file(joinpath(dir,"split.json")),
        "annotations_complete_sha256"=>sha256_file(complete),"estimates_sha256"=>sha256_file(joinpath(dir,"event_estimates_v2.csv")),
        "population"=>"every event with a frame and a train/heldout split; the fitter intersects with its eligibility",
        "created_utc"=>_p2_now())
    write_json(joinpath(dir,"estimator_review_v2.json"), receipt)
    receipt
end
