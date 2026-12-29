# Which camera and which setting recorded a video, read from the file itself with ffprobe and ffmpeg. Read-only.
#
# Julia version of two Python tools, so that a normal run needs no Python. The records have the same keys and values:
# - `identify_media`, `match_rig_media`: tools/media_identity.py (`identify`, `match_rig`)
# - `gopro_info`: tools/gpmf_lens_info.py (`info_for`)
# The Python tools stay as they are: the calibration app uses them, and the frozen calibration records name them.
# test/calibrate_rig/prepare/test_camera_identity.jl compares the two.

const CI_SCHEMA = "calibrate_rig/media_identity/1"

# container tags that name the maker, model and serial number, first match wins (lower-case keys)
const CI_MAKE_TAGS = ("com.apple.quicktime.make", "make", "manufacturer", "com.android.manufacturer", "encoder_make")
const CI_MODEL_TAGS = ("com.apple.quicktime.model", "model", "com.android.model", "device_model", "camera_model")
const CI_SERIAL_TAGS = ("com.apple.quicktime.serial", "serial", "serial_number", "camera_serial_number",
    "com.apple.quicktime.camera.identifier", "device_serial")
const CI_STABILISATION_TAGS = ("stabilization", "stabilisation", "com.apple.quicktime.video-stabilization", "eis",
    "image_stabilization")
const CI_COVER_DISPOSITIONS = ("attached_pic", "timed_thumbnails")

_ci_first_chars(text, n) = first(strip(text), n)

"ffprobe's report on a file. Error when ffprobe is missing or cannot read the file."
function _ci_ffprobe(path)
    exe = get(ENV, "FFPROBE", "")
    exe = isempty(exe) ? "ffprobe" : exe
    Sys.which(exe) === nothing && error("ffprobe (part of FFmpeg) is not installed or not on the PATH. " *
        "Install FFmpeg, or set FFPROBE to the full path of ffprobe.")
    out = IOBuffer(); err = IOBuffer()
    process = run(pipeline(ignorestatus(`$exe -v error -print_format json -show_format -show_streams $path`);
        stdout=out, stderr=err))
    if !success(process)
        reason = _ci_first_chars(String(take!(err)), 300)
        throw(ArgumentError("ffprobe could not read this file: " * (isempty(reason) ? "no output" : reason)))
    end
    return JSON.parse(String(take!(out)))
end

"The value of a key, with `nothing` for a missing one, as `dict.get` in Python."
_ci_get(d, key) = d isa AbstractDict ? get(d, key, nothing) : nothing
_ci_dict(x) = x isa AbstractDict ? x : Dict{String,Any}()
_ci_list(x) = x isa AbstractVector ? x : Any[]

"\"60000/1001\" as a number; `nothing` when it is not one."
function _ci_rate(text)
    parts = split(string(something(text, "0/1")), '/')
    length(parts) == 2 || return nothing
    num, den = tryparse(Float64, parts[1]), tryparse(Float64, parts[2])
    return num === nothing || den === nothing || den == 0 ? nothing : num / den
end

_ci_fps(rate) = rate === nothing || rate == 0 ? nothing : round(rate; digits=4)
_ci_float(x) = x === nothing || x == "" ? nothing : x isa Real ? Float64(x) : parse(Float64, x)
_ci_integer(x) = x isa Integer ? Int(x) : x isa AbstractString ? tryparse(Int, x) : nothing

"The tags of several ffprobe blocks with lower-case names; the first block that has a tag wins."
function _ci_tags(blocks...)
    out = Dict{String,Any}()
    for block in blocks, (k, v) in sort!(collect(_ci_dict(_ci_get(block, "tags"))); by=first)
        get!(out, lowercase(k), v)
    end
    return out
end

function _ci_pick(tags, names)
    for name in names
        value = get(tags, name, nothing)
        value === nothing || value == "" || return String(strip(string(value)))
    end
    return nothing
end

function _ci_rotation(stream)
    rotate = get(_ci_tags(stream), "rotate", nothing)
    angle = rotate === nothing ? nothing : tryparse(Float64, string(rotate))
    angle === nothing || return mod(trunc(Int, angle), 360)
    for side in _ci_list(_ci_get(stream, "side_data_list"))
        value = _ci_get(side, "rotation")
        angle = value === nothing ? nothing : tryparse(Float64, string(value))
        angle === nothing || return mod(round(Int, -angle), 360)      # display matrix: negative = clockwise
    end
    return 0
end

"A video stream that is not a cover picture."
function _ci_is_video(s)
    _ci_get(s, "codec_type") == "video" || return false
    disposition = _ci_dict(_ci_get(s, "disposition"))
    any(k -> !(get(disposition, k, 0) in (0, nothing, false)), CI_COVER_DISPOSITIONS) && return false
    still = _ci_get(s, "codec_name") in ("mjpeg", "png", "bmp")
    return !(still && something(_ci_rate(_ci_get(s, "avg_frame_rate")), 0.0) <= 0)
end

# ---- GoPro metadata (GPMF) -----------------------------------------------------------------------------------------

const CI_GPMF_SECONDS = 5
const CI_NUMBER_TYPES = Dict('b' => Int8, 'B' => UInt8, 's' => Int16, 'S' => UInt16, 'l' => Int32, 'L' => UInt32,
    'j' => Int64, 'J' => UInt64, 'f' => Float32, 'd' => Float64)

_ci_latin1(bytes) = String(Char.(bytes))
_ci_text(bytes) = String(strip(rstrip(==('\0'), _ci_latin1(bytes))))
_ci_big_endian(T, bytes) = ntoh(only(reinterpret(T, bytes[1:sizeof(T)])))
_ci_plain(x::Integer) = x <= typemax(Int) ? Int(x) : x
_ci_plain(x::AbstractFloat) = Float64(x)

function _ci_gpmf_value(type, size, repeat, payload)
    type == 'c' && return _ci_text(payload)
    T = get(CI_NUMBER_TYPES, type, nothing)
    T === nothing && return bytes2hex(payload)          # dates, four-letter codes, ids and unknown types: the bytes
    values = Any[]
    for i in 0:repeat-1
        size >= sizeof(T) || break
        push!(values, _ci_plain(_ci_big_endian(T, payload[i*size+1:(i+1)*size])))
    end
    return length(values) == 1 ? only(values) : values
end

"All tags of a GPMF block, nested ones too: name => its distinct values (the first 20)."
function _ci_gpmf_tags!(out, data; depth=0, max_depth=12)
    pos = 0
    while pos + 8 <= length(data)
        name = _ci_latin1(data[pos+1:pos+4])
        type, size = Char(data[pos+5]), Int(data[pos+6])
        repeat = Int(_ci_big_endian(UInt16, data[pos+7:pos+8]))
        pos += 8
        len = size * repeat
        pos + len <= length(data) || break
        payload = data[pos+1:pos+len]
        if type == '\0'
            depth < max_depth && _ci_gpmf_tags!(out, payload; depth=depth + 1, max_depth=max_depth)
        else
            value = _ci_gpmf_value(type, size, repeat, payload)
            values = get!(() -> Any[], out, name)
            value in values || length(values) >= 20 || push!(values, value)
        end
        pos += (len + 3) & ~3
    end
    return out
end

"`(name, first, last)` of the boxes of an MP4 file between two positions. Reads only the headers."
function _ci_boxes(io, start, stop)
    boxes = Tuple{String,Int,Int}[]
    pos = start
    while pos + 8 <= stop
        seek(io, pos)
        header = read(io, 8)
        length(header) == 8 || break
        size = UInt64(_ci_big_endian(UInt32, header[1:4]))
        header_size = 8
        if size == 1
            long = read(io, 8)
            length(long) == 8 || break
            size = _ci_big_endian(UInt64, long); header_size = 16
        elseif size == 0
            size = UInt64(stop - pos)
        end
        size >= header_size || break
        next = size > stop - pos ? stop : pos + Int(size)      # a damaged size can point beyond the end
        push!(boxes, (_ci_latin1(header[5:8]), pos + header_size, next))
        pos = next
    end
    return boxes
end

"The small boxes of moov/udta, where a GoPro keeps its settings: name => bytes (`nothing` above 4 MB)."
function _ci_udta(path)
    out = Dict{String,Any}()
    open(path) do io
        for (name, a, b) in _ci_boxes(io, 0, filesize(path))
            name == "moov" || continue
            for (inner, c, d) in _ci_boxes(io, a, b)
                inner == "udta" || continue
                for (box, e, f) in _ci_boxes(io, c, d)
                    out[box] = f - e > 4 * 1024 * 1024 ? nothing : (seek(io, e); read(io, max(0, f - e)))
                end
            end
        end
    end
    return out
end

function _ci_box_info(bytes, name)
    bytes === nothing && return nothing
    info = Dict{String,Any}("hex" => bytes2hex(bytes), "bytes" => length(bytes))
    if name in ("FIRM", "LENS")
        text = rstrip(==('\0'), _ci_latin1(bytes))
        !isempty(text) && all(c -> 32 <= Int(c) < 127, text) && (info["ascii"] = String(strip(text)))
    end
    return info
end

"The first seconds of the GoPro data stream: `(bytes, format, error text)`."
function _ci_gpmf_head(path, index)
    Sys.which("ffmpeg") === nothing && return UInt8[], nothing, "ffmpeg is not installed or not on the PATH"
    problem = ""
    for format in ("rawvideo", "data")
        out = IOBuffer(); err = IOBuffer()
        process = run(pipeline(ignorestatus(
            `ffmpeg -nostdin -v error -t $CI_GPMF_SECONDS -i $path -map 0:$index -c copy -f $format pipe:1`); stdout=out, stderr=err))
        bytes = take!(out)
        success(process) && !isempty(bytes) && return bytes, format, nothing
        problem = String(_ci_first_chars(String(take!(err)), 300))
    end
    return UInt8[], nothing, problem
end

"Lens mode, zoom, name and model from the tags of one GPMF block; `overwrite` lets this block win over an earlier one."
function _ci_gpmf_fields!(rec, tags, source; overwrite=false)
    for k in ("VFOV", "ZFOV")
        values = get(tags, k, Any[])
        (isempty(values) || !(overwrite || rec[k] === nothing)) && continue
        rec[k] = first(values); rec[k*"_distinct"] = values; rec[k*"_source"] = source
    end
    for k in ("DVNM", "MINF")
        values = get(tags, k, Any[])
        (isempty(values) || !(overwrite || rec[k] === nothing)) && continue
        rec[k] = first(values)
    end
    return rec
end

"""
    gopro_info(path) -> Dict

What a GoPro wrote about itself and its settings into an MP4 file: lens mode `VFOV`, zoom `ZFOV` (degrees), serial number
`CASN`, stabilisation (`udta_gpmf["EISA"]`), firmware and more. Never fails: `errors` says what could not be read.
"""
function gopro_info(path::AbstractString)
    rec = Dict{String,Any}(k => nothing for k in ("chapter", "counter", "width", "height", "fps", "duration_s",
        "creation_time", "gpmd_index", "VFOV", "VFOV_distinct", "VFOV_source", "ZFOV", "ZFOV_distinct", "ZFOV_source",
        "DVNM", "MINF", "FIRM", "LENS", "CAME", "SETT", "MUID", "HMMT", "CASN", "LINF", "FMWR", "PRJT",
        "gpmf_string_tags", "udta_gpmf", "udta_children", "gpmf_format"))
    rec["path"] = String(path); rec["filename"] = basename(path); rec["errors"] = Any[]
    m = match(r"^G[HX](\d{2})(\d{4})\.MP4$"i, rec["filename"])
    m === nothing || (rec["chapter"] = parse(Int, m[1]); rec["counter"] = parse(Int, m[2]))
    report = try
        _ci_ffprobe(path)
    catch err
        err isa InterruptException && rethrow()
        push!(rec["errors"], err isa ArgumentError ? err.msg : sprint(showerror, err))
        return rec
    end
    format = _ci_dict(_ci_get(report, "format"))
    duration = _ci_float(_ci_get(format, "duration"))
    rec["duration_s"] = duration === nothing ? nothing : round(duration; digits=3)
    rec["creation_time"] = _ci_get(_ci_get(format, "tags"), "creation_time")
    for s in _ci_list(_ci_get(report, "streams"))
        if _ci_get(s, "codec_type") == "video" && rec["width"] === nothing
            rec["width"], rec["height"] = _ci_get(s, "width"), _ci_get(s, "height")
            rate = _ci_rate(something(_ci_get(s, "avg_frame_rate"), _ci_get(s, "r_frame_rate"), "0/1"))
            rec["fps"] = rate === nothing ? nothing : round(rate; digits=4)
            rec["creation_time"] === nothing && (rec["creation_time"] = _ci_get(_ci_get(s, "tags"), "creation_time"))
        end
        _ci_get(s, "codec_tag_string") == "gpmd" && rec["gpmd_index"] === nothing && (rec["gpmd_index"] = s["index"])
    end
    if rec["gpmd_index"] === nothing
        push!(rec["errors"], "no gpmd stream")
    else
        bytes, rec["gpmf_format"], problem = _ci_gpmf_head(path, rec["gpmd_index"])
        if rec["gpmf_format"] === nothing
            push!(rec["errors"], "gpmf read failed: $problem")
        else
            tags = _ci_gpmf_tags!(Dict{String,Any}(), bytes)
            _ci_gpmf_fields!(rec, tags, "stream_head")
            rec["gpmf_string_tags"] = Dict{String,Any}(k => v for (k, v) in tags
                if all(x -> x isa AbstractString, v) && !(k in ("DVNM", "MINF")))
        end
    end
    try
        boxes = _ci_udta(path)
        rec["udta_children"] = sort!(collect(keys(boxes)))
        for k in ("FIRM", "LENS", "CAME", "SETT", "MUID", "HMMT")
            haskey(boxes, k) && (rec[k] = _ci_box_info(boxes[k], k))
        end
        block = get(boxes, "GPMF", nothing)
        if block !== nothing && !isempty(block)
            tags = _ci_gpmf_tags!(Dict{String,Any}(), block)
            rec["udta_gpmf"] = tags
            _ci_gpmf_fields!(rec, tags, "udta/GPMF"; overwrite=true)       # the file header knows the lens mode best
            for k in ("CASN", "LINF", "FMWR", "PRJT")
                rec[k] = haskey(tags, k) ? first(tags[k]) : nothing
            end
        end
    catch err
        err isa InterruptException && rethrow()
        push!(rec["errors"], "udta read failed: " * sprint(showerror, err))
    end
    return rec
end

# ---- identity of one file ------------------------------------------------------------------------------------------

"What `identify_media` keeps of `gopro_info`; `nothing` when the file has no usable GoPro data."
function _ci_gopro(path)
    rec = try
        gopro_info(path)
    catch err                                           # GoPro data is optional: never a reason to stop
        err isa InterruptException && rethrow()
        return Dict{String,Any}("errors" => Any["gpmf read failed: " * sprint(showerror, err)], "usable" => false)
    end
    udta = _ci_dict(rec["udta_gpmf"])
    head(x) = x isa AbstractVector && !isempty(x) ? first(x) : x
    gp = Dict{String,Any}("CASN" => rec["CASN"], "CAME" => rec["CAME"], "LINF" => rec["LINF"],
        "EISA" => head(get(udta, "EISA", nothing)), "EISE" => head(get(udta, "EISE", nothing)),
        "ZFOV" => rec["ZFOV"], "VFOV" => rec["VFOV"], "FMWR" => rec["FMWR"], "errors" => rec["errors"])
    known = _ci_present(gp["CASN"]) || _ci_present(gp["EISA"]) || gp["ZFOV"] !== nothing
    known && return gp
    isempty(gp["errors"]) && return nothing
    gp["usable"] = false
    return gp
end

_ci_present(x) = !(x === nothing || x == "" || x == 0 || x isa AbstractVector && isempty(x))

"""
    identify_media(path) -> Dict

Which camera recorded a file and with which setting: kind (`video`, `audio`, `unreadable`), length, sound streams,
`camera_identity`, `camera_key`, `setting_identity`, `stabilisation`. A file that cannot be read gets `reason`.
Contract: docs/calibrate_rig_contract.md, section 2.1.
"""
function identify_media(path::AbstractString)
    path = abspath(String(path))
    rec = Dict{String,Any}("schema" => CI_SCHEMA, "path" => path, "filename" => basename(path), "kind" => "unreadable",
        "reason" => nothing, "bytes" => isfile(path) ? filesize(path) : nothing)
    report = try
        _ci_ffprobe(path)
    catch err
        err isa ArgumentError || rethrow()              # no ffprobe at all: that is not the file's fault
        rec["reason"] = err.msg
        return rec
    end
    streams = _ci_list(_ci_get(report, "streams")); format = _ci_dict(_ci_get(report, "format"))
    videos = filter(_ci_is_video, streams)
    audios = filter(s -> _ci_get(s, "codec_type") == "audio", streams)
    has_gopro_data = any(s -> _ci_get(s, "codec_tag_string") == "gpmd" ||
        occursin("gopro met", lowercase(string(something(_ci_get(_ci_get(s, "tags"), "handler_name"), "")))), streams)
    rec["kind"] = !isempty(videos) ? "video" : !isempty(audios) ? "audio" : "unreadable"
    rec["kind"] == "unreadable" && (rec["reason"] = "no video or audio stream")
    rec["format_name"] = _ci_get(format, "format_name")
    rec["duration_s"] = _ci_float(_ci_get(format, "duration"))
    tags = _ci_tags(format, first(videos, 1)..., first(audios, 1)...)
    rec["creation_time"] = get(tags, "creation_time", nothing)
    rec["audio_streams"] = Any[Dict{String,Any}("index" => _ci_get(s, "index"), "codec" => _ci_get(s, "codec_name"),
        "sample_rate_hz" => _ci_integer(_ci_get(s, "sample_rate")), "channels" => _ci_get(s, "channels"),
        "sample_fmt" => _ci_get(s, "sample_fmt"), "bits_per_raw_sample" => _ci_integer(_ci_get(s, "bits_per_raw_sample")),
        "duration_s" => _ci_float(_ci_get(s, "duration")),
        "start_time_s" => something(_ci_float(_ci_get(s, "start_time")), 0.0)) for s in audios]
    container = nothing
    if !isempty(videos)
        v = first(videos)
        container = Dict{String,Any}("make" => _ci_pick(tags, CI_MAKE_TAGS), "model" => _ci_pick(tags, CI_MODEL_TAGS),
            "serial" => _ci_pick(tags, CI_SERIAL_TAGS), "width" => _ci_get(v, "width"), "height" => _ci_get(v, "height"),
            "fps" => something(_ci_fps(_ci_rate(_ci_get(v, "avg_frame_rate"))), _ci_fps(_ci_rate(_ci_get(v, "r_frame_rate"))), Some(nothing)),
            "codec" => _ci_get(v, "codec_name"), "rotation_deg" => _ci_rotation(v), "has_audio" => !isempty(audios),
            "pix_fmt" => _ci_get(v, "pix_fmt"), "nb_frames" => _ci_integer(_ci_get(v, "nb_frames")))
    end
    gp = has_gopro_data ? _ci_gopro(path) : nothing
    tag = _ci_pick(tags, CI_STABILISATION_TAGS)
    eisa = _ci_get(gp, "EISA")
    stabilisation = if _ci_present(eisa)
        mode = eisa in ("N/A", "Off", "off") ? "Off" : eisa
        Dict{String,Any}("eis_mode" => mode, "stabilised" => mode != "Off", "source" => "gpmf EISA")
    elseif tag !== nothing
        on = !(lowercase(strip(tag)) in ("0", "off", "false", "none", "no"))
        Dict{String,Any}("eis_mode" => tag, "stabilised" => on, "source" => "container tag")
    else
        Dict{String,Any}("eis_mode" => "Off", "stabilised" => false, "source" => "assumed off (no stabilisation metadata)")
    end
    rec["stabilisation"] = stabilisation
    if isempty(videos)
        rec["camera_identity"] = rec["camera_key"] = rec["setting_identity"] = nothing
        return rec
    end
    casn = _ci_get(gp, "CASN")
    source = _ci_present(casn) ? "gpmf" :
        any(k -> _ci_present(container[k]), ("serial", "make", "model")) ? "container" : "user"
    rec["camera_identity"] = Dict{String,Any}("source" => source, "name" => nothing, "container" => container,
        "gpmf" => gp === nothing ? nothing :
            Dict{String,Any}(k => get(gp, k, nothing) for k in ("CASN", "CAME", "LINF", "EISA", "ZFOV", "VFOV")))
    rec["camera_key"] = _ci_present(casn) ? casn : _ci_present(container["serial"]) ? container["serial"] :
        join((something(container[k], "") for k in ("make", "model")), "|")
    rec["setting_identity"] = Dict{String,Any}("eis_mode" => stabilisation["eis_mode"], "zfov_deg" => _ci_get(gp, "ZFOV"),
        "lens_mode" => _ci_get(gp, "VFOV"), "width" => container["width"], "height" => container["height"],
        "fps" => container["fps"], "codec" => container["codec"])
    return rec
end

"""
    identify_media(paths; rig=nothing) -> Vector{Dict}

One record per file; with a rig (a Dict or the path of its JSON file) each video also gets `rig_match`.
"""
function identify_media(paths::AbstractVector; rig=nothing)
    rig isa AbstractString && (rig = JSON.parsefile(rig))
    records = Any[identify_media(path) for path in paths]
    for rec in records
        rig !== nothing && rec["kind"] == "video" && (rec["rig_match"] = match_rig_media(rec, rig))
    end
    return records
end

# ---- does it fit a rig (contract 1.1) ------------------------------------------------------------------------------

_ci_number(x) = x isa Real ? Float64(x) : parse(Float64, string(x))
_ci_show(x) = x === nothing ? "None" : string(x)

"True when a recording's setting satisfies the `match` block of one rig setting."
function media_setting_matches(match, setting)
    for (k, want) in _ci_dict(match)
        have = _ci_get(setting, k)
        have === nothing && return false
        ok = if k == "eis_mode"
            off(x) = string(x) in ("N/A", "Off", "off") ? "Off" : string(x)
            off(have) == off(want)
        elseif k == "zfov_deg"
            abs(_ci_number(have) - _ci_number(want)) <= 0.01
        elseif k == "fps"
            abs(_ci_number(have) - _ci_number(want)) <= 0.005 * _ci_number(want)
        elseif k in ("width", "height")
            _ci_number(have) == _ci_number(want)
        else
            string(have) == string(want)
        end
        ok || return false
    end
    return true
end

function media_camera_matches(match, rec)
    identity = _ci_get(rec, "camera_identity")
    return all(_ci_dict(match)) do (k, want)
        have = k == "casn" ? _ci_get(_ci_get(identity, "gpmf"), "CASN") : _ci_get(_ci_get(identity, "container"), k)
        have !== nothing && string(have) == string(want)
    end
end

"`camera_ok`, `setting_id`, `candidates` and, when the setting is not clear, `message` for one video against a rig."
function match_rig_media(rec, rig)
    camera = _ci_dict(_ci_get(rig, "camera"))
    setting = _ci_dict(_ci_get(rec, "setting_identity"))
    candidates = Any[s["id"] for s in _ci_list(_ci_get(camera, "settings")) if media_setting_matches(_ci_get(s, "match"), setting)]
    out = Dict{String,Any}("camera_ok" => media_camera_matches(_ci_get(camera, "match"), rec), "setting_id" => nothing,
        "candidates" => candidates)
    if !out["camera_ok"]
        out["message"] = "This video does not come from the camera named in the rig settings ($(_ci_show(_ci_get(camera, "name")))). " *
            "Check that you picked the right rig, or edit the camera's serial number there."
    elseif length(candidates) == 1
        out["setting_id"] = only(candidates)
    elseif isempty(candidates)
        out["message"] = "This video's recording mode ($(_ci_describe(setting))) matches none of the rig's settings. " *
            "Pick the setting by hand, or add a new setting in the rig settings."
    else
        out["message"] = "This video matches several rig settings ($(join(candidates, ", "))). Pick the right one by hand."
    end
    return out
end

function _ci_describe(setting)
    value(k) = _ci_show(_ci_get(setting, k))
    parts = ["$(value("width"))x$(value("height"))", "$(value("fps")) fps", value("codec")]
    _ci_get(setting, "eis_mode") in (nothing, "Off") || push!(parts, "stabilisation " * value("eis_mode"))
    _ci_get(setting, "zfov_deg") === nothing || push!(parts, "ZFOV " * value("zfov_deg"))
    return join(parts, ", ")
end
