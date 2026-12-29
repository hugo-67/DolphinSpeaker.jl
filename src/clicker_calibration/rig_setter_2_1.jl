# Persistent rig calibration setters (calibrate_rig, multitdoa spot-check plan §1). The logic behind
# set_rig_calibration! / set_rig_calibration_auto! / clear_rig_calibration! / current_rig_calibration, whose thin
# front functions live in config.jl next to set_device__ophk_acoustic_D3. Like preset_bridge_2_1.jl (T23) this
# file is included many times: definitions only, the one state global is guarded.
#
# Unlike with_clicker_calibration_2_1 (scoped), the activation here stays until clear_rig_calibration!() or a
# later set_device__* call, as the set_device__ presets do. Selection is select_profile_v2_1 (its refusals and
# warnings unchanged); the activation is T23's _activate_clicker_calibration_2_1!.

isdefined(@__MODULE__, :recording_files) || include(joinpath(@__DIR__, "..", "recording_folders.jl"))
isdefined(@__MODULE__, :RIG_CALIBRATION_STATE) || (RIG_CALIBRATION_STATE = nothing)
# 2026-12-08: rig set without a recording = the calibration is chosen for each folder when a runner starts on it
isdefined(@__MODULE__, :RIG_CALIBRATION_PENDING) || (RIG_CALIBRATION_PENDING = nothing)
const _RS21_PER_FOLDER = "set_rig_calibration! (chosen for this folder)"

_rs21_say(msg) = @info "Rig calibration: $msg"

"""`rig` as a validated Dict: a preset id (:A, :B, "gopro_d3_A"), a rig.json path or a Dict."""
function _rs21_load_rig(rig)
    rig isa AbstractDict && return Dict{String,Any}(_clicker_call(:validate_rig, rig))
    s = string(rig)
    isfile(s) && return _clicker_call(:load_rig, s)
    path = try
        _clicker_call(:rig_preset_path, s)
    catch
        error("There is no rig \"$s\". What to do: give a bundled rig (:A or :B), or the path of your rig.json " *
              "(the calibration assistant saves it in <work folder>/rigs/).")
    end
    return _clicker_call(:load_rig, path)
end

_rs21_bundled_rigs() = sort([joinpath(@__DIR__, "rigs", f) for f in readdir(joinpath(@__DIR__, "rigs")) if endswith(f, ".json")])

"""The files of a recording folder without tap tests and earlier results (recording_folders.jl), for split_vid_au."""
_rs21_readdir_2(folder; join=true) = join ? recording_files(folder) : basename.(recording_files(folder))

"""(videos, recorder files) of `recording`: a recording folder or one video file."""
function _rs21_files(recording::AbstractString)
    if isfile(recording)
        return String[abspath(recording)], String[]
    end
    isdir(recording) || error("The recording $recording does not exist. What to do: give the folder that holds the video and the recorder files.")
    vids, auds = Base.invokelatest(split_vid_au, recording; readdir_func=_rs21_readdir_2)
    isempty(vids) && error("No video files were found in $recording. What to do: give the folder that holds the camera's videos.")
    return String.(vids), String.(auds)
end

"""
T29/I21: the recorder files of a recording folder by what the files ARE (ffprobe, as discovery S0 and preparation do),
not by a fixed extension list: every non-video file with a readable sound track, `.mat` recorder files included. The
second half of a `.mat` recording (`_2.mat`) belongs to its `_1.mat` and is not listed. Same order as split_vid_au
(sorted names). Returns `(files, unreadable)`; `unreadable` lists files with a sound-file extension that cannot be read
(a second half too: only the first half of that recording is then used).
"""
function _rs21_recorder_files_2(folder, videos)
    vids = Set(abspath.(videos)); files = String[]; unreadable = String[]
    sound_ext = Set(lowercase.(String.(autypes)))
    paths = [p for p in recording_files(folder) if isfile(p) && !(abspath(p) in vids)]
    second_halves = Set(filter(!isnothing, [_clicker_call(:pg_mat_second_half, p) for p in paths]))
    for p in paths
        half = p in second_halves
        ok = try
            _clicker_call(half ? :pg_mat_header : :pg_audio_info, p); true
        catch
            false
        end
        ok ? (half || push!(files, p)) : (lowercase(splitext(p)[2]) in sound_ext && push!(unreadable, p))
    end
    return files, unreadable
end

"""(videos, recorder files) of a recording folder (or one video file), the recorder files by `_rs21_recorder_files_2`."""
function _rs21_files_2(recording::AbstractString)
    vids, _ = _rs21_files(recording)
    isfile(recording) && return vids, String[]
    auds, bad = _rs21_recorder_files_2(recording, vids)
    isempty(bad) || error("These sound files cannot be read: $(join(basename.(bad), ", ")). What to do: check that they are " *
        "complete recorder files (copy them again from the recorder), or move them out of the folder.")
    return vids, auds
end

"""
    _rs21_session_files_2(folder, rig) -> (; videos, audio, left_out)

The files of a recording folder that can be analysed with `rig` (`nothing`: no rig), so that one bad file does not stop
the folder. Nothing in the folder is changed. `left_out` maps the names of the other files to the reason:
- recorder files that cannot be read, or that have another channel count than the rig's recorder (unless all have);
- with a per-recording sync (the old device), an empty video, a video without its sound file or a sound file without
  its video. The pairs are found by the date and time in the file names; names without one are paired in order, as
  before.
A recorder that runs through (rigs A and B) writes files that follow each other without a gap. So after a bad file
between two good ones the later ones are left out too: without it, their place in time is not known.
"""
function _rs21_session_files_2(folder, rig)
    videos, _ = _rs21_files(folder)
    audio, unreadable = _rs21_recorder_files_2(folder, videos)
    left_out = Dict{String,String}(basename(p) => "unreadable: check that it is a complete recorder file " *
        "(copy it again from the recorder)" for p in unreadable)
    isempty(audio) && error("No readable recorder file was found in $folder. What to do: check that it holds the recorder's sound files." *
        (isempty(unreadable) ? "" : " These cannot be read: $(join(basename.(unreadable), ", "))."))
    rig === nothing && return (; videos, audio, left_out)

    wanted = get(get(rig["array"], "recorder", Dict()), "n_channels", nothing)
    channels = [Int(_clicker_call(:pg_audio_info, p)["channels"]) for p in audio]
    if wanted !== nothing && Int(wanted) in channels
        for (p, n) in zip(audio, channels)
            n == wanted || (left_out[basename(p)] = "it has $n channel(s), this rig's recorder has $wanted: not an original recorder file")
        end
        audio = audio[channels .== wanted]
    end

    if get(get(rig, "sync", Dict()), "mode", "continuous") == "per_recording"
        for p in filter(p -> filesize(p) == 0, videos)
            left_out[basename(p)] = "the video is empty (0 bytes)"
        end
        filter!(p -> filesize(p) > 0, videos)
        isempty(videos) && error("Every video in $folder is empty (0 bytes). What to do: copy them again from the camera.")
        videos, audio = _rs21_pair_by_time_2!(left_out, videos, audio)
    else
        all_sound = sort!(vcat(audio, filter(p -> !(p in audio) && haskey(left_out, basename(p)), recording_files(folder))))
        kept = findall(in(audio), all_sound)
        gap = findfirst(!in(kept), first(kept):last(kept))
        if gap !== nothing
            bad = first(kept) + gap - 1
            for p in all_sound[filter(>(bad), kept)]
                left_out[basename(p)] = "it was recorded after $(basename(all_sound[bad])), which cannot be used, so its place in time is not known"
            end
            audio = all_sound[filter(<(bad), kept)]
        end
    end
    return (; videos, audio, left_out)
end

"""The videos and recorder files that share the date and time in their names, in time order; the others go to `left_out`.
Several sound files of one time are copies of the same recording: the recorder's own `.mat` is preferred, then FLAC."""
function _rs21_pair_by_time_2!(left_out, videos, audio)
    time_of(p) = (m = match(RS21_NAME_TIME_RE_2, basename(p)); m === nothing ? nothing : join(m.captures))
    any(isnothing, time_of.(vcat(videos, audio))) && return videos, audio
    allunique(time_of.(videos)) || return videos, audio
    preference(p) = something(findfirst(==(lowercase(splitext(p)[2])), (".mat", ".flac", ".wav")), 4)
    sound_at = Dict{String,String}()
    for p in sort(audio; by=preference)
        first_choice = get!(sound_at, time_of(p), p)
        first_choice == p || @info "$(basename(p)) is not used: $(basename(first_choice)) is the same recording"
    end
    times = sort!(collect(intersect(time_of.(videos), keys(sound_at))))
    isempty(times) && return videos, audio
    for p in videos
        time_of(p) in times || (left_out[basename(p)] = "no recorder file was made at the same time as this video")
    end
    for p in values(sound_at)
        time_of(p) in times || (left_out[basename(p)] = "no video was made at the same time as this recorder file")
    end
    video_at = Dict(time_of(p) => p for p in videos)
    return [video_at[t] for t in times], [sound_at[t] for t in times]
end

"""
T29/I21: a file the detection pipeline reads for `path`: WAV and `.mat` as they are; any other sound file (FLAC, AIFF,
...) decoded once by ffmpeg into a PCM WAV under `dir` (the same samples; integer PCM keeps the recorder's bit depth,
16 or 32 bit), so it can also be processed in blocks. Returns the path to use.
"""
function _rs21_runtime_audio_2(path, dir)
    ext = lowercase(splitext(path)[2])
    (ext == ".wav" || ext == ".mat") && return path
    info = _clicker_call(:pg_audio_info, path)
    mkpath(dir)
    out = joinpath(dir, splitext(basename(path))[1] * ".wav")
    codec = something(get(info, "bits", nothing), 32) <= 16 || occursin(r"16", string(get(info, "codec", ""))) ? "pcm_s16le" : "pcm_s32le"
    tmp = out * ".tmp.wav"
    run(Cmd([_clicker_call(:pg_ffmpeg), "-v", "error", "-nostdin", "-y", "-i", path, "-map", "0:a:0", "-c:a", codec, tmp]))
    missing_s = info["samples"] / info["fs"] - filesize(tmp) / (codec == "pcm_s16le" ? 2 : 4) / info["channels"] / info["fs"]
    if missing_s > 1                       # ffmpeg stops at a damaged place, or when the drive is gone, without an error
        throw_if_drive_gone()
        log_error("reading a sound file", "$(round(missing_s; digits=1)) s of $(basename(path)) cannot be read; the file seems damaged";
            file=basename(path), skipped="the sound that cannot be read. The rest of the file is analysed")
    end
    mv(tmp, out; force=true)
    return out
end

function _rs21_identify(videos; rig_path=nothing)
    return _clicker_call(:identify_media, videos; rig=rig_path)
end

"""T29/I06: media identity records with the rig's camera name in their camera_identity, so the canonical camera key
(camera_key_2_1: serial, else make|model|camera name) equals the key the profile was installed under."""
function _rs21_named!(idents, rig)
    name = get(get(rig, "camera", Dict()), "name", nothing)
    for r in idents
        ci = get(r, "camera_identity", nothing)
        ci isa AbstractDict && get(ci, "name", nothing) === nothing && (ci["name"] = name)
    end
    return idents
end

const RS21_NAME_TIME_RE_2 = r"(?<!\d)((?:19|20)\d{2})[-_]?(\d{2})[-_]?(\d{2})[_ T-](\d{2})[.:_-]?(\d{2})[.:_-]?(\d{2})(?!\d)"

# always so for the old device, so the runner does not count it as a warning
const RS21_DATE_FROM_NAME_2 = "the recording date comes from the file name (no creation_time tag)"

"""
The recording date and, when it is not the creation_time tag, a warning (T29 phase 2): the tag, else the date-time in
the file name (e.g. 20251006_14.27.56_log.mkv; the driver's discovery reads it the same way), else the file time.
"""
function _rs21_date_2(ident, video)
    creation = get(ident, "creation_time", nothing)
    creation === nothing || return _clicker_call(:_v2_recording_date, video; creation_time=creation), nothing
    m = match(RS21_NAME_TIME_RE_2, basename(string(video)))
    if m !== nothing
        d = tryparse(Dates.Date, "$(m.captures[1])-$(m.captures[2])-$(m.captures[3])")
        d === nothing || return d, RS21_DATE_FROM_NAME_2
    end
    return _clicker_call(:_v2_recording_date, video; creation_time=nothing),
        "the recording date comes from the file time (no creation_time tag); it may not be the recording date"
end

"""Does the video's camera identity satisfy the rig's camera.match (casn, else container keys)?"""
function _rs21_camera_matches(match, ident)
    ci = get(ident, "camera_identity", nothing); ci isa AbstractDict || return false
    gp = something(get(ci, "gpmf", nothing), Dict()); co = something(get(ci, "container", nothing), Dict())
    for (k, want) in match
        have = k == "casn" ? get(gp, "CASN", nothing) : get(co, k, nothing)
        (have === nothing || string(have) != string(want)) && return false
    end
    return true
end

"""
Reasons why this profile would give WRONG pixels on this recording, which `force` never overrides: video frame
size, recorder sample rate, recorder channel count, a camera serial different from the profile's or the rig's.
`idents` = `identify_media` records of the videos, `audio` = pg_audio_info of the recorder files (may be empty).
"""
function _rs21_hard_mismatches(rig, profile, idents, audio)
    out = String[]
    W = Int(profile["width"]); H = Int(profile["height"])
    wanted = String[]
    m = get(get(rig, "camera", Dict()), "match", Dict())
    haskey(m, "casn") && push!(wanted, string(m["casn"]))
    haskey(m, "serial") && push!(wanted, string(m["serial"]))          # T28/I07: non-GoPro serials too
    pc = get(profile, "camera_identity", nothing)
    if pc isa AbstractDict
        g = get(pc, "gpmf", nothing)
        s = g isa AbstractDict ? get(g, "CASN", nothing) : nothing
        s === nothing && (c = get(pc, "container", nothing); s = c isa AbstractDict ? get(c, "serial", nothing) : nothing)
        s === nothing || push!(wanted, string(s))
    end
    for r in idents
        co = something(get(get(r, "camera_identity", Dict()), "container", nothing), Dict())
        name = get(r, "filename", "video")
        (get(co, "width", nothing), get(co, "height", nothing)) == (W, H) ||
            push!(out, "Video $name is $(get(co, "width", "?"))x$(get(co, "height", "?")), but the calibration is for $(W)x$(H). " *
                       "What to do: use a calibration made for this video size.")
        gp = something(get(get(r, "camera_identity", Dict()), "gpmf", nothing), Dict())
        serial = something(get(gp, "CASN", nothing), get(co, "serial", nothing), Some(nothing))
        if serial !== nothing && any(!=(string(serial)), wanted)
            push!(out, "Video $name comes from camera $serial, but the calibration is for camera $(join(unique(wanted), ", ")). " *
                       "What to do: choose the rig of this camera.")
        end
        # T29/I06: cameras without a serial: the canonical key (make|model|the rig's camera name) must be the profile's
        if serial === nothing && isempty(wanted) && pc isa AbstractDict
            cname = get(get(rig, "camera", Dict()), "name", nothing)
            kp = _clicker_call(:camera_key_2_1, merge(Dict{String,Any}(string(k) => v for (k, v) in pc), Dict{String,Any}("name" => something(get(pc, "name", nothing), cname))))
            kv = _clicker_call(:camera_key_2_1, merge(Dict{String,Any}(string(k) => v for (k, v) in get(r, "camera_identity", Dict())), Dict{String,Any}("name" => cname)))
            kp !== nothing && kv !== nothing && kp != kv &&
                push!(out, "Video $name comes from camera $kv, but the calibration is for camera $kp. What to do: choose the rig of this camera.")
        end
    end
    append!(out, _clicker_call(:chapter_setting_mismatches_2_1, rig, profile, idents))   # T28/I07: every chapter, not chapter 1
    sr = Float64(get(get(profile, "estimator_spec", Dict()), "sample_rate_hz", 0))
    rec = get(rig["array"], "recorder", Dict())
    nwant = get(rec, "n_channels", nothing)
    highest = maximum(Int(s["recorder_channel"]) for s in rig["array"]["sensors"])
    for a in audio
        name = basename(string(get(a, "path", "recorder file")))
        sr > 0 && Float64(a["fs"]) != sr &&
            push!(out, "Recorder file $name is at $(a["fs"]) Hz, but the calibration is for $(round(Int, sr)) Hz. " *
                       "What to do: use a calibration made for this sample rate.")
        n = Int(a["channels"])
        if n < highest || (nwant !== nothing && n != Int(nwant))
            push!(out, "Recorder file $name has $n channel(s), but this rig's recorder has $(something(nwant, highest)). " *
                       "What to do: check that these are the original recorder files of this rig, not a mix-down.")
        end
    end
    return unique(out)
end

_rs21_audio_infos(audio) = [merge(Dict{String,Any}(_clicker_call(:pg_audio_info, p)), Dict{String,Any}("path"=>p)) for p in audio]

"""
The profile `force=true` takes when select_profile_v2_1 refuses: same rig, same camera, same setting (validity
windows ignored), not superseded. Several: the window nearest the date, then the latest valid_from.
"""
function _rs21_forced_candidate(rig_id, camera_identity, date, setting_id, registry_location)
    kw = registry_location === nothing ? (;) : (; registry_location=registry_location)
    entries = _clicker_call(:load_registry_v2_1, values(kw)...)
    key = _clicker_call(:camera_key_2_1, camera_identity)
    cands = [e for e in entries if e["rig_id"] == rig_id && get(e, "status", "") != "superseded" &&
             (get(e, "camera_key", nothing) === nothing || (key !== nothing && string(e["camera_key"]) == key)) &&
             (setting_id === nothing ?
                (get(e, "setting_match", nothing) isa AbstractDict && _clicker_call(:setting_matches_2_1, e["setting_match"], camera_identity)) :
                get(e, "setting_id", nothing) == string(setting_id))]
    isempty(cands) && return nothing
    edge(x) = x === nothing ? nothing : Date(first(string(x), 10))
    function distance(e)
        a = edge(get(e, "valid_from", nothing)); b = edge(get(e, "valid_until", nothing))
        a !== nothing && date < a && return Dates.value(a - date)
        b !== nothing && date > b && return Dates.value(date - b)
        return 0
    end
    sort!(cands; by=e -> (distance(e), -(edge(get(e, "valid_from", nothing)) === nothing ? 0 : Dates.value(edge(e["valid_from"])))))
    entry = first(cands)
    path = joinpath(dirname(entry["registry_path"]), entry["file"])
    isfile(path) || error("The registry points to a missing calibration file: $path")
    _clicker_call(:sha256_file, path) == entry["sha256"] ||
        error("Calibration file $path differs from the sha256 in $(entry["registry_path"]); it was changed after installation")
    return (path=path, entry=entry, others=length(cands) - 1)
end

"""
Choose the profile for `rig` and (optionally) a recording. Returns
`(; path, selection, warnings, forced, refusal, ident, date)`.
"""
function _rs21_choose(rig, ident, video, calibration_path, setting_id, force, registry_location)
    warnings = String[]
    auto = calibration_path === :auto
    if ident === nothing
        auto && error("To choose the calibration automatically, the recording is needed. What to do: pass " *
                      "recording=<folder>, or calibration_path=<calibration file>.")
        push!(warnings, "no recording was given, so the calibration file was not checked against a recording yet; the run checks it")
        return (; path=abspath(string(calibration_path)), selection=nothing, warnings, forced=false, refusal=nothing)
    end
    date, date_note = _rs21_date_2(ident, video)
    date_note === nothing || push!(warnings, date_note)
    sel = nothing; refusal = nothing
    try
        kw = registry_location === nothing ? (;) : (; registry_location=registry_location)
        sel = _clicker_call(:select_profile_v2_1; rig_id=rig["rig_id"], camera_identity=ident["camera_identity"],
            recording_date=date, setting_id=setting_id, kw...)
    catch err
        refusal = err isa ErrorException ? err.msg : sprint(showerror, err)
    end
    if refusal === nothing
        if auto
            append!(warnings, sel.warnings)
            return (; path=sel.path, selection=sel.entry, warnings, forced=false, refusal=nothing)
        end
        path = abspath(string(calibration_path))
        if !isfile(path) || _clicker_call(:sha256_file, path) != sel.entry["sha256"]
            push!(warnings, "you chose $(basename(path)); for this recording the installed choice would be $(sel.entry["file"])")
        else
            append!(warnings, sel.warnings)
        end
        return (; path, selection=sel.entry, warnings, forced=false, refusal=nothing)
    end
    force || error(refusal * "\nTo use a calibration anyway (you take responsibility for the camera and hydrophones not " *
                   "having moved), pass force=true.")
    if auto
        c = _rs21_forced_candidate(rig["rig_id"], ident["camera_identity"], date, setting_id, registry_location)
        c === nothing && error(refusal * "\nforce=true found no installed calibration of this rig, camera and setting either. " *
                                "What to do: pass calibration_path=<calibration file>.")
        push!(warnings, "FORCED: using $(basename(c.path)) although it was refused: $(first(split(refusal, '\n')))")
        c.others > 0 && push!(warnings, "FORCED: $(c.others) other installed calibration(s) of this setting were further from the recording date")
        reasons = get(c.entry, "reasons", Any[])
        get(c.entry, "status", "") == "provisional" && push!(warnings, "profile $(c.entry["file"]) is provisional" *
            (isempty(reasons) ? "" : ": " * join(string.(reasons), "; ")))
        note = get(_clicker_call(:read_json, c.path), "mount_note", nothing)
        note === nothing || push!(warnings, "profile $(c.entry["file"]) mount note: $note")
        return (; path=c.path, selection=c.entry, warnings, forced=true, refusal)
    end
    path = abspath(string(calibration_path))
    push!(warnings, "FORCED: using $(basename(path)) although it was refused: $(first(split(refusal, '\n')))")
    return (; path, selection=nothing, warnings, forced=true, refusal)
end

function _rs21_clear()
    st = RIG_CALIBRATION_STATE
    st === nothing && return false
    if active_clicker_calibration() === st.cal      # still in place: put every changed global back
        for (n, v) in st.restore
            setglobal!(@__MODULE__, n, v)
        end
    else
        global ACTIVE_CLICKER_CALIBRATION = nothing
        global ACTIVE_CLICKER_TOKEN = nothing
    end
    global RIG_CALIBRATION_STATE = nothing
    return true
end

function _set_rig_calibration!(rig; calibration_path=:auto, recording=nothing, c_m_s=nothing, setting_id=nothing, setting=nothing,
        force=false, detection=:dolphin, registry_location=nothing, quiet=false, chosen_how="set_rig_calibration!")
    detection in (:dolphin, :clicker) || throw(ArgumentError("detection must be :dolphin or :clicker"))
    setting_id === nothing || setting === nothing || string(setting_id) == string(setting) ||
        throw(ArgumentError("give the setting once (setting or setting_id)"))
    setting_id = setting_id === nothing ? (setting === nothing ? nothing : string(setting)) : string(setting_id)
    _ensure_clicker_module(); _c21_ensure_t17()
    if calibration_path === :auto && recording === nothing
        if setting_id === nothing      # the rig only: each folder gets its own calibration when a runner starts on it
            return Base.invokelatest(_rs21_set_pending_2, rig, c_m_s, Bool(force), detection, registry_location, Bool(quiet))
        end
        # the newest installed calibration of this rig and setting, used like a file you gave
        path = Base.invokelatest(_rs21_profile_for_setting_2, rig, setting_id, registry_location)
        global RIG_CALIBRATION_PENDING = nothing
        return Base.invokelatest(_rs21_set, rig, path, nothing, c_m_s, setting_id, Bool(force), detection,
            registry_location, Bool(quiet), "set_rig_calibration!(setting=\"$(setting_id)\")")
    end
    if chosen_how != _RS21_PER_FOLDER
        global RIG_CALIBRATION_PENDING = nothing     # an explicit choice replaces the per-folder mode
    end
    return Base.invokelatest(_rs21_set, rig, calibration_path, recording, c_m_s, setting_id, Bool(force), detection,
        registry_location, Bool(quiet), chosen_how)
end

"""set_rig_calibration!(rig) without a recording: remember the rig; runners choose the calibration per folder."""
function _rs21_set_pending_2(rigsrc, c_m_s, force, detection, registry_location, quiet)
    rig = _rs21_load_rig(rigsrc)
    _rs21_clear()                                   # a calibration chosen earlier is switched off
    global RIG_CALIBRATION_PENDING = (; rig, c_m_s, force, detection, registry_location)
    quiet || _rs21_say("rig $(rig["rig_id"]) set. The calibration is chosen for each folder when it is processed " *
        "(its camera setting and recording date), and written to that folder's calibration_used.json. Active until " *
        "clear_rig_calibration!() or another set_rig_calibration! call.")
    return RIG_CALIBRATION_PENDING
end

"""The rig set without a recording (per-folder choice), or `nothing`."""
_rs21_pending_2() = RIG_CALIBRATION_PENDING

"""Path of the newest installed (not superseded) calibration of `rig` in setting `setting_id`."""
function _rs21_profile_for_setting_2(rigsrc, setting_id, registry_location)
    rig = _rs21_load_rig(rigsrc)
    loc = registry_location === nothing ? _clicker_call(:default_registry_location_v2_1) : registry_location
    mine = [e for e in _clicker_call(:load_registry_v2_1, loc) if e["rig_id"] == rig["rig_id"] &&
            string(get(e, "status", "")) != "superseded"]
    hits = [e for e in mine if string(e["setting_id"]) == setting_id]
    isempty(hits) && error("No calibration of rig $(rig["rig_id"]) is installed for setting \"$setting_id\". " *
        "Installed settings: $(isempty(mine) ? "none" : join(sort(unique(string.(getindex.(mine, "setting_id")))), ", ")). " *
        "What to do: choose one of those, or call set_rig_calibration!(rig) and let each folder get its own.")
    e = hits[argmax([string(x["valid_from"]) for x in hits])]
    return abspath(joinpath(dirname(e["registry_path"]), e["file"]))
end

"""Run `f()` with the calibration chosen for `folder` from the rig set without a recording; afterwards the rig is
set again (per-folder mode) and every global the calibration changed is back."""
function _rs21_with_folder_profile_2(f, pending, folder)
    global RIG_CALIBRATION_PENDING = nothing        # the runner inside sees an ordinary active calibration
    try
        _set_rig_calibration!(pending.rig; recording=folder, c_m_s=pending.c_m_s, force=pending.force,
            detection=pending.detection, registry_location=pending.registry_location, chosen_how=_RS21_PER_FOLDER)
        return f()
    finally
        _rs21_clear()
        global RIG_CALIBRATION_PENDING = pending
    end
end

function _rs21_set(rigsrc, calibration_path, recording, c_m_s, setting_id, force, detection, registry_location, quiet, chosen_how)
    rig = _rs21_load_rig(rigsrc)
    vids = String[]; auds = String[]; idents = Any[]
    if recording !== nothing
        if chosen_how == _RS21_PER_FOLDER       # a runner analyses what it can read; the files left out go to its record
            files = _rs21_session_files_2(String(recording), rig)
            vids, auds = files.videos, files.audio
        else
            vids, auds = _rs21_files_2(String(recording))      # T29/I21: recorder files by content, any format
        end
        rig_json = tempname() * ".json"
        try
            _clicker_call(:write_json, rig_json, rig)
            idents = _rs21_named!(_rs21_identify(vids; rig_path=rig_json), rig)
        finally
            rm(rig_json; force=true)
        end
    end
    ident = isempty(idents) ? nothing : first(idents)
    choice = _rs21_choose(rig, ident, isempty(vids) ? nothing : first(vids), calibration_path, setting_id, force, registry_location)
    profile = try
        _clicker_call(:load_calibration_2_1, choice.path)
    catch err
        error("The calibration file $(choice.path) could not be used: " * sprint(showerror, err))
    end
    get(profile, "rig_id", rig["rig_id"]) == rig["rig_id"] ||
        error("The calibration file is for rig $(profile["rig_id"]), not $(rig["rig_id"]). What to do: choose the calibration made for this rig.")
    audio = _rs21_audio_infos(auds)
    bad = _rs21_hard_mismatches(rig, profile, idents, audio)
    isempty(bad) || error("This calibration cannot be used for this recording (force=true does not change that):\n  " * join(bad, "\n  "))

    rec = get(rig["array"], "recorder", Dict())
    nch = isempty(audio) ? get(rec, "n_channels", nothing) : Int(first(audio)["channels"])
    nch === nothing && (nch = maximum(Int(s["recorder_channel"]) for s in rig["array"]["sensors"]))
    sr = Float64(get(get(profile, "estimator_spec", Dict()), "sample_rate_hz", 0))
    fs = isempty(audio) ? (sr > 0 ? sr : Float64(rec["sample_rate_hz"])) : Float64(first(audio)["fs"])
    cms = Float64(something(c_m_s, get(rig, "sound_speed_m_s", nothing), CLICKER_SITE_SOUND_SPEED_M_S))

    _rs21_clear()   # one rig calibration at a time
    projector = _clicker_call(:profile_projector, profile; c_m_s=cms)
    rch = Int.(profile["array"]["recorder_channels"]); rig_ch = [Int(s["recorder_channel"]) for s in rig["array"]["sensors"]]
    rch == rig_ch || error("The calibration's channel map $(rch) differs from the rig's $(rig_ch). What to do: use the calibration made for this rig.")
    m = _c21_rx_vect(rig, Int(nch))
    G = reduce(vcat, [permutedims(Float64.(r)) for r in profile["geometry_m"]])
    Gr = permutedims(G[sortperm(m.columns), :])
    cal = ClickerCalibration21(profile, projector, rig, m.columns, m.relevant, m.ref_column, Gr, G,
        Int(profile["array"]["reference_index"]), fs, cms, Any[], Any[], ReentrantLock())
    before = _clicker_global_snapshot()
    delete!(before, :RIG_CALIBRATION_STATE)
    preset = nothing
    try
        preset = _activate_clicker_calibration_2_1!(rig, cal, detection, Int(nch), fs)
        rxr = rx_vect[:, get_relevant_channels(rx_vect)]
        maximum(abs.(rxr .- Gr)) < 1e-12 || error("The rig's sensor positions differ from the calibration's geometry. " *
            "What to do: use the calibration made for this rig.")
        cal.geometry_runtime .= rxr
    catch
        for n in _clicker_changed_names(before)
            setglobal!(@__MODULE__, n, before[n])
        end
        rethrow()
    end
    restore = Dict{Symbol,Any}(n => before[n] for n in _clicker_changed_names(before))

    selection = choice.selection === nothing ? nothing :
        Dict{String,Any}(string(k) => v for (k, v) in choice.selection)
    info = Dict{String,Any}("schema" => "calibrate_rig/calibration_used/2.1", "chosen_by" => chosen_how,
        "rig_id" => rig["rig_id"], "calibration_path" => abspath(choice.path),
        "profile_sha256" => _clicker_call(:sha256_file, choice.path), "profile_selection" => selection,
        "profile_schema" => get(profile, "source_schema_version", get(profile, "schema_version", nothing)),
        "setting_id" => get(profile, "setting_id", nothing), "fit_status" => get(profile, "fit_status", nothing),
        "valid_from" => get(profile, "valid_from", nothing), "valid_until" => get(profile, "valid_until", nothing),
        "auto_selected" => calibration_path === :auto, "forced" => choice.forced, "refusal_overridden" => choice.refusal,
        "selected_for" => recording === nothing ? nothing : abspath(String(recording)), "c_m_s" => cms,
        "detection_preset" => string(detection), "preset" => preset, "warnings" => copy(choice.warnings),
        "set_utc" => string(_clicker_call(:_v2_now_utc)))
    state = (; rig, profile, cal, calibration_path=abspath(choice.path), info, forced=choice.forced, warnings=copy(choice.warnings),
        auto_selected=calibration_path === :auto, setting_id, registry_location, detection, c_m_s=cms, fs, n_channels=Int(nch), restore)
    global RIG_CALIBRATION_STATE = state
    if !quiet
        _rs21_say("rig $(rig["rig_id"]), calibration $(basename(choice.path)) (setting $(get(profile, "setting_id", "?")), " *
                  "valid $(get(profile, "valid_from", "?")) to $(something(get(profile, "valid_until", nothing), "open")), " *
                  "sound speed $(cms) m/s), " *
                  (calibration_path === :auto ? "chosen automatically" * (recording === nothing ? "" : " for $(abspath(String(recording)))") :
                   startswith(chosen_how, "set_rig_calibration!(setting=") ? "the newest installed one for this setting" : "the file you gave") *
                  (chosen_how == _RS21_PER_FOLDER ? " (for this folder only)." : ". Active until clear_rig_calibration!() or another set_device__ call."))
        # chosen for one folder: the runner warns about it itself (they are in `info`)
        chosen_how == _RS21_PER_FOLDER || foreach(w -> @warn("Rig calibration: $w"), choice.warnings)
    end
    return state
end

"""The rig whose camera.match fits the recording's camera: the bundled rigs plus `rigs` (paths, ids or Dicts)."""
function _rs21_rig_of(recording, rigs)
    vids, _ = _rs21_files(String(recording))
    ident = first(_rs21_identify(vids[1:1]))
    candidates = [_rs21_load_rig(r) for r in vcat(collect(Any, rigs), collect(Any, _rs21_bundled_rigs()))]
    hits = Any[]; seen = Set{String}()
    for r in candidates
        r["rig_id"] in seen && continue
        push!(seen, r["rig_id"])
        m = get(get(r, "camera", Dict()), "match", Dict())
        !isempty(m) && _rs21_camera_matches(m, ident) && push!(hits, r)
    end
    key = get(ident, "camera_key", "unknown")
    isempty(hits) && error("No rig is known for the camera of this recording (camera $key). What to do: set up the rig in " *
        "the calibration assistant and pass it with rigs=[\"<work folder>/rigs/<name>.json\"], or call set_rig_calibration!(rig; recording=...).")
    length(hits) == 1 || error("Several rigs fit camera $key: $(join((r["rig_id"] for r in hits), ", ")). What to do: " *
        "call set_rig_calibration!(rig; recording=...) with the one you used.")
    return only(hits), key
end

function _set_rig_calibration_auto!(folder; rigs=(), kwargs...)
    _ensure_clicker_module(); _c21_ensure_t17()
    return Base.invokelatest() do
        rig, key = _rs21_rig_of(folder, rigs)
        _rs21_say("camera $key of $(abspath(String(folder))) belongs to rig $(rig["rig_id"])")
        _set_rig_calibration!(rig; recording=folder, chosen_how="set_rig_calibration_auto!", kwargs...)
    end
end

function _clear_rig_calibration!()
    had = _rs21_clear() | (RIG_CALIBRATION_PENDING !== nothing)
    global RIG_CALIBRATION_PENDING = nothing
    had && _rs21_say("switched off")
    return nothing
end

"""The state set by set_rig_calibration!, or `nothing` when none is set or a later set_device__ call switched it off."""
function _current_rig_calibration()
    st = RIG_CALIBRATION_STATE
    st === nothing && return nothing
    return active_clicker_calibration() === st.cal ? st : nothing
end

"""
Checks of one recording folder against the ACTIVE rig calibration, made by the runner before any heavy work.
Hard mismatches always refuse. When the calibration was chosen automatically, this folder must get the same
choice (else refuse, or warn when it was forced); when you gave the file, a difference is only a warning.
Returns `(; warnings, idents, date)`.
"""
function _rs21_check_folder(state, videos, audio_paths)
    rig_json = tempname() * ".json"
    idents = try
        _clicker_call(:write_json, rig_json, state.rig)
        _rs21_named!(_rs21_identify(videos; rig_path=rig_json), state.rig)
    finally
        rm(rig_json; force=true)
    end
    audio = _rs21_audio_infos(audio_paths)
    bad = _rs21_hard_mismatches(state.rig, state.profile, idents, audio)
    isempty(bad) || error("The active calibration cannot be used for this recording:\n  " * join(bad, "\n  "))
    warnings = String[]
    date, date_note = _rs21_date_2(first(idents), first(videos))
    date_note === nothing || push!(warnings, date_note)
    sel = nothing; refusal = nothing
    try
        kw = state.registry_location === nothing ? (;) : (; registry_location=state.registry_location)
        sel = _clicker_call(:select_profile_v2_1; rig_id=state.rig["rig_id"], camera_identity=first(idents)["camera_identity"],
            recording_date=date, setting_id=state.setting_id, kw...)
    catch err
        refusal = err isa ErrorException ? err.msg : sprint(showerror, err)
    end
    same = sel !== nothing && sel.entry["sha256"] == state.info["profile_sha256"]
    if same
        append!(warnings, sel.warnings)
    else
        why = refusal === nothing ? "for this recording the installed choice is $(sel.entry["file"])" : first(split(refusal, '\n'))
        text = "the active calibration $(basename(state.calibration_path)) is not the installed choice for this recording: $why"
        if state.forced
            push!(warnings, "FORCED: " * text)
        elseif !state.auto_selected
            push!(warnings, text)
        else
            error(uppercasefirst(text) * (refusal === nothing ? "" : "\n" * refusal) * "\nWhat to do: run " *
                  "set_rig_calibration_auto!(folder) for this recording first (force=true to use a calibration anyway).")
        end
    end
    return (; warnings, idents, date)
end
