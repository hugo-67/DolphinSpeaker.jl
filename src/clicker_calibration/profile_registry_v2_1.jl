# Registry 2.1 (T20): runtime profile selection by rig identity + camera key + setting + recording date.
# Contract: docs/calibrate_rig_contract.md §3. Reads the installed 1.0 registry (registry_v2.json, unchanged, lifted in
# memory) and the 2.1 registry (registry_v2_1.json) beside it. CLICKER_REGISTRY_V2 (env) overrides the location:
# a file (only that file is read) or a directory (both names inside it, each optional).
# Included after profile_registry.jl and calibration_v2_1.jl. Definitions only; loading does no I/O.

const CLICKER_REGISTRY_V2_1_SCHEMA = "clicker-profile-registry/2.1"
const CLICKER_REGISTRY_V2_1_FILE = "registry_v2_1.json"
const CLICKER_REGISTRY_V2_1_FPS_TOL = 0.005

"""    default_registry_location_v2_1() -> path: ENV CLICKER_REGISTRY_V2 if set, else the installed calibrations directory."""
default_registry_location_v2_1() = get(ENV, "CLICKER_REGISTRY_V2", "") != "" ? ENV["CLICKER_REGISTRY_V2"] : dirname(default_registry_path_v2())

"""The registry files read for `location` (a file or a directory), in order."""
function registry_files_v2_1(location::AbstractString)
    isfile(location) && return [abspath(location)]
    isdir(location) || error("Profile registry location $location is neither a file nor a directory (CLICKER_REGISTRY_V2?)")
    return [abspath(joinpath(location, f)) for f in ("registry_v2.json", CLICKER_REGISTRY_V2_1_FILE) if isfile(joinpath(location, f))]
end

"""A 1.0 registry entry as a 2.1 entry (§3.3)."""
function lift_registry_entry_1_0(e::AbstractDict)
    l = Dict{String,Any}(string(k) => v for (k, v) in e)
    device = string(l["device"])
    l["rig_id"] = "gopro_d3_" * device
    l["camera_key"] = get(l, "CASN", nothing)
    l["setting_match"] = Dict{String,Any}("eis_mode" => get(l, "eis_mode", nothing), "zfov_deg" => get(l, "zfov_deg", nothing))
    l["setting_id"] = _v21_setting_from_eis(get(l, "eis_mode", nothing))
    l["reasons"] = get(l, "reasons", Any[])
    l["lifted_from_registry_1_0"] = true
    return l
end

"""
    load_registry_v2_1(location=default_registry_location_v2_1()) -> Vector{Dict}

All entries as 2.1 entries; each carries `registry_path` (the file it came from, for resolving `file`).
"""
function load_registry_v2_1(location::AbstractString=default_registry_location_v2_1())
    entries = Dict{String,Any}[]
    for path in registry_files_v2_1(location)
        reg = read_json(path)
        schema = get(reg, "schema_version", nothing)
        for e in get(reg, "profiles", Any[])
            if schema == "clicker-profile-registry/1.0"
                l = lift_registry_entry_1_0(e)
            elseif schema == CLICKER_REGISTRY_V2_1_SCHEMA
                l = Dict{String,Any}(string(k) => v for (k, v) in e)
                for key in ("rig_id", "setting_id", "file", "sha256", "status", "valid_from")
                    haskey(l, key) || error("Registry $path: an entry lacks \"$key\"")
                end
            else
                error("Registry $path has an unsupported schema_version $(repr(schema))")
            end
            haskey(l, "valid_until") || (l["valid_until"] = nothing)
            l["registry_path"] = path
            push!(entries, l)
        end
    end
    return entries
end


"""Does a recording's identity (GPMF EISA/ZFOV/VFOV and container width/height/fps/codec) satisfy `match`?"""
function setting_matches_2_1(match::AbstractDict, identity::AbstractDict)
    g = get(identity, "gpmf", nothing); g = g isa AbstractDict ? g : Dict{String,Any}()
    k = get(identity, "container", nothing); k = k isa AbstractDict ? k : Dict{String,Any}()
    for (key, want) in match
        want === nothing && continue
        if key == "eis_mode"
            (e = get(g, "EISA", nothing); e !== nothing && _v2_eis_key(e) == _v2_eis_key(want)) || return false
        elseif key == "zfov_deg"
            z = get(g, "ZFOV", nothing)
            z isa Real && abs(Float64(z) - Float64(want)) <= CLICKER_V2_REGISTRY_ZFOV_TOL_DEG || return false
        elseif key == "lens_mode"
            string(get(g, "VFOV", "")) == string(want) || return false
        elseif key in ("width", "height")
            get(k, key, nothing) == want || return false
        elseif key == "fps"
            f = get(k, "fps", nothing)
            f isa Real && abs(Float64(f) - Float64(want)) <= CLICKER_REGISTRY_V2_1_FPS_TOL * Float64(want) || return false
        elseif key == "codec"
            string(get(k, "codec", "")) == string(want) || return false
        else
            return false          # an unknown rule never matches silently
        end
    end
    return true
end

_v21_entry_line(e) = "  $(e["rig_id"]) $(get(e, "setting_id", "?")) camera $(something(get(e, "camera_key", nothing), "any")) " *
    "$(get(e, "valid_from", "?"))..$(something(get(e, "valid_until", nothing), "open")) [$(get(e, "status", "?"))] $(e["file"])"

"""
    select_profile_v2_1(; rig_id, camera_identity, recording_date, setting_id=nothing,
                         registry_location=default_registry_location_v2_1()) -> (path, entry, warnings)

§3.3: same `rig_id`; same camera key ([`camera_key_2_1`](@ref) of `camera_identity`; an entry without one matches
any camera); the setting (`setting_id` when given, else the entry's `setting_match` against `camera_identity`);
the validity window containing `recording_date`. Entries with status `superseded` are skipped. Exactly one entry must remain, otherwise an error lists the
rig's installed entries in plain language. The file's sha256 must match. Warnings are returned, not logged.
For the same inputs a lifted 1.0 entry gives the same file as `select_profile_v2`.
"""
function select_profile_v2_1(; rig_id, camera_identity, recording_date, setting_id=nothing,
        registry_location::AbstractString=default_registry_location_v2_1())
    rig_id = string(rig_id)
    recording_date === nothing && throw(ArgumentError("recording_date is required to select a profile"))
    date = _v2_registry_date(recording_date)
    key = camera_key_2_1(camera_identity)
    entries = load_registry_v2_1(registry_location)
    rig_entries = [e for e in entries if e["rig_id"] == rig_id]
    active = [e for e in rig_entries if get(e, "status", "") != "superseded"]   # re-installed within a campaign (T17): never selected
    same_camera = [e for e in active if get(e, "camera_key", nothing) === nothing || (key !== nothing && string(e["camera_key"]) == key)]
    same_setting = setting_id === nothing ?
        [e for e in same_camera if get(e, "setting_match", nothing) isa AbstractDict && setting_matches_2_1(e["setting_match"], camera_identity)] :
        [e for e in same_camera if get(e, "setting_id", nothing) == string(setting_id)]
    matches = [e for e in same_setting if _v2_registry_contains(e, date)]
    if length(matches) != 1
        what = "rig $rig_id, camera $(something(key, "unknown")), setting $(something(setting_id, "from the video metadata")), recording date $date"
        problem = isempty(matches) ?
            "No calibration is installed for $what." :
            "$(length(matches)) installed calibrations fit $what, so the choice is ambiguous: $(join((e["file"] for e in matches), ", "))."
        listing = isempty(rig_entries) ? "  (none for this rig)" : join(map(_v21_entry_line, rig_entries), "\n")
        error(problem * "\nInstalled calibrations for this rig ($(registry_location)):\n" * listing *
            "\nWhat to do: calibrate this rig and setting for this period, or choose a profile file yourself.")
    end
    entry = only(matches)
    path = joinpath(dirname(entry["registry_path"]), entry["file"])
    isfile(path) || error("The registry points to a missing calibration file: $path")
    sha256_file(path) == entry["sha256"] || error("Calibration file $path differs from the sha256 in $(entry["registry_path"]); it was changed after installation")
    warnings = String[]
    get(entry, "status", "") == "provisional" && push!(warnings, "profile $(entry["file"]) is provisional" *
        (isempty(get(entry, "reasons", Any[])) ? "" : ": " * join(string.(entry["reasons"]), "; ")))
    for (edge, label) in ((get(entry, "valid_from", nothing), "start"), (get(entry, "valid_until", nothing), "end"))
        edge === nothing && continue
        abs(Dates.value(_v2_registry_edge(edge) - date)) <= CLICKER_V2_REGISTRY_EDGE_DAYS && push!(warnings,
            "recording date $date is within $(CLICKER_V2_REGISTRY_EDGE_DAYS) days of the validity $label ($edge) of $(entry["file"])")
    end
    mount = get(read_json(path), "mount_note", nothing)
    mount === nothing || push!(warnings, "profile $(entry["file"]) mount note: $mount")
    return (path=path, entry=entry, warnings=warnings)
end

"""
    chapter_setting_mismatches_2_1(rig, profile, idents) -> Vector{String}

T28/I07: plain reasons why the chapters of one recording cannot all use `profile`. Every chapter (`idents` =
`identify_media` records) must be in the profile's camera setting (the rig's `camera.settings` entry of the profile's
`setting_id`, when it has a `match`), and all chapters must agree on the GoPro setting keys (EISA, ZFOV, VFOV).
Empty when they do.
"""
function chapter_setting_mismatches_2_1(rig, profile, idents)
    out = String[]
    sid = get(profile, "setting_id", nothing)
    match = nothing; label = something(sid, "?")
    for s in get(get(rig, "camera", Dict()), "settings", Any[])
        if get(s, "id", nothing) == sid
            match = get(s, "match", nothing); label = string(get(s, "label", sid))
        end
    end
    # GoPro: the GPMF mode keys; any other camera (T29, item 8): the container's recording mode (size, fps, codec) and the
    # stabilisation label, so mixed settings of a generic camera are caught too
    function gkeys(r)
        g = get(get(r, "camera_identity", Dict()), "gpmf", nothing)
        g isa AbstractDict && return Tuple(get(g, k, nothing) for k in ("EISA", "ZFOV", "VFOV"))
        si = get(r, "setting_identity", nothing)
        si isa AbstractDict || return (nothing, nothing, nothing)
        fps = get(si, "fps", nothing)
        return (get(si, "eis_mode", nothing), (get(si, "width", nothing), get(si, "height", nothing),
            fps isa Real ? round(Float64(fps); digits=2) : nothing), get(si, "codec", nothing))
    end
    name(r) = get(r, "filename", "video")
    for r in idents
        ci = get(r, "camera_identity", nothing)
        if match isa AbstractDict && !isempty(match) && ci isa AbstractDict && !setting_matches_2_1(match, ci)
            push!(out, "Video $(name(r)) was not recorded in the calibration's camera setting (\"$label\"). What to do: run the " *
                "videos of each camera setting separately, each with the calibration of its setting.")
        end
    end
    if !isempty(idents) && any(r -> gkeys(r) != gkeys(first(idents)), idents)
        push!(out, "The videos of this recording were made in different camera settings (" *
            join(unique(["$(name(r)): stabilisation $(something(gkeys(r)[1], "?"))" for r in idents]), ", ") *
            "). What to do: run the videos of each setting separately, each with the calibration of its setting.")
    end
    # T29/I06: one camera for every chapter, by the canonical key (serial, else make|model|the rig's camera name)
    cname = get(get(rig, "camera", Dict()), "name", nothing)
    ckey(r) = (ci = get(r, "camera_identity", nothing); ci isa AbstractDict ?
        camera_key_2_1(merge(Dict{String,Any}(string(k) => v for (k, v) in ci), Dict{String,Any}("name" => cname))) : nothing)
    keys_ = unique(filter(!isnothing, ckey.(idents)))
    length(keys_) > 1 && push!(out, "The videos of this recording come from different cameras ($(join(keys_, ", "))). What to do: " *
        "put the videos of each camera in their own folder and run each with its own rig.")
    return unique(out)
end
