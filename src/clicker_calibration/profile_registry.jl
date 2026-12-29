# Registry of the installed v2 profiles (calibrations/registry_v2.json) and automatic selection per recording.
# A profile is chosen by device, stabilisation mode, ZFOV, camera serial and recording date; nothing is guessed:
# zero or several matches are errors. Included inside ClickerCalibration. Definitions only; loading does no I/O.

const CLICKER_V2_REGISTRY_SCHEMA = "clicker-profile-registry/1.0"
const CLICKER_V2_REGISTRY_ZFOV_TOL_DEG = 0.01
const CLICKER_V2_REGISTRY_EDGE_DAYS = 30
const CLICKER_V2_REGISTRY_KEYS = ("device", "eis_mode", "zfov_deg", "CASN", "valid_from", "valid_until",
    "file", "sha256", "status", "note")

export select_profile_v2, load_registry_v2

default_registry_path_v2() = joinpath(@__DIR__, "calibrations", "registry_v2.json")

# Stabilisation off is written "N/A" by GPMF EISA (with EISE = N) and "Off" by people and checkerboard runs.
function _v2_eis_key(mode)
    key = lowercase(strip(replace(string(mode), "_" => " ")))
    return key in ("off", "n/a", "n") ? "off" : String(key)
end

_v2_registry_date(x::Date) = x
_v2_registry_date(x::DateTime) = Date(x)
function _v2_registry_date(x::AbstractString)
    d = length(x) >= 10 ? tryparse(Date, x[1:10]) : nothing
    d === nothing && throw(ArgumentError("not an ISO date: \"$x\""))
    return d
end
_v2_registry_edge(x) = x === nothing ? nothing : _v2_registry_date(x)

"""
    load_registry_v2(path=default_registry_path_v2()) -> Vector

Read the profile registry and check that every entry has `$(join(CLICKER_V2_REGISTRY_KEYS, "`, `"))`.
"""
function load_registry_v2(path::AbstractString=default_registry_path_v2())
    raw = read_json(path)
    get(raw, "schema_version", nothing) == CLICKER_V2_REGISTRY_SCHEMA ||
        error("Unsupported profile registry schema in $path (need $CLICKER_V2_REGISTRY_SCHEMA)")
    entries = get(raw, "profiles", nothing)
    entries isa AbstractVector || error("Profile registry $path has no \"profiles\" list")
    for (i, e) in enumerate(entries)
        missing_keys = [k for k in CLICKER_V2_REGISTRY_KEYS if !(e isa AbstractDict && haskey(e, k))]
        isempty(missing_keys) || error("Profile registry $path entry $i is missing $(join(missing_keys, ", "))")
        e["status"] in ("fitted", "provisional") || error("Profile registry $path entry $i: status must be fitted or provisional")
        _v2_registry_edge(e["valid_from"]); _v2_registry_edge(e["valid_until"])
    end
    return entries
end

_v2_registry_window(e) = "$(something(e["valid_from"], "open"))..$(something(e["valid_until"], "open"))"
_v2_registry_line(e) = "  $(e["device"]) eis_mode \"$(e["eis_mode"])\" zfov_deg $(round(Float64(e["zfov_deg"]); digits=3)) " *
    "CASN $(e["CASN"]) $(_v2_registry_window(e)) $(e["status"]): $(e["file"])"

function _v2_registry_contains(e, date::Date)
    from = _v2_registry_edge(e["valid_from"]); until = _v2_registry_edge(e["valid_until"])
    return (from === nothing || date >= from) && (until === nothing || date <= until)
end

function _v2_selection_warnings(e, profile, date::Date)
    warnings = String[]
    e["status"] == "provisional" && push!(warnings, "profile $(e["file"]) is provisional: $(e["note"])")
    mount = get(profile, "mount_note", nothing)
    mount === nothing || push!(warnings, "profile $(e["file"]) mount note: $mount")
    for key in ("valid_from", "valid_until")
        edge = _v2_registry_edge(e[key])
        edge === nothing && continue
        days = abs(Dates.value(date - edge))
        days <= CLICKER_V2_REGISTRY_EDGE_DAYS && push!(warnings,
            "recording date $date is $days days from the $key edge ($edge) of profile $(e["file"]); check that the camera mount is the calibrated one")
    end
    return warnings
end

"""
    select_profile_v2(device; eis_mode, zfov_deg, casn=nothing, recording_date,
                      registry_path=default_registry_path_v2()) -> (path, entry, warnings)

Pick the installed v2 profile for a recording. Entries must match `device` ("A"/"B"), `eis_mode` (GPMF `EISA`;
"N/A" and "Off" are the same), `zfov_deg` (within $(CLICKER_V2_REGISTRY_ZFOV_TOL_DEG)°) and, when `casn` is given, the camera serial;
exactly one of them must have `recording_date` (`Date`, `DateTime` or ISO string) inside its validity window.
Otherwise an `ErrorException` lists the installed profiles. `warnings` reports a provisional status, the
profile's `mount_note` and a date within $(CLICKER_V2_REGISTRY_EDGE_DAYS) days of a window edge; it is returned, not logged.
"""
function select_profile_v2(device::Union{AbstractString,Symbol}; eis_mode, zfov_deg, casn=nothing, recording_date,
        registry_path::AbstractString=default_registry_path_v2())
    device = string(device)
    device in ("A", "B") || throw(ArgumentError("device must be \"A\" or \"B\""))
    eis_mode === nothing && throw(ArgumentError("eis_mode is required to select a profile (GPMF EISA, e.g. \"HS Boost\", \"HS EIS\", \"Off\")"))
    zfov_deg isa Real && isfinite(zfov_deg) || throw(ArgumentError("zfov_deg (GPMF ZFOV) is required to select a profile"))
    recording_date === nothing && throw(ArgumentError("recording_date is required to select a profile"))
    date = _v2_registry_date(recording_date)
    entries = load_registry_v2(registry_path)
    same_lens = [e for e in entries if e["device"] == device && _v2_eis_key(e["eis_mode"]) == _v2_eis_key(eis_mode) &&
        abs(Float64(e["zfov_deg"]) - Float64(zfov_deg)) <= CLICKER_V2_REGISTRY_ZFOV_TOL_DEG &&
        (casn === nothing || e["CASN"] === nothing || string(e["CASN"]) == string(casn))]
    matches = [e for e in same_lens if _v2_registry_contains(e, date)]
    if length(matches) != 1
        what = "device $device, eis_mode \"$eis_mode\", zfov_deg $zfov_deg, CASN $(something(casn, "unknown")), recording date $date"
        problem = isempty(matches) ? "No installed v2 profile matches $what" :
            "$(length(matches)) installed v2 profiles match $what (ambiguous validity windows): $(join((e["file"] for e in matches), ", "))"
        error(problem * ".\nInstalled profiles ($registry_path):\n" * join(map(_v2_registry_line, entries), "\n") *
            "\nTo choose one yourself pass calibration_path=\"/path/to/calibration_v2.json\" to run_contiguous_folders_calibrated " *
            "or with_clicker_calibration_2 (the runner still refuses a video whose lens identity differs from that profile).")
    end
    entry = only(matches)
    path = joinpath(dirname(abspath(registry_path)), entry["file"])
    isfile(path) || error("Profile registry entry points to a missing file: $path")
    sha256_file(path) == entry["sha256"] ||
        error("Profile $path differs from the sha256 in $registry_path; update the registry after reviewing the change")
    return (path=path, entry=entry, warnings=_v2_selection_warnings(entry, read_json(path), date))
end

"""
    _v2_auto_select_profile(device, lens_info, recording_date; creation_time=nothing, registry_path)

`select_profile_v2` driven by one `gopro_info` record (the first chapter). Returns
`(path, entry, warnings, record)`; `record` is what the runner writes to `calibration_used.json`.
`creation_time` is the video's tag; without a usable one the date came from the file mtime, which is warned.
"""
function _v2_auto_select_profile(device, lens_info, recording_date; creation_time=nothing,
        registry_path::AbstractString=default_registry_path_v2())
    how = "pass calibration_path=\"/path/to/calibration_v2.json\" to choose a profile yourself"
    lens_info === nothing && error("Cannot select a profile automatically: no GPMF lens info for the first video chapter; $how")
    eis = _v2_eisa(lens_info)
    zfov = get(lens_info, "ZFOV", nothing)
    casn = _v2_str(get(lens_info, "CASN", nothing))
    eis !== nothing && zfov isa Real || error("Cannot select a profile automatically: GPMF EISA or ZFOV is missing in the first video chapter; $how")
    recording_date === nothing && error("Cannot select a profile automatically: the recording date is unknown; $how")
    selection = select_profile_v2(device; eis_mode=eis, zfov_deg=zfov, casn=casn, recording_date=recording_date, registry_path=registry_path)
    from_tag = creation_time isa AbstractString && length(creation_time) >= 10 && tryparse(Date, creation_time[1:10]) !== nothing
    date_source = from_tag ? "creation_time" : "file_mtime"
    warnings = copy(selection.warnings)
    from_tag || push!(warnings, "recording date $(_v2_registry_date(recording_date)) comes from the file mtime (no creation_time tag); it may not be the recording date")
    entry = selection.entry
    reason = "only installed profile for device $(device), eis_mode \"$eis\", zfov_deg $zfov, CASN $(something(casn, "unknown")) " *
        "whose validity window $(_v2_registry_window(entry)) contains $(_v2_registry_date(recording_date)) ($date_source)"
    record = Dict{String,Any}("mode" => "auto", "registry_path" => abspath(registry_path), "registry_sha256" => sha256_file(registry_path),
        "inputs" => Dict{String,Any}("device" => string(device), "eis_mode" => eis, "zfov_deg" => zfov, "casn" => casn,
            "recording_date" => string(_v2_registry_date(recording_date)), "date_source" => date_source),
        "reason" => reason, "entry" => entry, "warnings" => warnings)
    return (path=selection.path, entry=entry, warnings=warnings, record=record)
end
