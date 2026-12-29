# Finds the recordings in a data folder: which folders hold a device's videos with their recorder files, and which
# files belong to each. Only folder and file names are looked at, nothing is opened or written, and only Base is needed.
# A folder that cannot be read is left out and logged (problem_log.jl).
#
# Folder names vary between sessions (Old_device, "Old device", Old_acoustics, New_device/A, New_device_A, or the files
# directly in Acoustics), so a recording is recognised by its files:
#   - a folder that holds both videos and recorder files, or
#   - a folder with the subfolders GoPro/ (videos) and Recorder/ or Recording/ (sound).
# The old device's IP camera writes .mkv; every other video is a GoPro's.

isdefined(@__MODULE__, :attempt) || include(joinpath(@__DIR__, "problem_log.jl"))

const VIDEO_EXTENSIONS = (".mkv", ".mp4", ".mov", ".avi")
const RECORDER_EXTENSIONS = (".mat", ".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3")
const NO_RECORDER_FILES = "videos but no recorder files"
const DEFAULT_SKIP_LIST = normpath(joinpath(@__DIR__, "..", "config", "skip_recordings.txt"))

"""The skip list in use; `SKIP_LIST[] = path` changes it for the session."""
const SKIP_LIST = Ref(DEFAULT_SKIP_LIST)

"""One device's recording: its folder and the device, `:A`, `:B`, `:New` (a GoPro rig not named A or B) or `:Old`."""
struct Recording
    folder::String
    device::Symbol
end

has_extension(path, extensions) = lowercase(splitext(path)[2]) in extensions
is_video(path) = has_extension(path, VIDEO_EXTENSIONS)
is_old_device_video(path) = has_extension(path, (".mkv",))
is_recorder_file(path) = has_extension(path, RECORDER_EXTENSIONS)

"""A name as the skip list and the device names compare it: lower case, without spaces, `_` and `-`."""
plain_name(name) = replace(lowercase(name), r"[\s_-]" => "")

"""The name patterns of a skip list file (`*` = anything, `#` = comment)."""
function load_skip_list(path=SKIP_LIST[])
    isfile(path) || throw(ArgumentError("The skip list does not exist: $path"))
    lines = filter(line -> !isempty(line) && !startswith(line, '#'), strip.(readlines(path)))
    return [Regex("^" * join(("\\Q$part\\E" for part in split(plain_name(line), '*')), ".*") * "\$") for line in lines]
end

is_skipped(name, skip) = any(pattern -> occursin(pattern, plain_name(name)), skip)
is_hidden(name) = startswith(name, r"[.@#~]")

"""The visible files and subfolders of `folder` (full paths, sorted). Media files are not checked on the disk, which
keeps the scan of a network drive fast."""
function folder_entries(folder)
    files = String[]; subfolders = String[]
    for name in readdir(folder)
        is_hidden(name) && continue
        path = joinpath(folder, name)
        media = is_video(name) || is_recorder_file(name)
        push!(!media && isdir(path) ? subfolders : files, path)
    end
    return files, subfolders
end

"""The `GoPro` and `Recorder` subfolders of a recording that keeps videos and sound apart, else `nothing`."""
function split_layout(subfolders)
    named(names...) = findfirst(path -> plain_name(basename(path)) in names, subfolders)
    video, sound = named("gopro"), named("recorder", "recording")
    return video === nothing || sound === nothing ? nothing : [subfolders[video], subfolders[sound]]
end

"""
    recording_files(folder; skip=load_skip_list()) -> Vector{String}

The files of the recording in `folder`: its own files when they include both videos and recorder files, else those of
its `GoPro` and `Recorder` subfolders, else also the files of all its subfolders. Names in the skip list are left out,
so a tap test in a subfolder never becomes part of the recording. Next to the old device's .mkv videos, other videos are
copies or come from other cameras, and are left out too.
"""
function recording_files(folder; skip=load_skip_list())
    files = candidate_files(folder, skip)
    any(is_old_device_video, files) && filter!(path -> !is_video(path) || is_old_device_video(path), files)
    return files
end

function candidate_files(folder, skip)
    files, subfolders = folder_entries(folder)
    filter!(path -> !is_skipped(basename(path), skip), files)
    any(is_video, files) && any(is_recorder_file, files) && return files
    filter!(path -> !is_skipped(basename(path), skip), subfolders)
    for subfolder in something(split_layout(subfolders), subfolders)
        append!(files, candidate_files(subfolder, skip))
    end
    return files
end

function device_of(folder, videos)
    any(is_old_device_video, videos) && return :Old
    name = plain_name(basename(folder))
    name in ("a", "newdevicea") && return :A
    name in ("b", "newdeviceb") && return :B
    return :New
end

"""
    find_recordings(root; skip=load_skip_list()) -> (; recordings, left_out)

Every recording in `root` and its subfolders, at any depth, and what was left out as `path => reason`: names in the skip
list, folders whose recorder files have no video next to them, device folders whose videos have no recorder files, and
folders that cannot be read (also logged as an error, with everything below them).
"""
function find_recordings(root; skip=load_skip_list())
    recordings = Recording[]; left_out = Pair{String,String}[]
    """Look into one folder. Returns the subfolders that are left to look into."""
    function look_into(folder)
        files, subfolders = folder_entries(folder)
        for path in vcat(files, subfolders)
            is_skipped(basename(path), skip) && push!(left_out, path => "in the skip list")
        end
        filter!(path -> !is_skipped(basename(path), skip), files)
        filter!(path -> !is_skipped(basename(path), skip), subfolders)
        videos = filter(is_video, files); sounds = filter(is_recorder_file, files)
        if !isempty(videos) && !isempty(sounds)
            push!(recordings, Recording(folder, device_of(folder, videos)))
        elseif (parts = split_layout(subfolders)) !== nothing
            videos, sounds = (recording_files(part; skip) for part in parts)
            if any(is_video, videos) && any(is_recorder_file, sounds)
                push!(recordings, Recording(folder, device_of(folder, filter(is_video, videos))))
            else
                push!(left_out, folder => "its GoPro or Recorder folder has no recording")
            end
            setdiff!(subfolders, parts)
        elseif !isempty(sounds)
            push!(left_out, folder => "recorder files but no video")
        elseif !isempty(videos) && device_of(folder, videos) !== :New      # not the folders of drones and other cameras
            push!(left_out, folder => NO_RECORDER_FILES)
        end
        return subfolders
    end
    function scan(folder)
        subfolders = attempt(() -> look_into(folder), "searching for recordings"; file=folder, skipped="this folder and everything below it",
            failed=reason -> push!(left_out, folder => "cannot be read: $reason"))
        foreach(scan, something(subfolders, String[]))
    end
    scan(root)
    return (; recordings, left_out)
end

"""The session folder of a recording: the folder that holds its device folders, never above `root`."""
function session_folder(recording, root)
    recording.folder == root && return root
    parent = dirname(recording.folder)
    return parent != root && plain_name(basename(parent)) == "newdevice" ? dirname(parent) : parent
end

"""
    results_folders(recordings, root, output; mirror=false) -> Vector{String}

The results base folder of each recording (the runner adds the device folder's name). One session: `output` itself.
Several: `output/<session path below root, joined with "-">`. `mirror=true` repeats the data folders below `output`.
"""
function results_folders(recordings, root, output; mirror=false)
    below_root(folder) = folder == root ? "" : relpath(folder, root)
    mirror && return [joinpath(output, r.folder == root ? "" : below_root(dirname(r.folder))) for r in recordings]
    sessions = [session_folder(r, root) for r in recordings]
    allequal(sessions) && return fill(output, length(recordings))
    return [joinpath(output, replace(below_root(session), '/' => '-', '\\' => '-')) for session in sessions]
end

"""The folder that names a recording's rig: its own, or the nearest one above it called A or B (A/2.Off is rig A)."""
function named_folder(recording, root)
    folder = recording.folder
    while recording.device === :New && folder != root
        device_of(folder, String[]) in (:A, :B) && return folder
        folder = dirname(folder)
    end
    return recording.folder
end

"""One session: its data folder, the folder for results about the session as a whole, and all its recordings."""
struct Session
    folder::String
    results::String
    recordings::Vector{Recording}
end

"""
    group_sessions(recordings, results, root, output; mirror=false) -> Vector{Session}

The recordings that were made together, in the order given. The device folders of a session can lie at two levels
(<session>/New_device and <session>/Acoustics/Old_device); a folder with a date in its name that holds the files itself
is a session of its own. `results`: from `results_folders`; the session's own lie next to its device folders.
"""
function group_sessions(recordings, results, root, output; mirror=false)
    function folder_of(r)
        r.folder != root && occursin(r"\d{1,2}_\d{1,2}_\d{4}|\d{8}", basename(r.folder)) && return r.folder
        folder = session_folder(Recording(named_folder(r, root), r.device), root)
        return folder != root && plain_name(basename(folder)) == "acoustics" ? dirname(folder) : folder
    end
    folders = folder_of.(recordings); sessions = unique(folders)
    return map(sessions) do folder
        mine = findall(==(folder), folders); below = folder == root ? "" : relpath(folder, root)
        place = mirror ? joinpath(output, below) : allequal(results[mine]) ? results[mine[1]] :
            length(sessions) == 1 ? output : joinpath(output, replace(below, '/' => '-', '\\' => '-'))
        Session(folder, place, recordings[mine])
    end
end
