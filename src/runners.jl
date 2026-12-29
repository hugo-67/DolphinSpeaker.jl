#!/usr/bin/env julia
# Runs run_contiguous_folders_multitdoa_2 on every recording of a session, or of a folder with many sessions.
#
#   julia --project=. --threads=auto src/runners.jl <input folder> <output folder> [options]      (--help lists them)
#
# or in a REPL:
#
#   include("src/runners.jl")
#   load_pipeline()
#   run_recordings(plan_runs(input, output)...; render=true, sync_rigs=true)
#
# The input folder is only read. Everything is written below the output folder, also error.md and warning.md
# (src/problem_log.jl): what fails is skipped and written there, and the rest goes on.

import JSON

isdefined(@__MODULE__, :attempt) || include(joinpath(@__DIR__, "problem_log.jl"))
isdefined(@__MODULE__, :find_recordings) || include(joinpath(@__DIR__, "recording_folders.jl"))

const RUNNER_USAGE = """
Usage: julia --project=. --threads=auto src/runners.jl <input folder> <output folder> [options]

  <input folder>    A session folder, or any folder above it. The recordings of the GoPro rigs (New_device, A, B)
                    and of the old device are found by their files, whatever the folders are called.
  <output folder>   Where the results go; not inside the input folder.
                      one session:       <output>/<device folder>
                      several sessions:  <output>/<session path joined with "-">/<device folder>

Options:
  --dry-run             Show what would run and what is left out, then stop.
  --only=A,B,New,Old    Only these devices. New: a GoPro folder not named A or B (its rig is read from the camera).
  --mirror              Repeat the folders of the input below the output folder.
  --skip-list=FILE      Names of folders and files to leave out (default: config/skip_recordings.txt).
  --methods=M1,M2       Only these methods, e.g. Impulse1_minmax,Impulse6_srpPhat (default: all).
  --chunk-s=SECONDS     Work through long sound files in blocks of this length, to save memory (more than 10 s; for files
                        longer than 1.25 x that). Inf: no blocks, whole files. auto: a fixed rule, blocks of 180 s for
                        files longer than 225 s. Default: chunk_s in config/runner_settings.json.
  --skip-done           Skip the recordings whose results folder already holds a finished run with what is asked for now
                        (the methods, and --render, --click-features, --click-trains), e.g. to resume a stopped batch.
                        The calibration, sync, block length and code used for it are not compared.
  --redo-errors         As --skip-done, but recordings that finished with a part missing run again.
  --skip-crashed        As --skip-done, and also skip recordings in which the last run broke off (Julia was ended or the
                        computer went off). They are listed in error.md. scripts/run_batch.jl uses it.
  --force-calibration   Use the nearest calibration for recordings that no calibration is valid for, e.g. the old device
                        before 2023-10-06. The directions can then be wrong; the results record that it was forced.
  --render              Also make the video with the detections drawn on it.
  --sync-refit          Fit the video/sound sync again instead of reusing the one in the results folder.
  --click-features      Also write the click feature table.
  --click-trains        Also write the click trains (includes --click-features). The only step that needs Python; packages
                        that are missing are installed with uv (docs/python_environment.md).
  --sync-rigs           After each session, put all its rigs on one clock, by the sound they share: session_sync.csv
                        (docs/session_sync_format.md) next to the device folders. Rigs left out by --only or --skip-done
                        are included. Sessions with one rig are passed over.
  -h, --help            Show this help.

Whatever fails is skipped, and the rest goes on. Two files in the output folder say what happened; neither is made when
there is nothing to say:
  error.md      something is missing from the results: which recording or file, and why
  warning.md    the results are complete, but something is worth a look

Exit status: 0 = nothing is missing, 1 = something is missing (error.md), 2 = wrong arguments or nothing to run.
"""

const RUNNER_FLAGS = ("dry-run", "mirror", "skip-done", "redo-errors", "skip-crashed", "force-calibration", "render", "sync-refit",
    "click-features", "click-trains", "sync-rigs")
const RUNNER_VALUES = ("only", "skip-list", "methods", "chunk-s")
const RUNNER_DEVICES = (:A, :B, :New, :Old)
# all methods (MULTITDOA_VARIANTS in run_multitdoa.jl), repeated here so that --skip-done needs no analysis code
const RUNNER_METHODS = ["Impulse1_minmax", "Impulse2_xcorrMaxEnergy", "Impulse3_envelopeFiltered", "Impulse4_xcorrMaxPeak",
    "Impulse5_gccPhatGuided", "Impulse6_srpPhat", "Impulse5g_gccPhatGuided-gated", "Impulse6g_srpPhat-gated"]

"""The folder arguments and a Dict of the options (`true` for a flag, the text for an option with a value)."""
function parse_runner_args(args)
    folders = String[]; options = Dict{String,Any}()
    rest = collect(String, args)
    while !isempty(rest)
        arg = popfirst!(rest)
        if !startswith(arg, "--")
            push!(folders, arg)
            continue
        end
        name, value... = split(chopprefix(arg, "--"), '='; limit=2)
        if name in RUNNER_FLAGS && isempty(value)
            options[name] = true
        elseif name in RUNNER_VALUES
            isempty(value) && isempty(rest) && throw(ArgumentError("--$name needs a value"))
            options[name] = String(isempty(value) ? popfirst!(rest) : only(value))
        else
            throw(ArgumentError("Unknown option: $arg"))
        end
    end
    length(folders) == 2 || throw(ArgumentError("Give two folders, <input folder> and <output folder> (got $(length(folders)))"))
    return folders, options
end

comma_list(text) = filter(!isempty, strip.(split(text, ',')))

"""The devices named in `--only`."""
function parse_devices(text)
    devices = [findfirst(d -> lowercase(string(d)) == lowercase(name), RUNNER_DEVICES) for name in comma_list(text)]
    (isempty(devices) || any(isnothing, devices)) &&
        throw(ArgumentError("--only takes devices from $(join(RUNNER_DEVICES, ", ")), not \"$text\""))
    return [RUNNER_DEVICES[i] for i in devices]
end

"""The runner's settings file; `RUNNER_SETTINGS[] = path` changes it for the session."""
const RUNNER_SETTINGS = Ref(normpath(joinpath(@__DIR__, "..", "config", "runner_settings.json")))

"""
A block length as `run_contiguous_folders_multitdoa_2` takes it, from `--chunk-s` or the settings file (`from` names it in
the error). Despite its name `:auto` adapts to nothing: it always means blocks of 180 s (3 min) for files longer than
225 s (3 min 45 s). `Inf` or `nothing` (null in the file): no blocks.
"""
function parse_chunk_s(value, from)
    (value === nothing || value === :auto) && return value
    value isa AbstractString && lowercase(strip(value)) == "auto" && return :auto
    seconds = value isa Bool ? nothing : value isa Real ? Float64(value) : value isa AbstractString ? tryparse(Float64, value) : nothing
    # 10 s: twice the overlap of the blocks
    seconds !== nothing && seconds > 10 || throw(ArgumentError("$from must be auto, Inf (no blocks) or a number of seconds above 10, not $(repr(value))"))
    return seconds
end

"""`chunk_s` of the settings file; `:auto` when there is no file or it does not set it."""
function configured_chunk_s(path=RUNNER_SETTINGS[])
    isfile(path) || return :auto
    settings = try
        JSON.parsefile(path)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError("$path is not valid JSON: $(first(split(sprint(showerror, err), '\n')))"))
    end
    settings isa AbstractDict || throw(ArgumentError("$path must hold { ... }"))
    unknown = filter(name -> name != "chunk_s" && !startswith(name, "_"), collect(keys(settings)))
    isempty(unknown) || throw(ArgumentError("Unknown setting in $path: $(join(unknown, ", "))"))
    return haskey(settings, "chunk_s") ? parse_chunk_s(settings["chunk_s"], "chunk_s in $path") : :auto
end

describe_chunk_s(chunk_s) = chunk_s === :auto ? "auto: blocks of 180 s for sound files longer than 225 s" :
    chunk_s === nothing || isinf(chunk_s) ? "none, whole sound files" :
    "blocks of $chunk_s s for sound files longer than $(1.25chunk_s) s"

"""
    plan_runs(input, output; devices=RUNNER_DEVICES, mirror=false) -> (recordings, results, left_out, sessions)

The recordings below `input`, the results base folder of each, and the sessions with all their recordings, also those
not in `devices`. Nothing is written. A folder that cannot be read is left out. Stops when `output` lies inside
`input` or two recordings would write to the same results folder.
"""
function plan_runs(input, output; devices=RUNNER_DEVICES, mirror=false)
    isempty(PROBLEMS.folder) && forget_problems!()                          # of an earlier search
    isdir(input) || throw(ArgumentError("The input folder does not exist: $input"))
    isfile(output) && throw(ArgumentError("The output is a file, not a folder: $output"))
    input, output = plain_path(input), plain_path(output)
    startswith(joinpath(output, ""), joinpath(input, "")) &&
        throw(ArgumentError("The output folder must not be inside the input folder: $output"))
    found = find_recordings(input)
    results = results_folders(found.recordings, input, output; mirror)
    targets = [joinpath(folder, basename(r.folder)) for (r, folder) in zip(found.recordings, results)]
    chosen = findall(r -> r.device in devices, found.recordings)
    for i in chosen, j in chosen
        i < j && targets[i] == targets[j] && throw(ArgumentError("Two recordings would write to $(targets[i]): " *
            "$(found.recordings[i].folder) and $(found.recordings[j].folder). Use --mirror."))
    end
    sessions = filter(s -> any(in(found.recordings[chosen]), s.recordings), group_sessions(found.recordings, results, input, output; mirror))
    return found.recordings[chosen], results[chosen], found.left_out, sessions
end

"""An absolute path without links or a final `/`; the part that does not exist yet is kept as it is."""
function plain_path(path)
    path = rstrip(abspath(path), '/')
    isempty(path) && return "/"
    ispath(path) && return realpath(path)
    dirname(path) == path && return path                # a Windows drive that is not connected
    return joinpath(plain_path(dirname(path)), basename(path))
end

# the last folders of a path, from the session's group down: the same on computers that mount the data elsewhere
path_end(path) = last(split(path, ['/', '\\']; keepempty=false), 5)

"""The calibration_used.json in `results_dir` when it is of the recording `folder`, else the reason to run it, as text."""
function last_run(folder, results_dir)
    path = joinpath(results_dir, "calibration_used.json")
    isfile(path) || return "no results yet"
    used = try
        JSON.parsefile(path)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    used isa AbstractDict || return "its calibration_used.json cannot be read"
    of = get(used, "folder", nothing)
    of isa AbstractString && path_end(of) == path_end(folder) ||
        return "the results there are of another recording and will be overwritten: $(something(of, "not named"))"
    return used
end

"""Whether Julia ended in the middle of the last run of the recording (a crash, no memory left, the computer went off)."""
function broke_off(folder, results_dir)
    used = last_run(folder, results_dir)
    return used isa AbstractDict && get(used, "status", "") == "started" && in_this_batch(joinpath(results_dir, "calibration_used.json"))
end

"""False for a file from before scripts/run_batch.jl started: a run that was stopped earlier says nothing about this batch."""
function in_this_batch(path)
    start = tryparse(Float64, get(ENV, "DOLPHIN_BATCH_START", ""))
    return start === nothing || mtime(path) >= start
end

"""
    why_not_done(folder, results_dir; methods=RUNNER_METHODS, render=false, click_features=false, click_trains=false,
                 redo_errors=false)

`nothing` when `results_dir` holds a finished run of the recording `folder` with all that is asked for, else the reason
to run it, going by the calibration_used.json there. `redo_errors`: a run that finished with a part missing is not enough.
"""
function why_not_done(folder, results_dir; methods=RUNNER_METHODS, render=false, click_features=false, click_trains=false, redo_errors=false)
    used = last_run(folder, results_dir)
    used isa AbstractDict || return used
    status = get(used, "status", "none")
    status in ("completed", "completed_with_errors") || return "the last run did not finish (status: $status)"
    redo_errors && status == "completed_with_errors" && return "a part is missing from the finished run"
    lacking = setdiff(methods, get(used, "methods", String[]))
    render && !haskey(used, "render") && push!(lacking, "the rendered video")          # written when the render worked
    clicks = haskey(used, "click_trains_error") ? Dict() : get(used, "click_trains", Dict())
    click_features && !haskey(clicks, "features_csv") && push!(lacking, "the click features")
    click_trains && !haskey(clicks, "trains") && push!(lacking, "the click trains")
    return isempty(lacking) ? nothing : "the finished run lacks " * join(lacking, ", ")
end

"""This file is there while the rigs of `session` are being lined up. Still there afterwards: Julia ended in the middle."""
sync_marker(session) = joinpath(session.results, "session_sync.running")

"""`nothing` when the rigs of `session` are lined up already, else the reason to do it."""
function why_not_synced(session)
    isfile(sync_marker(session)) && return "the last run ended in the middle of it"
    isfile(joinpath(session.results, "session_sync.csv")) || return "no session_sync.csv yet"
    info = try
        JSON.parsefile(joinpath(session.results, "session_sync.json"))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    of = info isa AbstractDict ? get(info, "session_folder", nothing) : nothing
    return of isa AbstractString && path_end(of) == path_end(session.folder) ? nothing : "the session_sync.csv there is of another session"
end

has_several_rigs(session) = length(unique(r.device for r in session.recordings)) > 1 || length(session.recordings) > 1 &&
    length(unique(basename(named_folder(r, session.folder)) for r in session.recordings)) > 1

"""`notes` (with --skip-done and the like): for each recording whether it runs, and why."""
function print_plan(io, recordings, results, left_out, notes=nothing)
    for (k, (r, folder)) in enumerate(zip(recordings, results))
        println(io, rpad(r.device, 4), r.folder, "\n      -> ", joinpath(folder, basename(r.folder)))
        notes === nothing || println(io, "      ", notes[k].runs ? "runs: " : "skipped: ", notes[k].why)
    end
    isempty(left_out) || println(io, "\nLeft out:")
    for (path, reason) in left_out
        println(io, "    ", path, " (", reason, ")")
    end
end

"""Load src/sync_rigs.jl as the module `RigSync`: the analysis code has functions of the same names."""
function load_rig_sync()
    isdefined(@__MODULE__, :RigSync) && return nothing
    isdefined(@__MODULE__, :ClickerCalibration) || include(joinpath(@__DIR__, "clicker_calibration.jl"))
    Base.invokelatest(keep_handled_failures)
    path = joinpath(@__DIR__, "sync_rigs.jl")
    Core.eval(@__MODULE__, :(module RigSync
        import ..JSON, ..ClickerCalibration, ..plan_runs, ..parse_runner_args, ..plain_path, ..SKIP_LIST, ..Recording,
            ..recording_files, ..session_folder, ..named_folder, ..device_of, ..is_video, ..is_recorder_file, ..plain_name,
            ..attempt, ..log_error, ..log_warning, ..with_problem_log, ..print_problems, ..note_handled, ..DriveGone, ..PROBLEMS,
            ..throw_if_drive_gone
        include($path)
    end))
    return nothing
end

"""Load the analysis code (about a minute the first time)."""
function load_pipeline()
    isdefined(@__MODULE__, :run_contiguous_folders_multitdoa_2) && return nothing
    include(joinpath(@__DIR__, "run_example.jl"))
    include(joinpath(@__DIR__, "run_multitdoa_2.jl"))
    Base.invokelatest(() -> _ensure_clicker_module())
    Base.invokelatest(keep_handled_failures)
    return nothing
end

"""Failures that the calibration code deals with itself (e.g. a text file is no sound file) become details of the next
real error, instead of lines in an error log."""
keep_handled_failures() = (ClickerCalibration.FAILURE_HOOK[] = note_handled; nothing)

"""The rig of a recording. A GoPro folder not named A or B is recognised by its camera's serial number."""
function rig_of(recording)
    recording.device === :Old && return joinpath(@__DIR__, "..", "rigs", "calf_hk_old.json")
    recording.device === :New || return recording.device
    rig, camera = _rs21_rig_of(recording.folder, ())
    @info "Camera $camera belongs to rig $(rig["rig_id"])"
    return rig
end

"""The deepest folder that holds all of `paths` (one path: itself)."""
function common_folder(paths)
    same(a, b) = a[1:something(findfirst(k -> a[k] != b[k], 1:min(length(a), length(b))), min(length(a), length(b)) + 1)-1]
    return joinpath(reduce(same, splitpath.(paths))...)
end

"""
    run_recordings(recordings, results, left_out=[], sessions=[]; force_calibration=false, sync_rigs=false, done=[],
                   chunk_s=configured_chunk_s(), kwargs...) -> Vector{Pair{String,String}}

Runs the recordings session by session, one after the other, each with its rig and the calibration that fits it (`force_calibration`: the
nearest one when none is valid); `kwargs` go to `run_contiguous_folders_multitdoa_2`. One that fails is written to `error.md` in the
folder that holds all results (`src/problem_log.jl`) and does not stop the others. Returns the failed ones,
`folder => error`. The first four arguments are the result of `plan_runs`.

`sync_rigs=true`: as soon as the last recording of a session is through, all rigs of that session are put on one clock
(`session_sync.csv`), then the next session starts. It needs only the sound, so it also runs when a recording failed.
`done`: recordings that are finished already and not run again; a session with nothing else is lined up only if it is
not yet. `skip_crashed`: do not line up a session again in which Julia ended while doing so.
`chunk_s`: block length for long sound files (`parse_chunk_s`), as in `config/runner_settings.json` when not given.
`needs`: the data and the results folder. When one cannot be read any more, the run waits up to an hour for it (`attempt`).
"""
function run_recordings(recordings, results, left_out=Pair{String,String}[], sessions=Session[];
    force_calibration=false, sync_rigs=false, done=Recording[], skip_crashed=false, chunk_s=configured_chunk_s(), needs=nothing, kwargs...)
    chunk_s = parse_chunk_s(chunk_s, "chunk_s")
    sync_rigs && isempty(sessions) && !isempty(recordings) && throw(ArgumentError("sync_rigs needs the sessions that plan_runs returns"))
    failed = Pair{String,String}[]
    places = isempty(results) ? [s.results for s in sessions] : results
    isempty(places) && return failed
    output = mkpath(common_folder(places))
    needs = something(needs, [common_folder(isempty(recordings) ? [s.folder for s in sessions] : [r.folder for r in recordings]), output])
    with_problem_log(output) do
        sync_rigs && load_rig_sync()
        todo = findall(!in(done), recordings); count = 0
        if get(kwargs, :click_trains, false) && !isempty(todo)       # looked at once, before the first recording
            python = attempt(() -> click_train_python(get(kwargs, :clicktrain_python, nothing)), "getting Python ready for the click trains";
                skipped="the click trains of all recordings; everything else is made")
            kwargs = (; kwargs..., (python === nothing ? (click_trains=false, click_features=true) : (; clicktrain_python=python))...)
        end
        # without sessions: all in one go, as given
        groups = isempty(sessions) ? [nothing => todo] : [s => filter(k -> recordings[k] in s.recordings, todo) for s in sessions]
        for (session, mine) in groups
            for k in mine
                count += 1
                @info "Recording $count of $(length(todo)), device $(recordings[k].device): $(recordings[k].folder)"
                problem = run_recording(recordings[k], results[k]; needs, force_calibration, chunk_s, kwargs...)
                problem === nothing || push!(failed, recordings[k].folder => problem)
            end
            sync_rigs && has_several_rigs(session) && (!isempty(mine) || why_not_synced(session) !== nothing) || continue
            problem = Base.invokelatest(sync_after, session, left_out; needs, skip_crashed)
            problem === nothing || push!(failed, session.folder => "lining up its rigs: " * problem)
        end
    end
    return failed
end

"""Put the rigs of a finished session on one clock. Returns the error, or `nothing`; the next session runs in any case."""
function sync_after(session, left_out; needs=String[], skip_crashed=false)
    running = sync_marker(session)
    if skip_crashed && isfile(running) && in_this_batch(running)
        reason = "Julia ended in the middle of it in the last run"
        log_error("lining up the rigs", reason; skipped="session_sync.csv of the session", session=session.folder)
        return reason
    end
    @info "Lining up the rigs of $(session.folder)"
    problem = nothing
    attempt("lining up the rigs"; session=session.folder, skipped="session_sync.csv of the session", needs, failed=reason -> problem = reason) do
        mkpath(session.results); touch(running)
        try
            inside = filter(((path, _),) -> startswith(path, joinpath(session.folder, "")), left_out)
            verdicts = RigSync.sync_session(session.folder, session.results, [r.folder => r.device for r in session.recordings], inside)
            verdicts === nothing && @info "Only one rig with sound: nothing to line up"
        finally
            rm(running; force=true)
        end
    end
    return problem
end

"""Run one recording. Returns the error, or `nothing`."""
function run_recording(recording, res_dir; needs=String[], force_calibration=false, kwargs...)
    problem = nothing
    attempt("processing the recording"; recording=recording.folder, skipped="the whole recording", needs, failed=reason -> problem = reason) do
        try
            mkpath(res_dir)
            set_rig_calibration!(rig_of(recording); force=force_calibration)
            result = cd(res_dir) do                 # savejld writes its file in the working folder first
                run_contiguous_folders_multitdoa_2(recording.folder; res_dir, kwargs...)
            end
            print_result(result)
        finally
            clear_rig_calibration!()
        end
    end
    return problem
end

"""The calibration a finished recording used, and the files that were left out."""
function print_result(result)
    used = result.calibration_used
    println("\n", used["status"], ": ", result.res_dir2, "\n  calibration ", basename(used["calibration_path"]),
        " (setting ", used["setting_id"], ", ", used["fit_status"], ", valid from ", used["valid_from"], " to ",
        something(used["valid_until"], "now"), ")")
    for (name, reason) in get(used, "file_errors", Dict())
        println("  not analysed: ", name, ": ", reason)
    end
end

"""Warn about each device folder that has videos but no sound. The other recordings run."""
function warn_no_sound(left_out)
    for (folder, reason) in left_out
        reason == NO_RECORDER_FILES && log_warning("A device folder is not analysed, it has $reason: $folder")
    end
end

function main(args)
    any(in(("-h", "--help")), args) && (print(RUNNER_USAGE); return 0)
    local recordings, results, left_out, sessions, options, input, output, chunk_s
    try
        (input, output), options = parse_runner_args(args)
        haskey(options, "skip-list") && (SKIP_LIST[] = abspath(options["skip-list"]))
        chunk_s = haskey(options, "chunk-s") ? parse_chunk_s(options["chunk-s"], "--chunk-s") : configured_chunk_s()
        devices = haskey(options, "only") ? parse_devices(options["only"]) : RUNNER_DEVICES
        recordings, results, left_out, sessions = plan_runs(input, output; devices, mirror=haskey(options, "mirror"))
        isempty(recordings) && !any(==(NO_RECORDER_FILES) ∘ last, left_out) && throw(ArgumentError("No recording was found in $input"))
    catch err
        err isa ArgumentError || rethrow()
        println(stderr, "Error: ", err.msg, "\n(--help shows the options)")
        return 2
    end
    methods = haskey(options, "methods") ? (; methods=String.(comma_list(options["methods"]))) : (;)
    wanted = (; methods..., render=haskey(options, "render"), click_features=haskey(options, "click-features"),
        click_trains=haskey(options, "click-trains"))
    skip_crashed = haskey(options, "skip-crashed"); redo_errors = haskey(options, "redo-errors")
    place(k) = joinpath(results[k], basename(recordings[k].folder))
    crashed = skip_crashed ? filter(k -> broke_off(recordings[k].folder, place(k)), eachindex(recordings)) : Int[]
    notes = !(skip_crashed || redo_errors || haskey(options, "skip-done")) ? nothing : map(eachindex(recordings)) do k
        k in crashed && return (runs=false, why="Julia ended in the middle of its last run")
        why = why_not_done(recordings[k].folder, place(k); wanted..., redo_errors)
        return (runs=why !== nothing, why=something(why, "already finished"))
    end
    print_plan(stdout, recordings, results, left_out, notes)
    println("\nBlocks (chunk_s): ", describe_chunk_s(chunk_s))
    flush(stdout)                       # in a log file the plan stands before the run's messages
    todo = notes === nothing ? eachindex(recordings) : findall(note -> note.runs, notes)
    skipped = length(recordings) - length(todo); done = recordings[setdiff(eachindex(recordings), todo)]
    sync_rigs = haskey(options, "sync-rigs")
    # after a session with something to run, and with --skip-done also where it is lacking
    to_sync = sync_rigs ? filter(s -> has_several_rigs(s) && (any(in(recordings[todo]), s.recordings) || why_not_synced(s) !== nothing), sessions) : Session[]
    if sync_rigs
        println("\nRigs to line up, each after its session:", isempty(to_sync) ? " none" : "")
        foreach(s -> println("    ", s.folder, "\n      -> ", joinpath(s.results, "session_sync.csv")), to_sync)
        flush(stdout)
    end
    skipped_text = notes === nothing ? "" : ", $(skipped - length(crashed)) skipped (already finished)" *
        (isempty(crashed) ? "" : ", $(length(crashed)) skipped (the last run broke off)")
    if haskey(options, "dry-run")
        notes === nothing || println("\n", length(todo), " of ", length(recordings), " recordings would run", skipped_text)
        return 0
    end

    output = plain_path(output)
    try
        mkpath(output)
    catch err
        println(stderr, "Error: the output folder cannot be made: ", plain_reason(err))
        return 2
    end
    return with_problem_log(output; command="src/runners.jl " * join(Base.shell_escape.(args), ' ')) do
        warn_no_sound(left_out)
        for k in crashed
            log_error("processing the recording", "Julia ended in the middle of it in the last run (no memory left, a crash, or the computer went off)";
                recording=recordings[k].folder, skipped="the whole recording")
        end
        failed = Pair{String,String}[]
        try
            if !isempty(todo) || !isempty(to_sync)
                isempty(todo) || load_pipeline()
                failed = Base.invokelatest(run_recordings, recordings, results, left_out, sessions; wanted..., sync_rigs, done, skip_crashed, chunk_s,
                    needs=[plain_path(input), output], force_calibration=haskey(options, "force-calibration"), sync_refit=haskey(options, "sync-refit"))
            end
            broken = count(((folder, _),) -> any(r -> r.folder == folder, recordings[todo]), failed)
            println("\n", length(todo) - broken, " of ", length(todo), " recordings processed", skipped_text)
        catch err
            root_error(err) isa InterruptException && rethrow()
            root_error(err) isa DriveGone ||                                # that one is in error.md already
                log_error("the run", plain_reason(err); skipped="everything after it", exception=(err, catch_backtrace()))
            println("\nThe run was ended early.")
        end
        print_problems(stdout)
        return isempty(PROBLEMS.errors) ? 0 : 1
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
