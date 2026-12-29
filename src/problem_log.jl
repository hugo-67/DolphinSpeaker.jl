# What went wrong in a run, written down for people, in two files of the results folder:
#   error.md     something is missing from the results: a recording, a sound file, a video, ...
#   warning.md   the results are complete, but something is worth a look
# Neither is made when there is nothing to say. Only Base is needed.
#
#   with_problem_log(results_folder) do
#       attempt("processing the recording"; recording=folder, skipped="the whole recording") do
#           ...                                 # an error in here is written down, and the program goes on
#       end
#   end
#
# `attempt` belongs around a few large steps (a recording, a sound file, an extra step), never inside the analysis.
# Every @warn and @error, of any package, also goes to warning.md. So use @info for what is normal.

const ERROR_FILE = "error.md"
const WARNING_FILE = "warning.md"

"""Seconds between two looks at a drive that is gone: the first pause (it doubles each time), the longest, and all together."""
const DRIVE_WAIT = Ref((first=10.0, longest=600.0, total=3600.0))

"""The data or results folder cannot be read any more. `given_up`: it did not come back within the time of `DRIVE_WAIT`."""
struct DriveGone <: Exception
    folder::String
    given_up::Bool
end
Base.showerror(io::IO, err::DriveGone) = print(io, "The drive with ", err.folder, " cannot be read any more",
    err.given_up ? " and did not come back within $(minutes(DRIVE_WAIT[].total))" : "")

minutes(seconds) = seconds < 90 ? "$(round(Int, seconds)) s" : "$(round(Int, seconds / 60)) min"

"""What the program works on: the session, the recording, the file, and the folders that must be there for it."""
const PLACE = Base.ScopedValues.ScopedValue((session="", recording="", file="", needs=String[]))

"""One time a problem was met. `count`: how often it, or one like it, was met in this place."""
mutable struct Occurrence
    place::NamedTuple
    time::String
    text::String
    count::Int
end

struct Problem
    key::Any                                    # equal problems have the same
    text::String
    step::String
    skipped::String
    details::String
    found::Vector{Occurrence}
end

"""The problems of the run that is going on. `folder` is empty when no run is: they are then kept until one starts."""
mutable struct ProblemLog
    folder::String
    heading::String
    command::String
    errors::Vector{Problem}
    warnings::Vector{Problem}
    handled::Vector{String}                     # failures the analysis dealt with itself: details for the next error
    sites::Dict{Any,Int}                        # different warnings from each line of code
    saved::Bool
    runs::Int
    lock::ReentrantLock
end
const PROBLEMS = ProblemLog("", "", "", Problem[], Problem[], String[], Dict{Any,Int}(), true, 0, ReentrantLock())

function forget_problems!()
    empty!(PROBLEMS.errors); empty!(PROBLEMS.warnings); empty!(PROBLEMS.handled); empty!(PROBLEMS.sites)
    PROBLEMS.saved = true
end

# ---- the texts

"""The error itself, without the layers that parallel tasks and `include` put around it."""
function root_error(err)
    err isa CompositeException && !isempty(err.exceptions) && return root_error(first(err.exceptions))
    err isa TaskFailedException && return root_error(err.task.exception)
    err isa CapturedException && return root_error(err.ex)
    err isa LoadError && return root_error(err.error)
    return err
end

"""An error in one plain line: the whole message when it was written for people, else its first line."""
function plain_reason(err)
    err = root_error(err)
    text = err isa Union{ErrorException,ArgumentError} ? join(split(err.msg), ' ') :
        String(first(split(sprint(showerror, err), '\n')))
    return shorten(isempty(text) ? string(typeof(err)) : text, 1000)
end

shorten(text, longest) = length(text) <= longest ? String(text) : first(text, longest - 1) * "…"
timestamp() = Libc.strftime("%Y-%m-%d %H:%M:%S", time())
in_markdown(text) = replace(text, '<' => "\\<", '\n' => ' ')

"""The end of a path, enough to recognise it in a heading."""
short_path(path) = join(last(split(path, ['/', '\\']; keepempty=false), 2), '/')

function technical_details(err, trace)
    text = sprint(showerror, err, trace; context=(:limit => true, :stacktrace_types_limited => Ref(false)))
    handled = lock(() -> copy(PROBLEMS.handled), PROBLEMS.lock)
    isempty(handled) || (text *= "\n\nHandled before that:\n" * join(handled, "\n"))
    return shorten(text, 12_000)
end

function error_text(number, p)
    (; place, time) = only(p.found)
    where = isempty(place.recording) ? place.session : place.recording
    name = isempty(where) ? "" : ": " * short_path(where)
    lines = ["### $number. " * in_markdown(isempty(p.skipped) ? uppercasefirst(p.step) : "Skipped: $(p.skipped)") * name, ""]
    for (label, value) in ("Reason" => in_markdown(p.text), "Step" => in_markdown(p.step), "File" => "`$(place.file)`",
            "Recording" => "`$(place.recording)`", "Session" => "`$(place.session)`", "Time" => time)
        value in ("", "``") || push!(lines, "- **$label:** $value")
    end
    isempty(p.details) || push!(lines, "", "<details><summary>Technical details</summary>", "", "~~~", p.details, "~~~", "", "</details>")
    return join(lines, '\n') * "\n"
end

function warning_text(number, p)
    heading = shorten(p.text, 160)
    lines = ["### $number. " * in_markdown(heading), ""]
    heading == p.text || push!(lines, in_markdown(p.text), "")
    for o in p.found
        where = isempty(o.place.recording) ? o.place.session : o.place.recording
        push!(lines, "- $(o.time)" * (isempty(where) ? "" : ", `$where`") * (isempty(o.place.file) ? "" : ", file `$(basename(o.place.file))`") *
            (o.text == p.text ? "" : ": " * in_markdown(o.text)) * (o.count > 1 ? " (and $(o.count - 1) more)" : ""))
    end
    return join(lines, '\n') * "\n"
end

const ABOUT_ERRORS = "# Errors\n\nBecause of these problems something is missing from the results. Everything else was processed.\n" *
    "The newest run is at the end.\n"
const ABOUT_WARNINGS = "# Warnings\n\nThe results are complete, but these points are worth a look.\nThe newest run is at the end.\n"

# ---- the files

"""Write the two files as they are now. An earlier run's part stays. Returns whether it worked; it is tried again with the
next entry and at the end of the run, e.g. when the results drive is away for a while."""
function save_problems()
    lock(PROBLEMS.lock) do
        isempty(PROBLEMS.folder) && return false
        PROBLEMS.saved = try
            for (file, about, problems, text) in ((ERROR_FILE, ABOUT_ERRORS, PROBLEMS.errors, error_text),
                    (WARNING_FILE, ABOUT_WARNINGS, PROBLEMS.warnings, warning_text))
                isempty(problems) && continue
                path = joinpath(PROBLEMS.folder, file)
                part = PROBLEMS.heading * PROBLEMS.command * join("\n" * text(k, p) for (k, p) in enumerate(problems))
                before = isfile(path) ? read(path, String) : about
                start = findfirst(PROBLEMS.heading, before)
                stop = start === nothing ? nothing : findnext("\n## Run of ", before, last(start))
                write(path * ".part", start === nothing ? before : before[1:prevind(before, first(start))], part,
                    stop === nothing ? "" : before[first(stop):end])
                mv(path * ".part", path; force=true)
            end
            true
        catch err
            err isa InterruptException && rethrow()
            false
        end
        return PROBLEMS.saved
    end
end

"""
    with_problem_log(f, folder; command="")

Run `f()` with `error.md` and `warning.md` in `folder`. Inside another `with_problem_log` it only runs `f()`: the files
stay where the outer one put them. `command`: how the run was started, for the heading.
"""
function with_problem_log(f, folder; command="")
    isempty(PROBLEMS.folder) || return f()
    PROBLEMS.folder = abspath(folder)
    PROBLEMS.runs += 1                          # makes the heading unique: it is how a run finds its own part of the file
    PROBLEMS.heading = "\n## Run of $(timestamp()) (process $(getpid())$(PROBLEMS.runs > 1 ? ", run $(PROBLEMS.runs)" : ""))\n"
    PROBLEMS.command = isempty(command) ? "" : "\n`$command`\n"
    isempty(PROBLEMS.errors) && isempty(PROBLEMS.warnings) || save_problems()        # from before the run, e.g. the search
    try
        return Base.CoreLogging.with_logger(f, ProblemLogger(Base.CoreLogging.current_logger()))
    finally
        if !save_problems()
            println(stderr, "\n$ERROR_FILE and $WARNING_FILE could not be written to $(PROBLEMS.folder). They would say:")
            foreach(((k, p),) -> println(stderr, "\n", error_text(k, p)), enumerate(PROBLEMS.errors))
            foreach(((k, p),) -> println(stderr, "\n", warning_text(k, p)), enumerate(PROBLEMS.warnings))
        end
        PROBLEMS.folder = ""
        forget_problems!()
    end
end

"""The errors so far, one line each, and where the two files are."""
function print_problems(io)
    for p in PROBLEMS.errors
        (; place) = only(p.found)
        where = filter(!isempty, [isempty(place.recording) ? place.session : place.recording, basename(place.file)])
        println(io, "  ", isempty(p.skipped) ? p.step : "skipped: " * p.skipped, isempty(where) ? "" : " (" * join(where, ", ") * ")", ": ", p.text)
    end
    isempty(PROBLEMS.errors) || println(io, "Errors, something is missing: ", joinpath(PROBLEMS.folder, ERROR_FILE))
    isempty(PROBLEMS.warnings) || println(io, "Warnings, worth a look: ", joinpath(PROBLEMS.folder, WARNING_FILE))
end

# ---- making entries

place_with(; session="", recording="", file="", needs=String[]) = (session=isempty(session) ? PLACE[].session : String(session),
    recording=isempty(recording) ? PLACE[].recording : String(recording), file=isempty(file) ? PLACE[].file : String(file),
    needs=isempty(needs) ? PLACE[].needs : collect(String, needs))

"""
    log_error(what, reason; skipped="", exception=nothing, session="", recording="", file="")

Write to `error.md` that `skipped` is missing from the results, because `what` failed for `reason`. The place is that of
the `attempt` around it when not given. The same error in the same place is written once. `exception`: `(error, backtrace)`.
"""
function log_error(what, reason; skipped="", exception=nothing, place...)
    here = place_with(; place...)
    message = "$(uppercasefirst(what)) failed: $reason" * join("\n$label: $value" for (label, value) in
        ("Skipped" => skipped, "File" => here.file, "Recording" => here.recording, "Session" => here.session) if !isempty(value))
    exception === nothing ? (@error message _group=:problem_log) : (@error message exception _group=:problem_log)
    details = exception === nothing ? "" : technical_details(exception...)
    lock(PROBLEMS.lock) do
        key = (what, reason, here.session, here.recording, here.file)
        any(p -> p.key == key, PROBLEMS.errors) && return
        push!(PROBLEMS.errors, Problem(key, reason, what, skipped, details, [Occurrence(here, timestamp(), reason, 1)]))
        save_problems()
    end
    return nothing
end

"""
    log_warning(text; session="", recording="", file="")

Write `text` to `warning.md`. The same warning for several recordings is listed once, with the recordings.
"""
function log_warning(text; place...)
    here = place_with(; place...)
    note_warning(String(text), here) && @warn text _group=:problem_log
    return nothing
end

"""Add a warning; returns whether it is new in this place. `site`: the line of code it comes from."""
function note_warning(text, here, site=nothing)
    lock(PROBLEMS.lock) do
        key = replace(text, r"\d+([.,:]\d+)*" => "#")                 # the same text with other numbers is the same warning
        p = findfirst(p -> p.key == key || p.key == site, PROBLEMS.warnings)
        if p === nothing
            seen = PROBLEMS.sites[site] = get(PROBLEMS.sites, site, 0) + 1
            site !== nothing && seen > 10 && (key = site)              # a flood: the rest of this line's go into one entry
            push!(PROBLEMS.warnings, Problem(key, text, "", "", "", [Occurrence(here, timestamp(), text, 1)]))
            save_problems()
            return true
        end
        found = PROBLEMS.warnings[p].found
        mine = findall(o -> (o.place.session, o.place.recording, o.place.file) == (here.session, here.recording, here.file), found)
        same = findfirst(k -> found[k].text == text, mine)
        if same !== nothing || length(mine) >= 3
            found[mine[something(same, end)]].count += 1               # not written at once: it can happen thousands of times
            PROBLEMS.saved = false
            return false
        end
        push!(found, Occurrence(here, timestamp(), text, 1))
        save_problems()
        return true
    end
end

"""A failure the analysis dealt with itself, e.g. a file that is no sound file: only a detail in case an error follows.
Returns whether it was kept: only during a run."""
function note_handled(operation, message)
    isempty(PROBLEMS.folder) && return false
    lock(PROBLEMS.lock) do
        length(PROBLEMS.handled) < 20 && push!(PROBLEMS.handled, "$(timestamp()) $operation: $(shorten(message, 500))")
    end
    return true
end

# warnings of packages that change nothing in the results: shown on the screen, but not in warning.md
const ROUTINE_WARNINGS = ("Multithreaded parsing failed and fell back to single-threaded parsing",)      # CSV.jl: only slower

"""Passes every message on and copies warnings and errors to `warning.md`."""
struct ProblemLogger <: Base.CoreLogging.AbstractLogger
    screen::Base.CoreLogging.AbstractLogger
end
Base.CoreLogging.min_enabled_level(l::ProblemLogger) = min(Base.CoreLogging.min_enabled_level(l.screen), Base.CoreLogging.Warn)
Base.CoreLogging.catch_exceptions(l::ProblemLogger) = Base.CoreLogging.catch_exceptions(l.screen)
Base.CoreLogging.shouldlog(l::ProblemLogger, level, _module, group, id) = level >= Base.CoreLogging.Warn ||
    Base.CoreLogging.shouldlog(l.screen, level, _module, group, id)
function Base.CoreLogging.handle_message(l::ProblemLogger, level, message, _module, group, id, file, line; kwargs...)
    if level >= Base.CoreLogging.min_enabled_level(l.screen) && Base.CoreLogging.shouldlog(l.screen, level, _module, group, id)
        Base.CoreLogging.handle_message(l.screen, level, message, _module, group, id, file, line; kwargs...)
    end
    level >= Base.CoreLogging.Warn && !(group in (:problem_log, :depwarn)) || return nothing
    text = message isa Exception ? plain_reason(message) : string(message)
    any(routine -> startswith(text, routine), ROUTINE_WARNINGS) && return nothing
    for (name, value) in kwargs
        name === :maxlog && continue
        value isa Tuple && !isempty(value) && first(value) isa Exception && (value = first(value))
        text *= value isa Exception ? ": " * plain_reason(value) : " ($name: $(shorten(string(value), 200)))"
    end
    note_warning(shorten(text, 2000), PLACE[], (id, file, line))
    return nothing
end

# ---- the helper

"""The first of `folders` that cannot be read now, or `nothing`. A folder without permission is there all the same."""
function missing_folder(folders)
    for folder in folders
        try
            readdir(folder)
        catch err
            err isa InterruptException && rethrow()
            err isa Base.IOError && err.code in (Base.UV_EACCES, Base.UV_EPERM) || return folder
        end
    end
    return nothing
end

"""
For code inside `attempt` that deals with an error itself: when a needed folder cannot be read now, that is the reason. The
`DriveGone` thrown here lets `attempt` wait for the drive and start again.
"""
function throw_if_drive_gone()
    gone = missing_folder(PLACE[].needs)
    gone === nothing || throw(DriveGone(gone, false))
    return nothing
end

"""
    attempt(f, what; skipped, needs=[], failed=nothing, session="", recording="", file="")

`f()`, or `nothing` when it fails: the error is then in `error.md`, with `what` was being done (e.g. "drawing the video")
and what is `skipped` because of it, and the program goes on. `failed(reason)` is called too, with the error in one line.

Ctrl-C is never caught. `needs`: the folders that must be readable. When one is not, the drive is gone: `attempt` looks
again after 10 s, 20 s, 40 s, ... (`DRIVE_WAIT`), and when it is back runs `f` again from the start. After an hour it
gives up with a `DriveGone` error, which ends the batch. An `attempt` without `needs` leaves this to the one around it.
"""
function attempt(f, what; skipped, needs=String[], failed=nothing, place...)
    here = place_with(; needs, place...)
    isempty(needs) || lock(() -> empty!(PROBLEMS.handled), PROBLEMS.lock)
    waited = 0.0; pause = DRIVE_WAIT[].first
    while true
        gone = ""
        try
            return Base.ScopedValues.with(f, PLACE => here)
        catch err
            root = root_error(err)
            root isa InterruptException && rethrow()
            root isa DriveGone && (isempty(needs) || root.given_up) && rethrow()
            gone = root isa DriveGone ? root.folder : something(missing_folder(here.needs), "")
            if isempty(gone)
                reason = plain_reason(err)
                log_error(what, reason; skipped, exception=(err, catch_backtrace()), here.session, here.recording, here.file)
                failed === nothing || failed(reason)
                return nothing
            end
        end
        isempty(needs) && throw(DriveGone(gone, false))
        before = waited
        while true
            if waited >= DRIVE_WAIT[].total
                log_error(what, "the drive with $gone cannot be read any more; waited $(minutes(waited)) for it";
                    skipped="this and everything after it", here.session, here.recording, here.file)
                throw(DriveGone(gone, true))
            end
            nap = min(pause, DRIVE_WAIT[].total - waited)
            @warn "The drive with $gone cannot be read. Looking again in $(minutes(nap))." _group=:problem_log
            sleep(nap)
            waited += nap; pause = min(2pause, DRIVE_WAIT[].longest)
            missing_folder(needs) === nothing && break
        end
        log_warning("The drive with $gone was away for about $(minutes(waited - before)). Then $what was started again from the beginning.";
            here.session, here.recording, here.file)
    end
end
