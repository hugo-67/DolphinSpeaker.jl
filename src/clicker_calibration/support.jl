# Shared I/O for ClickerCalibration; including this file performs no writes.
const CALIBRATION_ERROR_LOG = Ref{String}(get(ENV, "CLICKER_ERROR_LOG", ""))

read_json(path::AbstractString) = JSON.parsefile(path)
sha256_file(path::AbstractString) = bytes2hex(open(SHA.sha256, path))

function json_safe(value)
    value isa AbstractFloat && return isfinite(value) ? value : nothing
    value isa Symbol && return string(value)
    value isa AbstractDict && return Dict(string(k) => json_safe(v) for (k,v) in value)
    value isa NamedTuple && return Dict(string(k) => json_safe(v) for (k,v) in pairs(value))
    value isa AbstractArray && return map(json_safe, value)
    value isa Tuple && return map(json_safe, collect(value))
    value === missing && return nothing
    return value
end

function write_json(path::AbstractString, value)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp." * string(getpid())
    try
        open(tmp, "w") do io
            write(io, JSON.json(json_safe(value), 2), '\n')
            flush(io)
            ccall(:fsync, Cint, (Cint,), Base.fd(io))
        end
        mv(tmp, path; force=true)
    catch
        isfile(tmp) && rm(tmp)
        rethrow()
    end
    return path
end

"""A function `(operation, message) -> Bool` that gets each failure first; `true`: it took it, nothing is written here.
Set by src/runners.jl, which writes error.md. `nothing` (the calibration app): the error log below."""
const FAILURE_HOOK = Ref{Any}(nothing)

function log_failure(operation, exception, bt=catch_backtrace())
    FAILURE_HOOK[] !== nothing && FAILURE_HOOK[](string(operation), sprint(showerror, exception)) && return nothing
    path = CALIBRATION_ERROR_LOG[]
    isempty(path) && (path = get(ENV, "CLICKER_ERROR_LOG", joinpath(pwd(), "docs", "error.log")))
    message = sprint(showerror, exception, bt)
    message = replace(message, r"bot[0-9]+:[A-Za-z0-9_-]+" => "bot[REDACTED]")
    record = Dict("timestamp" => string(Dates.now(Dates.UTC)) * "Z",
        "worker" => get(ENV, "HAGENT_NAME", "clicker-calibration"),
        "pid" => getpid(), "operation" => string(operation),
        "exception_type" => string(typeof(exception)), "exception" => message)
    try
        mkpath(dirname(abspath(path)))
        open(path, "a") do io
            write(io, JSON.json(record), '\n')
            flush(io)
            ccall(:fsync, Cint, (Cint,), Base.fd(io))
        end
    catch log_error
        println(stderr, "Could not append calibration failure log: ", log_error)
        println(stderr, "Original failure: ", message)
    end
    return nothing
end

"""Execute a command; capture=true returns unmodified stdout bytes."""
function run_logged(cmd::Cmd; operation, capture::Bool=false)
    err = IOBuffer()
    try
        if capture
            return read(pipeline(cmd; stderr=err))
        end
        run(pipeline(cmd; stderr=err))
        return nothing
    catch exception
        stderr_text = String(take!(err))
        contextual = ErrorException("$(operation): $(cmd)\n$(sprint(showerror, exception))\n$(stderr_text)")
        log_failure(operation, contextual, catch_backtrace())
        throw(contextual)
    end
end

"""
    exercise_error_logging!(path)

Manual pre-launch check of the durable error log; nothing in the calibration workflow calls it.
It appends an intentional marker record, verifies it persisted, moves it to `error_archive.log`, and
then **rewrites** the whole log at `path` without the marker. Run it only before any worker starts,
since concurrent appends during the rewrite would be lost.
"""
function exercise_error_logging!(path::AbstractString)
    CALIBRATION_ERROR_LOG[] = abspath(path)
    marker = "clicker-calibration-error-control-" * string(getpid())
    try
        error(marker)
    catch exception
        log_failure("intentional error logger control", exception, catch_backtrace())
    end
    occursin(marker, read(path, String)) || error("Error logging control was not persisted")
    # The exercised incident is already resolved; retain the exact record in archive.
    lines = readlines(path; keep=true)
    resolved = filter(line -> occursin(marker, line), lines)
    active = filter(line -> !occursin(marker, line), lines)
    archive = joinpath(dirname(path), "error_archive.log")
    open(archive, "a") do io
        for line in resolved
            record = JSON.parse(line)
            record["resolution"] = "Intentional control; verified durable log contains marker before workload launch."
            write(io, JSON.json(record), '\n')
        end
        flush(io)
        ccall(:fsync, Cint, (Cint,), Base.fd(io))
    end
    # Only call this control before workers start, to avoid rewriting concurrent logs.
    open(path, "w") do io
        foreach(line -> write(io, line), active)
    end
    return Dict("marker" => marker, "passed" => true, "archive" => archive)
end

# ---- T28/I18 (review 2026-12-01): output folders never inside a source folder --------------------------------------
"""Real path of `p` even when it does not exist yet: the real path of its longest existing ancestor plus the rest."""
function _real_path_2(p)
    p = abspath(p); rest = String[]
    while !ispath(p)
        parent = dirname(p); parent == p && break
        pushfirst!(rest, basename(p)); p = parent
    end
    out = normpath(joinpath(ispath(p) ? realpath(p) : p, rest...))
    return Sys.iswindows() ? lowercase(out) : out
end

"""
    assert_output_outside_sources_2(output_dir, sources)

Refuse (plain error, before anything is created) an output folder that is a source folder or lies inside one.
`sources` are folders or files (a file stands for its folder). Symlinked parents are resolved first.
"""
function assert_output_outside_sources_2(output_dir, sources)
    sep = Base.Filesystem.path_separator
    trim(p) = (q = rstrip(p, ['/', '\\']); isempty(q) || endswith(q, ':') ? q * sep : q)   # keep "/" and "C:\\"
    out = trim(_real_path_2(output_dir))
    for s in sources
        src = isfile(s) ? dirname(abspath(s)) : abspath(s)
        r = trim(_real_path_2(src))
        (out == r || startswith(out, endswith(r, sep) ? r : r * sep)) &&
            error("The results folder $output_dir is $(out == r ? "the same folder as" : "inside") the recordings folder $src. " *
                "Recordings are never written to. Choose a results folder outside $src and run again.")
    end
    return nothing
end

"""`x` as it reads back from JSON (string keys, JSON numbers, `nothing`): for comparing settings with a stored copy (T28)."""
json_normalize_2(x) = JSON.parse(JSON.json(json_safe(x)))
