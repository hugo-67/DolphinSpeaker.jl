# The one entry point for the tests of this repository. See docs/testing.md.
#   julia --project=. -e 'using Pkg; Pkg.test()'                                # all that needs no recordings
#   julia --project=. -e 'using Pkg; Pkg.test(test_args=["data"])'              # plus the tests on local recordings
#   julia --project=. -e 'using Pkg; Pkg.test(test_args=["python"])'            # only the Python tests (pytest)
#   julia --project=. -e 'using Pkg; Pkg.test(test_args=["runner", "sync"])'    # files whose path has one of these
#
# Every test file runs in its own process, because the files load different parts of src/ under the same
# names. A file says what it needs in comment lines near its top:
#   # test-group: data     needs recordings or outputs of real runs; runs only with "data"
#   # test-group: excluded known not to work; runs only with "excluded" (test/README.md)
#   # test-memory: 8       GB of memory it may use (default 3)
#   # test-threads: 1      number of Julia threads it must have
#   # test-minutes: 8      a slow file: started first, so the whole run ends sooner

const ROOT = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_MEMORY_GB = 3.0

struct TestFile
    path::String              # relative to ROOT, always with "/"
    python::Bool
    data::Bool
    excluded::Bool
    memory::Float64
    threads::Union{Nothing,Int}
    minutes::Float64
end

function marker(lines, key)
    for line in lines
        m = match(Regex("^# test-$key:\\s*(\\S+)"), line)
        m === nothing || return String(m[1])
    end
    nothing
end

function TestFile(path::AbstractString)
    lines = first(readlines(path), 30)
    threads = marker(lines, "threads")
    memory = marker(lines, "memory")
    minutes = marker(lines, "minutes")
    TestFile(replace(relpath(path, ROOT), '\\' => '/'), endswith(path, ".py"), marker(lines, "group") == "data",
             marker(lines, "group") == "excluded",
             memory === nothing ? DEFAULT_MEMORY_GB : parse(Float64, memory),
             threads === nothing ? nothing : parse(Int, threads),
             minutes === nothing ? 0.0 : parse(Float64, minutes))
end

function discover()
    paths = String[]
    for (dir, _, files) in walkdir(joinpath(ROOT, "test"))
        occursin("fixtures", relpath(dir, ROOT)) && continue
        append!(paths, joinpath.(dir, filter(f -> startswith(f, "test_") && (endswith(f, ".jl") || endswith(f, ".py")), files)))
    end
    push!(paths, joinpath(ROOT, "test", "dolphin_whisper_domain", "runtests.jl"))    # older name, kept
    tools = joinpath(ROOT, "tools")
    append!(paths, joinpath.(tools, filter(f -> startswith(f, "test_") && endswith(f, ".py"), readdir(tools))))
    sort!(TestFile.(paths); by = f -> f.path)
end

function select(files, args)
    names = filter(a -> !(a in ("data", "python", "excluded")), args)
    pool = "python" in args ? filter(f -> f.python, files) : files
    matches(f) = isempty(names) || any(n -> occursin(n, f.path), names)
    chosen = filter(f -> matches(f) && ("data" in args || !f.data) && ("excluded" in args || !f.excluded), pool)
    if isempty(chosen)
        hidden = filter(matches, pool)
        isempty(hidden) && error("no test file matches $(join(names, ", "))")
        error("$(join(names, ", ")) matches only tests that do not run by default; add \"data\" or \"excluded\": " * join((f.path for f in hidden), ", "))
    end
    chosen
end

function python_command()
    haskey(ENV, "DOLPHIN_TEST_PYTHON") && return ENV["DOLPHIN_TEST_PYTHON"]
    venv = Sys.iswindows() ? joinpath(ROOT, ".venv", "Scripts", "python.exe") : joinpath(ROOT, ".venv", "bin", "python")
    isfile(venv) ? venv : nothing
end

have_pytest(python) = python !== nothing && success(pipeline(`$python -I -c "import pytest"`; stdout = devnull, stderr = devnull))

mutable struct Outcome
    file::TestFile
    status::Symbol            # :passed, :failed, :skipped
    passed::Int
    failed::Int
    skipped::Int
    seconds::Float64
    log::String
    note::String
end

Outcome(file, status, note) = Outcome(file, status, 0, 0, 0, 0.0, "", note)

"Start one file; returns (process, log path, result path)."
function start(file, index, dir, python, threads, env)
    log = joinpath(dir, "$(index)_$(replace(file.path, '/' => '_')).log")
    result = log * ".result"
    cmd = if file.python
        `$python -I -m pytest -p no:cacheprovider -q -rs --junitxml=$result $(file.path)`
    else
        julia = Base.julia_cmd()
        heap = "$(round(Int, file.memory * 1024))M"
        `$julia --project=$(dirname(Base.active_project())) --startup-file=no --threads=$(something(file.threads, threads))
         --heap-size-hint=$heap $(joinpath(ROOT, "test", "run_file.jl")) $result $(joinpath(ROOT, file.path))`
    end
    extra = file.threads === nothing ? env : merge(env, Dict("JULIA_NUM_THREADS" => string(file.threads)))
    process = run(pipeline(setenv(cmd, extra; dir = ROOT); stdin = devnull, stdout = log, stderr = log, append = true); wait = false)
    process, log, result
end

"Counts of a finished file from what it wrote."
function outcome(file, process, log, result, seconds)
    passed = failed = skipped = 0
    note = ""
    if !isfile(result)
        note = "ended without a result (exit code $(process.exitcode), signal $(process.termsignal))"
    elseif file.python
        xml = read(result, String)
        count_of(key) = sum((parse(Int, m[1]) for m in eachmatch(Regex("<testsuite [^>]*?\\b$key=\"(\\d+)\""), xml)); init = 0)
        failed = count_of("failures") + count_of("errors")
        skipped = count_of("skipped")
        passed = count_of("tests") - failed - skipped
    else
        passed, failed, skipped = parse.(Int, split(read(result, String)))
    end
    status = if !success(process) || !isempty(note) || failed > 0
        :failed
    elseif passed == 0 && skipped > 0
        :skipped
    elseif passed == 0
        note = "ran no checks"
        :failed
    else
        :passed
    end
    Outcome(file, status, passed, failed, skipped, seconds, log, note)
end

function report(o, done, total)
    counts = o.passed + o.failed + o.skipped == 0 ? "" :
        "  ($(o.passed) passed, $(o.failed) failed, $(o.skipped) skipped)"
    println("[$done/$total] ", rpad(uppercase(string(o.status)), 8), o.file.path, counts, "  ",
            round(Int, o.seconds), " s", isempty(o.note) ? "" : "  " * o.note)
    isfile(o.log) || return
    lines = readlines(o.log)
    if o.status == :failed
        println("----- output of ", o.file.path, length(lines) > 300 ? " (last 300 lines, all in $(o.log))" : "", " -----")
        foreach(println, last(lines, 300))
        println("----- end of ", o.file.path, " -----")
    else
        foreach(l -> println("        ", l), filter(l -> occursin("SKIP", l), lines))
    end
    flush(stdout)
end

"Run the files, several at once: not more than the cores and the free memory allow."
function run_files(files, dir)
    python = python_command()
    pytest = any(f -> f.python, files) && have_pytest(python)
    cores = Sys.CPU_THREADS
    budget = haskey(ENV, "DOLPHIN_TEST_MEMORY_GB") ? parse(Float64, ENV["DOLPHIN_TEST_MEMORY_GB"]) :
        0.8 * Sys.free_memory() / 2^30
    jobs = haskey(ENV, "DOLPHIN_TEST_JOBS") ? parse(Int, ENV["DOLPHIN_TEST_JOBS"]) : clamp(cores ÷ 4, 1, 8)
    threads = max(1, cores ÷ jobs)
    env = Dict{String,String}(ENV)
    env["JULIA_LOAD_PATH"] = join(["@", "@stdlib"], Sys.iswindows() ? ';' : ':')   # not the user's own packages
    env["DOLPHIN_TEST_DATA"] = any(f -> f.data, files) ? "1" : "0"
    haskey(env, "DOLPHIN_DATA_ROOT") && get!(env, "CALF_ROOT", joinpath(env["DOLPHIN_DATA_ROOT"], "calf"))
    get!(env, "OPENBLAS_NUM_THREADS", string(threads))                            # several files at once
    get!(env, "CLICKER_ERROR_LOG", joinpath(dir, "clicker_error.log"))            # not docs/error.log
    get!(env, "GKSwstype", "100")                                                 # plots without a display
    get!(env, "MPLBACKEND", "Agg")
    println("$(length(files)) test files, up to $jobs at once, $(round(budget; digits = 1)) GB, logs in $dir")

    outcomes = Outcome[]
    finish(o) = (push!(outcomes, o); report(o, length(outcomes), length(files)))
    waiting = sort(files; by = f -> (-f.minutes, f.python, -f.memory, f.path))        # slow and large ones first
    running = Vector{Any}()                                                       # (file, process, log, result, t0)
    index = 0
    try
        while !isempty(waiting) || !isempty(running)
            for i in reverse(eachindex(running))
                file, process, log, result, t0 = running[i]
                process_running(process) && continue
                deleteat!(running, i)
                finish(outcome(file, process, log, result, time() - t0))
            end
            i = 1
            while i <= length(waiting)
                file = waiting[i]
                if file.python && !pytest
                    deleteat!(waiting, i)
                    finish(Outcome(file, :skipped, "no Python with pytest; run `uv sync` (docs/testing.md)"))
                    continue
                end
                reserved = sum((r[1].memory for r in running); init = 0.0)
                fits = reserved + file.memory <= budget && Sys.free_memory() / 2^30 > min(file.memory, 2.0)
                if isempty(running) || (length(running) < jobs && fits)
                    deleteat!(waiting, i)
                    process, log, result = start(file, index += 1, dir, python, threads, env)
                    push!(running, (file, process, log, result, time()))
                else
                    i += 1
                end
            end
            sleep(0.5)
        end
    finally
        foreach(r -> process_running(r[2]) && kill(r[2]), running)               # Ctrl-C: stop our own processes
    end
    outcomes
end

function main(args)
    found = discover()
    files = select(found, args)
    dir = mktempdir(; prefix = "dolphin_tests_", cleanup = false)
    started = time()
    outcomes = run_files(files, dir)
    of(status) = filter(o -> o.status == status, outcomes)
    println("\n===== Summary =====")
    println("Files:  $(length(of(:passed))) passed, $(length(of(:failed))) failed, $(length(of(:skipped))) skipped, of $(length(outcomes))")
    println("Checks: $(sum(o -> o.passed, outcomes)) passed, $(sum(o -> o.failed, outcomes)) failed, $(sum(o -> o.skipped, outcomes)) skipped")
    println("Time:   $(round(Int, time() - started)) s")
    "excluded" in args || foreach(f -> println("Excluded: ", f.path, "  (test/README.md)"), filter(f -> f.excluded, found))
    for o in sort(of(:skipped); by = o -> o.file.path)
        println("Skipped: ", o.file.path, isempty(o.note) ? "" : "  " * o.note)
    end
    for o in sort(of(:failed); by = o -> o.file.path)
        println("FAILED:  ", o.file.path, "  ", o.log)
    end
    isempty(of(:failed)) ? 0 : 1
end

exit(main(ARGS))
