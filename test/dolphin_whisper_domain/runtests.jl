# test-threads: 1
# Original-checkout domain tests. test/runtests.jl runs them with one thread; alone:
#   julia -t 1 --project=. test/dolphin_whisper_domain/runtests.jl
using Test, SHA, TOML, Dates, JSON
const DOMAIN_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DOMAIN_OUTPUT = haskey(ENV, "DW_DOMAIN_OUTPUT") ? abspath(ENV["DW_DOMAIN_OUTPUT"]) : mktempdir(prefix="dolphin-domain-")
mkpath(DOMAIN_OUTPUT)
const DOMAIN_ERROR_LOG = get(ENV, "DW_DOMAIN_ERROR_LOG", joinpath(DOMAIN_OUTPUT, "error.log"))
function domain_failure(error, trace; operation)
    record = Dict("timestamp"=>string(now(UTC)), "worker"=>"dw-localization-1023a",
        "pid"=>getpid(), "operation"=>operation, "exception_type"=>string(typeof(error)),
        "message"=>sprint(showerror,error), "traceback"=>sprint(showerror,error,trace))
    try
        mkpath(dirname(DOMAIN_ERROR_LOG))
        open(DOMAIN_ERROR_LOG,"a") do io
            println(io,JSON.json(record));flush(io)
        end
    catch logging_error
        @error "Domain error logging failed; preserving original exception" exception=(logging_error,catch_backtrace())
    end
end
# The files as they were when the Python port was compared with them (Oct 2026). They have changed on purpose since, so a
# difference is only reported; what they compute is checked below. Do not update the list: it is the record of that state.
const DOMAIN_SOURCE_HASHES = TOML.parsefile(joinpath(@__DIR__,"source_hashes.toml"))["files"]
try
    VERSION==v"1.12.6" || error("This domain receipt requires Julia 1.12.6; got $VERSION")
    Threads.nthreads()==1 || error("Run with JULIA_NUM_THREADS=1")
    include(joinpath(@__DIR__,"suite.jl"))
catch error
    domain_failure(error,catch_backtrace();operation="original Julia domain test runner")
    rethrow()
end
