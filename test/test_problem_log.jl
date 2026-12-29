# Tests of error.md and warning.md (src/problem_log.jl). Only Base, a few seconds.
using Test, Logging
include(joinpath(@__DIR__, "..", "src", "problem_log.jl"))

text_of(folder, file) = (path = joinpath(folder, file); isfile(path) ? read(path, String) : "")
errors(folder) = text_of(folder, "error.md")
warnings(folder) = text_of(folder, "warning.md")
quietly(f) = with_logger(f, NullLogger())
logged(f, folder=mktempdir(); kw...) = (quietly(() -> with_problem_log(f, folder; kw...)); folder)

@testset "problem log" begin
    @testset "nothing to say: no files" begin
        @test isempty(readdir(logged(() -> @info "routine")))
        @test quietly(() -> with_problem_log(() -> 42, mktempdir())) == 42
        @test isempty(readdir(logged(() -> @test attempt(() -> 7, "a step"; skipped="x") == 7)))
    end

    @testset "an error is written down, the program goes on" begin
        reasons = String[]; after = false
        folder = logged(command="src/runners.jl in out") do
            attempt("reading the sound"; recording="/data/s1/A", file="/data/s1/A/x.WAV", skipped="this sound file", failed=r -> push!(reasons, r)) do
                error("the file\n  ends early")
            end
            after = true
        end
        text = errors(folder)
        @test after && reasons == ["the file ends early"] && isempty(warnings(folder))
        for part in ("## Run of ", "`src/runners.jl in out`", "### 1. Skipped: this sound file: s1/A", "- **Reason:** the file ends early", "- **Step:** reading the sound",
                "- **File:** `/data/s1/A/x.WAV`", "- **Recording:** `/data/s1/A`", "- **Time:** 20", "<details>", "Stacktrace")
            @test occursin(part, text)
        end
        @test !occursin("Session", text)                                                   # not given, so not there
    end

    @testset "the reason in one line" begin
        @test plain_reason(ErrorException("a\n b")) == "a b"
        @test plain_reason(BoundsError([1], 3)) == "BoundsError: attempt to access 1-element Vector{Int64} at index [3]"
        failed_task = try wait(Threads.@spawn error("inside")) catch err; err end
        @test plain_reason(failed_task) == "inside" && plain_reason(CompositeException([failed_task])) == "inside"
        @test !occursin('\n', plain_reason(try sum("a", 1, 2, 3) catch err; err end)) && length(plain_reason(ErrorException("x"^5000))) == 1000
    end

    @testset "places: from the attempt around it, also in tasks" begin
        folder = logged() do
            attempt("the recording"; recording="/d/A", session="/d", skipped="all") do
                fetch(Threads.@spawn attempt(() -> error("bad"), "the file"; file="f.wav", skipped="this file"))
                Threads.@threads for _ in 1:2
                    @warn "odd"
                end
            end
        end
        @test all(part -> occursin(part, errors(folder)), ("`/d/A`", "`/d`", "`f.wav`"))
        @test occursin("`/d/A` (and 1 more)", warnings(folder))
    end

    @testset "warnings" begin
        folder = logged() do
            for name in ("A", "B"), _ in 1:2
                attempt("x"; recording="/d/$name", skipped="") do
                    log_warning("$(name == "A" ? 12 : 1500.5) rows are odd"; file="/d/$name/f.wav")
                end
            end
            @warn "no such colour" exception=(ErrorException("why"), backtrace()) colour="red" maxlog=1
            @warn ErrorException("only the error")
            @warn ROUTINE_WARNINGS[1] * ". This can happen."                                    # says nothing about the results
            @error "from a package"
            for i in 1:1000; @warn "frame $i"; end                                          # a flood of one line of code
            for i in 1:30; @warn "file $("abcdefghijklmnopqrstuvwxyzABCD"[i]) is odd"; end   # the same, all different
        end
        text = warnings(folder)
        @test isempty(errors(folder))
        @test count("### ", text) == 5 + 11 && occursin("### 1. 12 rows are odd\n", text)
        @test occursin("`/d/A`, file `f.wav` (and 1 more)\n", text) && occursin("`/d/B`, file `f.wav`: 1500.5 rows are odd (and 1 more)\n", text)
        @test occursin("no such colour: why (colour: red)", text) && occursin("only the error", text) && occursin("from a package", text)
        @test occursin("frame 3 (and 997 more)", text) && count("frame", text) == 3
        @test filesize(joinpath(folder, "warning.md")) < 5000
    end

    @testset "messages still reach the screen, once" begin
        @test_logs (:info, "a") (:warn, "b") (:error, r"^A step failed: c\nSkipped: d") with_problem_log(mktempdir()) do
            @info "a"; @debug "not shown"; log_warning("b")
            attempt(() -> error("c"), "a step"; skipped="d")
        end
        folder = mktempdir()
        with_logger(() -> with_problem_log(() -> @warn("hidden"), folder), ConsoleLogger(devnull, Logging.Error))
        @test occursin("hidden", warnings(folder))
    end

    @testset "runs follow each other in one file; two programs do not lose each other's entries" begin
        folder = logged(() -> log_error("one", "first run"))
        other = "\n## Run of another program\n\n### 1. Theirs\n"
        logged(folder) do
            log_error("two", "second run")
            write(joinpath(folder, "error.md"), errors(folder) * other)
            log_error("three", "second run again"); log_error("three", "second run again")
        end
        text = errors(folder)
        @test [m.match for m in eachmatch(r"first run|second run again|second run|Theirs", text)] == ["first run", "second run", "second run again", "Theirs"]
        @test count("# Errors\n", text) == 1 && count("## Run of ", text) == 3 && startswith(text, "# Errors")
    end

    @testset "before a run: kept until one starts" begin
        quietly(() -> attempt(() -> error("no permission"), "searching"; file="/d/locked", skipped="this folder"))
        @test occursin("no permission", errors(logged(() -> nothing)))
        @test isempty(readdir(logged(() -> nothing)))                                     # and then forgotten
    end

    @testset "failures the analysis dealt with are details of the next error" begin
        folder = logged() do
            note_handled("probe notes.rtf", "not a sound file")
            attempt(() -> note_handled("probe b.rtf", "not either"), "the first recording"; needs=[tempdir()], skipped="all")
            attempt(() -> error("bad"), "a file"; skipped="this file")
        end
        @test occursin("probe b.rtf", errors(folder)) && !occursin("notes.rtf", errors(folder)) && isempty(warnings(folder))
    end

    @testset "Ctrl-C is not caught" begin
        for f in (() -> throw(InterruptException()), () -> wait(Threads.@spawn throw(InterruptException())))
            folder = mktempdir()
            err = try logged(() -> attempt(f, "x"; skipped="x"), folder) catch err; err end
            @test root_error(err) isa InterruptException && isempty(readdir(folder)) && isempty(PROBLEMS.folder)
        end
    end

    @testset "the drive is gone" begin
        usual = DRIVE_WAIT[]
        DRIVE_WAIT[] = (first=0.05, longest=0.2, total=1.0)
        try
            drive = mktempdir(); data = mkdir(joinpath(drive, "data")); runs = 0
            read_data() = (runs += 1; runs == 1 && mv(data, data * "_away"); readdir(data); "read")
            folder = logged() do                                                            # it comes back
                @async (sleep(0.3); mv(data * "_away", data))
                @test attempt(read_data, "the recording"; recording="/d/A", needs=[data], skipped="all") == "read"
            end
            @test runs == 2 && isempty(errors(folder)) && occursin("was away for about", warnings(folder))

            runs = 0; later = false; reasons = String[]                                     # it does not; found by an inner attempt
            started = time()
            folder = mktempdir()
            err = try
                logged(folder) do
                    attempt("the recording"; needs=[data], skipped="all") do
                        attempt(read_data, "the file"; skipped="this file", failed=r -> push!(reasons, r))
                    end
                    later = true
                end
            catch err; err end
            @test err isa DriveGone && err.given_up && !later && isempty(reasons) && 1 <= time() - started < 5
            @test count("### ", errors(folder)) == 1 && occursin("cannot be read any more", errors(folder)) && isempty(warnings(folder))
            mv(data * "_away", data)

            if !Sys.iswindows() && ccall(:geteuid, Cint, ()) != 0                           # no permission is not a gone drive
                chmod(data, 0o000)
                folder = logged(() -> attempt(() -> readdir(data), "the recording"; needs=[data], skipped="all"))
                chmod(data, 0o755)
                @test occursin("permission denied", errors(folder)) && isempty(warnings(folder))
            end

            results = mkdir(joinpath(drive, "results"))                                     # the results drive: entries wait for it
            logged(results) do
                mv(results, results * "_away")
                log_error("one", "while it was away")
                @test !ispath(results)
                mv(results * "_away", results)
                log_warning("two")
                @test occursin("while it was away", errors(results))
            end
            said = mktemp() do path, io
                redirect_stderr(() -> logged(() -> (log_error("one", "never written"); rm(results; recursive=true)), results), io)
                close(io); read(path, String)
            end
            @test occursin("could not be written", said) && occursin("never written", said)
        finally
            DRIVE_WAIT[] = usual
        end
    end
end
