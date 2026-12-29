# Tests of scripts/run_batch.jl with a stand-in for the runner. Only Base, half a minute (it starts Julia often).
using Test
include(joinpath(@__DIR__, "..", "scripts", "run_batch.jl"))

# The stand-in: "recordings" 1 to 4, each done when its file is there. It dies in number 2, and in all when told so.
const STAND_IN = raw"""
out = ARGS[2]; option(name) = name in ARGS
option("--bad") && exit(2)
option("--dry-run") && (println("the plan"); exit(0))
write(joinpath(out, "arguments"), join(ARGS, " "))
abs(parse(Float64, ENV["DOLPHIN_BATCH_START"]) - time()) < 300 || exit(1)
option("--error") && exit(1)
for k in 1:4
    place = joinpath(out, "recording$k")
    isfile(place) && (read(place, String) == "done" || option("--skip-crashed")) && continue
    write(place, "started"); println("recording $k"); println(stderr, "a message"); flush(stdout)
    (k == 2 || option("--all")) && (Sys.iswindows() ? exit(99) : ccall(:kill, Cint, (Cint, Cint), getpid(), 9)); sleep(0.1)
    write(place, "done")
end
"""

@testset "run_batch" begin
    script = tempname() * ".jl"; write(script, STAND_IN)
    command(args) = `$(Base.julia_cmd()) --startup-file=no $script $args`
    said = Ref("")
    function go(args...)
        path = tempname()
        code = open(io -> redirect_stdout(() -> batch(collect(String, args); command, pause=0), io), path, "w")
        said[] = read(path, String)
        return code
    end
    new_folder() = joinpath(mktempdir(), "out")

    out = new_folder()
    @test go("in", out, "--render") == 0                                   # dies in 2, the others finish
    @test [read(joinpath(out, "recording$k"), String) for k in 1:4] == ["done", "started", "done", "done"]
    logs = [read(joinpath(out, "run_$k.log"), String) for k in 1:2]
    @test occursin("recording 2", logs[1]) && occursin("a message", logs[1]) && occursin("recording 4", logs[2]) && !occursin("recording 1", logs[2])
    @test !isfile(joinpath(out, "run_3.log")) && read(joinpath(out, "arguments"), String) == "in $out --render --skip-done --skip-crashed"
    @test occursin("Julia died (", said[]) && occursin("the plan", said[])

    out = new_folder(); mkpath(out); write(joinpath(out, "run_1.log"), "old")
    @test go("in", out, "--all") == 0                                      # dies in each of the four, never in the same twice
    @test read(joinpath(out, "run_1.log"), String) == "old" && isfile(joinpath(out, "run_6.log")) && !isfile(joinpath(out, "run_7.log"))

    out = new_folder(); mkpath(out)                                         # it always dies: no endless loop
    always(args) = "--dry-run" in args ? `$(Base.julia_cmd()) -e "exit(0)"` : `$(Base.julia_cmd()) -e "exit(99)"`
    @test redirect_stdout(() -> batch(["in", out]; command=always, pause=0), devnull) == 3 && length(readdir(out)) == 1 + MOST_RESTARTS

    out = new_folder()
    @test go("in", out, "--bad") == 2 && !ispath(out)                       # wrong arguments: nothing is written
    @test go("in", out, "--dry-run") == 0 && !ispath(out)
    @test go("in", out, "--error") == 1 && !isfile(joinpath(out, "run_2.log"))   # an ordinary error: no restart
    @test go("in") == 2 && go("--render", "in", out) == 2 && go("--help") == 0

    text = string(runner_command(["a b"]))                                  # the real command
    @test isfile(RUNNER) && occursin("--threads=auto", text) && occursin("'a b'", text)
end
