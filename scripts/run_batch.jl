#!/usr/bin/env julia
# Starts src/runners.jl again when Julia itself dies during a long batch (no memory left, a crash), so that the other
# recordings still run. Not needed for a normal run. It needs no packages and works the same on Linux, Mac and Windows:
#
#   julia scripts/run_batch.jl <input folder> <output folder> [options of src/runners.jl]
#
# - It runs   src/runners.jl <the same arguments> --skip-done   in a second Julia.
# - Everything that one prints is also kept in the output folder: run_1.log, run_2.log, ...
# - When it dies it is started again with --skip-crashed, at most 5 times. That leaves out the recording it died in:
#   Julia would die there again. The recording is listed in error.md.
# - An ordinary error does not need this: the runner skips it, writes it to error.md and goes on by itself.
# - In a systemd service with a memory limit add -p OOMPolicy=continue; otherwise systemd ends this helper too.
# To try the left-out recordings again, run src/runners.jl --skip-done afterwards.

const MOST_RESTARTS = 5
const RUNNER = normpath(joinpath(@__DIR__, "..", "src", "runners.jl"))
const USAGE = """
Usage: julia scripts/run_batch.jl <input folder> <output folder> [options]

Runs src/runners.jl with --skip-done, and starts it again when Julia itself dies (at most $MOST_RESTARTS times), without the
recording it died in. The two folders come first. The options are those of src/runners.jl (--help there). What it
prints is kept in the output folder: run_1.log, run_2.log, ...

Exit status: that of the last run: 0 = nothing is missing, 1 = something is missing (error.md), 2 = wrong arguments or
nothing to run; 3 = Julia died too often.
"""

runner_command(args) = `$(Base.julia_cmd()) --project=$(dirname(dirname(RUNNER))) --startup-file=no --threads=auto $RUNNER $args`

"""Whether Julia itself died: ended by a signal, or with a status that the runner never gives."""
died(process) = process.termsignal != 0 || !(process.exitcode in (0, 1, 2))
how_it_ended(process) = process.termsignal != 0 ? "signal $(process.termsignal)$(process.termsignal == 9 ? ", often: no memory left" : "")" :
    "exit status $(process.exitcode)"

"""The next free run_N.log in `folder`."""
next_log(folder) = joinpath(folder, "run_$(first(n for n in Iterators.countfrom(1) if !ispath(joinpath(folder, "run_$n.log")))).log")

"""Run `command`; what it prints goes to the screen and to the file `log`. Returns the ended process. `start`: when the batch
began; the runner's --skip-crashed leaves out only recordings that broke off after that."""
function run_and_keep(command, log, start)
    keep(text...) = try
        open(io -> write(io, text...), log, "a")
    catch err                                          # the results drive is away: the runner waits for it, so go on too
        err isa InterruptException && rethrow()
    end
    keep(Libc.strftime("%Y-%m-%d %H:%M:%S", time()), " ", string(command), "\n\n")
    output = Pipe()
    process = run(pipeline(ignorestatus(addenv(command, "DOLPHIN_BATCH_START" => string(start))); stdin=devnull, stdout=output, stderr=output); wait=false)
    close(output.in)
    while !eof(output)
        text = readavailable(output)
        write(stdout, text); flush(stdout)
        keep(text)
    end
    wait(process)
    return process
end

function batch(args; command=runner_command, pause=10)
    if length(args) < 2 || any(in(("-h", "--help")), args) || any(startswith("-"), args[1:2])
        print(USAGE)
        return any(in(("-h", "--help")), args) ? 0 : 2
    end
    # the runner checks the arguments and shows the plan; nothing is written before that
    plan = run(ignorestatus(command([args; "--dry-run"; "--skip-done"])))
    (plan.exitcode != 0 || "--dry-run" in args) && return plan.exitcode
    folder = mkpath(args[2])
    mark = tempname(folder); touch(mark); start = mtime(mark); rm(mark)        # by the clock of the results drive
    process = plan
    for restart in 0:MOST_RESTARTS
        log = next_log(folder)
        println("\n", restart == 0 ? "Run" : "Restart $restart of at most $MOST_RESTARTS", ", kept in ", log)
        process = run_and_keep(command([args; "--skip-done"; restart == 0 ? String[] : ["--skip-crashed"]]), log, start)
        process.termsignal == 2 && return 130           # Ctrl-C
        died(process) || return process.exitcode
        println("\nJulia died (", how_it_ended(process), "), see the end of ", log)
        restart < MOST_RESTARTS && sleep(pause)         # the memory of the dead one has to come back
    end
    println("Julia died too often. The recordings after that did not run; the same command again goes on there.")
    return 3
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(batch(ARGS))
end
