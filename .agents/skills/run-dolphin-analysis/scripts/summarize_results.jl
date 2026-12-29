# Shows what a results folder of src/runners.jl holds: the state of every recording, the rigs' common clock, and what the last run
# wrote to error.md and warning.md. Reads only.
#   julia --project=. --startup-file=no .agents/skills/run-dolphin-analysis/scripts/summarize_results.jl <results folder>
using CSV, JSON

length(ARGS) == 1 && isdir(ARGS[1]) || (println(stderr, "usage: summarize_results.jl <results folder>"); exit(2))
const ROOT = abspath(ARGS[1])

"The folders below the results folder that hold `name`. Their own subfolders are not searched."
function folders_with(name, dir=ROOT, depth=0)
    isfile(joinpath(dir, name)) && name != "session_sync.csv" && return [dir]
    found = isfile(joinpath(dir, name)) ? [dir] : String[]
    depth > 6 && return found
    for inner in filter(isdir, readdir(dir; join=true))
        islink(inner) || append!(found, folders_with(name, inner, depth + 1))
    end
    return found
end

function show_recording(dir)
    used = try JSON.parsefile(joinpath(dir, "calibration_used.json")) catch; nothing end
    println("\n", relpath(dir, ROOT))
    used === nothing && return println("  calibration_used.json cannot be read")
    println("  status       ", get(used, "status", "?"), haskey(used, "error") ? ": " * first(string(used["error"]), 300) : "")
    println("  recording    ", get(used, "folder", "?"), "  (run of ", get(used, "started_utc", "?"), " UTC)")
    path = get(used, "calibration_path", nothing)
    path === nothing || println("  calibration  ", basename(path), "  (", get(used, "fit_status", "?"), ")")
    foreach(((file, why),) -> println("  MISSING      ", file, ": ", first(string(why), 250)), sort!(collect(something(get(used, "file_errors", nothing), Dict())); by=first))
    for (key, what) in ("render_error" => "the video", "click_trains_error" => "the click trains", "summary_plot_error" => "the summary plot")
        haskey(used, key) && println("  MISSING      ", what, ": ", first(string(used[key]), 250))
    end
    trains = get(used, "click_trains", nothing)
    trains isa AbstractDict && haskey(trains, "trains") && println("  click trains ", trains["trains"], " with ", get(trains, "clicks_in_trains", "?"), " of ", get(trains, "detections", "?"), " clicks")
    for (folder, note) in (dir => "", joinpath(dir, "no_sync") => "  (no_sync: without the video)")
        file = joinpath(folder, "multitdoa_summary.csv"); isfile(file) || continue
        println("  clicks, share inside the picture", note)
        foreach(r -> println("    ", rpad(r.variant, 32), lpad(r.clicks, 8), lpad(ismissing(r.inside_frame_pct) ? "-" : string(round(r.inside_frame_pct; digits=1)), 7), " %"), CSV.File(file))
        status = joinpath(folder, "Impulse1_minmax_status.csv")
        isfile(status) && println("    tones (rows)                    ", lpad(count(l -> occursin(",tonal,", l), eachline(status)), 8))
    end
end

recordings = folders_with("calibration_used.json")
println(length(recordings), " recordings in ", ROOT)
foreach(show_recording, recordings)

for dir in folders_with("session_sync.csv")
    rows = collect(CSV.File(joinpath(dir, "session_sync.csv")))
    println("\nCommon clock of ", dir == ROOT ? "the session" : relpath(dir, ROOT), ": ", join(("$(count(r -> r.verdict == v, rows)) $v" for v in ("ok", "check", "failed")), ", "), " (sound files)")
    foreach(r -> r.verdict == "ok" || println("  ", r.verdict, "  ", r.rig, " ", r.recorder_file, ": ", r.evidence), rows)
end

for name in ("error.md", "warning.md")
    path = joinpath(ROOT, name)
    isfile(path) || (println("\n", name, ": none"); continue)
    lines = readlines(path); start = something(findlast(startswith("## Run of "), lines), 1)
    println("\n", name, ", ", lstrip(lines[start], ['#', ' ']), "   (compare the time: the last run may have had nothing to add)")
    foreach(line -> println("  ", first(line[5:end], 300)), filter(startswith("### "), lines[start:end]))
end
