#!/usr/bin/env julia
# Compares the detections of two runs of the same recording: every column of every <method>_status.csv found in both, for the
# sound files found in both. Says how many rows differ in which column; reads only.
#   julia --project=. scripts/compare_results.jl <device folder of the new run> <device folder of the reference run>
using CSV, DataFrames
new, ref = ARGS[1:2]
for f in filter(f -> endswith(f, "_status.csv") && startswith(f, "Impulse"), readdir(ref))
    isfile(joinpath(new, f)) || (println(f, ": not in the new run"); continue)
    a = CSV.read(joinpath(new, f), DataFrame); b = CSV.read(joinpath(ref, f), DataFrame)
    files = intersect(unique(a.file), unique(b.file)); println(f, ": files new ", unique(a.file), " compared ", files)
    a = a[in.(a.file, Ref(files)), :]; b = b[in.(b.file, Ref(files)), :]
    for kind in ("impulsive", "tonal")
        x, y = a[a.kind .== kind, :], b[b.kind .== kind, :]
        print("   ", kind, " rows ", nrow(x), " / ", nrow(y))
        nrow(x) == nrow(y) || (println("  DIFFERENT NUMBER"); continue)
        nrow(x) == 0 && (println(); continue)
        differing = String[]
        for c in intersect(names(x), names(y))
            c == "row" && continue
            same = eltype(x[!, c]) <: Union{Missing,Number} && eltype(y[!, c]) <: Union{Missing,Number} ?
                map((p, q) -> isequal(p, q) || (!ismissing(p) && !ismissing(q) && isapprox(p, q; atol=1e-6, rtol=1e-9)), x[!, c], y[!, c]) : map((p, q) -> isequal(p, q) || string(p) == string(q), x[!, c], y[!, c])
            all(same) || push!(differing, "$c ($(count(!, same)))")
        end
        println("  differing columns: ", isempty(differing) ? "none" : join(differing, ", "))
    end
end
