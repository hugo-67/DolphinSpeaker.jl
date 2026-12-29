# T30b: the cross-check between two rigs finds a camera clock offset larger than 2 s (2026-12-03: 2.19 s).
using Test, CSV, DataFrames, JSON, Random
if !isdefined(@__MODULE__, :ClickerCalibration)
    include(joinpath(@__DIR__, "..", "..", "src", "clicker_calibration", "ClickerCalibration.jl"))
end
const CC = ClickerCalibration

function t30_cross_dir(dir, creation, times)
    mkpath(dir)
    open(joinpath(dir, "videos.json"), "w") do io
        JSON.print(io, [Dict("creation_time" => creation)])
    end
    CSV.write(joinpath(dir, "events.csv"), DataFrame(event_id = ["e$(i)" for i in eachindex(times)],
        sync_status = fill("mapped", length(times)), video_global_time_s = times))
    dir
end

@testset "cross-check window covers a 2.19 s camera clock offset" begin
    root = mktempdir()
    t = sort(cumsum(0.3 .+ rand(MersenneTwister(30), 400)))       # irregular clicks over ~6 min
    a = t30_cross_dir(joinpath(root, "a"), "2026-12-03T14:47:09.000000Z", t)
    b = t30_cross_dir(joinpath(root, "b"), "2026-12-03T14:47:11.000000Z", t .+ 0.19)   # absolute offset 2.19 s
    narrow = CC.p2_cross_device_match(a, b; out_dir = joinpath(root, "narrow"))         # the former 2 s window
    @test get(narrow, "fraction_a_matched", 0.0) < 0.5
    wide = CC.p2_cross_device_match(a, b; out_dir = joinpath(root, "wide"), prior_s = CC.PG_CROSS_PRIOR_S_2)
    @test wide["status"] == "matched"
    @test abs(wide["offset_s"] - 2.19) < 1e-3
    @test wide["fraction_a_matched"] > 0.95
end
