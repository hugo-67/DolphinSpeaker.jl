# T29 (review group B) runtime pieces on synthetic data: the array-aware SRP search and gate (I12), the video time of
# a per-recording sync (item 10), the recorder files by content and the decoding of non-WAV files (I21).
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_t29_runtime.jl
using Test, LinearAlgebra, Random, WAV
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRATCH = joinpath(REPO, "calibration_runs", "test_t29_runtime")
rm(SCRATCH; recursive=true, force=true); mkpath(SCRATCH)
get!(ENV, "CLICKER_ERROR_LOG", joinpath(SCRATCH, "test_error.log"))
cd(joinpath(REPO, "src"))
include(joinpath(REPO, "src", "run_example.jl"))
cd(REPO)
include(joinpath(REPO, "src", "run_multitdoa_2.jl"))
_ensure_clicker_module()
const CC = ClickerCalibration
ff_run(args...) = run(pipeline(Cmd(["ffmpeg", "-v", "error", "-nostdin", "-y", args...]); stdout=devnull))

"""Samples × channels: one broadband click (Ricker, 15 kHz) per channel at `centre + t[i]` samples (fractional), plus noise."""
function t29_clicks(t; n=4000, centre=2000, fs=96000.0, f=15000.0, rng=MersenneTwister(3))
    a = pi * f / fs
    ricker(x) = (1 - 2 * (a * x)^2) * exp(-(a * x)^2)
    return reduce(hcat, [[ricker(k - centre - t[i]) for k in 1:n] .+ 1e-3 .* randn(rng, n) for i in eachindex(t)])
end

@testset "T29 runtime" begin
    fs = 96000.0; c = 1500.0
    @testset "I12: SRP searches the array's own geometry" begin
        P = 0.15 .* [1 1 1; 1 -1 -1; -1 1 -1; -1 -1 1]                       # non-planar tetrahedron
        am = CC.ArrayModel(P; reference_index=4); rx = Matrix(P')
        u = normalize([0.3, 0.2, -0.9])                                      # behind the array (z < 0)
        t = [-(dot(P[i, :], u)) / c * fs for i in 1:4]; expected = t .- t[4]
        data = t29_clicks(t; fs=fs)
        T2, q = get_tdoa_srp_2(data, [2000]; window=-200:200, ref_channel=4, fs=fs, rx_vect=rx, array=am, c=c, return_quality=true)
        @test maximum(abs.(T2[1, :] .- expected)) < 0.3 && dot(q.u[:, 1], u) > cosd(2)
        T1 = get_tdoa_srp(data, [2000]; window=-200:200, ref_channel=4, fs=fs, rx_vect=rx, c=c)   # +z hemisphere only
        @test maximum(abs.(T1[1, :] .- expected)) > 1
        # planar array in the XZ plane (front hint -y): the in-plane disk covers every direction on the front side
        Q = [0.2 0.0 0.0; -0.1 0.0 0.17; -0.1 0.0 -0.17]
        aq = CC.ArrayModel(Q; reference_index=3, front_hint=[0.0, -1.0, 0.0]); rq = Matrix(Q')
        w = normalize([0.4, -0.5, -0.6])                                     # z < 0: outside get_tdoa_srp's grid for this plane
        tq = [-(dot(Q[i, :], w)) / c * fs for i in 1:3]
        Tq = get_tdoa_srp_2(t29_clicks(tq; fs=fs), [2000]; window=-200:200, ref_channel=3, fs=fs, rx_vect=rq, array=aq, c=c)
        @test maximum(abs.(Tq[1, :] .- (tq .- tq[3]))) < 0.3
        @test _mt2_xy_planar(rx) == false && _mt2_xy_planar([0.0 1 0; 0 0 1; 0.5 0.5 0.5]) == true
    end

    @testset "I12: gate flags for an array outside the x-y plane" begin
        Q = [0.2 0.0 0.0; -0.1 0.0 0.17; -0.1 0.0 -0.17]
        aq = CC.ArrayModel(Q; reference_index=3, front_hint=[0.0, -1.0, 0.0]); rq = Matrix(Q')
        cal = (projector=(array=aq,), ref_column=3, columns=[1, 2], c_m_s=c)
        w = normalize([0.4, -0.5, 0.6]); good = [-(dot(Q[i, :], w)) / c * fs for i in 1:3]; good .-= good[3]
        T = vcat(permutedims(good), [60.0 -60.0 0.0])                       # second: no plane wave gives these delays
        @test _mt2_flag_clicks_2(T, [0.2, 0.2], rq, fs, cal) == [false, true]
        @test _mt2_flag_clicks_2(T, [2.0, 0.2], rq, fs, cal; closure_max=1.0) == [true, true]
        # an x-y planar array keeps flag_clicks exactly
        D = [0.09 -0.0519615242270663 0.0; 0.0 0.103923048454133 0.0; -0.09 -0.0519615242270663 0.0]'
        Td = [3.0 -2.0 0.0; 200.0 -150.0 0.0]
        @test _mt2_flag_clicks_2(Td, [0.1, 0.1], D, 192000.0, nothing) == flag_clicks(Td, [0.1, 0.1], D, 192000.0)[1]
    end

    @testset "item 10: video time of a per-recording sync" begin
        info = Dict("status" => "valid", "pieces" => [Dict("recorder_start_s" => 0.0, "offset_s" => -0.3, "scale" => 1.0),
                                                      Dict("recorder_start_s" => 8.0, "offset_s" => -1.4, "scale" => 1.0 + 50e-6)])
        m = _mt2_with_pieces((scale=1.0, offset=-0.3, mode=:affine, timeline=nothing), info)
        @test _mt2_video_time(m, [1.5, 10.1]) ≈ [1.2, -1.4 + (1 + 50e-6) * 10.1]
        @test !hasproperty(_mt2_with_pieces((scale=1.0, offset=0.0, mode=:affine, timeline=nothing), Dict("status" => "valid")), :pieces)
    end

    @testset "I21: recorder files by what they are; non-WAV decoded" begin
        d = joinpath(SCRATCH, "folder"); mkpath(d)
        ff_run("-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2", "-c:v", "libx264", "-preset", "ultrafast", joinpath(d, "cam.mp4"))
        src = "aevalsrc=exprs='0.2*sin(2*PI*700*t)|0.1*sin(2*PI*1300*t)':s=48000:d=2"
        ff_run("-f", "lavfi", "-i", src, "-c:a", "pcm_s16le", joinpath(d, "a.wav"))
        ff_run("-f", "lavfi", "-i", src, "-c:a", "pcm_s16be", joinpath(d, "b.aiff"))
        ff_run("-f", "lavfi", "-i", src, "-c:a", "flac", joinpath(d, "c.flac"))
        write(joinpath(d, "notes.txt"), "not a sound"); write(joinpath(d, "broken.wav"), "not a sound either")
        files, bad = _rs21_recorder_files_2(d, [joinpath(d, "cam.mp4")])
        @test basename.(files) == ["a.wav", "b.aiff", "c.flac"] && basename.(bad) == ["broken.wav"]
        out = joinpath(SCRATCH, "decoded")
        @test _rs21_runtime_audio_2(joinpath(d, "a.wav"), out) == joinpath(d, "a.wav")      # WAV as it is
        wa, _ = wavread(joinpath(d, "a.wav"); format="native")
        for name in ("b.aiff", "c.flac")
            w = _rs21_runtime_audio_2(joinpath(d, name), out)
            x, fsx = wavread(w; format="native")
            @test endswith(w, ".wav") && fsx == 48000 && size(x) == size(wa)
            @test maximum(abs.(Float64.(x) ./ (eltype(x) == Int16 ? 1 : 2^16) .- Float64.(wa))) <= 1   # the same samples
        end
        whole = joinpath(d, "noise.flac"); cut = joinpath(SCRATCH, "cut.flac")               # a file that ends in the middle
        ff_run("-f", "lavfi", "-i", "anoisesrc=r=48000:d=6:a=0.1", "-c:a", "flac", whole); bytes = read(whole); rm(whole)
        write(cut, bytes[1:end÷2]); before = length(PROBLEMS.errors)
        x, _ = wavread(_rs21_runtime_audio_2(cut, out); format="native")
        @test 2 < size(x, 1) / 48000 < 4 && length(PROBLEMS.errors) == before + 1
        e = try _rs21_files_2(d) catch err err end
        @test e isa ErrorException && occursin("broken.wav", e.msg)
    end
    @testset "v4: the picture lag (camera.video_lag_s / profile timing) moves the frames, 0 changes nothing" begin
        pts = [collect(0.0:0.05:9.95)]
        tl = [(global_start_s=0.0, audio_start_s=0.0, first_pts_s=0.0, n_frames=200, cum_before=0)]
        m0 = (scale=1.0, offset=-0.3, mode=:affine, timeline=tl)
        @test _mt2_with_lag_2(m0, 0.0) === m0                                    # no lag: the very same model
        m = _mt2_with_lag_2(m0, 0.207)
        @test _mt2_video_time(m, [1.3]) ≈ [1.207]
        f0 = _mt2_frames_2(m0, [1.3, 2.31], 20.0, pts, 200); f = _mt2_frames_2(m, [1.3, 2.31], 20.0, pts, 200)
        @test f0.frame == [20, 40] && f.frame == [24, 44] && f.frame_pts_s ≈ [1.2, 2.2]
        info = Dict("status" => "valid", "pieces" => [Dict("recorder_start_s" => 0.0, "offset_s" => -0.3, "scale" => 1.0),
                                                      Dict("recorder_start_s" => 8.0, "offset_s" => -1.4, "scale" => 1.0)])
        mp = _mt2_with_lag_2(_mt2_with_pieces((scale=1.0, offset=-0.3, mode=:affine, timeline=nothing), info), 0.2)
        @test _mt2_video_time(mp, [1.5, 10.1]) ≈ [1.4, 8.9]
        w = String[]
        rig = Dict{String,Any}("camera" => Dict{String,Any}("video_lag_s" => 0.207))
        @test _mt2_video_lag_2(nothing, nothing, nothing, w) == (0.0, nothing)                       # nothing declared
        lag, rec = _mt2_video_lag_2(nothing, rig, nothing, w); @test lag == 0.207 && rec["source"] == "rig camera.video_lag_s"
        prof = Dict{String,Any}("timing" => Dict{String,Any}("video_lag_s" => 0.23, "rule" => "generic-4 video_lag"))
        lag, rec = _mt2_video_lag_2(prof, rig, nothing, w)
        @test lag == 0.23 && occursin("calibration", rec["source"]) && length(w) == 1 && occursin("0.207", w[1])   # rig differs: warned
        lag, _ = _mt2_video_lag_2(prof, Dict{String,Any}("camera" => Dict{String,Any}("video_lag_s" => 0.2302)), nothing, w); @test length(w) == 1
        lag, rec = _mt2_video_lag_2(prof, rig, 0.1, w); @test lag == 0.1 && occursin("given", rec["source"])
    end
    @testset "phase 2: the recording date from the file name when there is no creation_time tag" begin
        d, note = _rs21_date_2(Dict{String,Any}("creation_time" => "2025-10-06T14:27:56Z"), "/x/any.mkv")
        @test d == Dates.Date(2025, 10, 6) && note === nothing
        d, note = _rs21_date_2(Dict{String,Any}(), "/x/20251006_14.27.56_log.mkv")         # the old device's names
        @test d == Dates.Date(2025, 10, 6) && occursin("file name", note)
        f = joinpath(SCRATCH, "no_date_in_name.mkv"); write(f, "x")
        d, note = _rs21_date_2(Dict{String,Any}(), f)
        @test d isa Dates.Date && occursin("file time", note)
    end
end
