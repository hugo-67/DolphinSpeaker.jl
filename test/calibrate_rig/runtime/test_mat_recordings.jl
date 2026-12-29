# NI recorder .mat files (old device) and the choice of a folder's usable files (rig_setter_2_1.jl), on small synthetic
# files. The data folder is made read-only: nothing here may write into it.
#   julia --project=. --startup-file=no test/calibrate_rig/runtime/test_mat_recordings.jl
using Test, Random
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
get!(ENV, "CLICKER_ERROR_LOG", joinpath(mktempdir(), "test_error.log"))
cd(joinpath(REPO, "src")) do
    include(joinpath(REPO, "src", "run_example.jl"))
end
include(joinpath(REPO, "src", "run_multitdoa_2.jl"))
_ensure_clicker_module()
const CC = ClickerCalibration
using MAT

const N1 = 5000; const N2 = 3210
const X = randn(MersenneTwister(1), N1 + N2, 4)
write_mat(path, x; fs=nothing) = matwrite(path, fs === nothing ? Dict("data" => x) : Dict("data" => x, "fs" => Float64(fs)); compress=true)
truncate_file(path) = open(io -> truncate(io, filesize(path) ÷ 2), path, "a")
video(path) = run(pipeline(`ffmpeg -v error -nostdin -y -f lavfi -i testsrc=size=160x120:rate=10:duration=1 $path`; stdout=devnull))
time_name(k) = "20261221_16.0$k.52_log"
rig(mode; channels=4) = Dict("array" => Dict("recorder" => Dict("n_channels" => channels)), "sync" => Dict("mode" => mode))
names(files) = basename.(files)

@testset ".mat recordings" begin
    dir = mktempdir()
    one, two = joinpath(dir, time_name(1) * "._1.mat"), joinpath(dir, time_name(1) * "._2.mat")
    write_mat(one, X[1:N1, :]); write_mat(two, X[N1+1:end, :])

    @testset "both halves are one recording, as readAudio reads them" begin
        info = CC.pg_audio_info(one)
        @test (info["samples"], info["channels"], info["fs"], info["samples_exact"]) == (N1 + N2, 4, 500_000, true)
        @test _mt2_audio_rate_2(one) == 500_000 && _mt2_file_duration_2(one) ≈ (N1 + N2) / 500_000
        @test CC.pg_read_mat(one, 1:4) == X == first(readAudio(one; fname2timestamp_func=nothing))
        for (a, b) in ((1, 10), (N1 - 3, N1 + 4), (N1 + 1, N1 + 1), (N1 + 5, N1 + N2), (4000, 10^9))   # around the join
            @test CC.pg_read_mat(one, [3, 1], a, b) == X[a:min(b, end), [3, 1]]
        end
        @test size(CC.pg_read_mat(one, [1], 10^6, 10^6 + 5)) == (0, 1)
        @test CC.pg_decode_audio(info, [2, 4]; chunk_frames=777) == Float32.(X[:, [2, 4]])
        fs = 500_000
        @test CC._pg_decode_channel_2(one, 4, fs; start=(N1 - 100) / fs, duration=300 / fs) == X[N1-99:N1+200, 4]
        @test CC._pg_decode_channel_2(one, 4, fs) == X[:, 4]
        @test _ct_nsamples(one) == N1 + N2 && _ct_read_range(one, N1, N1 + 1) == X[N1:N1+1, :]
        @test CC.pg_mat_second_half(two) === nothing
    end
    @testset "a stored sample rate is used" begin
        path = joinpath(mktempdir(), "x..mat"); write_mat(path, X; fs=250_000)
        @test CC.pg_audio_info(path)["fs"] == 250_000
    end
    @testset "blocks" begin
        w = _mt2_layout_2(one)
        @test (w.samples, w.fs, w.channels) == (N1 + N2, 500_000, 4)
        block = _mt2_write_block(one, w, N1 - 9, N1 + 700, joinpath(mktempdir(), "block.WAV"))
        x, fs = wavread(block; format="native")
        @test fs == 500_000 && x == Float32.(X[N1-9:N1+700, :])
        lw = _mt2_layout_2(block)                                       # the WAV file is read the same way as before
        @test _mt2_read_samples_2(block, lw, 3, 8) == x[3:8, :]
        @test _mt2_chunk_for(one, 360.0, :auto, 0) == 180.0 && _mt2_chunk_for(one, 100.0, :auto, 0) == 101.0
        @test _mt2_chunk_for(one, 360.0, nothing, 0) === nothing        # whole file on request
    end
    @testset "sound file for ffmpeg (render)" begin
        tmp = mktempdir(); out = _mt2_ffmpeg_sound_2(one, tmp)
        raw = read(`ffmpeg -v error -i $out -f f32le -`)
        @test reshape(reinterpret(Float32, raw), 4, :)' == Float32.(X)
        @test _mt2_ffmpeg_sound_2("a.wav", tmp) == "a.wav"
    end
end

@testset "video packets with the same time" begin
    d = mktempdir(); plain = joinpath(d, "plain.mkv"); twice = joinpath(d, "twice.mkv")
    run(`ffmpeg -v error -y -f lavfi -i testsrc=size=160x120:rate=20:duration=3 -bf 0 $plain`)
    same_time = raw"setts=ts=if(eq(N\,30)\,PREV_OUTPTS\,PTS)"
    run(`ffmpeg -v error -y -i $plain -c copy -bsf:v $same_time $twice`)
    @test_throws "Duplicate packet PTS" CC.pg_video_info(twice)          # a calibration video stays strict
    pts = CC.pg_video_info(twice; repeated_times=true)["pts"]
    @test length(pts) == 60 && count(==(pts[30]), pts) == 2              # two pictures, both decoded: both counted
    @test CC.pg_video_info(plain; repeated_times=true)["pts"] == CC.pg_video_info(plain)["pts"]
end

@testset "a video that was cut off has no duration in its header" begin
    d = mktempdir(); whole = joinpath(d, "whole.mkv"); cut = joinpath(d, "cut.mkv"); silent = joinpath(d, "silent.mkv")
    source = `ffmpeg -v error -f lavfi -i testsrc=size=160x120:rate=20:duration=6 -f lavfi -i sine=1000:sample_rate=8000:duration=6`
    run(`$source -bf 0 -c:a pcm_mulaw $whole`)
    live = read(`$source -bf 0 -c:a pcm_mulaw -f matroska pipe:1`)      # written to a pipe: no duration
    write(cut, live[1:length(live)*2÷3])
    run(pipeline(`ffmpeg -v error -i $cut -an -c copy -f matroska pipe:1`; stdout=silent, stderr=devnull))
    @test CC.pg_video_info(whole)["duration_s"] ≈ 6 atol=0.1            # a header with a duration is used as before
    @test CC.pg_video_info(whole)["timeline_duration_source"] == "camera audio track duration"
    v = @test_logs (:warn, r"no duration in its header") CC.pg_video_info(cut)
    @test 2 < v["duration_s"] < 5.5 && v["duration_s"] == last(v["pts"])
    @test v["audio_duration_s"] ≈ v["duration_s"] atol=0.6
    @test length(CC._prep_decode_audio(cut, 8000)) >= round(Int, 8000v["audio_duration_s"])   # not longer than what is there
    s = @test_logs (:warn, r"no duration in its header") CC.pg_video_info(silent)
    @test !s["has_audio"] && s["audio_duration_s"] == s["duration_s"] > 2
end

@testset "a recording without the sync tone is left out, the others keep their sync" begin
    d = mktempdir(); vids = String[]; auds = String[]
    burst(t, f) = "0.3*sin(2*PI*$f*(t-$t))*between(t,$t,$(t + 0.25))*pow(sin(PI*(t-$t)/0.25),2)"
    noise = "0.004*(random(0)-0.5)"
    for (k, tone, shift) in ((1, true, 0.3), (2, false, 0.2), (3, true, 0.1))
        v, a = joinpath(d, time_name(k) * ".mkv"), joinpath(d, time_name(k) * ".flac")
        cam = tone ? "$noise+$(burst(2 - shift, 3000))+$(burst(30 - shift, 2000))" : noise
        run(Cmd(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=20:duration=40", "-f", "lavfi", "-i",
            "aevalsrc=exprs='$cam':s=8000:d=40", "-c:a", "pcm_mulaw", "-shortest", v]))
        run(Cmd(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "aevalsrc=exprs='0|0|0|$noise+$(burst(2, 3000))+$(burst(30, 2000))':s=48000:d=40", a]))
        push!(vids, v); push!(auds, a)
    end
    oldrig = CC.load_rig(joinpath(REPO, "rigs", "calf_hk_old.json"))
    sync(v, a; kw...) = _mt2_sync(v, a, mktempdir(), oldrig; refit=true, sync_spec=nothing, allow_constant_fallback=false, warnings=String[], kw...)
    left_out = Dict{String,String}(); v, a = copy(vids), copy(auds)
    info, model, _ = sync(v, a; left_out)
    @test names(v) == time_name.([1, 3]) .* ".mkv" && names(a) == time_name.([1, 3]) .* ".flac"
    @test collect(keys(left_out)) == [time_name(2) * ".flac"] && occursin("sync burst", only(values(left_out)))
    @test info["status"] == "valid" && isapprox([p["local_offset_s"] for p in info["pieces"]], [-0.3, -0.1]; atol=5e-3)
    @test_throws "sync burst" sync(vids[2:2], auds[2:2])                 # none can be synced: still an error
end

@testset "usable files of a folder; the folder stays as it is" begin
    d = mktempdir(); at(name) = joinpath(d, name)
    video(at("v.mkv"))
    for k in (1, 2, 4, 5); cp(at("v.mkv"), at(time_name(k) * ".mkv")); end
    rm(at("v.mkv"))
    write_mat(at(time_name(1) * "._1.mat"), X[1:N1, :]); write_mat(at(time_name(1) * "._2.mat"), X[N1+1:end, :])
    write_mat(at(time_name(2) * "._1.mat"), X[1:N1, :]); write_mat(at(time_name(2) * "._2.mat"), X[N1+1:end, :])
    truncate_file(at(time_name(2) * "._2.mat"))                        # damaged second half: the first is used
    write_mat(at(time_name(3) * "..mat"), X)                           # no video (Two-way_2males_05_12_2025)
    write_mat(at(time_name(4) * "..mat"), X); truncate_file(at(time_name(4) * "..mat"))    # damaged
    write_mat(at(time_name(5) * "..mat"), X[:, 1:2])                   # two channels
    touch(at(time_name(6) * ".mkv")); write_mat(at(time_name(6) * "..mat"), X)      # an empty video (12 in the calf data)
    run(`ffmpeg -v error -f lavfi -i anoisesrc=r=48000:d=1:a=0.1 -ac 4 $(at(time_name(1) * ".flac"))`)   # a converted copy
    mkpath(at("UW_taptest")); write_mat(at("UW_taptest/20261221_15.00.00_log..mat"), X)
    listing() = [(root, f, mtime(joinpath(root, f))) for (root, _, files) in walkdir(d) for f in files]
    before = listing(); chmod(d, 0o555)
    r = _rs21_session_files_2(d, rig("per_recording"))
    chmod(d, 0o755)
    @test listing() == before
    @test names(r.videos) == time_name.(1:2) .* ".mkv"
    @test names(r.audio) == time_name.(1:2) .* "._1.mat"
    @test Set(keys(r.left_out)) == Set([time_name(2) * "._2.mat", time_name(3) * "..mat", time_name(4) * "..mat",
        time_name(5) * "..mat", time_name(4) * ".mkv", time_name(5) * ".mkv", time_name(6) * ".mkv", time_name(6) * "..mat"])
    @test occursin("empty", r.left_out[time_name(6) * ".mkv"])
    @test occursin("no video", r.left_out[time_name(3) * "..mat"]) && occursin("2 channel", r.left_out[time_name(5) * "..mat"])

    # rigs A and B: files that follow each other; a bad file is left out, and the good ones after it too
    g = mktempdir(); wav(name, ch=4) = run(`ffmpeg -v error -y -f lavfi -i anoisesrc=r=48000:d=1:a=0.1 -ac $ch $(joinpath(g, name))`)
    video(joinpath(g, "GH01.mp4")); foreach(k -> wav("261223_001_000$k.WAV"), 1:3)
    @test names(_rs21_session_files_2(g, rig("continuous")).audio) == "261223_001_000" .* ["1", "2", "3"] .* ".WAV"
    write(joinpath(g, "261223_001_0003.WAV"), "damaged")
    r = _rs21_session_files_2(g, rig("continuous"))
    @test length(r.audio) == 2 && haskey(r.left_out, "261223_001_0003.WAV")
    wav("261223_001_0003.WAV"); write(joinpath(g, "261223_001_0002.WAV"), "damaged")
    r = _rs21_session_files_2(g, rig("continuous"))                    # the files before the damaged one are used
    @test names(r.audio) == ["261223_001_0001.WAV"] && occursin("cannot be used", r.left_out["261223_001_0003.WAV"]) && occursin("unreadable", r.left_out["261223_001_0002.WAV"])
    @test length(_rs21_session_files_2(g, nothing).audio) == 2         # without a rig: only what can be read
    # no file has the rig's channel count: all are kept, so the calibration check names the wrong recorder
    @test length(_rs21_session_files_2(d, rig("per_recording"; channels=6)).audio) >= 2
end
