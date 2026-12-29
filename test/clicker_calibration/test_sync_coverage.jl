# test-minutes: 1
# Which recorder files and videos must have sync points (prep_coverage in prepare.jl): what was not filmed needs none, sound
# that was filmed but matches nothing is still refused. On the timeline of a real refused session, and on made-up sound.
#   julia --project=. --startup-file=no test/clicker_calibration/test_sync_coverage.jl
using Test, Random, JSON, WAV
include(joinpath(@__DIR__, "..", "..", "src", "clicker_calibration", "ClickerCalibration.jl"))
const C = ClickerCalibration
coverages(list) = [c["coverage"] for c in list]

@testset "a real session whose recorder ran longer than the camera" begin
    d = JSON.parsefile(joinpath(@__DIR__, "fixtures", "sync_unfilmed_sound_file.json"))
    infos, videos, anchors = d["recorder_files"], d["videos"], [Dict{String,Any}(a) for a in d["anchors"]]
    judge(anchors) = C.prep_coverage(infos, videos, anchors, d["offset_s"], d["scale"])
    c = judge(anchors)
    @test coverages(c.recorder_files) == ["covered", "covered", "covered", "not_filmed"] && all(==("covered"), coverages(c.videos))
    @test isempty(C.prep_more_starts(c))                                                   # the same windows as before
    exact = C.p2_exact_sync(Dict("anchors" => anchors), infos, videos)
    @test exact["status"] == "valid" && isapprox(exact["scale"], d["scale"]; atol=1e-6)
    @test exact["offset_s"] ≈ d["offset_s"] atol=1e-3

    # the 3rd file was filmed, so it must match
    without = judge([a for a in anchors if a["audio_file"] != infos[3]["path"]])
    @test coverages(without.recorder_files) == ["covered", "covered", "uncovered", "not_filmed"]
    more = C.prep_more_starts(without)                                                     # no window was tried there: 3 more, all filmed
    @test length(more) == 6
    third = without.recorder_files[3]
    @test count(t -> third["overlap_from_s"] < t < third["overlap_to_s"] - 6, more) >= 3
    text = C.prep_sync_problem(Dict("status" => "incomplete_source_coverage", "coverage" => Dict("recorder_files" => without.recorder_files, "videos" => without.videos)))
    @test startswith(text, "no matching sound was found for $(infos[3]["path"]), of which 661 s were filmed")
end

@testset "one point is enough only where two do not fit" begin
    infos = [Dict("path" => "a", "start_sample" => 0, "fs" => 1, "duration_s" => 100.0), Dict("path" => "b", "start_sample" => 100, "fs" => 1, "duration_s" => 100.0)]
    anchor(t, file) = Dict{String,Any}("recording_time_s" => t, "audio_file" => file, "video_file" => "v", "fit_inlier" => true)
    b(length_s, points) = C.prep_coverage(infos, [Dict("path" => "v")], [anchor.([10, 50], "a"); anchor.(fill(101, points), "b")], 0.0, 1.0;
        video_starts=[0.0], video_durations=[length_s]).recorder_files[2]["coverage"]
    @test [b(107, 0), b(109, 0), b(109, 1), b(120, 1), b(120, 2)] == ["not_filmed", "uncovered", "covered_short_single_anchor", "uncovered", "covered"]
end

@testset "made-up sessions" begin
    low = 2000; fs = 96000; offset = 2.5; scale = 1.0002
    # recorder files of `lengths` s and videos of `chapters` s; `silent`: recorder files with sound the camera did not hear
    function session(dir, lengths, chapters; silent=Int[])
        rng = MersenneTwister(414); total = sum(lengths); raw = 0.1randn(rng, total * low)
        camera = 0.1randn(rng, round(Int, sum(chapters) * low))                            # its own sound where the recorder is off
        for k in eachindex(camera)
            at = ((k - 1) / low - offset) / scale * low + 1
            1 <= at < length(raw) && (j = floor(Int, at); w = at - j; camera[k] = (1 - w) * raw[j] + w * raw[j+1])
        end
        infos = map(enumerate(lengths)) do (k, len)
            a = sum(lengths[1:k-1]) * low; part = k in silent ? 0.1randn(rng, len * low) : raw[a+1:a+len*low]
            path = joinpath(dir, "sound$k.WAV"); wavwrite(repeat(C.prep_resample_exact(part, fs, low), 1, 2), path; Fs=fs, nbits=24, compression=1)
            C.prep_wav_info(path)
        end
        C.prep_boundaries(infos)
        whole = joinpath(dir, "camera.wav"); wavwrite(C.prep_resample_exact(camera, fs, low), whole; Fs=fs, nbits=16, compression=1)
        videos = map(enumerate(chapters)) do (k, len)
            path = joinpath(dir, "video$k.mp4"); from = sum(chapters[1:k-1])
            run(`ffmpeg -v error -nostdin -y -f lavfi -i color=size=320x180:rate=1 -ss $from -i $whole -t $len -map 0:v:0 -map 1:a:0 -c:v libx264 -c:a aac -b:a 192k $path`)
            Dict{String,Any}("path" => path, "duration_s" => Float64(len), "audio_duration_s" => Float64(len))
        end
        return C.prep_synchronize(infos, videos)
    end
    fitted(sync) = isapprox(sync["offset_s"], offset; atol=2e-4) && isapprox(sync["drift_ppm"], 200; atol=20)
    files(sync) = coverages(sync["coverage"]["recorder_files"]); chapters_of(sync) = coverages(sync["coverage"]["videos"])

    sync = session(mktempdir(), [25, 25, 25], [18, 18, 18]); @test sync["status"] == "valid" && files(sync) == ["covered", "covered", "not_filmed"]
    @test fitted(sync) && length(sync["refinement_history"]) == 2
    sync = session(mktempdir(), [25, 25], [18, 18, 18, 18])                                # the last video: the recorder was off
    @test sync["status"] == "valid" && fitted(sync) && chapters_of(sync) == ["covered", "covered", "covered", "no_recorder_overlap"]
    sync = session(mktempdir(), [33, 34, 60], [80])                                        # 10 s of the last file, missed by the usual windows
    @test sync["status"] == "valid" && fitted(sync) && startswith(files(sync)[3], "covered") && length(sync["refinement_history"]) == 4
    sync = session(mktempdir(), [30, 30, 30], [80]; silent=[2])
    @test sync["status"] != "valid"
    @test occursin("sound2.WAV, of which 30 s were filmed", C.prep_sync_problem(sync))
end
