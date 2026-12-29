# Tests of the recording search (src/recording_folders.jl) and the runner's arguments and plan (src/runners.jl), on
# empty files in the folder layouts of the calf data. Only the JSON package, a few seconds:
#   julia --project=. --startup-file=no test/test_recording_folders.jl
using Test, Logging
include(joinpath(@__DIR__, "..", "src", "runners.jl"))

function make_files(root, paths...)
    for path in paths
        mkpath(dirname(joinpath(root, path)))
        touch(joinpath(root, path))
    end
    return realpath(root)
end

found(root) = Dict(relpath(r.folder, root) => r.device for r in find_recordings(root).recordings)

const OLD = ["20261221_16.05.52_log.mkv", "20261221_16.05.52_log._1.mat", "20261221_16.05.52_log._2.mat"]
const GOPRO = ["GH012176.MP4", "GH022176.MP4", "261223_001_0001.WAV"]

@testset "recording folders and runner" begin
    @testset "old device: every folder name in use" begin
        for name in ("Old_device", "Old device", "Old _device", "Old_Device", "Old_acoustics", "Old_device ",
                "Old_recorder", "Acoustic", "Acoustics ", "Acousrics", "Session", "Raw")
            root = make_files(mktempdir(), joinpath.("Acoustics", name, OLD)...)
            @test found(root) == Dict(joinpath("Acoustics", name) => :Old)
        end
        @test found(make_files(mktempdir(), joinpath.("Acoustics", OLD)...)) == Dict("Acoustics" => :Old)
        root = make_files(mktempdir(), OLD...)
        @test only(find_recordings(root).recordings) == Recording(root, :Old)
    end

    @testset "GoPro rigs" begin
        root = make_files(mktempdir(), joinpath.("s1/New_device/A", GOPRO)..., joinpath.("s2/New_device_B", GOPRO)...,
            joinpath.("s3/New_device", GOPRO)..., "s4/New_device/GoPro/01.mp4", "s4/New_device/Recorder/251126_001_0001.WAV",
            "s5/Acoustics/GoPro/01.mp4", "s5/Acoustics/Recording/251126_001_0001.WAV", "s5/Acoustics/Drone/DJI_0027.MP4")
        @test found(root) == Dict("s1/New_device/A" => :A, "s2/New_device_B" => :B, "s3/New_device" => :New,
            "s4/New_device" => :New, "s5/Acoustics" => :New)
        @test basename.(recording_files(joinpath(root, "s4/New_device"))) == ["01.mp4", "251126_001_0001.WAV"]
        @test basename.(recording_files(joinpath(root, "s5/Acoustics"))) == ["01.mp4", "251126_001_0001.WAV"]   # no drone video
    end

    @testset "skip list" begin
        taps = ["UW_taptest", "UW taptest", "UWtaptest", "UW_Taptest", "UW_tapest", "UW_test", "Tap_test", "Annotation",
            "UW tap test", "Tap-test", "Tap_test_0011", "UW_clicktest", "Tap_wire_Test", "Acoustics calibration", "Overlaid"]
        root = make_files(mktempdir(), joinpath.("Old_device", OLD)..., "Old_device/20261221_overlaid.mkv",
            (joinpath("Old_device", t, f) for t in taps for f in OLD)..., "Old_device/.DS_Store", "Old_device/._x.mkv")
        r = find_recordings(root)
        @test found(root) == Dict("Old_device" => :Old)
        @test Set(basename.(first.(r.left_out))) == Set([taps; "20261221_overlaid.mkv"])
        @test sort(basename.(recording_files(joinpath(root, "Old_device")))) == sort(OLD)

        own = joinpath(root, "own.txt"); write(own, "# mine\n\nannotation*\n")
        @test length(find_recordings(root; skip=load_skip_list(own)).recordings) == length(taps)   # the tap tests too
        @test is_skipped("a.b", load_skip_list(own)) == false
        write(own, "a.b\n"); @test is_skipped("A_.B", load_skip_list(own)) && !is_skipped("axb", load_skip_list(own))
        @test_throws ArgumentError load_skip_list(joinpath(root, "missing.txt"))
        # the names above the input are not checked: a tap test runs when it is the input
        @test only(find_recordings(joinpath(root, "Old_device", "Tap_test")).recordings).device == :Old
    end

    @testset "copies and other cameras next to the .mkv videos" begin
        root = make_files(mktempdir(), joinpath.("Acoustics", [OLD; "20261221_16.05.52_log.mp4"; "GoPro.mp4";
            "20261221_16.05.52_log_overlaid_t9_d200.mkv_normalized-audio.mp4"])...)
        @test found(root) == Dict("Acoustics" => :Old)
        @test sort(basename.(recording_files(joinpath(root, "Acoustics")))) == sort(OLD)
    end

    @testset "incomplete folders are reported" begin
        root = make_files(mktempdir(), "s/Old_device/" .* OLD[2:3]..., "s/Drone/DJI_0027.MP4")
        r = find_recordings(root)
        @test isempty(r.recordings) && r.left_out == [joinpath(root, "s/Old_device") => "recorder files but no video"]
        root = make_files(mktempdir(), joinpath.("New_device/A", GOPRO)..., joinpath.("New_device/B", GOPRO[1:2])...)
        @test found(root) == Dict("New_device/A" => :A)
        @test find_recordings(root).left_out == [joinpath(root, "New_device/B") => "videos but no recorder files"]
    end

    @testset "results folders" begin
        a, b = "Coop/TT-shape/7males/04. 23_12_2026/Acoustics", "Coop/Two-ways/Single/An,Gr/1. 21_08_2026/Acoustics"
        root = make_files(mktempdir(), joinpath.(a, "New_device/A", GOPRO)..., joinpath.(a, "Old_device", OLD)...,
            joinpath.(b, "Old device", OLD)...)
        base(input; kw...) = (p = plan_runs(input, "/out"; kw...); relpath.(p[2], "/out"))
        @test base(joinpath(root, a)) == [".", "."]                                   # one session: as before
        @test base(joinpath(root, "Coop/TT-shape")) == [".", "."]
        flat = "TT-shape-7males-04. 23_12_2026-Acoustics"
        @test base(joinpath(root, "Coop")) == [flat, flat, "Two-ways-Single-An,Gr-1. 21_08_2026-Acoustics"]
        @test base(root; mirror=true) == [joinpath(a, "New_device"), a, b]
        @test base(root; devices=[:Old]) == ["Coop-" * flat, "Coop-Two-ways-Single-An,Gr-1. 21_08_2026-Acoustics"]
        @test base(joinpath(root, a, "Old_device")) == ["."]
        @test base(joinpath(root, a, "New_device") * "/") == ["."]
    end

    @testset "refusals" begin
        root = make_files(mktempdir(), joinpath.("s", "Old_device", OLD)...)
        @test_throws "inside the input" plan_runs(root, joinpath(root, "results"))
        @test_throws "inside the input" plan_runs(root * "/", root)
        link = joinpath(mktempdir(), "link"); symlink(root, link)
        @test_throws "inside the input" plan_runs(root, joinpath(link, "new", "results"))
        @test plan_runs(root, root * "_results")[2] == [root * "_results"]             # a sibling with the same start
        @test_throws "does not exist" plan_runs(joinpath(root, "nothing"), "/out")
        clash = make_files(mktempdir(), joinpath.("s/A", GOPRO)..., joinpath.("s/New_device/A", GOPRO)...)
        @test_throws "Two recordings" plan_runs(clash, "/out")
        @test length(plan_runs(clash, "/out"; mirror=true)[1]) == 2
    end

    @testset "skip finished recordings" begin
        source = read(joinpath(@__DIR__, "..", "src", "run_multitdoa.jl"), String)
        definition = Meta.parse(source, first(findfirst("const MULTITDOA_VARIANTS", source)))[1]
        @test RUNNER_METHODS == eval(definition.args[1].args[2])        # the copy in runners.jl is up to date

        folder = "/mnt/data/Coop/TT-shape/7males/04. 23_12_2026/Acoustics/Old_device"
        dir = mktempdir()
        used(; kw...) = write(joinpath(dir, "calibration_used.json"), JSON.json(merge(
            Dict{String,Any}("status" => "completed", "folder" => folder, "methods" => RUNNER_METHODS),
            Dict{String,Any}(string(k) => v for (k, v) in kw))))
        why(; kw...) = why_not_done(folder, dir; kw...)
        @test why() == "no results yet"
        write(joinpath(dir, "calibration_used.json"), "{\"status\": \"compl"); @test occursin("cannot be read", why())
        write(joinpath(dir, "calibration_used.json"), "[1]"); @test occursin("cannot be read", why())
        used(); @test why() === nothing
        used(status="completed_with_errors"); @test why() === nothing && occursin("part is missing", why(redo_errors=true))
        used(); @test why(redo_errors=true) === nothing && !broke_off(folder, dir)
        used(status="started"); @test broke_off(folder, dir) && !broke_off(folder * "x", dir)
        for (batch, left_out) in ((time() - 100, true), (time() + 100, false))            # stopped in this batch of scripts/run_batch.jl, or before it
            withenv(() -> (@test broke_off(folder, dir) == left_out), "DOLPHIN_BATCH_START" => string(batch))
        end
        for status in ("started", "failed")
            used(; status); @test occursin("status: $status", why())
        end
        used(methods=["Impulse1_minmax"])
        @test why(methods=["Impulse1_minmax"]) === nothing && occursin("Impulse6_srpPhat", why())
        used()
        @test occursin("rendered video", why(render=true)) && occursin("click features", why(click_features=true)) &&
            occursin("click trains", why(click_trains=true))
        used(rendered_video=nothing, render_error="no ffmpeg"); @test occursin("rendered video", why(render=true))
        used(render=Dict("final_video" => "v.mp4")); @test why(render=true) === nothing
        used(click_trains=Dict("features_csv" => "f.csv"))
        @test why(click_features=true) === nothing && occursin("click trains", why(click_trains=true))
        used(click_trains=Dict("features_csv" => "f.csv", "trains" => 0))
        @test why(click_features=true, click_trains=true) === nothing
        used(click_trains_error="python"); @test occursin("click features", why(click_features=true))
        # the same data mounted elsewhere (also on Windows) is the same recording; another session or group is not
        for same in ("/media/x/Coop/TT-shape/7males/04. 23_12_2026/Acoustics/Old_device",
                "Z:\\Coop\\TT-shape\\7males\\04. 23_12_2026\\Acoustics\\Old_device")
            used(folder=same); @test why() === nothing
        end
        for other in ("05. 24_12_2026" => "04. 23_12_2026", "6males" => "7males")
            used(folder=replace(folder, reverse(other))); @test occursin("another recording", why())
        end
        used(folder=nothing); @test occursin("another recording", why())

        # the runner: a dry run shows what is skipped; with everything finished nothing is loaded or run
        root = make_files(mktempdir(), joinpath.("s", "Old_device", OLD)...); out = joinpath(mktempdir(), "out")
        results_dir = mkpath(joinpath(out, "Old_device"))
        write(joinpath(results_dir, "calibration_used.json"), JSON.json(Dict("status" => "completed",
            "folder" => joinpath(root, "s", "Old_device"), "methods" => RUNNER_METHODS)))
        said(args) = (file = tempname(); code = open(io -> redirect_stdout(() -> main(args), io), file, "w"); (code, read(file, String)))
        code, text = said([root, out, "--skip-done", "--dry-run"])
        @test code == 0 && occursin("skipped: already finished", text) && occursin("0 of 1 recordings would run, 1 skipped", text)
        code, text = said([root, out, "--skip-done", "--dry-run", "--render"])
        @test code == 0 && occursin("runs: the finished run lacks the rendered video", text)
        code, text = said([root, out, "--skip-done"])
        @test code == 0 && occursin("0 of 0 recordings processed, 1 skipped (already finished)", text)
        @test !isdefined(@__MODULE__, :run_contiguous_folders_multitdoa_2)
    end

    @testset "arguments" begin
        folders, options = parse_runner_args(["in", "--only", "a,Old", "out", "--render", "--methods=Impulse1_minmax"])
        @test folders == ["in", "out"] && options == Dict("only" => "a,Old", "render" => true, "methods" => "Impulse1_minmax")
        @test parse_devices("a, old") == [:A, :Old]
        for bad in (["in"], ["in", "out", "--what"], ["in", "out", "--only"], ["in", "out", "--render=yes"])
            @test_throws ArgumentError parse_runner_args(bad)
        end
        @test_throws ArgumentError parse_devices("C"); @test_throws ArgumentError parse_devices(",")
        root = make_files(mktempdir(), joinpath.("s", "Old_device", OLD)...); out = joinpath(mktempdir(), "out")
        quiet(args) = redirect_stdio(() -> main(args); stdout=devnull, stderr=devnull)
        @test quiet([root, out, "--dry-run"]) == 0 && !ispath(out)                    # a dry run writes nothing
        @test quiet([root, out, "--dry-run", "--only=A"]) == 2 && quiet(["--help"]) == 0 && quiet([root]) == 2
    end

    @testset "block length" begin
        @test [parse_chunk_s(v, "x") for v in ("auto", "Auto", "600", "Inf", 90, nothing, Inf)] == [:auto, :auto, 600.0, Inf, 90.0, nothing, Inf]
        for bad in ("10", "0", "-5", "NaN", "long", "", true, [1])
            @test_throws "x must be auto, Inf" parse_chunk_s(bad, "x")
        end
        @test configured_chunk_s() === :auto                                          # the file in config/ as shipped
        file(text) = (path = tempname(); write(path, text); path)
        @test configured_chunk_s("/no/such/file") === :auto === configured_chunk_s(file("{}"))
        @test configured_chunk_s(file("""{"_note": 1, "chunk_s": "Inf"}""")) == Inf && configured_chunk_s(file("""{"chunk_s": null}""")) === nothing
        @test_throws "Unknown setting" configured_chunk_s(file("""{"chunks": 5}"""))
        @test_throws "not valid JSON" configured_chunk_s(file("{chunk_s: 5"))
        @test_throws "chunk_s in" configured_chunk_s(file("""{"chunk_s": 5}"""))
    end

    @testset "a device without sound: only a warning" begin
        root = make_files(mktempdir(), joinpath.("New_device/B", GOPRO[1:2])...)
        out = joinpath(mktempdir(), "results")
        run(args...) = redirect_stdout(() -> main([root, out, args...]), devnull)
        @test run("--dry-run") == 0 && !ispath(out)
        @test (@test_logs (:warn, r"no recorder files.*New_device/B") run()) == 0
        @test occursin(joinpath(root, "New_device/B"), read(joinpath(out, "warning.md"), String)) && readdir(out) == ["warning.md"]
    end

    @testset "a folder that cannot be read" begin
        root = make_files(mktempdir(), joinpath.("s/A", GOPRO)..., joinpath.("s/B", GOPRO)..., joinpath.("s/zz/Old_device", OLD)...)
        locked = joinpath(root, "s/B"); chmod(locked, 0o000)
        try
            if ccall(:geteuid, Cint, ()) != 0                                             # root may read everything
                (; recordings, left_out) = with_logger(() -> find_recordings(root), NullLogger())
                @test [relpath(r.folder, root) for r in recordings] == ["s/A", "s/zz/Old_device"]
                @test only(left_out).first == locked && occursin("cannot be read: IOError", only(left_out).second)
                out = joinpath(mktempdir(), "results")
                go(args...) = redirect_stdio(() -> with_logger(() -> main([root, out, args...]), NullLogger()); stdout=devnull, stderr=devnull)
                @test go("--dry-run") == 0 && !ispath(out)
                @test go("--only=B") == 2 && !ispath(out)                                 # nothing left to run
            end
        finally
            chmod(locked, 0o755)
        end
    end

    @testset "sessions" begin
        root = make_files(mktempdir(), joinpath.("TT/01. 16_12_2026/Acoustics/New_device/A", GOPRO)..., joinpath.("TT/01. 16_12_2026/Acoustics/New_device/B", GOPRO)...,
            joinpath.("TT/01. 16_12_2026/Acoustics/Old_device", OLD)..., joinpath.("TT/02. 17_12_2026/New_device", GOPRO)..., joinpath.("TT/02. 17_12_2026/Acoustics", OLD)...,
            joinpath.("TT/18_12_2026", OLD)..., joinpath.("clicks/A/2.Off", GOPRO)..., joinpath.("clicks/B/2.Off", GOPRO)...)
        list(input; kw...) = Dict(relpath(s.folder, root) => (relpath(s.results, "/out"), length(s.recordings)) for s in plan_runs(input, "/out"; kw...)[4])
        two = "TT-02. 17_12_2026"
        @test list(root) == Dict("TT/01. 16_12_2026" => ("TT-01. 16_12_2026-Acoustics", 3), "TT/02. 17_12_2026" => (two, 2), "TT/18_12_2026" => ("TT", 1), "clicks" => ("clicks", 2))
        @test list(root; mirror=true)["TT/01. 16_12_2026"] == ("TT/01. 16_12_2026", 3)
        @test list(joinpath(root, "TT/02. 17_12_2026")) == Dict("TT/02. 17_12_2026" => (".", 2))
        @test list(joinpath(root, "TT/01. 16_12_2026/Acoustics"); devices=[:Old]) == Dict("TT/01. 16_12_2026/Acoustics" => (".", 3))      # all rigs, also with --only
    end
end

# Stand-ins for the analysis and for src/sync_rigs.jl, to test in which order the runner calls them.
const CHUNKS = Any[]; const TRAINS = Any[]; const CALLS = Tuple{String,String}[]; const BROKEN = String[]
when_called = () -> nothing
note_call(what, path) = (push!(CALLS, (what, path)); when_called(); any(b -> endswith(path, "/" * b), BROKEN) && error("broken on purpose"); nothing)
set_rig_calibration!(rig; force) = nothing
clear_rig_calibration!() = nothing
function run_contiguous_folders_multitdoa_2(folder; res_dir, methods=RUNNER_METHODS, chunk_s=:missing, click_trains=false,
        click_features=false, clicktrain_python=nothing, kwargs...)
    push!(CHUNKS, chunk_s); push!(TRAINS, (click_trains, click_features, clicktrain_python)); note_call("run", folder)
    used = Dict("status" => "completed", "folder" => folder, "methods" => methods, "calibration_path" => "c", "setting_id" => "s",
        "fit_status" => "f", "valid_from" => "2020-01-01", "valid_until" => nothing)
    target = mkpath(joinpath(res_dir, basename(folder)))
    write(joinpath(target, "calibration_used.json"), JSON.json(used))
    return (; calibration_used=used, res_dir2=target)
end
module RigSync
import ..JSON, ..note_call
function sync_session(folder, output, recordings, left_out)
    note_call("line up", folder)
    write(joinpath(output, "session_sync.csv"), "rig\n"); write(joinpath(output, "session_sync.json"), JSON.json(Dict("session_folder" => folder)))
    return ["ok"]
end
end

@testset "--sync-rigs: after each session, before the next" begin
    root = make_files(mktempdir(), (joinpath(s, d, f) for s in ("s1", "s2", "s3") for (d, files) in ("A" => GOPRO, "Old_device" => OLD) for f in files if (s, d) != ("s3", "A"))...)
    out = joinpath(mktempdir(), "out"); short(path) = relpath(path, root)
    empty!(CALLS); empty!(BROKEN)
    go(args...) = (empty!(CALLS); redirect_stdio(() -> with_logger(() -> main([root, out, args...]), NullLogger()); stdout=devnull, stderr=devnull))
    steps() = [(what, short(path)) for (what, path) in CALLS]
    s1, s2, s3 = [("run", "s1/A"), ("run", "s1/Old_device")], [("run", "s2/A"), ("run", "s2/Old_device")], [("run", "s3/Old_device")]
    lined(s) = ("line up", s)
    @test go() == 0 && steps() == [s1; s2; s3]                                             # off by default
    @test go("--sync-rigs") == 0 && steps() == [s1; lined("s1"); s2; lined("s2"); s3]      # s3 has one rig
    @test go("--sync-rigs", "--only=Old") == 0 && steps() == [s1[2]; lined("s1"); s2[2]; lined("s2"); s3]
    @test go("--sync-rigs", "--dry-run") == 0 && isempty(CALLS)
    push!(BROKEN, "s1/A", "s2")                                                            # a rig fails; lining up fails
    @test go("--sync-rigs") == 1 && steps() == [s1; lined("s1"); s2; lined("s2"); s3]
    problems = read(joinpath(out, "error.md"), String)
    @test count("### ", problems) == 2 && occursin("Skipped: the whole recording: s1/A", problems) && occursin("lining up the rigs", problems) &&
        occursin("- **Session:** `$(joinpath(root, "s2"))`", problems) && !isfile(joinpath(out, "warning.md"))
    @test !isfile(joinpath(out, "s2", "session_sync.running"))
    rm(joinpath(out, "s1", "A"); recursive=true); rm(joinpath(out, "s2", "session_sync.csv"))   # of the runs before
    @test go("--sync-rigs", "--skip-done", "--skip-crashed") == 1 && steps() == [s1[1]; lined("s1"); lined("s2")]
    write(joinpath(out, "s2", "session_sync.csv"), "old\n"); touch(joinpath(out, "s2", "session_sync.running"))   # Julia had ended in there
    @test go("--sync-rigs", "--skip-done") == 1 && steps() == [s1[1]; lined("s1"); lined("s2")]
    touch(joinpath(out, "s2", "session_sync.running"))
    @test go("--sync-rigs", "--skip-crashed") == 1 && steps() == [s1[1]; lined("s1")]
    @test occursin("Julia ended in the middle", read(joinpath(out, "error.md"), String))
    empty!(BROKEN); go("--sync-rigs"); empty!(CALLS)
    @test go("--sync-rigs", "--skip-done") == 0 && isempty(CALLS)                          # all finished
    rm(joinpath(out, "s2", "session_sync.csv")); rm(joinpath(out, "s1", "Old_device"); recursive=true)
    @test go("--sync-rigs", "--skip-done") == 0 && steps() == [s1[2]; lined("s1"); lined("s2")]
    @test go("--skip-done") == 0 && isempty(CALLS)
    recordings, results, left_out, _ = plan_runs(root, out)
    @test_throws "sessions that plan_runs returns" run_recordings(recordings, results, left_out; sync_rigs=true)
end

@testset "--chunk-s wins over the settings file, which wins over the default" begin
    root = make_files(mktempdir(), joinpath.("s/Old_device", OLD)...); out = joinpath(mktempdir(), "out"); shipped = RUNNER_SETTINGS[]
    go(args...) = (empty!(CHUNKS); redirect_stdio(() -> with_logger(() -> main([root, out, args...]), NullLogger()); stdout=devnull, stderr=devnull))
    @test go() == 0 && CHUNKS == [:auto]
    try
        RUNNER_SETTINGS[] = tempname(); write(RUNNER_SETTINGS[], """{"chunk_s": 600}""")
        @test go() == 0 && CHUNKS == [600.0]
        @test go("--chunk-s=Inf") == 0 && CHUNKS == [Inf]
        @test go("--chunk-s", "auto") == 0 && CHUNKS == [:auto]
        @test go("--chunk-s=5") == 2 && isempty(CHUNKS)
        empty!(CHUNKS); with_logger(() -> redirect_stdout(() -> run_recordings(plan_runs(root, out)...), devnull), NullLogger()); @test CHUNKS == [600.0]
        write(RUNNER_SETTINGS[], "{"); @test go() == 2 && isempty(CHUNKS)
    finally
        RUNNER_SETTINGS[] = shipped
    end
end

const PYTHON_IS_READY = Ref(true)                           # stand-in for src/python_environment.jl
click_train_python(python) = PYTHON_IS_READY[] ? "/ready/python" : error("numba is missing. What to do: install uv.")

@testset "--click-trains looks at Python once, before the first recording" begin
    root = make_files(mktempdir(), (joinpath(s, "Old_device", f) for s in ("s1", "s2") for f in OLD)...); out = joinpath(mktempdir(), "out")
    go(args...) = (empty!(TRAINS); redirect_stdio(() -> with_logger(() -> main([root, out, args...]), NullLogger()); stdout=devnull, stderr=devnull))
    @test go("--click-trains") == 0 && TRAINS == [(true, false, "/ready/python") for _ in 1:2] && !isfile(joinpath(out, "error.md"))
    PYTHON_IS_READY[] = false
    @test go() == 0 && TRAINS == [(false, false, nothing) for _ in 1:2]           # not asked for: Python does not matter
    @test go("--click-trains") == 1 && TRAINS == [(false, true, nothing) for _ in 1:2]      # everything else is made
    text = read(joinpath(out, "error.md"), String)
    @test count("### ", text) == 1 && occursin("Skipped: the click trains of all recordings", text) && occursin("install uv", text)
    PYTHON_IS_READY[] = true
end

@testset "a run whose Julia ended in the middle of a recording" begin
    root = make_files(mktempdir(), (joinpath(s, "Old_device", f) for s in ("s1", "s2", "s3") for f in OLD)...); out = joinpath(mktempdir(), "out")
    go(args...) = (empty!(CALLS); redirect_stdio(() -> with_logger(() -> main([root, out, args...]), NullLogger()); stdout=devnull, stderr=devnull))
    ran() = [relpath(path, root) for (_, path) in CALLS]
    mark(session, status) = write(joinpath(mkpath(joinpath(out, session, "Old_device")), "calibration_used.json"), JSON.json(
        Dict("status" => status, "folder" => joinpath(root, session, "Old_device"), "methods" => RUNNER_METHODS)))
    mark("s1", "started"); mark("s2", "completed_with_errors"); empty!(BROKEN)
    @test go("--skip-crashed", "--dry-run") == 0 && isempty(ran()) && !isfile(joinpath(out, "error.md"))
    @test go("--skip-crashed") == 1 && ran() == ["s3/Old_device"]
    text = read(joinpath(out, "error.md"), String)
    @test count("### ", text) == 1 && occursin("s1/Old_device", text) && occursin("Julia ended in the middle", text)
    @test go("--redo-errors") == 0 && ran() == ["s1/Old_device", "s2/Old_device"]          # the crashed one gets another try
    @test go("--redo-errors") == 0 && isempty(ran())
end

@testset "the results drive is gone for good: the batch ends, with what is known on the screen" begin
    root = make_files(mktempdir(), (joinpath(s, "Old_device", f) for s in ("s1", "s2") for f in OLD)...); out = joinpath(mktempdir(), "out")
    usual = DRIVE_WAIT[]; DRIVE_WAIT[] = (first=0.05, longest=0.1, total=0.3); empty!(CALLS); empty!(BROKEN); push!(BROKEN, "s1/Old_device")
    try
        global when_called = () -> mv(out, out * "_away")
        said = tempname()
        code = open(io -> redirect_stdio(() -> with_logger(() -> main([root, out]), NullLogger()); stdout=io, stderr=io), said, "w")
        @test code == 1 && length(CALLS) == 1 && occursin("The run was ended early", read(said, String)) && occursin("cannot be read any more", read(said, String))
    finally
        global when_called = () -> nothing
        DRIVE_WAIT[] = usual; empty!(BROKEN)
    end
end
