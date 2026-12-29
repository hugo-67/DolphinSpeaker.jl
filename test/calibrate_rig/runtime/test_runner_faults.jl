# test-minutes: 2
# test-memory: 4
# What the runner does when a part of a recording fails (src/run_multitdoa_2.jl, src/problem_log.jl): the part is skipped
# and written to error.md, the rest is made. Parts of the runner are replaced by functions that fail.
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_runner_faults.jl
using Test
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRATCH = mktempdir()
ENV["CLICKER_PYTHON"] = ENV["CLICKER_V2_PYTHON"] = joinpath(SCRATCH, "no_python")      # a normal run needs none
cd(joinpath(REPO, "src"))
include(joinpath(REPO, "src", "run_example.jl"))
cd(REPO)
include(joinpath(REPO, "src", "run_multitdoa_2.jl"))
_ensure_clicker_module()
const CC = ClickerCalibration
include(joinpath(@__DIR__, "synthetic_session.jl"))

@testset "what fails is skipped and logged, the rest is made (2026-12-29)" begin
    folder = make_folder(joinpath(SCRATCH, "rec_faults"), P3); whole = joinpath(folder, "rec_0001.wav")      # in two files
    parts = [joinpath(folder, "part_000$k.wav") for k in 1:2]
    ff_run("-i", whole, "-t", "18", "-c", "copy", parts[1]); ff_run("-ss", "18", "-i", whole, "-c", "copy", parts[2]); rm(whole)
    rig3 = joinpath(SCRATCH, "rig3.json"); CC.write_json(rig3, rig_of("synthetic_tri", P3))
    registry = joinpath(SCRATCH, "registry3"); install_profile(registry, CC.validate_rig(rig_of("synthetic_tri", P3)))
    go(res; fresh=true, kw...) = (fresh && rm(res; recursive=true, force=true); set_rig_calibration!(rig3; registry_location=registry);
        run_contiguous_folders_multitdoa_2(folder; res_dir=res, methods=["Impulse1_minmax"], chunk_s=nothing, kw...))
    log_of(res, file) = (p = joinpath(res, file); isfile(p) ? read(p, String) : "")
    function replace_with(name, f; mod=Main)
        old = getfield(mod, name)
        foreach(Base.delete_method, [collect(methods(old)); collect(methods(Core.kwcall, Tuple{Any,typeof(old),Vararg}))])
        Core.eval(mod, :($name(args...; kwargs...) = $f(args...; kwargs...)))
    end

    res = joinpath(SCRATCH, "faults_none")
    @test go(res).calibration_used["status"] == "completed" && !isfile(joinpath(res, "error.md")) && filesize(joinpath(res, basename(folder), "validity_summary.png")) > 10_000
    routine = filter(startswith("### "), split(log_of(res, "warning.md"), '\n'))
    @test all(l -> occursin(r"profile|calibration|lens", l), routine)                 # only about the made-up calibration

    # click trains with the project's Python; a recording without clicks has 0 trains and that is no error
    python = withenv(default_python, "CLICKER_PYTHON" => nothing)
    if python_lacks(python) === nothing
        res = joinpath(SCRATCH, "click_trains"); out = go(res; click_trains=true, clicktrain_python=python, clicktrain_params=(inputs=(min_detections=50,),))
        made = out.calibration_used["click_trains"]; dir = joinpath(out.res_dir2, "clicktrains")
        @test out.calibration_used["status"] == "completed" && made["trains"] > 0 && made["clicks_in_trains"] > 50 && !isfile(joinpath(res, "error.md"))
        labels = read(joinpath(dir, "impulses_relabeled__audacity.txt")); cp(dir, joinpath(out.res_dir2, "again"))
        wrapped = Sys.iswindows() ? python : python_without_carriage_returns(python, SCRATCH)      # as on Windows: the same labels
        run_clicktrains_2(joinpath(out.res_dir2, "again", "params.toml"); python=wrapped)
        @test read(joinpath(out.res_dir2, "again", "impulses_relabeled__audacity.txt")) == labels
        few = @test_logs (:warn, r"fewer than 200 clicks") match_mode=:any clicktrains_for_results_2(out.res_dir2, parts, [0.0, 18.0]; python)
        @test few["trains"] == 0 && !any(endswith("raven.txt"), readdir(dir)) && few["detections"] > 100 && !isfile(joinpath(dir, "impulses_relabeled__audacity.txt"))
        quiet = mkpath(joinpath(SCRATCH, "quiet"))
        made = clicktrains_for_results_2(quiet, parts, [0.0, 18.0]; python)
        @test made["trains"] == 0 && isfile(made["features_csv"]) && filesize(joinpath(quiet, "clicktrains", "clicktrains__audacity.txt")) == 0
    else
        @test_skip "Python with numpy, pandas, numba and tabulate (uv sync)"
    end

    # a sound file that was not filmed: a warning, nothing is missing
    late = joinpath(folder, "part_0003.wav"); ff_run("-f", "lavfi", "-i", "anoisesrc=r=$FS:d=6:a=0.05", "-ac", "3", "-c:a", "pcm_s24le", late)
    res = joinpath(SCRATCH, "not_filmed")
    @test go(res).calibration_used["status"] == "completed" && !isfile(joinpath(res, "error.md")) && occursin("part_0003.wav was not filmed", log_of(res, "warning.md"))
    rm(late)

    # a camera that heard something else: clicks and tones are saved without the video
    with_sync = read_csv(joinpath(SCRATCH, "faults_none", basename(folder), "Impulse1_minmax_status.csv"))
    video = joinpath(folder, "cam_0001.mp4"); kept = joinpath(SCRATCH, "kept.mp4"); mv(video, kept)
    ff_run("-i", kept, "-f", "lavfi", "-i", "anoisesrc=r=48000:a=0.05", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", "-movflags", "use_metadata_tags", "-map_metadata", "0", video)
    res = joinpath(SCRATCH, "no_sync"); cp(joinpath(SCRATCH, "faults_none"), res)                     # over an earlier, complete result
    write(joinpath(res, basename(folder), "overlay_x_DYnormalized-audio.mp4"), "old"); used = go(res; fresh=false, render=true).calibration_used; text = log_of(res, "error.md")
    @test used["status"] == "completed_with_errors" && sort(collect(keys(used["file_errors"]))) == ["part_0001.wav", "part_0002.wav"]
    @test count("### ", text) == 1 && occursin("The clicks and tones are in no_sync", text) && occursin("match in only", text)
    dir = joinpath(res, basename(folder)); alone = joinpath(dir, "no_sync"); st = read_csv(joinpath(alone, "Impulse1_minmax_status.csv"))
    clicks(t) = t[t.kind .== "impulsive", :]
    @test names(st) == names(with_sync) && all(c -> all(ismissing, st[!, c]), ["frame", "t_video_s", "in_video", "chapter", "frame_pts_s"])
    @test isapprox(clicks(st).time_s, clicks(with_sync).time_s; atol=1e-3) && isequal(clicks(st).px, clicks(with_sync).px)     # time and direction as with the video
    @test isfile(joinpath(alone, "combined_impulse__audacity.txt")) && !any(n -> occursin("webui", n) || occursin("video", n) || occursin("detection_pixels", n), readdir(alone))
    @test sort(readdir(dir)) == ["calibration_used.json", "no_sync", "rig.json", "sync_affine.json"]                       # nothing that looks like a full result
    mv(kept, video; force=true)
    @test go(joinpath(SCRATCH, "no_sync")).calibration_used["status"] == "completed" && !isdir(alone)

    calls = Ref(0)                                                                    # the second sound file fails, and three extra steps
    replace_with(:_mt2_trains, (_, clicks) -> (calls[] += 1) == 2 ? error("odd sound") : (zeros(Int, length(clicks)), zeros(Int, length(clicks))))
    replace_with(:_mt2_render_2, (args...; kwargs...) -> error("no video today"))
    replace_with(:plot_validity_summary, (args...; kwargs...) -> error("no plot today"); mod=CC)
    replace_with(:clicktrains_for_results_2, (args...; kwargs...) -> error("no trains today"))
    res = joinpath(SCRATCH, "faults_all")
    out = Base.invokelatest(go, res; render=true, click_trains=true); used = out.calibration_used; text = log_of(res, "error.md")
    @test used["status"] == "completed_with_errors" && used["render_error"] == "no video today" && used["summary_plot_error"] == "no plot today" && used["click_trains_error"] == "no trains today"
    @test used["file_errors"] == Dict("part_0002.wav" => "odd sound") && CC.nrow(read_csv(joinpath(out.res_dir2, "Impulse1_minmax_status.csv"))) > 50
    @test [m[1] for m in eachmatch(r"### \d\. Skipped: ([^\n]*)", text)] == ["this sound file", "the summary plot", "the click trains", "the rendered video"]
    @test all(part -> occursin(part, text), ("odd sound", "part_0002.wav`", "no trains today", "no video today")) && filter(startswith("### "), split(log_of(res, "warning.md"), '\n')) == routine

    replace_with(:_mt2_trains, (args...) -> throw(InterruptException()))              # Ctrl-C ends it
    res = joinpath(SCRATCH, "faults_stop")
    err = try Base.invokelatest(go, res) catch err; err end
    @test root_error(err) isa InterruptException && !isfile(joinpath(res, "error.md"))
    clear_rig_calibration!()
end
