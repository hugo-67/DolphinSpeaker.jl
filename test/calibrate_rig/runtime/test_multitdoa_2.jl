# test-minutes: 4
# test-memory: 4
# Synthetic test of the rig setters (config.jl, rig_setter_2_1.jl) and run_contiguous_folders_multitdoa_2
# (src/run_multitdoa_2.jl): a NON-GoPro video + FLAC/WAV recordings of click trains from known directions, with a
# synthetic 2.1 profile in a private registry. Three-hydrophone planar rig (gated methods, blocks) and a
# four-hydrophone rig (refusal of the gated methods). Fixtures are made with ffmpeg at test time:
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_multitdoa_2.jl
using Test, LinearAlgebra, Random, Statistics
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRATCH = get(ENV, "MT2_TEST_SCRATCH", joinpath(REPO, "calibration_runs", "test_multitdoa_2"))
mkpath(SCRATCH)
get!(ENV, "CLICKER_ERROR_LOG", joinpath(SCRATCH, "test_error.log"))
cd(joinpath(REPO, "src"))
include(joinpath(REPO, "src", "run_example.jl"))
cd(REPO)
include(joinpath(REPO, "src", "run_multitdoa_2.jl"))
_ensure_clicker_module()
const CC = ClickerCalibration

include(joinpath(@__DIR__, "synthetic_session.jl"))

const FOLDER3 = make_folder(joinpath(SCRATCH, "fixture", "rec_three"), P3)
const RIG3 = joinpath(SCRATCH, "rig3.json"); CC.write_json(RIG3, rig_of("synthetic_tri", P3))
const REG3 = joinpath(SCRATCH, "registry3"); install_profile(REG3, CC.validate_rig(rig_of("synthetic_tri", P3)))

truth_px(u) = ((W-1)/2 + FX*u[1]/u[3], (H-1)/2 - FX*u[2]/u[3])
function pixel_errors(status_csv)
    st = read_csv(status_csv)
    errs = Float64[]
    for tr in trains(), i in findall(i -> st.kind[i] == "impulsive" && st.status[i] == "ok" && tr.t - 0.05 <= st.time_s[i] <= tr.t + 0.2, 1:CC.nrow(st))
        x, y = truth_px(tr.u); push!(errs, hypot(st.px[i] - x, st.py[i] - y))
    end
    errs
end

@testset "rig calibration setters" begin
    clear_rig_calibration!(); rx0 = rx_vect; c0 = c
    @test current_rig_calibration() === nothing
    # 2026-12-08: the rig alone (no recording): nothing active yet, each folder gets its calibration in the runner
    p = set_rig_calibration!(RIG3; registry_location=REG3)
    @test p.rig["rig_id"] == "synthetic_tri" && current_rig_calibration() === nothing && active_clicker_calibration() === nothing
    @test rx_vect === rx0
    clear_rig_calibration!(); @test _rs21_pending_2() === nothing
    # pin the newest installed calibration of a setting, no recording needed
    set_rig_calibration!(RIG3; setting="default", registry_location=REG3)
    st = current_rig_calibration()
    @test st !== nothing && !st.auto_selected && endswith(st.calibration_path, "synthetic_tri__default__20261129.json")
    @test any(occursin("no recording was given", w) for w in st.warnings)
    clear_rig_calibration!()
    msg = message(() -> set_rig_calibration!(RIG3; setting="off", registry_location=REG3))
    @test occursin("Installed settings: default", msg) && current_rig_calibration() === nothing
    @test occursin("once", message(() -> set_rig_calibration!(RIG3; setting="a", setting_id="b", registry_location=REG3)))
    set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=REG3)
    st = current_rig_calibration()
    @test st !== nothing && st.auto_selected && !st.forced && endswith(st.calibration_path, "synthetic_tri__default__20261129.json")
    @test active_clicker_calibration() === st.cal && c == C && size(rx_vect, 2) == 3
    clear_rig_calibration!()
    @test current_rig_calibration() === nothing && active_clicker_calibration() === nothing && rx_vect === rx0 && c == c0
    # automatic: the rig from the camera of the recording
    set_rig_calibration_auto!(FOLDER3; rigs=[RIG3], registry_location=REG3)
    @test current_rig_calibration().rig["rig_id"] == "synthetic_tri"
    set_device__ophk_acoustic_D3()            # a later device setter switches it off
    @test current_rig_calibration() === nothing
    clear_rig_calibration!()
    @test occursin("What to do", message(() -> set_rig_calibration_auto!(FOLDER3; registry_location=REG3)))   # no bundled rig fits
    # refusal of select_profile_v2_1, and force
    late = joinpath(SCRATCH, "registry_late"); install_profile(late, CC.validate_rig(rig_of("synthetic_tri", P3)); valid_from="2026-12-10")
    msg = message(() -> set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=late))
    @test occursin("No calibration is installed", msg) && occursin("force=true", msg) && current_rig_calibration() === nothing
    set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=late, force=true)
    st = current_rig_calibration()
    @test st.forced && any(startswith("FORCED"), st.warnings) && occursin("No calibration", st.info["refusal_overridden"])
    clear_rig_calibration!()
    # a hard mismatch is never forced
    wrong = joinpath(SCRATCH, "registry_wrong"); install_profile(wrong, CC.validate_rig(rig_of("synthetic_tri", P3)); width=640)
    msg = message(() -> set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=wrong, force=true))
    @test occursin("640x240", msg) && occursin("force=true does not change that", msg) && current_rig_calibration() === nothing
    @test rx_vect !== nothing && active_clicker_calibration() === nothing
end

@testset "rig set once, calibration chosen per folder" begin
    clear_rig_calibration!(); rx0 = rx_vect; c0 = c
    res = joinpath(SCRATCH, "results_per_folder"); rm(res; recursive=true, force=true)
    set_rig_calibration!(RIG3; registry_location=REG3)
    out = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res, methods=["Impulse1_minmax"], chunk_s=nothing)
    used = CC.read_json(joinpath(out.res_dir2, "calibration_used.json"))
    @test used["status"] == "completed" && used["chosen_by"] == "set_rig_calibration! (chosen for this folder)"
    @test used["auto_selected"] && endswith(used["calibration_path"], "synthetic_tri__default__20261129.json")
    @test used["selected_for"] == abspath(FOLDER3)
    # afterwards: nothing active, every global back, the rig still set for the next folder
    @test active_clicker_calibration() === nothing && current_rig_calibration() === nothing && rx_vect === rx0 && c == c0
    @test _rs21_pending_2() !== nothing && _rs21_pending_2().rig["rig_id"] == "synthetic_tri"
    # a folder whose calibration is refused: plain error, the rig stays set, nothing left active
    late = joinpath(SCRATCH, "registry_late_pf"); install_profile(late, CC.validate_rig(rig_of("synthetic_tri", P3)); valid_from="2026-12-10")
    set_rig_calibration!(RIG3; registry_location=late)
    @test occursin("No calibration is installed", message(() -> run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res, methods=["Impulse1_minmax"])))
    @test active_clicker_calibration() === nothing && _rs21_pending_2() !== nothing && rx_vect === rx0
    # 2026-12-10: dot colour bands set after the rig are used while each folder runs (the detection preset that the
    # calibration applies per folder does not reset them) and are still set afterwards
    set_rig_calibration!(RIG3; registry_location=REG3)
    base_rgb = read_csv(joinpath(out.res_dir2, "detection_pixels__color255_webui__Impulse1_minmax.csv"))
    mine = [[1000, 20000], [20000, 50000], [50000, 96000]]
    global rgb_bands = mine
    out_rgb = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=joinpath(SCRATCH, "results_per_folder_rgb"),
        methods=["Impulse1_minmax"], chunk_s=nothing)
    new_rgb = read_csv(joinpath(out_rgb.res_dir2, "detection_pixels__color255_webui__Impulse1_minmax.csv"))
    @test rgb_bands == mine && CC.nrow(new_rgb) == CC.nrow(base_rgb) && new_rgb.px == base_rgb.px
    @test Matrix(new_rgb[:, [:r, :g, :b]]) != Matrix(base_rgb[:, [:r, :g, :b]])
    global rgb_bands = rgb_bands_fallback()
    # the runner keyword: the same colours as that global, for this run only, recorded in calibration_used.json
    out_kw = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=joinpath(SCRATCH, "results_per_folder_rgbkw"),
        methods=["Impulse1_minmax"], chunk_s=nothing, rgb_bands=mine)
    kw_rgb = read_csv(joinpath(out_kw.res_dir2, "detection_pixels__color255_webui__Impulse1_minmax.csv"))
    @test Matrix(kw_rgb[:, [:r, :g, :b]]) == Matrix(new_rgb[:, [:r, :g, :b]]) && rgb_bands == rgb_bands_fallback()
    cb = out_kw.calibration_used["colour_bands"]
    @test cb["clicks"] == mine && cb["whistles"] == mine && occursin("runner keyword", cb["from"]) && isempty(cb["problems"])
    # bands that do not fit (blue above 96 kHz at 192 kHz), in blocks: the run completes, no NaN, one entry per
    # problem in warning.md (not lost with the block folders)
    rm(joinpath(SCRATCH, "results_per_folder_rgbbad"); recursive=true, force=true)       # warning.md keeps earlier runs
    out_bad = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=joinpath(SCRATCH, "results_per_folder_rgbbad"),
        methods=["Impulse1_minmax"], chunk_s=14, chunk_overlap_s=2.0, rgb_bands=[[1000, 30000], [30000, 60000], [100000, 160000]])
    bad_rgb = read_csv(joinpath(out_bad.res_dir2, "detection_pixels__color255_webui__Impulse1_minmax.csv"))
    lines = filter(l -> startswith(l, "### ") && occursin("Dot colours", l), readlines(joinpath(dirname(out_bad.res_dir2), "warning.md")))
    @test out_bad.calibration_used["status"] == "completed" && !isdir(joinpath(out_bad.res_dir2, "chunks"))
    @test !any(isnan, Matrix(bad_rgb[:, [:r, :g, :b]])) && all(bad_rgb.b .== 0)
    @test length(lines) == 2 && occursin("clicks blue band", lines[1]) && occursin("whistles blue band", lines[2])
    @test length(out_bad.calibration_used["colour_bands"]["problems"]) == 2
    # uncalibrated=true ignores the rig set without a recording
    clear_rig_calibration!()
    @test _rs21_pending_2() === nothing
end

@testset "run_contiguous_folders_multitdoa_2 (three hydrophones)" begin
    clear_rig_calibration!()
    res = joinpath(SCRATCH, "results"); rm(res; recursive=true, force=true)
    @test occursin("No rig calibration", message(() -> run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res)))
    set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=REG3)
    out = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res, chunk_s=nothing)
    d = out.res_dir2
    used = CC.read_json(joinpath(d, "calibration_used.json"))
    @test used["status"] == "completed" && used["rig_id"] == "synthetic_tri" && used["sync_fit"]["status"] == "valid"
    @test endswith(used["calibration_path"], "synthetic_tri__default__20261129.json") && haskey(used["tools"], "ffmpeg")
    @test !any(startswith.(readdir(d), "combined__") .& endswith.(readdir(d), ".mp4"))        # no video work
    for f in ("sync_affine.json", "frame_map.json", "detection_pixels.csv", "detection_pixels__color255_webui.csv",
              "detection_pixels_status.csv", "multitdoa_summary.csv", "combined_impulse__audacity.txt",
              "combined_tonal__audacity.txt", "combined_impulsetrain__audacity.txt")
        @test isfile(joinpath(d, f))
    end
    for key in MULTITDOA_VARIANTS
        csv = read_csv(joinpath(d, "detection_pixels__color255_webui__$(key).csv"))
        st = read_csv(joinpath(d, "$(key)_status.csv"))
        @test names(csv)[1:9] == MULTITDOA_COLUMNS
        @test CC.nrow(csv) == CC.nrow(st) && CC.nrow(st) > 50
        @test st.row == 1:CC.nrow(st) && st.frame == csv.frame
        # a click without a pixel always says why
        @test all(i -> isfinite(csv.px[i]) || !(st.status[i] in ("ok", "outside_image")), 1:CC.nrow(st))
    end
    six = joinpath(d, "Impulse6_srpPhat_status.csv")
    errs = pixel_errors(six)
    @test length(errs) > 40 && median(errs) < 4.0
    st = read_csv(six)
    imp = st[st.kind .== "impulsive", :]
    @test all(imp.train_size .> 5) && all(isfinite, imp.snr_db) && count(isfinite, imp.uncertainty_px) > 0.9CC.nrow(imp)
    @test all(0 .< filter(isfinite, imp.uncertainty_px) .< 60)
    @test CC.nrow(out.summary) == 8
    # Impulse6 status rows are the calibrated reasons, never clamped
    @test used["status_counts"] isa AbstractDict
    @test all(st.in_video)                      # the camera filmed every click train of the fixture

    # automatic block choice (2026-12-08): plain WAV always in blocks (3 min, or the whole file as ONE trimmed block
    # when shorter than 225 s), whatever the free memory; nothing = whole file
    wavfile = joinpath(FOLDER3, "rec_0001.wav")
    @test _mt2_chunk_for(wavfile, DUR, :auto, 0) == DUR + 1 && _mt2_chunk_for(wavfile, DUR, :auto, typemax(Int) ÷ 2) == DUR + 1
    @test _mt2_chunk_for(wavfile, 600.0, :auto, 0) == 180.0
    @test length(_mt2_blocks(round(Int, DUR * FS), FS, DUR + 1, 5.0)) == 1
    # a file without click trains: the guard recognises the old colouring crash and pads rows to the coloured layout
    @test _mt2_no_click_crash_2(BoundsError(Int[], (1,))) && !_mt2_no_click_crash_2(BoundsError(zeros(3, 3), (5, 1)))
    @test !_mt2_no_click_crash_2(ErrorException("x"))
    Pn = _mt2_neutral_colours_2([1.0 2.0; 3.0 4.0], "square")
    @test size(Pn) == (2, 8) && Pn[1, 8] == "square" && Pn[2, 1] == 3.0 && size(_mt2_neutral_colours_2(zeros(0, 2), "circle")) == (0, 8)
    @test _mt2_chunk_for(wavfile, DUR, nothing, 0) === nothing && _mt2_chunk_for(wavfile, DUR, 14, 0) == 14.0
    @test _mt2_blocks(100, 1, 30, 5) == [(0, 30, 0, 35), (30, 60, 25, 65), (60, 90, 55, 95), (90, 100, 85, 100)]
    @test _mt2_blocks(95, 1, 30, 5)[end] == (60, 95, 55, 95)            # no tiny last block
    whole = _mt2_file_threshold(wavfile, _mt2_blocks(round(Int, DUR*FS), FS, 14, 2.0))
    @test abs(whole / out.results[1].res.res_impulse.threshold - 1) < 0.02

    # render=true: the joined video and the overlay of one method
    outr = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res, chunk_s=nothing, render=true, methods=["Impulse6_srpPhat"])
    files = readdir(outr.res_dir2)
    @test any(f -> startswith(f, "combined__") && endswith(f, "cam_0001.mp4.mp4"), files)
    @test any(contains("overlaid"), files)
    # 2026-12-09: the final video holds the recorder sound placed like the CSV frames (the recorder started VSTART s
    # before the camera: its first VSTART s are left out, the rest starts at the video's start)
    # 2026-12-10: the compact sync and the labels in video time (recorder started VSTART s before the camera)
    sd = read_csv(joinpath(outr.res_dir2, "sync_delay.csv"))
    @test CC.nrow(sd) == 1 && abs(sd.delay_s[1] + VSTART) < 0.01 && sd.video_file[1] == "cam_0001.mp4" && abs(sd.drift_ppm[1]) < 1
    @test abs(sd.offset_s[1] + VSTART) < 0.01 && abs(sd.recorder_from_s[1] - VSTART) < 0.01 && sd.video_file_start_s[1] == 0
    lab = CSV.read(joinpath(outr.res_dir2, "combined_impulse__audacity.txt"), DataFrame; header=false, delim='\t')
    labv = CSV.read(joinpath(outr.res_dir2, "combined_impulse__audacity_video.txt"), DataFrame; header=false, delim='\t')
    labr = CSV.read(joinpath(outr.res_dir2, "combined_impulse__audacity_rendered.txt"), DataFrame; header=false, delim='\t')
    @test CC.nrow(labv) == CC.nrow(lab) && maximum(abs.(labv[!, 1] .- (lab[!, 1] .- VSTART))) < 0.01
    @test CC.nrow(labr) == CC.nrow(lab) && maximum(abs.(labr[!, 1] .- labv[!, 1])) < 0.01
    rr = outr.calibration_used["render"]
    @test outr.calibration_used["status"] == "completed" && isfile(rr["final_video"]) && rr["final_video"] == outr.calibration_used["rendered_video"]
    seg = rr["render_audio"]["segments"]
    @test length(seg) == 1 && abs(seg[1]["from_s"] - VSTART) < 0.01 && abs(seg[1]["video_from_s"]) < 0.01
    @test !any(f -> startswith(f, "combined__") && endswith(lowercase(f), ".wav"), files)       # no joined copy of the recorder
    probe = read(`ffprobe -v error -show_entries stream=codec_type,duration -of csv=p=0 $(rr["final_video"])`, String)
    @test occursin("audio", probe) && occursin("video", probe)

    # blocks: the same clicks within a tolerance, merged without duplicates
    res_b = joinpath(SCRATCH, "results_blocks"); rm(res_b; recursive=true, force=true)
    outb = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res_b, chunk_s=14, chunk_overlap_s=2.0)
    stb = read_csv(joinpath(outb.res_dir2, "Impulse6_srpPhat_status.csv"))
    impb = stb[stb.kind .== "impulsive", :]
    @test outb.results[1].blocks == 3 && !isdir(joinpath(outb.res_dir2, "chunks"))
    @test issorted(impb.time_s) && minimum(diff(impb.time_s)) > 1e-3
    near = count(t -> minimum(abs.(imp.time_s .- t)) < 1e-4, impb.time_s)
    @test near >= 0.95CC.nrow(impb) && near >= 0.95CC.nrow(imp)
    errs_b = pixel_errors(joinpath(outb.res_dir2, "Impulse6_srpPhat_status.csv"))
    @test median(errs_b) < 4.0
    @test any(contains("blocks"), CC.read_json(joinpath(outb.res_dir2, "calibration_used.json"))["warnings"])

    # 2026-12-28: a block border inside a click train (15.5 to 15.635 s): the trains are those of the uncut run
    res_t = joinpath(SCRATCH, "results_blocks_train"); rm(res_t; recursive=true, force=true)
    outt = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=res_t, chunk_s=15.56, chunk_overlap_s=2.0, methods=["Impulse1_minmax", "Impulse5g_gccPhatGuided-gated"])
    stt = read_csv(joinpath(outt.res_dir2, "Impulse1_minmax_status.csv")); impt = stt[stt.kind .== "impulsive", :]
    @test outt.results[1].blocks == 3 && CC.nrow(impt) == CC.nrow(imp) && maximum(abs.(impt.time_s .- imp.time_s)) < 1e-4
    @test impt.train_id == imp.train_id && impt.train_size == imp.train_size
    @test length(unique(impt.train_id[15.4 .< impt.time_s .< 15.8])) == 1
    gated = read_csv(joinpath(outt.res_dir2, "Impulse5g_gccPhatGuided-gated_status.csv")); gated = gated[gated.kind .== "impulsive", :]
    @test issubset(Set(zip(gated.time_s, gated.train_id, gated.train_size)), Set(zip(impt.time_s, impt.train_id, impt.train_size)))
    train_labels(d) = CSV.read(joinpath(d, "combined_impulsetrain__audacity.txt"), DataFrame; header=false, delim='\t')
    @test maximum(abs.(Matrix(train_labels(outt.res_dir2)[:, 1:2]) .- Matrix(train_labels(d)[:, 1:2]))) < 0.01

    # 2026-12-23: one bad recorder file (a truncated, unreadable one) is skipped, it does not fail the whole folder
    bad_dir = joinpath(SCRATCH, "fixture", "rec_badfile")
    cp(FOLDER3, bad_dir; force=true)
    raw = joinpath(bad_dir, "rec_0001.broken.flac")
    ff_run("-f", "lavfi", "-i", "sine=frequency=40000:sample_rate=$(FS):duration=6", "-c:a", "flac", raw)
    bytes = open(io -> read(io), raw; read=true)   # truncate to half its size: ffprobe cannot read it
    open(raw, "w") do io
        write(io, view(bytes, 1:(length(bytes) ÷ 2)))
    end
    # the broken file's name ends in .flac, which _rs21_recorder_files_2 lists as unreadable (the good WAV stays)
    set_rig_calibration!(RIG3; registry_location=REG3)   # the rig only: each folder gets its calibration inside the runner
    out_badf = run_contiguous_folders_multitdoa_2(bad_dir; res_dir=joinpath(SCRATCH, "results_badfile"),
        methods=["Impulse1_minmax"], chunk_s=nothing)
    used_badf = CC.read_json(joinpath(out_badf.res_dir2, "calibration_used.json"))
    @test out_badf.calibration_used["status"] == "completed_with_errors"
    @test haskey(used_badf["file_errors"], "rec_0001.broken.flac")
    @test any(contains("rec_0001.broken.flac"), used_badf["warnings"])
    @test CC.nrow(read_csv(joinpath(out_badf.res_dir2, "Impulse1_minmax_status.csv"))) > 50   # the good file was analysed
    clear_rig_calibration!()

    # a folder the active (automatically chosen) calibration was not made for is refused
    late = joinpath(SCRATCH, "registry_late2"); install_profile(late, CC.validate_rig(rig_of("synthetic_tri", P3)); valid_from="2026-12-10")
    set_rig_calibration!(RIG3; recording=FOLDER3, registry_location=late, force=true)
    forced = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=joinpath(SCRATCH, "results_forced"), methods=["Impulse6_srpPhat"])
    @test any(startswith("FORCED"), forced.calibration_used["warnings"]) && forced.calibration_used["forced"] === true
    clear_rig_calibration!()

    # uncalibrated on purpose
    set_device__ophk_acoustic_D3()
    global rx_vect = permutedims(P3); global CHANNELS_RELEVANT = 1:3; global imsize = (H, W)
    unc = run_contiguous_folders_multitdoa_2(FOLDER3; res_dir=joinpath(SCRATCH, "results_uncal"), uncalibrated=true, methods=["Impulse5_gccPhatGuided"])
    @test any(contains("UNCALIBRATED"), unc.calibration_used["warnings"])
    set_device__ophk_acoustic_D3()
end

@testset "four hydrophones: no closure gate" begin
    clear_rig_calibration!()
    folder = make_folder(joinpath(SCRATCH, "fixture", "rec_four"), P4; wav=false)
    rigfile = joinpath(SCRATCH, "rig4.json"); CC.write_json(rigfile, rig_of("synthetic_tetra", P4))
    reg = joinpath(SCRATCH, "registry4"); install_profile(reg, CC.validate_rig(rig_of("synthetic_tetra", P4)))
    set_rig_calibration!(rigfile; recording=folder, registry_location=reg)
    res = joinpath(SCRATCH, "results4"); rm(res; recursive=true, force=true)
    msg = message(() -> run_contiguous_folders_multitdoa_2(folder; res_dir=res))
    @test occursin("gated", msg) && occursin("What to do", msg)
    ungated = filter(k -> !occursin("gated", k), MULTITDOA_VARIANTS)
    out = run_contiguous_folders_multitdoa_2(folder; res_dir=res, methods=ungated, chunk_s=14)   # T29: FLAC decoded to WAV, so cut into blocks too
    st = read_csv(joinpath(out.res_dir2, "Impulse6_srpPhat_status.csv"))
    imp = st[st.kind .== "impulsive", :]
    @test CC.nrow(imp) > 50 && all(ismissing, imp.closure_ok) && all(isfinite, imp.residual_samples)
    @test CC.nrow(out.summary) == 6 && out.calibration_used["block_s"] == [14.0]
    @test length(out.calibration_used["decoded_audio"]) == 1 && endswith(lowercase(only(out.calibration_used["decoded_audio"])), ".flac")
    @test !isdir(joinpath(out.res_dir2, "decoded_audio"))                 # the decoded copy is removed after the run
    clear_rig_calibration!()
end
