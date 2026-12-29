# test-memory: 4
# Synthetic end-to-end test of the generic calibrated runtime (T23): run_contiguous_folders_calibrated_2_1 on a
# NON-GoPro video + a 4-channel FLAC from a NON-PLANAR array, with a synthetic schema-2.1 profile installed in a
# private registry. The recording holds dolphin-like click TRAINS (the main pipeline's impulse-train detector)
# from known directions, two of them behind the camera. Checks: profile selection by rig + camera + setting + date,
# calibration_used.json, pixels at the projected truth, reasons (behind_camera) instead of "nonfinite", validity
# summary, globals restored. Fixtures are generated with ffmpeg at test time (never /tmp):
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_runtime_2_1.jl
using Test, LinearAlgebra, Random, Statistics
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRATCH = get(ENV, "RT21_TEST_SCRATCH", joinpath(REPO, "calibration_runs", "test_runtime_2_1"))
mkpath(SCRATCH)
get!(ENV, "CLICKER_ERROR_LOG", joinpath(SCRATCH, "test_error.log"))
cd(joinpath(REPO, "src")) do
    include(joinpath(pwd(), "run_example.jl"))
end
include(joinpath(REPO, "src", "run_example_2.jl"))
_ensure_clicker_module()
const CC = ClickerCalibration

const FS = 192000; const C = 1500.0; const DUR = 36.0; const FPS = 10
const VSTART = 2.0; const VDUR = 32.0; const OFFSET = -VSTART           # t_video = t_rec + OFFSET
const W = 320; const H = 240; const FX = 200.0
const P4 = [0.0 0.0 0.0; 0.5 0.0 0.0; 0.0 0.5 0.0; 0.05 0.1 0.45]

ff_run(args...) = run(pipeline(Cmd(["ffmpeg", "-v", "error", "-nostdin", "-y", args...]); stdout=devnull))

rig4() = Dict{String,Any}("schema_version"=>"calibrate_rig/rig/1", "rig_id"=>"synthetic_tetra", "label"=>"synthetic 4-sensor rig",
    "camera"=>Dict("name"=>"TestCam", "match"=>Dict("make"=>"TestMaker"),
        "settings"=>[Dict("id"=>"default", "label"=>"default", "match"=>Dict("width"=>W, "height"=>H))]),
    "array"=>Dict("array_id"=>"tetra_0p5", "sensors"=>[Dict("id"=>"s$i", "position_m"=>P4[i, :], "recorder_channel"=>i) for i in 1:4],
        "reference"=>"s1", "recorder"=>Dict("name"=>"synthetic", "n_channels"=>4, "sample_rate_hz"=>FS)),
    "source"=>Dict("kind"=>"clicker"), "sync"=>Dict("method"=>"camera_audio"), "sound_speed_m_s"=>C,
    "frames"=>Dict("array"=>"x_right_y_up_z_forward", "camera"=>"x_right_y_up_z_forward"))

"""Click trains: start time, unit direction (array frame = camera frame here), 10 clicks 15 ms apart."""
function trains()
    rng = MersenneTwister(5); out = NamedTuple[]
    for (k, t) in enumerate(3.0:2.5:31.0)
        behind = k in (4, 9)
        az = deg2rad(behind ? 180 + (-20 + 40rand(rng)) : (-30 + 60rand(rng))); el = deg2rad(-20 + 40rand(rng))
        push!(out, (t=t, u=[cos(el)*sin(az), sin(el), cos(el)*cos(az)], behind=behind))
    end
    out
end

function make_folder(dir)
    rm(dir; recursive=true, force=true); mkpath(dir)
    n = round(Int, DUR*FS); rng = MersenneTwister(13)
    amb = randn(rng, n); a = 0.0
    for i in eachindex(amb); a = 0.995a + 0.005amb[i]; amb[i] = a; end
    amb .*= 0.02/std(amb)
    X = zeros(Float32, n, 4)
    for j in 1:4, i in 1:n; X[i, j] = (j == 1 ? amb[i] : 0.0) + 0.001randn(rng); end
    σ = 0.03e-3; f0 = 40000.0
    for tr in trains(), k in 0:9
        tc = tr.t + 0.015k
        for j in 1:4
            t0 = tc - dot(P4[j, :] - P4[1, :], tr.u)/C
            lo = max(1, floor(Int, (t0 - 2e-4)*FS)); hi = min(n, ceil(Int, (t0 + 2e-4)*FS))
            for s in lo:hi; τ = (s - 1)/FS - t0; X[s, j] += Float32(0.5exp(-(τ/σ)^2)*sin(2π*f0*τ)); end
        end
    end
    raw = joinpath(dir, "rec.f32"); write(raw, permutedims(X))
    ff_run("-f", "f32le", "-ar", string(FS), "-ac", "4", "-i", raw, "-c:a", "flac", "-sample_fmt", "s32", joinpath(dir, "rec_0001.flac"))
    cam = joinpath(dir, "cam.f32"); a0 = round(Int, VSTART*FS)
    write(cam, X[a0+1:a0+round(Int, VDUR*FS), 1])
    ff_run("-f", "lavfi", "-i", "testsrc=size=$(W)x$(H):rate=$FPS:duration=$VDUR", "-f", "f32le", "-ar", string(FS), "-ac", "1", "-i", cam,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest",
        "-movflags", "use_metadata_tags", "-metadata", "make=TestMaker", "-metadata", "model=X1",
        "-metadata", "creation_time=2026-11-29T10:00:00Z", joinpath(dir, "cam_0001.mp4"))
    rm(raw); rm(cam)
    dir
end

function install_profile(regdir, rig)
    mkpath(regdir)
    ident = Dict{String,Any}("source"=>"container", "name"=>"TestCam", "gpmf"=>nothing,
        "container"=>Dict{String,Any}("make"=>"TestMaker", "model"=>"X1", "serial"=>nothing, "width"=>W, "height"=>H, "fps"=>FPS, "codec"=>"h264"))
    lens = Dict{String,Any}("family"=>"brown_conrady", "params"=>Dict{String,Any}("fx"=>FX, "fy"=>FX, "cx"=>(W-1)/2, "cy"=>(H-1)/2,
        "k1"=>0.0, "k2"=>0.0, "k3"=>0.0, "p1"=>0.0, "p2"=>0.0), "source"=>"synthetic")
    file = joinpath(regdir, "synthetic_tetra__default__20261129.json")
    CC.write_calibration_v2_1(file; rig=rig, setting_id="default", rotation=Matrix{Float64}(I, 3, 3), lens=lens, width=W, height=H,
        sound_speed_m_s=C, model_ladder_choice="M1", metrics=Dict{String,Any}(), provenance=Dict{String,Any}("note"=>"synthetic T23 test"),
        camera_identity=ident, sample_rate_hz=Float64(FS), valid_from="2026-01-01")
    CC.write_json(joinpath(regdir, "registry_v2_1.json"), Dict("schema_version"=>"clicker-profile-registry/2.1", "profiles"=>[
        Dict("rig_id"=>"synthetic_tetra", "setting_id"=>"default", "camera_key"=>nothing, "setting_match"=>Dict("width"=>W, "height"=>H),
             "valid_from"=>"2026-01-01", "valid_until"=>nothing, "file"=>basename(file), "sha256"=>CC.sha256_file(file),
             "status"=>"fitted", "reasons"=>String[], "note"=>"synthetic", "source"=>"test", "installed"=>"2026-11-29T00:00:00")]))
    file
end

@testset "generic calibrated runtime 2.1 (synthetic, 4 sensors, non-GoPro)" begin
    folder = make_folder(joinpath(SCRATCH, "fixture", "rec_synthetic"))
    rig = rig4(); rigfile = joinpath(SCRATCH, "rig.json"); CC.write_json(rigfile, rig)
    regdir = joinpath(SCRATCH, "registry"); install_profile(regdir, CC.validate_rig(rig))
    res = joinpath(SCRATCH, "results"); rm(res; recursive=true, force=true)
    rx_before = rx_vect; c_before = c
    out = withenv("CLICKER_REGISTRY_V2"=>regdir) do
        run_contiguous_folders_calibrated_2_1(folder, rigfile; res_dir=res, flag_overlayvideo=false)
    end
    @test rx_vect === rx_before && c == c_before && active_clicker_calibration() === nothing     # globals restored

    used = CC.read_json(joinpath(res, "rec_synthetic", "calibration_used.json"))
    @test used["status"] == "completed" && used["rig_id"] == "synthetic_tetra" && used["setting_id"] == "default"
    @test endswith(used["calibration_path"], "synthetic_tetra__default__20261129.json")
    @test used["profile_selection"]["rig_id"] == "synthetic_tetra"
    @test used["preset"]["relevant_channels"] == [1, 2, 3, 4] && used["preset"]["ref_channel"] == 1
    @test haskey(used["tools"], "ffmpeg") && used["tools"]["ffmpeg"]["version"] != "unknown"
    @test used["rows_without_logged_reason"] == 0
    # the generic sync was fitted (FLAC + non-GoPro video), not the silent constant-delay fallback
    @test used["sync_fit"]["status"] == "valid" && used["sync_fit"]["method"] == "camera_audio"
    @test abs(used["sync_fit"]["offset_s"] - OFFSET) < 2e-3
    sj = CC.read_json(joinpath(res, "rec_synthetic", "sync_affine.json"))
    @test sj["status"] == "valid" && sj["path_used"] == "generic (pg_sync_session)" && length(sj["video_timeline"]["files"]) == 1

    dp = CC.CSV.read(joinpath(out.res_dir2, "detection_pixels.csv"), CC.DataFrame)
    st = CC.CSV.read(joinpath(out.res_dir2, "detection_pixels_status.csv"), CC.DataFrame)
    t6 = CC.CSV.read(joinpath(out.res_dir2, "detection_pixels_status_t6.csv"), CC.DataFrame)
    @test CC.nrow(dp) == CC.nrow(st) == CC.nrow(t6) && CC.nrow(dp) > 0
    # statuses: the same as T6 for finite pixels; a named reason instead of "nonfinite" otherwise
    for i in 1:CC.nrow(st)
        t6.status[i] == "nonfinite" ? (@test !(st.status[i] in ("ok", "outside_image", "nonfinite"))) : (@test st.status[i] == t6.status[i])
    end
    imp = st.kind .== "impulsive"
    @test count(==("behind_camera"), st.status[imp]) > 0
    # impulse-train pixels at the projected truth direction (identity rotation, pinhole, y down)
    errs = Float64[]
    for tr in trains(), i in findall(imp .& (st.status .== "ok"))
        t_rec = dp.frame[i]/FPS - OFFSET
        tr.t - 0.2 <= t_rec <= tr.t + 0.35 || continue
        tr.behind && (@test false; continue)
        push!(errs, hypot(dp.px[i] - ((W-1)/2 + FX*tr.u[1]/tr.u[3]), dp.py[i] - ((H-1)/2 - FX*tr.u[2]/tr.u[3])))
    end
    @test length(errs) > 20
    @test median(errs) < 3.0
    @test isfile(joinpath(out.res_dir2, "validity_summary.csv"))

    # refusal: a registry with no matching profile is written to calibration_used.json in plain language
    empty = joinpath(SCRATCH, "registry_empty"); mkpath(empty)
    CC.write_json(joinpath(empty, "registry_v2_1.json"), Dict("schema_version"=>"clicker-profile-registry/2.1", "profiles"=>Any[]))
    res2 = joinpath(SCRATCH, "results_refused"); rm(res2; recursive=true, force=true)
    @test_throws ErrorException withenv(() -> run_contiguous_folders_calibrated_2_1(folder, rigfile; res_dir=res2, flag_overlayvideo=false),
        "CLICKER_REGISTRY_V2"=>empty)
    u2 = CC.read_json(joinpath(res2, "rec_synthetic", "calibration_used.json"))
    @test u2["status"] == "refused" && occursin("What to do", u2["message"])
    @test rx_vect === rx_before && active_clicker_calibration() === nothing
    # a missing ffmpeg is a plain refusal before any work (never a silent constant-delay fallback)
    res3 = joinpath(SCRATCH, "results_noffmpeg"); rm(res3; recursive=true, force=true)
    @test_throws ErrorException withenv(() -> run_contiguous_folders_calibrated_2_1(folder, rigfile; res_dir=res3, flag_overlayvideo=false),
        "CLICKER_REGISTRY_V2"=>regdir, "FFMPEG"=>joinpath(SCRATCH, "no_such_ffmpeg"))
    u3 = CC.read_json(joinpath(res3, "rec_synthetic", "calibration_used.json"))
    @test u3["status"] == "refused" && occursin("FFMPEG", u3["message"])
end
