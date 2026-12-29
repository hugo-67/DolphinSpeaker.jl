# test-group: data
# test-memory: 16
# Data-dependent end-to-end equivalence (T23): the generic runtime on the D3 path (rig preset A, auto selection)
# reproduces the D3 runner (run_contiguous_folders_calibrated, A auto) on the Tutti 2026-11-13 A folder:
# same detections, and while the camera filmed the same frames, pixels (≤ 1e-9 px) and T6 status, and a reason wherever
# T6 said "nonfinite". The reference of 2026-11-28 is kept on purpose: an independent older result. Two things changed
# since then by intention: sounds outside the filmed time have the status "not_filmed" and no pixel (the reference gave
# them a frame outside the video or a pixel), and the dot colours (2026-12-10), which are not compared.
# Skips when the data or the reference outputs are absent. Heavy (~5-7 min, the whole detection pipeline).
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_tutti_equivalence.jl [--overlay]
# Output: a temporary folder, or $DOLPHIN_TEST_OUTPUT/t23_tutti (large: the combined chapter video).
using Test
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(REPO, "test", "helpers.jl"))
const CALF = calf_root()
const FOLDER = joinpath(CALF, "upload", "Single_dolphin_target", "13_11_2026_Tutti", "A")
const REF = joinpath(CALF, "upload", "results", "calibrated_v2_rollout_20261128", "tutti_20261113", "A_auto", "A")
# large (~3 GB); never beside the recordings
const OUT = get(ENV, "DOLPHIN_TEST_OUTPUT", "") == "" ? mktempdir() : joinpath(ENV["DOLPHIN_TEST_OUTPUT"], "t23_tutti")
# the tools the reference run used (the D3 runner defaults); FFmpeg versions can decode camera AAC differently
isfile("/usr/bin/ffmpeg") && !haskey(ENV, "FFMPEG") && (ENV["FFMPEG"] = "/usr/bin/ffmpeg")
isfile("/usr/bin/ffprobe") && !haskey(ENV, "FFPROBE") && (ENV["FFPROBE"] = "/usr/bin/ffprobe")

const HAVE = isdir(FOLDER) && isfile(joinpath(REF, "detection_pixels.csv"))
if HAVE   # load at top level, so the test body runs in the world that has the pipeline's methods
    cd(joinpath(REPO, "src")) do
        include(joinpath(pwd(), "run_example.jl"))
    end
    include(joinpath(REPO, "src", "run_example_2.jl"))
    _ensure_clicker_module()
end

@testset "Tutti A: generic 2.1 runtime == D3 runner" begin
    if !HAVE
        @test_skip "Tutti A data or reference outputs absent"
    else
        CC = ClickerCalibration
        mkpath(OUT)
        t0 = time()
        out = run_contiguous_folders_calibrated_2_1(FOLDER, CC.rig_preset_path("A"); res_dir=OUT, c_m_s=1530.0,
            flag_overlayvideo="--overlay" in ARGS)
        @info "generic runtime finished" elapsed_s=time()-t0
        mine = out.res_dir2
        used = CC.read_json(joinpath(mine, "calibration_used.json")); ref_used = CC.read_json(joinpath(REF, "calibration_used.json"))
        @test used["status"] == "completed"
        @test basename(used["calibration_path"]) == basename(ref_used["calibration_path"])
        @test used["profile_sha256"] == ref_used["profile_sha256"]
        s = CC.read_json(joinpath(mine, "sync_affine.json")); rs = CC.read_json(joinpath(REF, "sync_affine.json"))
        @test s["offset_s"] == rs["offset_s"] && s["scale"] == rs["scale"]
        g = CC.CSV.read(joinpath(mine, "detection_pixels.csv"), CC.DataFrame); r = CC.CSV.read(joinpath(REF, "detection_pixels.csv"), CC.DataFrame)
        @test CC.nrow(g) == CC.nrow(r)
        if CC.nrow(g) == CC.nrow(r)
            st = CC.CSV.read(joinpath(mine, "detection_pixels_status.csv"), CC.DataFrame)
            out_of_film = st.status .== "not_filmed"; film = findall(!, out_of_film)
            @test length(film) > 0.9CC.nrow(g)                    # the recorder ran on after the camera: 1590 of 17355
            @test all(i -> isnan(g.px[i]) && isnan(g.py[i]), findall(out_of_film))
            # nothing filmed is called not filmed: the reference has these at the last frame or before the first one
            @test all(i -> r.frame[i] < 0 || r.frame[i] == maximum(r.frame), findall(out_of_film))
            @test g.frame[film] == r.frame[film]
            same(a, b) = (isnan(a) && isnan(b)) || abs(a - b) <= 1e-9
            dpx = [same(Float64(g.px[i]), Float64(r.px[i])) && same(Float64(g.py[i]), Float64(r.py[i])) for i in film]
            @info "pixel agreement" rows=CC.nrow(g) identical=count(i->isequal(g.px[i], r.px[i]) && isequal(g.py[i], r.py[i]), 1:CC.nrow(g)) within_1e9=count(dpx)
            @test all(dpx)
            for c in ("radius", "a", "shape"); @test isequal(g[!, c], r[!, c]); end
            t6 = CC.CSV.read(joinpath(mine, "detection_pixels_status_t6.csv"), CC.DataFrame)
            rst = CC.CSV.read(joinpath(REF, "detection_pixels_status.csv"), CC.DataFrame)
            @test isequal(t6.status[film], rst.status[film])      # the T6 status is unchanged
            more_specific = [rst.status[i] == "nonfinite" ? !(st.status[i] in ("ok", "outside_image", "nonfinite")) : st.status[i] == rst.status[i]
                for i in film]
            @test all(more_specific)
            @info "status counts" mine=used["status_counts"] reference=Dict(k=>count(==(k), rst.status) for k in unique(rst.status)) unmatched=used["rows_without_logged_reason"]
            v = CC.CSV.read(joinpath(mine, "detection_pixels_valid.csv"), CC.DataFrame); rv = CC.CSV.read(joinpath(REF, "detection_pixels_valid.csv"), CC.DataFrame)
            dropped = count(i -> out_of_film[i] && isfinite(r.px[i]), 1:CC.nrow(r))       # had a pixel in the reference
            @test CC.nrow(v) == CC.nrow(rv) - dropped && issubset(v.frame, rv.frame)
        end
    end
end
