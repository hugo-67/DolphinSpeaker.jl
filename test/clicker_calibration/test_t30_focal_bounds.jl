# T30e: M1 focal bounds of an Off-mode prior whose edge pixel lies just outside the image circle (B, 2026-12-01 boards).
using Test
include(joinpath(@__DIR__, "..", "helpers.jl"))
if !isdefined(@__MODULE__, :ClickerCalibration)
    include(joinpath(@__DIR__, "..", "..", "src", "clicker_calibration", "ClickerCalibration.jl"))
end
const CF = ClickerCalibration

@testset "focal bounds with an image circle that clips the frame edge" begin
    W, H = 2704, 1520
    S = (hfov_bounds=(60.0, 100.0),)
    # B's Off circle: the right edge pixel of the centre row (2703.5, 759.5) is 0.2 px outside r - margin
    circle = Dict{String,Any}("cx" => 1329.0953254996496, "cy" => 774.86482790397, "r" => 1388.1864516680168,
        "margin_px" => 13.881864516680169)
    base = CF._cf_pinhole_lens(W, H, (W / 2) / tand(40))
    clipped = merge(base, Dict{String,Any}("image_circle" => circle))
    @test !CF._v2_inside_image_circle(circle, W - 0.5, (H - 1) / 2)
    @test isnan(first(CF._cf_fov_deg(clipped, W, H)))                            # the old HFOV: NaN
    @test all(isapprox.(CF._cf_focal_bounds(clipped, W, H, S.hfov_bounds), 4.0; atol=1e-9))   # the bug: both bounds at 4
    open_bounds = CF._cf_focal_bounds(base, W, H, S.hfov_bounds)
    b2 = CF._cf_focal_bounds_2(clipped, W, H, S.hfov_bounds)
    @test b2 == open_bounds                                                      # the lens map's HFOV, not "too wide"
    @test first(CF._cf_fov_deg_2(CF._cf_scaled_lens(clipped, exp(b2[1]), nothing), W, H)) ≈ 100 atol=1e-6
    @test first(CF._cf_fov_deg_2(CF._cf_scaled_lens(clipped, exp(b2[2]), nothing), W, H)) ≈ 60 atol=1e-6
    @test b2[1] < 0 < b2[2]
    # unchanged whenever the edge rays are valid: no circle, or a circle that contains the edges (A's Off case)
    @test CF._cf_focal_bounds_2(base, W, H, S.hfov_bounds) == open_bounds
    wide = merge(base, Dict{String,Any}("image_circle" => merge(circle, Dict{String,Any}("r" => 1500.0))))
    @test CF._cf_focal_bounds_2(wide, W, H, S.hfov_bounds) == CF._cf_focal_bounds(wide, W, H, S.hfov_bounds)
    @test CF._cf_fov_deg_2(wide, W, H) == CF._cf_fov_deg(wide, W, H)
    # the real B Off prior (when the data disk is mounted): finite bounds around the board focal
    path = joinpath(calf_root(), "upload", "results", "calibrate_rig_dev", "t30_clicker", "campaign", "intrinsics",
        "gopro_d3_B__off__15324bfaea", "gopro_d3_B", "off", "intrinsics.json")
    if have_data(path)
        prior = CF._cf_lens_prior_from_intrinsics(path; width=W, height=H)
        @test all(isapprox.(CF._cf_focal_bounds(prior, W, H, S.hfov_bounds), 4.0; atol=1e-9))
        lo, hi = CF._cf_focal_bounds_2(prior, W, H, S.hfov_bounds)
        @test lo < log(1228 / 1369.86) < hi && hi < 1.0                         # the clicks' focal (T30e) is inside
    end
end
