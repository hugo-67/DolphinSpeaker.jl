# Pixel status reasons (T17; contract §5.4): every status from synthetic delays, the angles-only path, the status
# CSV (valid CSV identical to T6's), and the time-binned validity summary.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_v2_pixel_status.jl
using Test, CSV, DataFrames
include(joinpath(@__DIR__, "t17_test_helpers.jl"))

module T6Ref   # T6's write_valid_detection_pixels, to compare the valid CSV
using CSV, DataFrames
const imsize = (1520, 2704)
include(joinpath(@__DIR__, "..", "..", "src", "detection_pixels_valid.jl"))
end

@testset "pixel status reasons" begin
C = ClickerCalibration
fs = 192000.0
base = C.read_json(T17_FIXTURE)                 # pinhole, identity rotation, fx 1500, D3 geometry, c 1530
G = reduce(vcat, permutedims.(Float64.(r) for r in base["geometry_m"]))
ray(az, el) = [sind(az) * cosd(el), sind(el), cosd(az) * cosd(el)]
# absolute arrival times (samples) of a plane wave from direction u, plus an arbitrary common offset
delays(u; c=1530.0, offset=1000.0) = permutedims([-(G[i, :] ⋅ u) / c * fs + offset for i in 1:3])
using LinearAlgebra: ⋅

@testset "every status from delays (matrix and single click)" begin
    T = vcat(delays(ray(0, 0)), delays(ray(60, 0)), [0.0 100.0 0.0], [NaN 0.0 0.0], delays(ray(5, 5)))
    st = C.pixel_status_reasons_2(base, T; fs=fs)
    @test st == ["ok", "outside_image", "impossible_tdoa", "nonfinite_tdoa", "ok"]
    @test C.pixel_status_reasons_2(base, vec(delays(ray(0, 0))); fs=fs) == "ok"
    back = deepcopy(base); back["rotation_array_to_camera"] = [[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]]
    @test C.pixel_status_reasons_2(back, delays(ray(0, 0)); fs=fs) == ["behind_camera"]
    warped = deepcopy(base); warped["camera"]["k1"] = -0.5
    @test C.pixel_status_reasons_2(warped, vcat(delays(ray(50, 0)), delays(ray(2, 0))); fs=fs) == ["invalid_distortion", "ok"]
    circ = deepcopy(base); circ["image_circle"] = Dict("cx" => 1351.5, "cy" => 759.5, "r" => 500.0, "margin_px" => 5.0)
    circ = C.validate_calibration_2(circ)
    @test C.pixel_status_reasons_2(circ, vcat(delays(ray(28, 0)), delays(ray(3, 0))); fs=fs) == ["outside_image_circle", "ok"]
    # the reference column is what calibrated_tdoa2dir uses (the last one); another column gives other (wrong) rays
    @test C.pixel_status_reasons_2(base, delays(ray(60, 0)); fs=fs, reference_column=3) == ["outside_image"]
    @test_throws ArgumentError C.pixel_status_reasons_2(base, delays(ray(0, 0)); fs=fs, reference_column=4)
    @test all(in(C.CLICKER_PIXEL_STATUSES_2), vcat(st, ["behind_camera", "invalid_distortion", "outside_image_circle"]))
    @test C.pixel_status_name_2("nonfinite_projection") == "invalid_distortion" && C.pixel_status_name_2("ok") == "ok"
end

@testset "schema 2.1 profiles (lifted D3): same statuses, reference from array.reference_index" begin
    if isdefined(C, :lift_calibration_2_0)
        lifted = C.lift_calibration_2_0(C.validate_calibration_2(deepcopy(base)))
        @test C._ps2_is_v2_1(lifted) && lifted["array"]["reference_index"] == 3
        T = vcat(delays(ray(0, 0)), delays(ray(60, 0)), [0.0 100.0 0.0], [NaN 0.0 0.0], delays(ray(-20, 10)))
        @test C.pixel_status_reasons_2(lifted, T; fs=fs) == C.pixel_status_reasons_2(base, T; fs=fs)
        @test C.pixel_status_reasons_2(lifted, vec(delays(ray(0, 0))); fs=fs) == "ok"
        A = [0.0 0.0; deg2rad(60) 0.0; NaN NaN]
        @test C.pixel_status_from_angles_2(lifted, A) == C.pixel_status_from_angles_2(base, A) == ["ok", "outside_image", "no_direction"]
        # a 2.1 profile whose reference is sensor 1: the default re-references to column 1
        moved = deepcopy(lifted); moved["array"]["reference_index"] = 1
        @test C._ps2_reference_column(moved, 3) == 1 && C._ps2_reference_column(base, 3) == 3
    else
        @test_skip "T20's calibration_v2_1.jl not loaded"
    end
end

@testset "angles-only path agrees with the delays path" begin
    us = [ray(0, 0), ray(60, 0), ray(-10, 8)]
    A = reduce(vcat, [[atan(u[1], u[3]) asin(u[2])] for u in us])
    A = vcat(A, [NaN NaN])
    @test C.pixel_status_from_angles_2(base, A) == ["ok", "outside_image", "ok", "no_direction"]
    @test C.pixel_status_from_angles_2(base, A[1:3, :]) == C.pixel_status_reasons_2(base, reduce(vcat, delays.(us)); fs=fs)
end

v2_scratch() do dir
    @testset "status CSV names the reason; valid CSV identical to T6" begin
        path = joinpath(dir, "detection_pixels.csv")
        write(path, "frame,px,py,radius,r,g,b,a,shape\n" * join(["$f,$x,$y,20,1,0,0,0.5,circle\n" for (f, x, y) in
            ((0, 100.0, 200.0), (5, 5000.0, 10.0), (12, "NaN", "NaN"), (20, "NaN", "NaN"), (25, "NaN", "NaN"), (31, "NaN", "NaN"))]))
        reasons = ["ok", "outside_image", "impossible_tdoa", "behind_camera", missing, "ok"]
        kinds = ["impulsive", "impulsive", "impulsive", "tonal", "tonal", "tonal"]
        w = C.write_valid_detection_pixels_2(path, reasons; imsize=(1520, 2704), kinds=kinds)
        st = CSV.read(w.status_path, DataFrame)
        @test st.status == ["ok", "outside_image", "impossible_tdoa", "behind_camera", "nonfinite", "nonfinite"]
        @test st.kind == kinds && st.row == 1:6
        @test w.n_inconsistent == 2 && w.counts["impossible_tdoa"] == 1 && w.n_written == 2
        valid_2 = read(w.out_path)
        t6 = T6Ref.write_valid_detection_pixels(path; out_path=joinpath(dir, "t6_valid.csv"), status_path=joinpath(dir, "t6_status.csv"))
        @test read(t6.out_path) == valid_2
        @test_throws DimensionMismatch C.write_valid_detection_pixels_2(path, reasons[1:5]; imsize=(1520, 2704))

        @testset "validity summary" begin
            df = C.validity_summary_2(w.status_path; fps=10.0, bin_s=1.0, title="test")
            all_ = df[df.kind .== "all", :]
            @test all_.bin_start_s == [0.0, 1.0, 2.0, 3.0] && all_.n_total == [2, 1, 2, 1]
            @test all_.n_ok == [1, 0, 0, 0] && all_.n_outside_image == [1, 0, 0, 0] && all_.n_impossible_tdoa == [0, 1, 0, 0]
            @test all_.n_behind_camera == [0, 0, 1, 0] && all_.n_nonfinite == [0, 0, 1, 1]
            @test all_.frac_ok[1] == 0.5 && all_.frac_no_pixel == [0.0, 1.0, 1.0, 1.0]
            @test Set(df.kind) == Set(["all", "impulsive", "tonal"]) && sum(df.n_total[df.kind .== "tonal"]) == 3
            @test isfile(joinpath(dir, "validity_summary.csv"))
            @test filesize(joinpath(dir, "validity_summary.png")) > 10_000                 # drawn in Julia, no Python
        end
    end
end
end
