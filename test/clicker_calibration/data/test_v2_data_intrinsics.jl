# test-group: data
# DATA CHECK: A's measured checkerboard intrinsics: coverage regions as tools/checkerboard_coverage_check.py
# reports them, and superview2d round trips on the measured parameters. From smoke t3_final_candidates/t3_sv2d.
# Needs: calibration_records/intrinsics/A/{hs_eis,hs_boost__2025-09,off,hs_boost}/intrinsics.json (committed copies;
#   falls back to calibration_runs/intrinsics/A/ when the records are absent)
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/data/test_v2_data_intrinsics.jl
include(joinpath(@__DIR__,"v2_data_common.jl"))
using Random

let C=ClickerCalibration
    # failing regions per mode, as of the 2026-11-27 checkerboards (update if A is recalibrated)
    expected=Dict("hs_eis"=>Set(["bottom_left","bottom_centre","bottom_right"]),"hs_boost__2025-09"=>Set{String}(),
        "off"=>Set(["mid_right","bottom_left","bottom_centre","bottom_right"]),"hs_boost"=>Set(["top_left","bottom_right"]))
    records=joinpath(V2_REPO_ROOT,"calibration_records","intrinsics","A")
    root=isdir(records) ? records : joinpath(V2_RUNS,"intrinsics","A")
    intr(mode)=joinpath(root,mode,"intrinsics.json")
    v2_data_check("coverage regions and measured-lens round trips (A)",intr.(keys(expected))) do
        for (mode,low) in expected
            _,regions=C._cf_coverage_regions(intr(mode))
            @test Set(k for (k,v) in regions if !v["ok"])==low
            model=C.read_json(intr(mode))["model"];@test model["family"]=="superview2d"
            p=model["params"];rng=MersenneTwister(3);worst=0.0
            for _ in 1:5000
                x=rand(rng)*2703;y=rand(rng)*1519
                xn,yn=C._v2_lens_unproject(Val(:superview2d),p,x,y);xy=C._v2_lens_project(Val(:superview2d),p,xn,yn)
                worst=max(worst,hypot(xy[1]-x,xy[2]-y))
            end
            @test worst<1e-9
        end
    end
end
