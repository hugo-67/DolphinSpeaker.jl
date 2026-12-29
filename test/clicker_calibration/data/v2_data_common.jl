# Setup for the DATA-DEPENDENT v2 checks. Every check names the files it needs and is skipped (reported as
# "Broken" by Test, with the missing paths logged) when any of them is absent. Source data is read-only;
# anything written goes to calibration_runs/test_v2_scratch/.
using Test
include(joinpath(@__DIR__,"..","..","helpers.jl"))
include(joinpath(@__DIR__,"..","v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end

if !isdefined(@__MODULE__,:v2_data_check)
    const V2_RUNS=joinpath(V2_REPO_ROOT,"calibration_runs")
    # $CALF_ROOT or $DOLPHIN_DATA_ROOT, else the first of the two known mounts that exists.
    const V2_CALF_ROOT=get(ENV,"CALF_ROOT") do
        roots=(calf_root(),"/media/spin/anas/data/calf")
        something(findfirst(isdir,roots)===nothing ? nothing : roots[findfirst(isdir,roots)],roots[1])
    end

    function v2_data_check(f,name,needed)
        absent=filter(!ispath,collect(needed))
        if isempty(absent)
            @testset "$name" begin
                f()
            end
        else
            @info "SKIPPED (data absent): $name" absent
            @testset "$name (skipped: data absent)" begin
                @test_skip false
            end
        end
    end
end
