# test-group: data
# DATA CHECK, HEAVY (about 13 min; decodes the audio of three chapters): fit_folder_sync_affine on the
# 2026-02-09 clicker recording of rig A against the stored v1 synchronization, then the runner's chapter mapping.
# Runs only with CLICKER_DATA_HEAVY=1. From smoke t5_real_A.jl and the real-data part of t4_smoke_include.jl.
# Needs: $CALF_ROOT/Clicktest/clicker_20260209/A/{GH0[1-3]1574.MP4, 260209_001_000[1-2].WAV},
#        calibration_runs/clicker_20260209/20261030_v1/A/synchronization.json
#   CLICKER_DATA_HEAVY=1 julia --project=. --startup-file=no --threads=auto test/clicker_calibration/data/test_v2_data_folder_sync.jl
include(joinpath(@__DIR__,"v2_data_common.jl"))

# The runner helpers come from the legacy include chain, in their own module.
module V2DataRunner
    cd(joinpath(@__DIR__,"..","..","..","src")) do
        include(joinpath(pwd(),"run_example.jl"))
    end
    include(joinpath(@__DIR__,"..","..","..","src","run_example_2.jl"))
end

if get(ENV,"CLICKER_DATA_HEAVY","0")!="1"
    @info "SKIPPED (heavy): real folder sync of rig A; set CLICKER_DATA_HEAVY=1"
    @testset "real folder sync, rig A (skipped: heavy)" begin
        @test_skip false
    end
else
    let C=ClickerCalibration
        dir=joinpath(V2_CALF_ROOT,"Clicktest","clicker_20260209","A")
        vids=[joinpath(dir,"GH0$(i)1574.MP4") for i in 1:3];auds=[joinpath(dir,"260209_001_000$(i).WAV") for i in 1:2]
        stored=joinpath(V2_RUNS,"clicker_20260209","20261030_v1","A","synchronization.json")
        v2_data_check("real folder sync, rig A",[vids;auds;stored]) do
            v2_scratch() do scratch
                d=C.fit_folder_sync_affine(vids,auds;out_path=joinpath(scratch,"folder_sync_A.json"))
                @test d["status"]=="valid"
                ref=C.read_json(stored)
                # tolerances: the stored v1 fit uses the same anchors method; agreement within about one frame
                @test abs(d["offset_s"]-ref["offset_s"])<0.017
                @test abs(d["drift_ppm"]-ref["drift_ppm"])<5
                m=V2DataRunner._rc2_sync_from_info(C.read_json(joinpath(scratch,"folder_sync_A.json")),0.0,
                    [f["path"] for f in d["video_timeline"]["files"]])
                @test m.mode==:affine && m.timeline!==nothing && sum(r.n_frames for r in m.timeline)==31860*2+17916
            end
        end
    end
end
