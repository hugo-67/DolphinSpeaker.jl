# test-group: data
# DATA CHECK (no fitting): event-time IORI coverage for the 2026-02-09 clicker events of A and B, with an
# independent check of the interpolation against the raw orientation CSV. From smoke t3_iori_coverage.jl.
# Needs under calibration_runs/: clicker_20260209/{20261030_v2_fit/A, 20261030_v2/B},
# intrinsics/gopro_camera_identity_all.csv, intrinsics/orientation/<clip>_orientation.csv
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/data/test_v2_data_iori.jl
include(joinpath(@__DIR__,"v2_data_common.jl"))
using Statistics, LinearAlgebra, CSV, DataFrames

let C=ClickerCalibration
    runs=joinpath(V2_RUNS,"clicker_20260209")
    manifest_path=joinpath(V2_RUNS,"intrinsics","gopro_camera_identity_all.csv")
    dirs=("A"=>joinpath(runs,"20261030_v2_fit","A"),"B"=>joinpath(runs,"20261030_v2","B"))
    v2_data_check("event IORI coverage and interpolation",[last.(dirs)...,manifest_path,C._cf_default_orientation_dir()]) do
        S=C._cf_settings(C._cf_json_normal(C.constrained_v2_protocol_v3()))
        manifest=CSV.read(manifest_path,DataFrame;stringtype=String)   # lists every chapter
        for (device,dir) in dirs
            b=C._cf_binding(dir,joinpath(V2_REPO_ROOT,"src","clicker_calibration","calibrations","clicker_20260209_$(device).json"))
            L=C._mr_load(b.output_dir,b);rows=L.methods["gcc"].event_row;events=L.input.events
            ev=C._cf_event_iori(events,rows,C._cf_default_orientation_dir())
            m=C._cf_eis_matrices(ev,C._cf_eis_candidates(S.eis)[2],L.train)   # wxyz order
            @testset "device $device" begin
                @test all(ev.available)
                for clip in unique(ev.clip)           # each clip has a calf copy in the manifest
                    @test any(p->splitext(basename(p))[1]==clip && occursin("/data/calf/",p),manifest.path)
                end
                tables=Dict(c=>CSV.read(joinpath(C._cf_default_orientation_dir(),c*"_orientation.csv"),DataFrame) for c in unique(ev.clip))
                for i in 1:7:length(rows)             # independent nearest-bracket check
                    table=tables[ev.clip[i]];k=searchsortedlast(table.t_s,ev.time[i])
                    a=C._cf_unit([table.iori_w[k],table.iori_x[k],table.iori_y[k],table.iori_z[k]])
                    bq=C._cf_unit([table.iori_w[k+1],table.iori_x[k+1],table.iori_y[k+1],table.iori_z[k+1]])
                    q=m.q[:,i]
                    @test min(norm(q-a),norm(q+a))<=norm(a-bq)+1e-9 || abs(dot(q,bq))>abs(dot(q,a))-1e-12
                    @test table.t_s[k]<=ev.time[i]<table.t_s[k+1]
                end
            end
        end
    end
end
