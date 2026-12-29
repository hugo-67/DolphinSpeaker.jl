# test-group: data
# DATA CHECK: the frozen preregistrations of the 2026-02-09 work still hold exactly the protocols in the code,
# so earlier selections remain reproducible. From calibration_runs/smoke/t3_selection_v2.jl.
# Needs: calibration_runs/clicker_20260209/constrained_v2/preregistration{,_v2..v6}.json
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/data/test_v2_data_protocols.jl
include(joinpath(@__DIR__,"v2_data_common.jl"))

let C=ClickerCalibration
    base=joinpath(V2_RUNS,"clicker_20260209","constrained_v2")
    paths=[joinpath(base,v==1 ? "preregistration.json" : "preregistration_v$(v).json") for v in 1:6]
    protocols=(C.constrained_v2_protocol,C.constrained_v2_protocol_v2,C.constrained_v2_protocol_v3,
        C.constrained_v2_protocol_v4,C.constrained_v2_protocol_v5,C.constrained_v2_protocol_v6)
    v2_data_check("frozen preregistrations match protocols 1-6",paths) do
        for v in 1:6
            @test C.read_json(paths[v])["protocol"]==C._cf_json_normal(protocols[v]())
        end
        for v in 2:6    # each amendment binds the unchanged earlier file
            @test C.read_json(paths[v])["supersedes"]["sha256"]==C.sha256_file(paths[v-1])
        end
    end
end
