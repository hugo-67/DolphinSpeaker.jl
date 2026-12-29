# test-group: data
# T25: the runtime's video timestamps from container packets (no decode) equal the decoded frames' timestamps.
# Data-dependent (real GoPro clips under $CALF_ROOT/upload/checkerboard_20261127); skips when they are absent.
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_packet_pts.jl
using Test
include(joinpath(@__DIR__, "..", "..", "..", "src", "clicker_calibration", "ClickerCalibration.jl"))
using .ClickerCalibration
const CC = ClickerCalibration

include(joinpath(@__DIR__, "..", "..", "helpers.jl"))
const CALF = calf_root()
const CLIPS = [joinpath(CALF, "upload", "checkerboard_20261127", "A", m, f) for (m, f) in (("Off", "GH012101.MP4"), ("Boost", "GH012087.MP4"))]

@testset "packet PTS == decoded frame PTS (real GoPro clips)" begin
    present = filter(isfile, CLIPS)
    if isempty(present)
        @test_skip "GoPro clips absent (calf drive not mounted)"
    end
    for clip in present
        probe = CC.pg_ffprobe()
        a = CC.prep_video_info(clip; ffprobe=probe)            # decodes every frame
        t = @elapsed b = CC.prep_video_info_packets(clip; ffprobe=probe)
        @test b == a                                           # same keys, same values, same PTS order
        @test length(b["pts"]) > 100
        println(basename(clip), ": ", length(b["pts"]), " frames, packet PTS in ", round(t; digits=2), " s")
    end
end
