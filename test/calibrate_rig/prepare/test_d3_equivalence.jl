# test-group: data
# test-memory: 5
# Data-dependent check (T21): the generic preparation on the D3 path (rig preset A, integer WAV
# fast path, camera-audio sync) reproduces prepare_v2 BIT-IDENTICALLY on a real 2026-11-25
# session. Skips when the source data or the prepare_v2 reference output is absent.
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/prepare/test_d3_equivalence.jl [Session] [Device]
# Default Boost A (≈2 min, ≈4 GB). Output: calibration_runs/t21_d3_equivalence/<Session>_<Device>.
using Test
include(joinpath(@__DIR__,"..","..","..","src","clicker_calibration","ClickerCalibration.jl"))
using .ClickerCalibration
const CC = ClickerCalibration
using .CC: CSV, DataFrame, read_json
using .CC.DataFrames: nrow

const REPO = abspath(joinpath(@__DIR__,"..","..",".."))
const SES = length(ARGS) >= 1 ? ARGS[1] : "Boost"
const DEV = length(ARGS) >= 2 ? ARGS[2] : "A"
const REF = joinpath(REPO,"calibration_runs","clicker_20261125","prepare_v2",SES,DEV)
const PLAN = joinpath(REPO,"calibration_runs","clicker_20261125","prepare_v2", SES == "Boost" ? "plan_boost.json" : "plan_offon.json")

const COLUMNS = [:event_id,:device,:audio_file,:sample_index,:audio_time_s,:recording_time_s,:fs,:video_file,:video_time_s,
    :video_global_time_s,:frame_index,:frame_pts_s,:frame_id,:width,:height,:sync_error_s,:sync_status,
    :minmax2_d1,:minmax2_d2,:minmax2_d3,:minmax_d1,:minmax_d2,:minmax_d3,:gcc_d1,:gcc_d2,:gcc_d3,:gcc_closure_samples,
    :peak_envelope,:threshold,:window_status,:window_source_segments,:snippet_byte_offset,:snippet_samples,
    :snippet_channels,:snippet_peak_index,:snippet_sha256,:session,:audio_file_uid]

same(a, b) = (ismissing(a) && ismissing(b)) || (!ismissing(a) && !ismissing(b) && (a === b || isequal(a, b)))

@testset "D3 path bit-identical to prepare_v2 ($SES $DEV)" begin
    if !(isfile(joinpath(REF,"events.csv")) && isfile(PLAN))
        @test_skip "prepare_v2 reference output absent: $REF"
    else
        spec = only(s for s in read_json(PLAN)["sessions"] if s["device"] == DEV && s["session"] == SES)
        if !all(isfile, vcat(spec["wavs"], spec["videos"]))
            @test_skip "source data absent (calf drive not mounted)"
        else
            out = joinpath(REPO,"calibration_runs","t21_d3_equivalence","$(SES)_$(DEV)")
            m = prepare_session_generic(Dict("rig_path"=>CC.rig_preset_path(DEV),"device"=>DEV,"session"=>SES,
                    "audio"=>spec["wavs"],"videos"=>spec["videos"]);
                output_dir=out, mode="full", extract_frames=false, previews=false, lens=false,
                # the tools prepare_v2 used (its defaults); FFmpeg versions decode camera AAC differently
                ffmpeg=isfile("/usr/bin/ffmpeg") ? "/usr/bin/ffmpeg" : CC.pg_ffmpeg(), ffprobe=isfile("/usr/bin/ffprobe") ? "/usr/bin/ffprobe" : CC.pg_ffprobe())
            @test m["sync_method"] == "camera_audio"
            g = CSV.read(joinpath(out,"events.csv"), DataFrame; stringtype=String)
            r = CSV.read(joinpath(REF,"events.csv"), DataFrame; stringtype=String)
            @test nrow(g) == nrow(r)
            @test g.event_id == r.event_id
            bad = Dict{Symbol,Int}()
            for c in COLUMNS, i in 1:min(nrow(g), nrow(r))
                same(g[i,c], r[i,c]) || (bad[c] = get(bad,c,0) + 1)
            end
            isempty(bad) || @info "differing columns" bad
            @test isempty(bad)
            # snippet cache and SRP estimates
            @test read_json(joinpath(out,"stages","audio.json"))["result"]["snippet_cache"]["sha256"] ==
                  read_json(joinpath(REF,"stages","audio.json"))["result"]["snippet_cache"]["sha256"]
            ge = CSV.read(joinpath(out,"event_estimates_v2.csv"), DataFrame; stringtype=String)
            re = CSV.read(joinpath(REF,"event_estimates_v2.csv"), DataFrame; stringtype=String)
            @test all(c->all(same.(ge[!,c], re[!,c])), names(re))
            gs = read_json(joinpath(out,"sync_affine.json")); rs = read_json(joinpath(REF,"sync_affine.json"))
            @test gs["offset_s"] === rs["offset_s"] && gs["scale"] === rs["scale"] && gs["status"] == rs["status"]
            @test read_json(joinpath(out,"split.json"))["train_event_ids"] == read_json(joinpath(REF,"split.json"))["train_event_ids"]
            @test isfile(joinpath(out,"precheck_events.csv"))
        end
    end
end
