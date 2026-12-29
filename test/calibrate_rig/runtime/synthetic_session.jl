# A made-up session for the runner's tests: click trains from known directions, recorded by an array of three (P3) or four
# (P4) hydrophones and filmed by a camera that is no GoPro; its rig, and a calibration in a registry of its own.
# Included after src/run_multitdoa_2.jl, `_ensure_clicker_module()` and `const CC = ClickerCalibration`.
using LinearAlgebra, Random, Statistics

const FS = 192000; const C = 1500.0; const DUR = 36.0; const FPS = 10
const VSTART = 2.0; const VDUR = 32.0
const W = 320; const H = 240; const FX = 200.0
const P3 = [0.15 -0.0866 0.0; 0.0 0.1732 0.0; -0.15 -0.0866 0.0]
const P4 = [0.0 0.0 0.0; 0.5 0.0 0.0; 0.0 0.5 0.0; 0.05 0.1 0.45]

ff_run(args...) = run(pipeline(Cmd(["ffmpeg", "-v", "error", "-nostdin", "-y", args...]); stdout=devnull))

rig_of(id, P) = Dict{String,Any}("schema_version"=>"calibrate_rig/rig/1", "rig_id"=>id, "label"=>id,
    "camera"=>Dict("name"=>"TestCam", "match"=>Dict("make"=>"TestMaker"),
        "settings"=>[Dict("id"=>"default", "label"=>"default", "match"=>Dict("width"=>W, "height"=>H))]),
    "array"=>Dict("array_id"=>"$(id)_array", "sensors"=>[Dict("id"=>"s$i", "position_m"=>P[i, :], "recorder_channel"=>i) for i in axes(P, 1)],
        "reference"=>"s$(size(P, 1))", "recorder"=>Dict("name"=>"synthetic", "n_channels"=>size(P, 1), "sample_rate_hz"=>FS)),
    "source"=>Dict("kind"=>"clicker"), "sync"=>Dict("method"=>"camera_audio"), "sound_speed_m_s"=>C,
    "frames"=>Dict("array"=>"x_right_y_up_z_forward", "camera"=>"x_right_y_up_z_forward"))

"""Click trains: start time and unit direction; 10 clicks 15 ms apart."""
function trains()
    rng = MersenneTwister(5)
    map(3.0:2.5:31.0) do t
        az = deg2rad(-30 + 60rand(rng)); el = deg2rad(-20 + 40rand(rng))
        (t=t, u=[cos(el)*sin(az), sin(el), cos(el)*cos(az)])
    end
end

function make_folder(dir, P; wav=true)
    rm(dir; recursive=true, force=true); mkpath(dir)
    M = size(P, 1); n = round(Int, DUR*FS); rng = MersenneTwister(13)
    amb = randn(rng, n); a = 0.0
    for i in eachindex(amb); a = 0.995a + 0.005amb[i]; amb[i] = a; end
    amb .*= 0.02/std(amb)
    X = zeros(Float32, n, M)
    for j in 1:M, i in 1:n; X[i, j] = amb[i] + 0.001randn(rng); end
    σ = 0.03e-3; f0 = 40000.0
    for tr in trains(), k in 0:9
        tc = tr.t + 0.015k
        for j in 1:M
            t0 = tc - dot(P[j, :] - P[end, :], tr.u)/C
            for s in max(1, floor(Int, (t0 - 2e-4)*FS)):min(n, ceil(Int, (t0 + 2e-4)*FS))
                τ = (s - 1)/FS - t0; X[s, j] += Float32(0.5exp(-(τ/σ)^2)*sin(2π*f0*τ))
            end
        end
    end
    raw = joinpath(dir, "rec.f32"); write(raw, permutedims(X))
    audio = joinpath(dir, wav ? "rec_0001.wav" : "rec_0001.flac")
    ff_run("-f", "f32le", "-ar", string(FS), "-ac", string(M), "-i", raw,
        (wav ? ["-c:a", "pcm_s24le", "-rf64", "never"] : ["-c:a", "flac", "-sample_fmt", "s32"])..., audio)
    cam = joinpath(dir, "cam.f32"); a0 = round(Int, VSTART*FS)
    write(cam, X[a0+1:a0+round(Int, VDUR*FS), 1])
    ff_run("-f", "lavfi", "-i", "testsrc=size=$(W)x$(H):rate=$FPS:duration=$VDUR", "-f", "f32le", "-ar", string(FS), "-ac", "1", "-i", cam,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-shortest",
        "-movflags", "use_metadata_tags", "-metadata", "make=TestMaker", "-metadata", "model=X1",
        "-metadata", "creation_time=2026-11-29T10:00:00Z", joinpath(dir, "cam_0001.mp4"))
    rm(raw); rm(cam)
    dir
end

function install_profile(regdir, rig; valid_from="2026-01-01", width=W)
    rm(regdir; recursive=true, force=true); mkpath(regdir)
    ident = Dict{String,Any}("source"=>"container", "name"=>"TestCam", "gpmf"=>nothing,
        "container"=>Dict{String,Any}("make"=>"TestMaker", "model"=>"X1", "serial"=>nothing, "width"=>width, "height"=>H, "fps"=>FPS, "codec"=>"h264"))
    lens = Dict{String,Any}("family"=>"brown_conrady", "params"=>Dict{String,Any}("fx"=>FX, "fy"=>FX, "cx"=>(W-1)/2, "cy"=>(H-1)/2,
        "k1"=>0.0, "k2"=>0.0, "k3"=>0.0, "p1"=>0.0, "p2"=>0.0), "source"=>"synthetic")
    id = rig["rig_id"]
    file = joinpath(regdir, "$(id)__default__20261129.json")
    CC.write_calibration_v2_1(file; rig=rig, setting_id="default", rotation=Matrix{Float64}(I, 3, 3), lens=lens, width=width, height=H,
        sound_speed_m_s=C, model_ladder_choice="M1", metrics=Dict{String,Any}(), provenance=Dict{String,Any}("note"=>"synthetic"),
        camera_identity=ident, sample_rate_hz=Float64(FS), valid_from=valid_from)
    CC.write_json(joinpath(regdir, "registry_v2_1.json"), Dict("schema_version"=>"clicker-profile-registry/2.1", "profiles"=>[
        Dict("rig_id"=>id, "setting_id"=>"default", "camera_key"=>nothing, "setting_match"=>Dict("width"=>W, "height"=>H),
             "valid_from"=>valid_from, "valid_until"=>nothing, "file"=>basename(file), "sha256"=>CC.sha256_file(file),
             "status"=>"fitted", "reasons"=>String[], "note"=>"synthetic", "source"=>"test", "installed"=>"2026-11-29T00:00:00")]))
    file
end

message(f) = try f(); "" catch err; sprint(showerror, err) end
read_csv(p) = CC.CSV.read(p, CC.DataFrame)
