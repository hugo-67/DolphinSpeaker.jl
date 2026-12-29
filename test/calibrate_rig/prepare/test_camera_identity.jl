# Which camera recorded a file (src/clicker_calibration/camera_identity.jl): the cases of test_media_identity.py, made-up
# GoPro settings in a file header, damaged files, and the same records as the Python tools when python3 is there.
#   julia --project=. --startup-file=no test/calibrate_rig/prepare/test_camera_identity.jl
using Test, JSON
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(REPO, "src", "clicker_calibration.jl"))
const CC = ClickerCalibration
const DIR = mktempdir()

ff(args...) = run(`ffmpeg -v error -nostdin -y $(collect(String, args))`)
file(name) = joinpath(DIR, name)
be(x) = collect(reinterpret(UInt8, [hton(x)]))
box(name, bytes) = [be(UInt32(length(bytes) + 8)); codeunits(name); bytes]
function klv(name, type, size, bytes)                  # one GoPro tag, filled up to 4 bytes
    return [codeunits(name); UInt8(type); UInt8(size); be(UInt16(length(bytes) ÷ size)); bytes; zeros(UInt8, mod(-length(bytes), 4))]
end

"The same file with a block added to its moov box, which must be the last one."
function with_header_block(from, to, block)
    bytes = read(from)
    at = findlast(codeunits("moov"), bytes)
    start = first(at) - 4
    size = Int(ntoh(only(reinterpret(UInt32, bytes[start:start+3]))))
    @assert start + size - 1 == length(bytes)
    write(to, [bytes[1:start-1]; be(UInt32(size + length(block))); bytes[start+4:end]; block])
    return to
end

ff("-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2", "-f", "lavfi", "-i", "sine=f=440:d=2", "-c:v", "libx264",
    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "use_metadata_tags", "-metadata", "make=TestMaker",
    "-metadata", "model=X1", file("cam.mp4"))
ff("-display_rotation:v:0", "90", "-i", file("cam.mp4"), "-c", "copy", file("turned.mp4"))
ff("-f", "lavfi", "-i", "sine=f=1000:d=1:sample_rate=48000", "-ac", "4", "-c:a", "flac", file("rec.flac"))
ff("-f", "lavfi", "-i", "testsrc=size=64x64:rate=1:duration=1", "-frames:v", "1", file("cover.png"))
ff("-f", "lavfi", "-i", "sine=f=440:d=1", "-i", file("cover.png"), "-map", "0", "-map", "1", "-c:a", "aac", "-c:v", "png",
    "-disposition:v", "attached_pic", file("song.m4a"))
write(file("notes.txt"), "not media\n")
ff("-i", file("cam.mp4"), "-c", "copy", "-metadata:s:v:0", "handler_name=GoPro MET", "-fflags", "+bitexact", file("plain.mp4"))
const SETTINGS = [klv("CASN", 'c', 1, codeunits("C0000000000001")); klv("EISA", 'c', 1, codeunits("HS Boost\0"));
    klv("ZFOV", 'f', 4, be(148.25f0)); klv("VFOV", 'c', 1, codeunits("S")); klv("GAIN", 's', 2, [be(Int16(-3)); be(Int16(7))]);
    klv("DATE", 'U', 16, codeunits("261229120000.000")); klv("BIGN", 'J', 8, be(typemax(UInt64)))]
const NESTED = klv("DEVC", '\0', 1, [klv("LINF", 'c', 1, codeunits("LAJ1")); klv("GAIN", 's', 2, [be(Int16(-3)); be(Int16(7))])])
with_header_block(file("plain.mp4"), file("GX020123.MP4"),
    box("udta", [box("GPMF", [SETTINGS; NESTED]); box("FIRM", codeunits("H22.03\0\0")); box("CAME", UInt8[1, 2, 255])]))
with_header_block(file("plain.mp4"), file("broken.mp4"), box("udta", [box("GPMF", [SETTINGS; codeunits("CUTOc"); 0x01; 0xff; 0xff]);
    be(UInt32(1)); codeunits("LONG"); fill(0xff, 8)]))            # a tag and a box that point beyond the end

@testset "make, model and size from the file" begin
    r = CC.identify_media(file("cam.mp4")); c = r["camera_identity"]["container"]
    @test r["kind"] == "video" && r["camera_identity"]["source"] == "container" && r["camera_identity"]["gpmf"] === nothing
    @test (c["make"], c["model"], c["width"], c["height"], c["codec"], c["fps"]) == ("TestMaker", "X1", 320, 240, "h264", 25.0)
    @test c["has_audio"] === true && c["rotation_deg"] == 0 && r["camera_key"] == "TestMaker|X1"
    @test r["stabilisation"]["eis_mode"] == "Off" && r["stabilisation"]["stabilised"] === false
    @test r["setting_identity"]["width"] == 320 && r["audio_streams"][1]["sample_rate_hz"] == 44100
    @test CC.identify_media(file("turned.mp4"))["camera_identity"]["container"]["rotation_deg"] in (90, 270)
end

@testset "sound, cover pictures and unreadable files" begin
    r = CC.identify_media(file("rec.flac"))
    @test r["kind"] == "audio" && r["camera_identity"] === nothing
    @test r["audio_streams"][1]["channels"] == 4 && r["audio_streams"][1]["sample_rate_hz"] == 48000
    @test CC.identify_media(file("song.m4a"))["kind"] == "audio"
    for name in ("notes.txt", "missing.mp4")
        r = CC.identify_media(file(name)); @test r["kind"] == "unreadable" && !isempty(r["reason"])
        @test !isempty(CC.gopro_info(file(name))["errors"])
    end
    withenv("FFPROBE" => file("no_such_ffprobe")) do
        @test_throws "FFPROBE" CC.identify_media(file("cam.mp4"))
    end
end

@testset "GoPro settings in the file header" begin
    r = CC.identify_media(file("GX020123.MP4")); g = r["camera_identity"]["gpmf"]
    @test r["camera_key"] == "C0000000000001" && r["camera_identity"]["source"] == "gpmf"
    @test (g["ZFOV"], g["VFOV"], g["EISA"], g["LINF"]) == (148.25, "S", "HS Boost", "LAJ1")
    @test r["setting_identity"]["eis_mode"] == "HS Boost" && r["stabilisation"]["stabilised"] === true
    i = CC.gopro_info(file("GX020123.MP4"))
    @test (i["chapter"], i["counter"], i["FIRM"]["ascii"], i["CAME"]["hex"]) == (2, 123, "H22.03", "0102ff")
    @test i["udta_gpmf"]["GAIN"] == [[-3, 7]] && i["udta_gpmf"]["BIGN"] == [typemax(UInt64)]
    @test CC.identify_media(file("broken.mp4"))["camera_key"] == "C0000000000001"
end

@testset "which setting of a rig" begin
    setting = Dict{String,Any}("eis_mode" => "N/A", "zfov_deg" => 148.2805, "width" => 2704, "height" => 1520, "fps" => 59.94, "codec" => "hevc")
    @test CC.media_setting_matches(Dict("eis_mode" => "Off", "zfov_deg" => 148.277), setting)
    @test !CC.media_setting_matches(Dict("zfov_deg" => 148.25), setting)
    @test CC.media_setting_matches(Dict("fps" => 60.0), setting) && !CC.media_setting_matches(Dict("fps" => 50.0), setting)
    @test !CC.media_setting_matches(Dict("lens_mode" => "S"), setting)                 # a missing key never matches
    r = CC.identify_media(file("cam.mp4"))
    small, big, also = (Dict("id" => i, "match" => m) for (i, m) in (("small", Dict("width" => 320)), ("big", Dict("width" => 1920)), ("also", Dict("height" => 240))))
    rig(match, settings...) = Dict("camera" => Dict("name" => "TestCam", "match" => match, "settings" => collect(settings)))
    maker = Dict("make" => "TestMaker")
    m = CC.match_rig_media(r, rig(maker, small, big)); @test m["camera_ok"] && m["setting_id"] == "small" && !haskey(m, "message")
    m = CC.match_rig_media(r, rig(maker, small, big, also)); @test m["setting_id"] === nothing && occursin("several", m["message"])
    m = CC.match_rig_media(r, rig(maker, big)); @test occursin("320x240, 25.0 fps, h264", m["message"])
    m = CC.match_rig_media(r, rig(Dict("serial" => "ABC"), small)); @test !m["camera_ok"] && occursin("serial", m["message"])
end

const PYTHON = something(Sys.which("python3"), Sys.which("python"), "")
@testset "the same records as the Python tools" begin
    names = ["cam.mp4", "turned.mp4", "rec.flac", "song.m4a", "GX020123.MP4", "broken.mp4", "notes.txt"]
    if isempty(PYTHON)
        @test_skip "python3 is not installed"
    else
        rig = joinpath(REPO, "src", "clicker_calibration", "rigs", "gopro_d3_A.json")
        plain(x) = JSON.parse(JSON.json(x))
        python = JSON.parse(read(`$PYTHON -I $(joinpath(REPO, "tools", "media_identity.py")) identify --rig $rig $(file.(names))`, String))
        @test isequal(python, plain(CC.identify_media(file.(names); rig=rig)))
        lines = readlines(`$PYTHON -I $(joinpath(REPO, "tools", "gpmf_lens_info.py")) $(file.(names[1:end-1]))`)
        @test isequal(JSON.parse.(lines), plain(CC.gopro_info.(file.(names[1:end-1]))))
    end
end
