# test-memory: 8
# Tests of lining up the rigs of a session (src/sync_rigs.jl) on synthetic recordings with known starts and drifts. The
# real data is not needed; about a minute, most of it compiling:
#   julia --project=. --startup-file=no --threads=auto test/test_sync_rigs.jl
using Test, Random
ENV["CLICKER_ERROR_LOG"] = joinpath(mktempdir(), "error.log")      # not the one in docs/
include(joinpath(@__DIR__, "..", "src", "sync_rigs.jl"))

const NOISE = MersenneTwister(1)
noise(n...) = randn(NOISE, Float32, n...)

"""Bursts of sound between 0 and `seconds` s on the reference clock: `(start, length, loudness)`."""
bursts(seconds, seed) = (rng = MersenneTwister(seed); [(seconds * rand(rng), 0.005 + 0.05rand(rng), 0.02 * 5.0^randn(rng)) for _ in 1:3seconds])

"""
What one rig records of `events`: `seconds` of sound from `start` (reference clock) on, with its own noise and drift.
`press`: `(start, length, loudness)` of the lighter on the reference clock; `hum`: loudness of a steady tone next to it.
"""
function record(events, start, seconds, fs, channels; drift=0.0, press=nothing, hum=0.0, floor=1e-3)
    x = floor .* noise(round(Int, seconds * fs), channels)
    own(t) = (t - start) / (1 + drift * 1e-6)                              # reference clock -> this recorder's clock
    samples(t, len) = max(1, round(Int, own(t) * fs) + 1):min(size(x, 1), round(Int, own(t + len) * fs))
    for (t, len, loudness) in events
        rows = samples(t, len); isempty(rows) || (x[rows, :] .+= Float32(min(loudness, 0.1)) .* noise(length(rows), channels))
    end
    if press !== nothing
        t, len, loudness = press
        for i in samples(t, len), k in 1:4
            k * 17600 < fs / 2 && (x[i, :] .+= Float32(loudness * sinpi(2 * mod(k * 17600.0 * (i - 1) / fs, 1.0))))
        end
    end
    hum > 0 && (x .+= Float32[hum * sinpi(2 * mod(35212.0 * (i - 1) / fs, 1.0)) for i in axes(x, 1)])
    return x
end

function write_wav(path, x, fs; bits=16)
    bytes = bits ÷ 8; channels = size(x, 2); n = length(x) * bytes
    mkpath(dirname(path))
    raw = Vector{UInt8}(undef, n); top = 2.0f0^(bits - 1) - 1; at = 0
    for i in axes(x, 1), c in 1:channels
        v = round(Int32, clamp(x[i, c], -1, 1) * top)
        for k in 0:bytes-1; raw[at+=1] = (v >> 8k) % UInt8; end
    end
    open(path, "w") do io
        write(io, "RIFF", UInt32(36 + n), "WAVEfmt ", UInt32(16), UInt16(1), UInt16(channels), UInt32(fs), UInt32(fs * channels * bytes),
            UInt16(channels * bytes), UInt16(bits), "data", UInt32(n), raw)
    end
end

function write_flac(path, x, fs)
    wav = tempname() * ".wav"; write_wav(wav, x, fs); mkpath(dirname(path))
    run(`ffmpeg -v fatal -nostdin -y -i $wav $path`); rm(wav)
end

"""As the NI recorder writes it: chunks of some rows of all channels."""
function write_mat(path, x, fs; chunk=(2047, size(x, 2)))
    mkpath(dirname(path))
    h5open(path, "w") do file
        file["data", chunk=chunk, deflate=1] = x
        file["fs"] = fill(Float64(fs), 1, 1)
    end
end

read_csv(path) = [NamedTuple(row) for row in ClickerCalibration.CSV.File(path)]
snapshot(root) = [(path, filesize(path), mtime(path)) for (dir, _, files) in walkdir(root) for path in [dir; joinpath.(dir, files)]]
quietly(f) = redirect_stdout(f, devnull)

@testset verbose=true "sync_rigs" begin
    @testset "which files form a recording" begin
        zoom(names...) = [[basename(p) for p in take] for take in gopro_takes(["/d/$n.WAV" for n in names])]
        @test zoom("261216_001_0002", "261216_001_0001", "261216_001_0003") == [["261216_001_000$k.WAV" for k in 1:3]]
        @test length.(zoom("261216_001_0001", "261216_001_0002", "261216_002_0001", "261216_002_0002")) == [2, 2]       # two takes
        @test length.(zoom("261216_001_0001", "261216_001_0003", "261216_001_0004")) == [1, 2]                           # 0002 is missing
        @test length.(zoom("261125_002", "261125_003", "take1", "take2")) == [1, 1, 1, 1]

        root = mktempdir(); name(k) = "20261214_15.3$k.43_log."
        for file in ["$(name(3))_1.mat", "$(name(3))_2.mat", "$(name(3)).flac", "$(name(4)).flac", "$(name(4)).wav", "$(name(5)).mat"]
            touch(joinpath(root, file))
        end
        @test basename.(only.(old_takes(readdir(root; join=true)))) == ["$(name(3))_1.mat", "$(name(4)).flac", "$(name(5)).mat"]
        @test name_time("20261214_00.00.05_log.flac") - name_time("20261213_23.59.55_log.flac") == 10 && isnan(name_time("log.flac"))

        root = realpath(mktempdir())
        for file in ["s1/Acoustics/A/x.MP4", "s1/Acoustics/A/261216_001_0001.WAV", "s1/Acoustics/B/2.Off/x.MP4", "s1/Acoustics/B/2.Off/261216_001_0001.WAV",
                "s1/Acoustics/Old/$(name(3))mkv", "s1/Acoustics/Old/$(name(3))flac", "s1/Acoustics/Old/UW taptest/$(name(1))flac",
                "s2/New_device/x.MP4", "s2/New_device/x.WAV", "s2/New_device/261217_001_0001.WAV", "s2/Acoustics/Old_device/$(name(4))mkv", "s2/Acoustics/Old_device/$(name(4))flac"]
            mkpath(dirname(joinpath(root, file))); touch(joinpath(root, file))
        end
        found(root) = [(t.rig, t.folder, t.number) for t in session_takes(find_recordings(root).recordings, root)]
        @test found(joinpath(root, "s1")) == [("A", "Acoustics/A", 1), ("B", "Acoustics/B/2.Off", 1), ("Old", "Acoustics/Old", 1)]
        @test found(joinpath(root, "s2")) == [("New", "New_device", 1), ("Old", "Acoustics/Old_device", 1)]     # folders at two levels
        @test found(joinpath(root, "s1/Acoustics/A")) == [("A", ".", 1)]
        @test_throws ArgumentError found(root)                                                 # two sessions
        touch(joinpath(root, "s1/Acoustics/A/261217_001_0001.WAV"))                            # two days, although one folder
        @test_throws r"recordings of 2 days \(261216, 261217\)" found(joinpath(root, "s1"))
    end

    @testset "work sized to the computer" begin
        GB = 10^9; piece = 120_000_000; recording = 1_300_000_000
        fits(threads, free) = (p = work_plan(threads, free, piece, recording); p.recordings * recording + p.pieces * piece <= 0.6free)
        @test work_plan(28, 80GB, piece, recording) == (; recordings=7, pieces=42)             # a workstation: all cores
        @test work_plan(128, 500GB, piece, recording) == (; recordings=32, pieces=192)
        @test work_plan(8, 6GB, piece, recording) == (; recordings=1, pieces=10)               # a laptop: all cores, little memory
        @test work_plan(16, 4GB, piece, recording).pieces == 9                                 # limited by the memory
        @test work_plan(16, GB, piece, recording) == (; recordings=1, pieces=1)                # never less than one
        @test all(fits(threads, free * GB) for threads in (1, 4, 16, 64), free in (3, 8, 30, 200))
        running = Threads.Atomic{Int}(0); most = Threads.Atomic{Int}(0)
        @test parallel_map(1:40; tasks=3) do i
            Threads.atomic_max!(most, Threads.atomic_add!(running, 1) + 1); sleep(0.002); Threads.atomic_sub!(running, 1); 2i
        end == 2:2:80
        @test most[] <= 3
    end

    @testset "reading: every format, any stretch" begin
        dir = mktempdir(); fs = 96000; n = 250_001
        x = clamp.(0.2f0 .* noise(n, 5), -0.99f0, 0.99f0); paths = [joinpath(dir, "$k") for k in 1:8]
        write_wav(paths[1] * ".wav", x, fs); write_wav(paths[2] * ".wav", x, fs; bits=24); write_flac(paths[3] * ".flac", x, fs)
        y = Float64.(x[:, 1:4]); half = 100_003
        write_mat(paths[4] * "_1.mat", y[1:half, :], fs); write_mat(paths[4] * "_2.mat", y[half+1:end, :], fs)
        write_mat(paths[5] * ".mat", y, fs; chunk=(1000, 2))                                    # not the recorder's layout
        write_wav(paths[6] * "_1.wav", x[1:half, :], fs); write_wav(paths[6] * "_2.wav", x[half+1:end, :], fs)
        write_flac(paths[7] * "_1.flac", x[1:half, :], fs); write_flac(paths[7] * "_2.flac", x[half+1:end, :], fs)
        one = [[paths[1] * ".wav"], [paths[2] * ".wav"], [paths[3] * ".flac"], [paths[4] * "_1.mat"], [paths[5] * ".mat"],
            paths[6] .* ["_1.wav", "_2.wav"], paths[7] .* ["_1.flac", "_2.flac"]]
        for (files, kind) in zip(one, (:wav, :wav, :ffmpeg, :mat, :mat, :wav, :ffmpeg))
            sound = open_sound(files); truth = kind === :mat ? x[:, 1:3] : x[:, 3:5]
            @test (sound.samples, sound.fs, sound.files[1].kind) == (n, fs, kind)
            kind === :mat && @test (sound.files[1].info["chunk"] === nothing) == (files == one[5])
            for (a, b) in ((0, 500), (half - 700, half + 900), (n - 50, n + 50), (12_345, 12_346))
                @test maximum(abs, read_stretch(sound, a, b) .- truth[a+1:min(b, n), :]) < 1e-4
            end
            slot = Slot(70_000 + 1920, 3); decoders = Dict{Int,Decoder}(); good = true          # from start to end, with overlap
            for from in 0:70_000:n-1
                to = min(from + 70_000 + 1920, n); got = unpack!(slot, sound, read_raw!(slot, sound, from, to, decoders))
                good &= size(got, 1) == to - from && maximum(abs, got .- truth[from+1:to, :]) < 1e-4
            end
            @test good
        end
        mats = open_sound.(one[4:5]); places = [(rand(NOISE, 1:2), rand(NOISE, 0:n-5000)) for _ in 1:400]     # many readers at once
        @test all(parallel_map(places; tasks=16) do (k, a)
            rand() < 0.05 && GC.gc(false)
            read_stretch(mats[k], a, a + 5000) == Float32.(y[a+1:a+5000, 1:3])
        end)
        write_wav(paths[8] * ".wav", x[:, 1:2], fs)
        @test_throws ErrorException open_sound([paths[1] * ".wav", paths[8] * ".wav"])           # not one recording
    end

    @testset "curves run on across files" begin
        dir = mktempdir(); fs = 96000; x = record(bursts(25, 5), 0.0, 25, fs, 1); cut = 1_111_111
        write_wav(joinpath(dir, "one.wav"), x, fs); write_wav(joinpath(dir, "a.wav"), x[1:cut, :], fs); write_wav(joinpath(dir, "b.wav"), x[cut+1:end, :], fs)
        slots = Channel{Slot}(2); foreach(_ -> put!(slots, Slot(ceil(Int, 10.02fs) + 1, 1)), 1:2)
        whole = listen(open_sound([joinpath(dir, "one.wav")]), slots; lighter=false).curves
        joined = listen(open_sound(joinpath.(dir, ["a.wav", "b.wav"])), slots; lighter=false).curves
        @test size(whole) == (24_998, 4) && whole ≈ joined
        cut_off = joinpath(dir, "copy.flac"); write_flac(cut_off, x, fs); open(io -> truncate(io, filesize(cut_off) * 6 ÷ 10), cut_off, "a")
        part = listen(open_sound([cut_off]), slots; lighter=false).curves
        @test 12_000 < size(part, 1) < 17_000                                                  # what is there is used
        rows = quietly(() -> line_up([Take("A", "A", 1, [joinpath(dir, "one.wav")]), Take("B", "B", 1, [cut_off])]))
        @test startswith(only(rows.warnings), "copy.flac ends") && rows.reference.rig == "A"
        @test part[1:12_000, :] ≈ whole[1:12_000, :] rtol = 1e-3
    end

    @testset "tone" begin
        for fs in (96000, 192000, 500000)
            f = 35200.0; t = (0:fs÷4-1) ./ fs; x = Float32.(0.1 .* cospi.(2 .* mod.((f + 100) .* t, 1.0)) .+ 0.3)
            y = shift_down(reshape(x, :, 1), fs, f)[:, 1]; k = 100:900
            @test y[k] ≈ 0.05 .* cispi.(2 .* 100 .* (k .- 1) ./ TONE_RATE) rtol = 0.02
        end
        dir = mktempdir(); fs = 96000; n = 11 * fs + 77; write_wav(joinpath(dir, "x.wav"), 0.1f0 .* noise(n, 1), fs)
        sound = open_sound([joinpath(dir, "x.wav")]); slots = Channel{Slot}(1); put!(slots, Slot(ceil(Int, 10.02fs) + 1, 1))
        @test tone_band(sound, 100, n, 35200.0, slots) ≈ shift_down(read_stretch(sound, 100, n), fs, 35200.0) rtol = 1e-2
    end

    @testset "matching" begin
        x = Float64.(noise(500)); x4 = [x[clamp(i + k, 1, 500)] for i in 1:500, k in -2:2]
        @test moving_mean(x, 5)[3:498] ≈ vec(mean(x4; dims=2))[3:498]
        @test moving_mean([1.0, 2, 3, 4], 4) ≈ [6, 7, 10, 13] ./ 4                             # 2 1|1 2, 1|1 2 3, 1 2 3 4, 2 3 4|4
        r = noise(3000, 4); o = r[701:1700, :] .+ 0.5f0 .* noise(1000, 4); q = match_curves(o, Searchable(r))
        direct(k) = (w = Float64.(r[k+1:k+1000, :]); w .-= mean(w; dims=1); v = o .- mean(o; dims=1); sum(w .* v) / sqrt(sum(abs2, w) * sum(abs2, v)))
        @test argmax(q) == 701 && isapprox(q[701] / q[43], direct(700) / direct(42); rtol=1e-4)
        @test match_curves(zeros(Float32, 1000, 4), Searchable(r)) === nothing

        a = flatten_curves(noise(200_000, 4) .+ 3); b = a[30_001:130_000, :] .+ noise(100_000, 4)
        b[40_001:62_000, :] .= 0                                                               # one silent window does not spoil the rest
        k = link(b, [(a, 0.0)], 31.0)
        @test abs(k.start - 30) < 0.001 && accepted(k) && k.windows < 5
        @test abs(rough_start(b, a).start - 30) < 0.01
        for (from, to) in ((30_000, 90_000), (0, 55_000), (105_000, 160_000))                  # a short reference: 25 s in common are enough
            @test abs(rough_start(b, a[from+1:to, :]).start - (30 - from / 1000)) < 0.01
        end
        @test !accepted(link(noise(100_000, 4), [(a, 0.0)], 31.0)) && link(b[1:10_000, :], [(a, 0.0)], 31.0) === nothing
    end

    @testset "lighter and sound as two sources" begin
        a = noise(200_000, 4); b = a[30_001:130_000, :] .+ noise(100_000, 4); other = noise(100_000, 4)
        press(t, score=70.0; len=1.2) = Press("start", score, 17600.0, t, t + len, ComplexF32[])
        rig(name, curves, presses...) = Heard(Take(name, name, 1, ["$name.wav"]), Sound(SoundFile[], Int[], 0, 192000, 1:1), curves, Press[presses...])
        solve(b_curves, in_a, in_b) = (A = rig("A", a, in_a...); line_up_gopro(rig("B", b_curves, in_b...), A, [(A.curves, 0.0)]))
        row, start, known = solve(b, [press(50.0), press(90.0, 20.0)], [press(20.002)])
        @test (row.verdict, row.source, row.uncertainty) == ("ok", "sound+lighter", 0.01) && occursin("lighter agrees (1 press, -2 ms)", row.evidence) && abs(start - 30) < 0.001
        @test [p.t0 for p in known] == [50.0]
        row, _, _ = solve(b, [], [])
        @test (row.verdict, row.source) == ("ok", "sound") && endswith(row.evidence, "lighter not used")
        row, start, _ = solve(b, [press(50.0)], [press(25.0)])
        @test (row.verdict, row.source) == ("check", "sound") && occursin("DISAGREES", row.evidence) && start === nothing && isnan(row.uncertainty)
        row, start, _ = solve(other, [press(50.0)], [press(20.0)])
        @test (row.verdict, row.source, row.uncertainty, row.start, row.drift) == ("check", "lighter", 0.02, 30, 0) && start === nothing
        @test solve(other, [press(50.0)], [press(20.0; len=0.9)])[1].verdict == "failed"        # another press, not the same one
        @test solve(other, [press(50.0), press(60.0)], [press(20.0)])[1].verdict == "failed"    # two answers: no answer
        row, _, _ = solve(other, [], [])
        @test (row.verdict, row.source) == ("failed", "none") && isnan(row.start) && isnan(row.uncertainty)
    end

    # A whole session. On the reference clock: A 0 - 150 s in three files, B from 3.2 s on with its own drift, the old
    # device from 8.5 s (.mat in two halves, with hum next to the lighter), 75.25 s (.flac) and 143 s (4 s of near silence).
    root = realpath(mktempdir()); session = joinpath(root, "data"); results = joinpath(root, "results"); events = bursts(150, 7)
    press = (20.0, 1.2, 0.01); old_name(t) = "20261214_" * Libc.strftime("%H.%M.%S", 40_000 + t) * "_log."
    x = record(events, 0.0, 150, 192000, 5; press); x[:, 1:2] .= 0.3f0 .* noise(size(x, 1), 2)  # the mix is not listened to
    for (k, s) in enumerate((0:59, 60:119, 120:149)); write_wav(joinpath(session, "New_device/A/261216_001_000$k.WAV"), x[first(s)*192000+1:(last(s)+1)*192000, :], 192000); end
    write_wav(joinpath(session, "New_device/B/261216_001_0001.WAV"), record(events, 3.2, 140, 192000, 1; drift=80.0, press), 192000; bits=24)
    x = record(events, 8.5, 65, 96000, 4; drift=-60.0, press=(20.0, 1.2, 0.002), hum=0.003); old = joinpath(session, "Old_device")
    write_mat(joinpath(old, old_name(8) * "_1.mat"), x[1:3_000_000, :], 96000); write_mat(joinpath(old, old_name(8) * "_2.mat"), x[3_000_001:end, :], 96000)
    write_flac(joinpath(old, old_name(75) * "flac"), record(events, 75.25, 66, 96000, 4; drift=-60.0), 96000)
    write_flac(joinpath(old, old_name(143) * "flac"), record([], 143.0, 4, 96000, 4), 96000)
    write_flac(joinpath(old, "other.flac"), record(bursts(65, 99), 0.0, 65, 96000, 4), 96000)   # does not belong here
    touch(joinpath(old, "damaged.flac")); touch.(joinpath.(session, ["New_device/A/x.MP4", "New_device/B/x.MP4", "Old_device/x.mkv"]))
    before = snapshot(session)
    run(`chmod -R a-w $session`)

    @testset "a whole session" begin
        @test quietly(() -> sync_main([session, results, "--dry-run"])) == 0 && !ispath(results)
        @test quietly(() -> sync_main([session, results])) == 1                                # `other` and `damaged` fail
        text = read(joinpath(results, "session_sync.csv"), String); rows = read_csv(joinpath(results, "session_sync.csv"))
        @test startswith(text, "rig,recording,recorder_file,rig_folder,duration_s,start_s,drift_ppm,picture_lag_s,verdict,source,uncertainty_s,evidence\n")
        @test !occursin("\r", text) && endswith(text, "\n") && !occursin("NaN", text)
        @test occursin("\nA,1,261216_001_0002.WAV,New_device/A,60.0000,60.0000,0.000,0,ok,reference,0,reference\n", text)
        @test [(r.rig, r.recording) for r in rows] == [("A", 1), ("A", 1), ("A", 1), ("B", 1), ("Old", 1), ("Old", 2), ("Old", 3), ("Old", 4), ("Old", 5)]
        row(text) = only(r for r in rows if occursin(text, r.recorder_file)); b = [r for r in rows if r.rig == "B"][1]
        old1, old2, short, other, damaged = row.([old_name(8), old_name(75), old_name(143), "other", "damaged"])
        # start and drift together give the right time at the beginning and at the end of a recording
        wrong_ms(r, start, drift) = maximum(1000abs(r.start_s - start + t * (r.drift_ppm - drift) / 1e6) for t in (0, r.duration_s))
        @test (b.verdict, b.source, b.uncertainty_s, b.duration_s) == ("ok", "sound+lighter", 0.01, 140) && wrong_ms(b, 3.2, 80) < 2
        @test (old1.verdict, old1.source, old1.duration_s) == ("ok", "sound+lighter", 65) && wrong_ms(old1, 8.5, -60) < 4     # both halves
        @test (old2.verdict, old2.source) == ("ok", "sound") && wrong_ms(old2, 75.25, -60) < 4 && old1.drift_ppm == old2.drift_ppm
        @test (short.verdict, short.source, short.uncertainty_s) == ("check", "file_name", 1) && abs(short.start_s - 143) < 1.1
        @test all(r -> (r.verdict, r.source) == ("failed", "none") && ismissing(r.start_s) && ismissing(r.uncertainty_s), (other, damaged))
        @test other.duration_s == 65 && ismissing(damaged.duration_s) && damaged.evidence == "cannot be read: damaged.flac holds no sound"
        tiny = Placed(-1e-6, -1e-6, "ok", "sound", "say \"a, b\"")                               # RFC 4180, and never -0.0000
        @test join(file_rows(Take("Old", ".", 2, ["/d/a,b.wav"]), nothing, tiny)[1], ",") == "Old,2,\"a,b.wav\",.,,0.0000,0.000,0,ok,sound,0.01,\"say \"\"a, b\"\"\""
        info = JSON.parsefile(joinpath(results, "session_sync.json"))
        @test (info["format"], info["format_version"], info["program"], info["session_folder"], info["verdict"]) == ("session_sync", 1, "sync_rigs.jl", session, "failed")
        @test info["reference"] == Dict("rig" => "A", "recording" => 1, "rig_folder" => "New_device/A") && endswith(info["created_utc"], "Z")
        @test isempty(info["left_out"]) && isempty(info["warnings"])

        problems = read(joinpath(results, "error.md"), String); doubts = read(joinpath(results, "warning.md"), String)
        @test count("### ", problems) == 2 && occursin("damaged.flac holds no sound", problems) && occursin("other.flac", problems)
        @test count("### ", doubts) == 1 && occursin("NO sound match", doubts) && occursin(old_name(143) * "flac", doubts)

        # the cache: used for the same files, not for changed ones; damaging it changes nothing
        files = readdir(joinpath(results, "sync_rigs_cache"); join=true); stamps = mtime.(files)
        changed = joinpath(old, "other.flac"); run(`touch -d 2020-01-01 $changed`); write(files[1], "damaged")
        quietly(() -> sync_main([session, results]))
        @test length(files) == 6 && basename.(files[mtime.(files) .!= stamps]) == [basename(files[1]), only(basename(f) for f in files if occursin("other", f))]
        @test read(joinpath(results, "session_sync.csv"), String) == text
    end

    @testset "the lighter in the old device, next to hum" begin
        sound = open_sound([joinpath(old, old_name(8) * "_1.mat")]); slots = Channel{Slot}(2); foreach(_ -> put!(slots, Slot(ceil(Int, 10.02 * 96000) + 1, 3)), 1:2)
        presses = begin
            a = open_sound([joinpath(session, "New_device/A/261216_001_000$k.WAV") for k in 1:3])
            big = Channel{Slot}(2); foreach(_ -> put!(big, Slot(ceil(Int, 10.02 * 192000) + 1, 3)), 1:2)
            filter(p -> p.score >= 40, listen(a, big; lighter=true).presses)
        end
        @test length(presses) == 1 && abs(presses[1].t0 - 20) < 0.01 && abs(presses[1].t1 - 21.2) < 0.01 && abs(presses[1].pitch - 17600) <= 12.5
        place = only(lighter_places(presses, sound, slots))
        @test place.strength > 2 && abs(place.offset + 8.5) < (place.exact ? 0.01 : 0.25)
        hum = joinpath(root, "hum.flac"); write_flac(hum, record(events, 0.0, 40, 96000, 3; hum=0.003), 96000)
        @test isempty(lighter_places(presses, open_sound([hum]), slots))
    end

    @testset "what cannot be lined up" begin
        @test quietly(() -> sync_main([joinpath(session, "New_device/A"), joinpath(root, "one")])) == 0 && !ispath(joinpath(root, "one"))
        wrong(args...) = redirect_stderr(() -> sync_main([args...]), devnull)
        @test wrong(session) == wrong(session, joinpath(session, "results")) == wrong(session, results, "--unknown") == wrong(joinpath(root, "none"), results) == 2
        @test quietly(() -> sync_main(["--help"])) == 0
        broken = joinpath(root, "broken")
        for path in ("New_device/A/261216_001_0001.WAV", "New_device/A/GH010001.MP4", "Old_device/20261214_15.33.43_log.flac", "Old_device/20261214_15.33.43_log.mkv")
            mkpath(dirname(joinpath(broken, path))); write(joinpath(broken, path), "not a recording")
        end
        nothing_there = mkdir(joinpath(root, "nothing")); tables = joinpath.(nothing_there, ["session_sync.csv", "session_sync.json"])
        foreach(path -> write(path, "of an earlier run"), tables)
        @test quietly(() -> wrong(broken, nothing_there, "--dry-run")) == 0 && all(isfile, tables)
        @test quietly(() -> wrong(broken, nothing_there)) == 2 && !any(isfile, tables)
        foreach(path -> write(path, "of an earlier run"), tables)                             # as the runner calls it
        @test_throws ArgumentError quietly(() -> sync_session(broken, nothing_there, [joinpath(broken, "New_device/A") => :A, joinpath(broken, "Old_device") => :Old]))
        @test !any(isfile, tables)
    end

    @testset "a drive that is gone is no damaged recording: attempt has to wait for it" begin
        drive = mkdir(joinpath(root, "drive")); path = joinpath(drive, "a.flac"); write_flac(path, record(events, 0.0, 12, 96000, 1), 96000)
        sound = open_sound([path]); take = Take("A", "A", 1, [path]); slots = Channel{Slot}(1); put!(slots, Slot(ceil(Int, 10.02 * 96000) + 1, 3)); rm(drive; recursive=true)
        Base.ScopedValues.with(PLACE => place_with(; needs=[drive])) do
            @test_throws DriveGone quietly(() -> line_up([take]))
            @test_throws DriveGone quietly(() -> listen_or_error(take, sound, slots, nothing))
        end
        @test occursin("cannot be read", only(quietly(() -> line_up([take])).rows)[3].evidence)
    end

    @testset "the data folder is only read" begin
        after = snapshot(session)
        @test first.(after) == first.(before) && all(a == b || endswith(a[1], "other.flac") for (a, b) in zip(after, before))
    end
    run(`chmod -R u+w $session`)
end
