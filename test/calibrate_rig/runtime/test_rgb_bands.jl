# 2026-12-10: overlay colour bands (plan reviews/plans/rgb-bands-analysis-setting-2026-12-10.md).
#   julia --project=. --startup-file=no --threads=auto test/calibrate_rig/runtime/test_rgb_bands.jl
using Test, Random, Statistics, FFTW, WAV
const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const SCRATCH = joinpath(REPO, "calibration_runs", "test_rgb_bands")
rm(SCRATCH; recursive=true, force=true); mkpath(SCRATCH)
get!(ENV, "CLICKER_ERROR_LOG", joinpath(SCRATCH, "test_error.log"))
cd(joinpath(REPO, "src"))
include(joinpath(REPO, "src", "run_example.jl"))
cd(REPO)

"""sig2rgb as it was before 2026-12-10 (verbatim body), to show the edit changes nothing that worked."""
function sig2rgb_before(sig; fs=1.0, rgb_bands=[[1000, 70_000], [70_000, 120_000], [120_000, 170_000]], kwargs...)
    fft_val, freqss = compute_rfft(sig, fs; kwargs...)
    rgb = zeros(Float32, 4, size(fft_val,2))
    for (i, band) in enumerate(rgb_bands)
        mask = (freqss .>= band[1]) .& (freqss .< band[2])
        rgb[i, :] = mean(fft_val[mask,:], dims=1)
    end
    sum_rgb = sum(rgb; dims=1)
    rgb[4,:] = sum_rgb./maximum(sum_rgb)
    rgb[1:3, :] .= @view(rgb[1:3, :]) ./ maximum(@view(rgb[1:3, :]); dims=1)
    rgb
end

"""A click-like clip: 100 samples x channels, a decaying burst at f0 plus a little noise."""
clip(fs, f0; n=100, ch=3, rng=MersenneTwister(1)) =
    [exp(-((k - 50) / 8)^2) * sin(2pi * f0 * k / fs) * (1 + 0.2c) + 1e-3 * randn(rng) for k in 1:n, c in 1:ch]


ff_run(args...) = run(pipeline(Cmd(["ffmpeg", "-v", "error", "-nostdin", "-y", args...]); stdout=devnull))
const P3 = [0.15 -0.0866 0.0; 0.0 0.1732 0.0; -0.15 -0.0866 0.0]

"""A 6 s, 192 kHz, 3-hydrophone recording with three click trains (broadband clicks) and one whistle, and a video."""
function rgb_fixture(dir)
    mkpath(dir); fs = 192000; n = 6fs; rng = MersenneTwister(4)
    X = 2e-3 .* randn(rng, n, 3)
    for t0 in (1.0, 2.5, 4.0), k in 0:11, c in 1:3
        tc = t0 + 0.012k + 1e-4c
        for s in round(Int, (tc - 2e-4) * fs):round(Int, (tc + 2e-4) * fs)
            τ = s / fs - tc
            X[s, c] += 0.4exp(-(τ / 3e-5)^2) * (sin(2pi * 40000τ) + 0.6sin(2pi * 15000τ))
        end
    end
    for s in round(Int, 3.2fs):round(Int, 3.9fs), c in 1:3       # a whistle, 8 -> 14 kHz
        t = s / fs - 3.2; X[s, c] += 0.05sin(2pi * (8000t + 4285t^2))
    end
    wav = joinpath(dir, "rec.wav"); wavwrite(X, wav; Fs=fs, nbits=24, compression=WAV.WAVE_FORMAT_PCM)
    vid = joinpath(dir, "cam.mp4"); ff_run("-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", vid)
    return wav, vid
end

"""Uncalibrated three-hydrophone detection settings, as the runner tests use."""
function rgb_device!()
    set_device__ophk_acoustic_D3()
    global rx_vect = permutedims(P3); global CHANNELS_RELEVANT = 1:3; global imsize = (240, 320)
end
colours_of(out) = Float64.(vcat(out.pixel_related_impulsive[2][:, 4:6], out.pixel_related_tonal[2][:, 4:6]))

@testset "overlay colour bands (2026-12-10)" begin
    @testset "commit 1: sig2rgb is unchanged where it worked, never NaN where it did not" begin
        # ordinary clips and bands inside the recording: exactly the old output
        for (fs, bands) in ((192000, [[1000, 30000], [30000, 60000], [60000, 96000]]),
                            (500000, [[1000, 30000], [30000, 60000], [60000, 96000]]),
                            (500000, [[1000, 30000], [30000, 60000], [60000, 160000]]),
                            (192000, [[1000, 30_000], [30_000, 60_000], [60_000, 170_000]]))       # runs past Nyquist: as before
            for f0 in (12000, 45000, 80000)
                x = clip(fs, f0)
                @test first(sig2rgb(x; fs, rgb_bands=bands)) == sig2rgb_before(x; fs, rgb_bands=bands)
            end
        end
        @test first(sig2rgb(clip(192000, 20000)[:, 1]; fs=192000, rgb_bands=rgb_bands_fallback())) ==
              sig2rgb_before(clip(192000, 20000)[:, 1]; fs=192000, rgb_bands=rgb_bands_fallback())   # one channel

        x = clip(192000, 20000); fs = 192000
        nonan(r) = !any(isnan, r) && all(isfinite, r)
        # a band entirely above Nyquist: that colour 0, no NaN (before: NaN everywhere)
        r = first(sig2rgb(x; fs, rgb_bands=[[1000, 30000], [30000, 60000], [100000, 160000]]))
        @test nonan(r) && all(r[3, :] .== 0) && any(isnan, sig2rgb_before(x; fs, rgb_bands=[[1000, 30000], [30000, 60000], [100000, 160000]]))
        # low >= high, negative, NaN: that colour 0
        for bad in ([5000, 5000], [9000, 2000], [-10, 3000], [NaN, 3000])
            r = first(sig2rgb(x; fs, rgb_bands=[bad, [30000, 60000], [60000, 96000]]))
            @test nonan(r) && all(r[1, :] .== 0)
        end
        # narrower than one bin (1.92 kHz bins for 100 samples at 192 kHz): the nearest bin, not NaN
        r = first(sig2rgb(x; fs, rgb_bands=[[20100, 20200], [30000, 60000], [60000, 96000]]))
        @test nonan(r) && any(r[1, :] .> 0)
        # not three numeric bands: the default bands
        for bad in ([[1000, 30000], [30000, 60000]], [[1000, 30000], [30000, 60000], ["a", "b"]], "red", nothing)
            @test first(sig2rgb(x; fs, rgb_bands=bad)) == first(sig2rgb(x; fs, rgb_bands=rgb_bands_fallback()))
        end
        # a channel of NaN counts as 0; a silent channel is grey with alpha 0; all silent: grey, alpha 0
        y = copy(x); y[:, 2] .= NaN
        r = first(sig2rgb(y; fs, rgb_bands=rgb_bands_fallback()))
        @test nonan(r) && r[4, 2] == 0 && all(r[1:3, 2] .== 0.5f0)
        y = copy(x); y[:, 3] .= 0
        r = first(sig2rgb(y; fs, rgb_bands=rgb_bands_fallback()))
        @test nonan(r) && r[4, 3] == 0 && all(r[1:3, 3] .== 0.5f0) && r[4, 1] > 0
        r = first(sig2rgb(zeros(100, 3); fs, rgb_bands=rgb_bands_fallback()))
        @test nonan(r) && all(r[4, :] .== 0) && all(r[1:3, :] .== 0.5f0)
    end

    @testset "commit 1: check_rgb_bands says what is cut or ignored" begin
        u, m = check_rgb_bands([[1000, 30000], [30000, 60000], [60000, 96000]], 192000; clip_len=100)
        @test u == [[1000.0, 30000.0], [30000.0, 60000.0], [60000.0, 96000.0]] && isempty(m)     # A/B: nothing to say
        u, m = check_rgb_bands([[1000, 30000], [30000, 60000], [60000, 160000]], 500000; clip_len=100)
        @test isempty(m)                                                                       # Old: nothing to say
        u, m = check_rgb_bands([[1000, 30000], [30000, 60000], [60000, 160000]], 192000)
        @test u[3] == [60000.0, 160000.0] && length(m) == 1 && occursin("runs past", m[1]) && occursin("96.0 kHz", m[1])
        u, m = check_rgb_bands([[1000, 30000], [30000, 60000], [100000, 160000]], 192000)
        @test u[3] === nothing && occursin("lies above", only(m)) && occursin("blue stays 0", only(m))
        u, m = check_rgb_bands([[9000, 2000], [30000, 60000], [60000, 96000]], 192000; kind="whistles")
        @test u[1] === nothing && occursin("whistles red band", only(m))
        u, m = check_rgb_bands([[20100, 20200], [30000, 60000], [60000, 96000]], 192000; clip_len=100)
        @test u[1] == [20100.0, 20200.0] && occursin("narrower than one frequency step", only(m))
        u, m = check_rgb_bands([[1, 2]], 192000)
        @test u == [[1000.0, 30000.0], [30000.0, 60000.0], [60000.0, 96000.0]] && occursin("default bands", only(m))
    end

    @testset "commit 2: process_detections reads rgb_bands / rgb_bands_tonal (globals by default, keywords)" begin
        wav, vid = rgb_fixture(joinpath(SCRATCH, "fixture"))
        rgb_device!()
        @test rgb_bands == [[1000, 30000], [30000, 60000], [60000, 96000]] && rgb_bands_tonal === nothing   # config.jl
        run_pd(dir; kw...) = (rm(dir; recursive=true, force=true); mkpath(dir);
            process_detections(wav, vid; res_dir=dir, flag_return=true, kw...))
        base = run_pd(joinpath(SCRATCH, "pd_default"))
        @test size(base.pixel_related_impulsive[2], 1) >= 30 && size(base.pixel_related_tonal[2], 1) >= 1
        @test !any(isnan, colours_of(base)) && !isfile(joinpath(SCRATCH, "pd_default", "warning.md"))
        # the keyword and the global give the same colours; other bands give other colours
        other = [[1000, 20000], [20000, 50000], [50000, 96000]]
        kw = run_pd(joinpath(SCRATCH, "pd_kw"); rgb_bands=other)
        @test colours_of(kw) != colours_of(base)
        global rgb_bands = other
        gl = run_pd(joinpath(SCRATCH, "pd_global"))
        @test colours_of(gl) == colours_of(kw)
        global rgb_bands = rgb_bands_fallback()
        # whistles: their own bands change only the squares
        tw = run_pd(joinpath(SCRATCH, "pd_tonal"); rgb_bands_tonal=[[2000, 8000], [8000, 14000], [14000, 24000]])
        @test tw.pixel_related_impulsive[2][:, 4:6] == base.pixel_related_impulsive[2][:, 4:6]
        @test tw.pixel_related_tonal[2][:, 4:6] != base.pixel_related_tonal[2][:, 4:6]
        # a band that does not fit: the run goes on, no NaN, one entry per problem in warning.md, said once
        bad = [[1000, 30000], [30000, 60000], [100000, 160000]]
        d = joinpath(SCRATCH, "pd_bad")
        b1 = run_pd(d; rgb_bands=bad)
        process_detections(wav, vid; res_dir=d, flag_return=true, rgb_bands=bad)          # same folder again
        entries(dir) = filter(startswith("### "), readlines(joinpath(dir, "warning.md")))
        lines = entries(d); text = read(joinpath(d, "warning.md"), String)
        @test !any(isnan, colours_of(b1)) && all(b1.pixel_related_impulsive[2][:, 6] .== 0)
        @test length(lines) == 2 && occursin("clicks blue band", lines[1]) && occursin("whistles blue band", lines[2])
        @test all(l -> occursin("Dot colours", l), lines) && count("rec.wav", text) == 2 && !isfile(joinpath(d, "error.md"))
        # whistle bands of their own that fit: only the click line
        d2 = joinpath(SCRATCH, "pd_bad2")
        run_pd(d2; rgb_bands=bad, rgb_bands_tonal=[[2000, 8000], [8000, 14000], [14000, 24000]])
        @test length(entries(d2)) == 1
    end

    @testset "commit 3: per-device bands from the setters and set_rig_calibration! (the last one set wins)" begin
        A_B = [[1000, 30000], [30000, 60000], [60000, 96000]]; OLD = [[1000, 30000], [30000, 60000], [60000, 160000]]
        @test ANALYSIS_SETTINGS_BY_RIG["gopro_d3_A"].rgb_bands == A_B && ANALYSIS_SETTINGS_BY_RIG["gopro_d3_B"].rgb_bands == A_B
        @test ANALYSIS_SETTINGS_BY_RIG["calf_hk_old"].rgb_bands == OLD
        set_device__calf_hk(); @test rgb_bands == OLD
        set_device__ophk_acoustic_D3(); @test rgb_bands == A_B
        clear_rig_calibration!()
        set_rig_calibration!(joinpath(REPO, "rigs", "calf_hk_old.json")); @test rgb_bands == OLD
        set_rig_calibration!(:A); @test rgb_bands == A_B
        set_rig_calibration!(joinpath(REPO, "rigs", "calf_hk_old.json"))
        mine = [[1000, 20000], [20000, 50000], [50000, 120000]]
        global rgb_bands = mine                                        # set after the setter: it is the one used
        @test rgb_bands == mine
        clear_rig_calibration!(); @test rgb_bands == mine              # clear leaves the bands as they are
        global rgb_bands_tonal = mine
        apply_analysis_settings!("some_other_rig")                   # a rig not in the table: the defaults
        @test rgb_bands == A_B && rgb_bands_tonal === nothing
        set_device__calf_hk(); @test rgb_bands == OLD                # (config.jl applies this setter when it loads)
        set_rig_calibration!(joinpath(SCRATCH, "rig_other.json") |> p -> (write(p, replace(read(joinpath(REPO, "rigs",
            "calf_hk_old.json"), String), "\"calf_hk_old\"" => "\"some_other_rig\"")); p))
        @test rgb_bands == A_B
        clear_rig_calibration!()
        global rgb_bands = rgb_bands_fallback()
    end
end

