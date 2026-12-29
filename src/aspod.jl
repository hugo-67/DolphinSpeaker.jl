using Pipe:@pipe
# using FFMPEG
# include("detector_impulsive.jl")
# include("localization.jl")
# threshold_impulsive = nothing
# include("detector_tonal.jl")

if false
    aufname = "/Users/abel/Documents/data/calf/Clicktest/20231005/20231005_16.27.34_log.flac" #"/Volumes/One Touch/calf/clicker_calib/20231005/20231005_16.27.34_log._1.mat"
    vidfname = "/Users/abel/Documents/data/calf/Clicktest/20231005/20231005_16.27.34_log.mkv" #"/Volumes/One Touch/calf/clicker_calib/20231005/20231005_16.27.34_log.mkv"
    res_dir = "/Users/abel/Documents/data_res/calf/click_test/20231005" #"/Volumes/One Touch/res/calf/clickertest/20231005"

    aufname = "/Volumes/One Touch/calf/clicker_calib/20231005/20231005_16.23.55_log.flac"


    analyse_dir = "/Volumes/One Touch/calf/clicker_calib/20211214"
    res_dir = "/Volumes/One Touch/res/calf/clickertest/20211214"
    analyse_dir = "/Volumes/One Touch/calf/coop/20231120"
    res_dir = "/Volumes/One Touch/res/calf/coop/20231120"

    auftype = r".wav|.flac";
    mkpath(res_dir)

    aufnames = @pipe readdir(analyse_dir; join=true) |> skiphiddenfiles |> filter( x-> occursin(auftype, x), _)
    res_impulses = detect_impulse.(aufnames, Ref(res_dir); return_datafilt=true)
    angle_list = map(res_impulse -> detection2angle(res_impulse.data_filt, res_impulse.pind_good, rx_vect; fs=res_impulse.fs, return_residual=true, window=window_impulsive), res_impulses)

    plotlyjs()
    flag_savefig = res_dir #nothing
    for ind = 1:length(angle_list)
        scatter(res_impulses[ind].pind_good_inS, angle_list[ind][1][1].|>rad2deg; markershape=:xcross, alpha=res_impulses[ind].ppeak.^2/maximum(res_impulses[ind].ppeak.^2), labels=["azimuth" "inclination"]); 
        title!(aufnames[ind]|>basename; xlabel="Time(s)", ylabel="Angle(°)") |> display
        isnothing(flag_savefig) && continue;
        savefig(joinpath(res_dir, splitext(aufnames[ind]|>basename)[1]*"_angles.png"))
        savefig(joinpath(res_dir, splitext(aufnames[ind]|>basename)[1]*"_angles.html"))

        scatter(angle_list[ind][1][1].|>rad2deg; markershape=:xcross, alpha=res_impulses[ind].ppeak.^2/maximum(res_impulses[ind].ppeak.^2), labels=["azimuth" "inclination"]); 
        title!(aufnames[ind]|>basename; xlabel="Detection Index", ylabel="Angle(°)") |> display
        savefig(joinpath(res_dir, splitext(aufnames[ind]|>basename)[1]*"_angles-index.png"))
        savefig(joinpath(res_dir, splitext(aufnames[ind]|>basename)[1]*"_angles-index.html"))
    end

    ind = 1
    res = res_impulses[ind]
    aufname = aufnames[ind]
    vidfname = splitext(aufname)[1]*".mkv"
    include("plotting.jl"); include("readImages.jl")
    using VideoIO
    plot_all_clicks(joinpath(res_dir,splitext(aufname|>basename)[1]), vidfname, res.pind_good_inS, res.data_filt, res.pind_good, angle_list[ind][2], window_impulsive, angle_list[ind][1][1]; plotsize=(1280,720))



    scatter(angs[1].|>rad2deg; markershape=:xcross, alpha=res_impulse.ppeak.^2/maximum(res_impulse.ppeak.^2))

end

################### ^  ###################  ^ ################### ^  ###################   ###################   
# # aufname = "/Users/abel/Documents/data/calf/coop/20231120/20231120_14.20.14_log.flac"
# vidfname = splitext(aufname)[1]*".mkv"
# # res_dir = "/Users/abel/Documents/data_res/calf/coop"
# # res_impulse = res_impulses[2]
# mkpath(res_dir)

# res_impulse = detect_impulse(aufname, res_dir; return_datafilt=true); #band_pass=[500 Inf], dist=80, threshold=.01)
# res_impulsetrain = detect_impulsetrain(res_impulse, res_dir);
# res_tonal = detect_tonal(aufname, res_dir)
# res = res_impulse;

# include("localization.jl")
# angs, tdoas = detection2angle(res_impulse.data_filt, res_impulse.pind_good, rx_vect; fs=res_impulse.fs, return_residual=true, window=window_impulsive)#, ref_channel=ref_channel, channels_relevant=get_relevant_channels(rx_vect),
# # getTDOA_func=get_tdoa_raw, solver_func=default_tdoa2dir_solver, cost_tdoa2ang=cost_tdoa2ang, return_residual=false)

# scatter(res_impulse.pind_good_inS, angs[1].|>rad2deg; markershape=:xcross, alpha=res_impulse.ppeak.^2/maximum(res_impulse.ppeak.^2), labels=["azimuth" "inclination"]); 
# title!(aufname|>basename; xlabel="Time(s)", ylabel="Angle(°)") |> display


# ## using Plots
# ## p1 = plot(angs[1] .|> rad2deg);
# ## p2 = plot(angs[2]);
# ## p3 = plot(res_impulse.ppeak);
# ## plot(p1, p2, p3, layout=(3,1)) 
# #
# ## plot(angs .|> rad2deg)#, tdoas, seriestype=:scatter, xlabel="angle", ylabel="tdoa", legend=false)
# ## plot(tdoas[:,1:2])#, seriestype=:scatter, xlabel="angle", ylabel="tdoa", legend=false)

# include("plotting.jl"); include("readImages.jl")
# using VideoIO
# outfol = joinpath(res_dir,splitext(aufname|>basename)[1])
# plot_all_clicks(outfol, vidfname, res.pind_good_inS, res.data_filt, res.pind_good, tdoas, window_impulsive, angs[1]; plotsize=(1280,720))

# outfol_img = joinpath(outfol, "%d.png")
# outfol_clicks = outfol * "_clicks.mp4"

# @ffmpeg_env run(`ffmpeg -framerate 30 -i $outfol_img -c:v libx264 -r 30 -pix_fmt yuv420p $outfol_clicks`)

# plotlyjs()
# scatter(res_impulse.pind_good_inS, angs[1].|>rad2deg; markershape=:xcross, alpha=res_impulse.ppeak.^2/maximum(res_impulse.ppeak.^2), labels=["azimuth" "inclination"]); 
# p=title!(aufname|>basename; xlabel="Time(s)", ylabel="Angle(°)");# |> display
# savefig(outfol * "_clicks.png")
# savefig(outfol * "_clicks.html")
# display(p)


if false

    include("run_example.jl");include("detector_impulsive.jl")
    aufname = "/Volumes/One Touch/calf/coop/20231120/20231120_14.20.14_log._1.mat"
    vidfname = "/Volumes/One Touch/calf/coop/20231120/20231120_14.20.14_log.mkv"
    res_dir = "/Volumes/One Touch/res/calf/coop"
    band_pass = tonal_band_pass; threshold_tonal = -60; threshold_impulsive = 0.050800082760299394

    process_one_set(vidfname, aufname, res_dir)


    ### showcase
    findAudioBlip("/Volumes/One Touch/calf/clicker_calib/20231006/20231006_11.37.13_log.flac"; plot_window_inS=[-1 1], band_pass=[2900 3100])
    title!("Acoustic Synchronization Channel")
    savefig("Acoustic_sync.html")
    savefig("Acoustic_sync.png")

    findVidAudioBlip("/Volumes/One Touch/calf/clicker_calib/20231006/20231006_11.37.13_log.mkv"; band_pass=[2900 3100], plot_window_inS=[-1 1])
    savefig("Video_sync.html")
    savefig("Video_sync.png")

    mat2flac("/Volumes/One Touch/calf/clicker_calib"; skipdone=true)
    mat2flac("/Volumes/One Touch/calf/coop/20231120"; skipdone=true)

    tt = findBlip_bothVidAudio.(readdir("/Volumes/One Touch/calf/clicker_calib";join=true)[4:end] |> skiphiddenfiles; plot_window_inS=[-1 1], filename_only=true, band_pass=[2900 3100], flag_savefig="/Volumes/One Touch/res/calf/clickertest/sync2")

end

include("localization.jl")
include("media_info.jl")
include("detector.jl")
include("audio.jl")
include("plotting.jl")

function localization_method(res, window, rx_vect, fs, getTDOA_func, fov_angle, aufname, vidfname, res_dir, prefix)
    #~ impulse lowpassed hilbert
    res_new = res.res_impulsetrain
    # window = window_impulsive#-130:130#
    angs3 = detection2angle(res.res_impulse.data_filt, res_new.pind_good, rx_vect;
        fs=fs, window=window, return_residual=true,
        getTDOA_func=getTDOA_func)
    ang3 = angs3[1][1]

    # convert to pixel
    p_pixels3 = angle2px(ang3, fov_angle)
    pind_vidframes3 = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    pixel_related_impulsive3 = [pind_vidframes3, p_pixels3]
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_$(prefix)_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist)*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py"], ',')
            writedlm(io, [pind_vidframes3 p_pixels3], ',')
        end
    end

    return pixel_related_impulsive3
end

# aufname = "/Users/abel/Documents/data/calf/coop/20231128/20231128_15.16.48_log.flac"
# vidfname = splitext(aufname)[1]*".mkv"
# res_dir = "/Users/abel/Documents/data_res/calf/coop/20231128_test-20231215_tt2"
# 2026-12-10: problems with the dot colour bands are said once per results folder: a yellow warning in the log and a
# entry in warning.md (problem_log.jl). A Set of (folder, message) pairs already said, kept across calls (files, blocks).
isdefined(@__MODULE__, :RGB_BANDS_REPORTED) || (RGB_BANDS_REPORTED = Set{Tuple{String,String}}())

"""Warn about colour-band problems `msgs` (from `check_rgb_bands`) once per results folder, also in the `warning.md` of
the run, or of `res_dir` when no run is going on; the run goes on (the colours are cut or set to 0, never NaN)."""
function report_rgb_bands(msgs, res_dir, aufname)
    folder = res_dir === nothing || isempty(res_dir) ? "" : abspath(res_dir)
    for m in msgs
        (folder, m) in RGB_BANDS_REPORTED && continue
        push!(RGB_BANDS_REPORTED, (folder, m))
        warn() = log_warning("Dot colours: $m"; file=string(aufname))
        isempty(folder) ? warn() : with_problem_log(warn, folder)
    end
    return nothing
end

function process_detections(aufname, vidfname; res_dir=nothing, flag_color=true, default_radius=OVERLAY_RADIUS, flag_return=false,
        rgb_bands=rgb_bands, rgb_bands_tonal=rgb_bands_tonal, rgb_report_dir=res_dir, kwargs...)
    # 2026-12-10: dot colour bands from the config.jl globals (or these keywords); whistles use rgb_bands when
    # rgb_bands_tonal is nothing. Bands that do not fit the recording are cut or skipped, with a warning and a line
    # in warning.md (of the run, else in <rgb_report_dir>, default res_dir; report_rgb_bands); the colours themselves never become NaN (sig2rgb).
    processed_skip_flag = false
    @info aufname
    data, fs, nbits, opt, timestamp = readAudio(aufname)
    bands_tonal = something(rgb_bands_tonal, rgb_bands)
    if flag_color
        report_rgb_bands(last(check_rgb_bands(rgb_bands, fs; clip_len=100, kind="clicks")), rgb_report_dir, aufname)
        report_rgb_bands(last(check_rgb_bands(bands_tonal, fs; kind="whistles")), rgb_report_dir, aufname)
    end
    res = detect_impulseNtonal((aufname, data, fs, timestamp), res_dir; threshold_tonal=nothing, processed_skip_flag=processed_skip_flag, return_datafilt=true);
    # isnothing(res) && (@info("___no results found!..."); return nothing)

    @info "Calculating angles..."
    #~ impulsive to angle to pixel
    res_new = res.res_impulsetrain
    window = window_impulsive
    # detection2angle(res_new.data_filt, res_impulse.pind_good, rx_vect; fs=res_new.fs, return_residual=true, window=window)
    # angs = detection2angle(res_new.data_filt, res_new.pind_good, rx_vect; fs=fs, window=window, return_residual=true)
    @debug size(res.res_impulse.data_filt)
    angs = detection2angle(res.res_impulse.data_filt, res_new.pind_good, rx_vect[:,get_relevant_channels(rx_vect)]; fs=fs, window=window, return_residual=true)
    # res = (;  Base.structdiff(res, NamedTuple{(:res_impulse,)})..., res_impulse=Base.structdiff(res.res_impulse, NamedTuple{(:data_filt,)}))
    ang = angs[1][1]
    # plot_ang(res_new, ang; label=["azimuth" "inclination"], type="Power")
    # for list
    # angle_list = map(res_impulse -> detection2angle(res_impulse.data_filt, res_impulse.pind_good, rx_vect; fs=res_new.fs, return_residual=true, window=window), res_new)

    # convert to pixel
    p_pixels = angle2px(ang, fov_angle)
    pind_vidframes = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    # writedlm( joinpath(res_dir, splitext(basename(aufname))[1] *"_t"*string(thresh)*"_d"*string(dist)*".csv"), ["p_pixel" "px" "py"], ',')
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Impulse_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist)*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py"], ',')
            writedlm(io, [pind_vidframes p_pixels], ',')
        end
    end

    # [pind_vidframes, p_pixels]



    #~ impulse xcorr
    res_new = res.res_impulsetrain
    window = -130:130#window_impulsive
    angs2 = detection2angle(res.res_impulse.data_filt, res_new.pind_good, rx_vect[:,get_relevant_channels(rx_vect)];
        fs=fs, window=window, return_residual=true,
        getTDOA_func=get_tdoa_raw_MaxEnergyRefChannel)
    ang2 = angs2[1][1]

    # convert to pixel
    p_pixels2 = angle2px(ang2, fov_angle)
    pind_vidframes2 = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1
    
    #~ adding colors based on frequency bands
    if flag_color
        clips = extract_clips(res.res_impulse.data_filt, res.res_impulsetrain.pind_good, 100)
        coloring = sig2rgb.(clips; fs=fs, rgb_bands=rgb_bands)
        colorings = hcat( (coloring .|> x-> x[1][1:3,argmax(x[1][end,:])])...)' #.* 255
        pow = @pipe extrema.(clips; dims=1) .|> reduce.(-, _) .|> minimum .|> log10(-_)
        alphas = stretch(pow, 0.4, 0.8)
        p_pixels2 = [p_pixels2 repeat([default_radius], size(p_pixels2, 1)) colorings alphas repeat(["circle"], size(p_pixels2, 1))]
        p_pixels = [p_pixels repeat([default_radius], size(p_pixels, 1)) colorings alphas repeat(["circle"], size(p_pixels, 1))]
        clips=nothing; GC.gc()
    end
   
    pixel_related_impulsive2 = [pind_vidframes2, p_pixels2]
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Impulse2_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist)*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py" "radius" "r" "g" "b" "a" "type"], ',')
            writedlm(io, [pind_vidframes2 p_pixels2], ',')
        end
    end

    #~ impulse lowpassed hilbert
    res_new = res.res_impulsetrain
    window = window_impulsive#-130:130#
    angs3 = detection2angle(res.res_impulse.data_filt, res_new.pind_good, rx_vect[:,get_relevant_channels(rx_vect)];
        fs=fs, window=window, return_residual=true,
        getTDOA_func=get_tdoa_envelope_filtered)
    ang3 = angs3[1][1]

    # convert to pixel
    p_pixels3 = angle2px(ang3, fov_angle)
    pind_vidframes3 = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    pixel_related_impulsive3 = [pind_vidframes3, p_pixels3]
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Impulse3_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist)*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py"], ',')
            writedlm(io, [pind_vidframes3 p_pixels3], ',')
        end
    end
    
    pixel_related_impulsive4 = localization_method(res, window_impulsive, rx_vect[:,get_relevant_channels(rx_vect)], fs, get_tdoa_raw_MaxPeakRefChannel, fov_angle, aufname, vidfname, res_dir, "Impulse4")

    if !flag_return
       res = (;  Base.structdiff(res, NamedTuple{(:res_impulse,)})..., res_impulse=Base.structdiff(res.res_impulse, NamedTuple{(:data_filt,)}))
    end


    #~ tonal to angle to pixel
    res_new = res.res_tonalsegment
    windows_tonal = map( i -> res_new.train_start[i]:res_new.train_end[i], eachindex(res_new.train_start))
    data_filt = filter_simple(@view(data[:,get_relevant_channels(rx_vect)]), tonal_band_pass; fs=fs)
    ang_tonal, tdoas_tonal = detection2angle(data_filt, windows_tonal, rx_vect[:,get_relevant_channels(rx_vect)];
        getTDOA_func = get_tdoa_raw_flexi,        
        fs=fs, window=window_impulsive)#, getTDOA_func=get_tdoa_max)

    # plot_ang(res_new, ang_tonal; label=["azimuth" "inclination"], type="Power")

    # convert to pixel
    p_pixels_tonal = angle2px(ang_tonal, fov_angle)
    pind_vidframes_tonal = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    # pind_vidframes_tonal = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    #~ adding colors based on frequency bands
    if flag_color
        clips = extract_clips(data_filt, windows_tonal)
        coloring = sig2rgb.(clips; fs=fs, rgb_bands=bands_tonal)
        colorings = hcat( (coloring .|> x-> x[1][1:3,argmax(x[1][end,:])])...)' #.* 255
        alphas = stretch(res_new.ppeak, 0.4, 0.8)
        @debug size(p_pixels_tonal), size(colorings), size(alphas)
        p_pixels_tonal = [p_pixels_tonal repeat([default_radius], size(p_pixels_tonal, 1)) colorings alphas repeat(["square"], size(p_pixels_tonal,1))]
        clips=nothing; GC.gc()
    end

    #~ repeat drawing between each start and end
    if  PARAM_TONALSPREAD 
    # (res_new.train_start[i] ./ fs : 1/get_fps(vidfname) : res_new.train_end[i] ./ fs) |> collect for i in eachindex(res_new.train_start)
    # a=[(res_new.train_start[i] ./ fs : 1/get_fps(vidfname) : res_new.train_end[i] ./ fs) |> collect for i in eachindex(res_new.train_start)]
        t=Array{Any}(undef, length(res_new.train_start)); val=Array{Any}(undef, length(res_new.train_start));
        for i in eachindex(res_new.train_start)
            t[i] = (res_new.train_start[i] ./ fs : 1/get_fps(vidfname) : res_new.train_end[i] ./ fs) |> collect
            val[i] = repeat(p_pixels_tonal[i:i,:], length(t[i]))
        end
        
        
        pind_vidframes_tonal = round.(Int, vcat(t...) * get_fps(vidfname)) .+ 1
        p_pixels_tonal = vcat(val...)
    end

    
    pixel_related_tonal = [pind_vidframes_tonal, p_pixels_tonal]
    # pixel_related_tonal = [pind_vidframes_tonal, p_pixels_tonal]

    res_new = res.res_tonal
    # writedlm( joinpath(res_dir, splitext(basename(aufname))[1] *"_t"*string(thresh)*"_d"*string(dist)*".csv"), ["p_pixel" "px" "py"], ',')
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Tonal_t"*string(res_new.threshold)*"tonal_bp"*string(res_new.band_pass[1])*"_"*string(res_new.band_pass[2])*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py"], ',')
            writedlm(io, [pind_vidframes_tonal p_pixels_tonal], ',')
        end
    end

    #~ tonal short window
    # ang_tonal_short, tdoas_tonal_short = detection2angle(data_filt, windows_tonal, rx_vect[:,get_relevant_channels(rx_vect)];
    #     getTDOA_func = get_tdoa_raw_flexi,        
    #     fs=fs, window=window_impulsive)#, getTDOA_func=get_tdoa_max)
    ang_tonal_short = detection2angle(data_filt, res_new.pind_good, rx_vect[:,get_relevant_channels(rx_vect)]; fs=fs, window=window, return_residual=true)
    ang_tonal_short = ang_tonal_short[1][1]

    # plot_ang(res_new, ang_tonal; label=["azimuth" "inclination"], type="Power")

    # convert to pixel
    p_pixels_tonal_short = angle2px(ang_tonal_short, fov_angle)
    pind_vidframes_tonal_short = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    #~ adding colors based on frequency bands
    if flag_color
        nfft = nextfastfft(round(Int, nfft_inS*res_new.fs))
        clips = extract_clips(data_filt, res_new.pind_good .+ [0 nfft-1])
        coloring = sig2rgb.(clips; fs=fs, rgb_bands=bands_tonal)
        colorings = hcat( (coloring .|> x-> x[1][1:3,argmax(x[1][end,:])])...)' #.* 255
        alphas = stretch(res_new.ppeak, 0.4, 0.8)
        @debug size(p_pixels_tonal), size(colorings), size(alphas)
        p_pixels_tonal_short = [p_pixels_tonal_short repeat([default_radius], size(p_pixels_tonal_short, 1)) colorings alphas repeat(["square"], size(p_pixels_tonal_short,1))]
        clips=nothing; GC.gc()
    end
    
    pixel_related_tonal_short = [pind_vidframes_tonal_short, p_pixels_tonal_short]
    if !isnothing(res_dir) && !isempty(res_dir)
        open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Tonal-short_t"*string(res_new.threshold)*"tonal_bp"*string(res_new.band_pass[1])*"_"*string(res_new.band_pass[2])*".csv"), "w") do io
            writedlm(io, ["p_pixel" "px" "py"], ',')
            writedlm(io, [pind_vidframes_tonal_short p_pixels_tonal_short], ',')
        end
    end


    pixel_related_impulsive = [pind_vidframes, p_pixels]
    # pixel_related_tonal = [pind_vidframes_tonal, p_pixels_tonal]

    @info res_dir
    @info res.fname
    if !isnothing(res_dir) && !isempty(res_dir)
        savejld(joinpath(res_dir, splitext(res.fname)[1]*"_angles.jld2"); ang_impulsive=angs, ang_tonal=ang_tonal, ang_tonal_short=ang_tonal_short,
            pixel_related_impulsive=pixel_related_impulsive, pixel_related_tonal=pixel_related_tonal, pixel_related_tonal_short=pixel_related_tonal_short)
    end
    
    # return [pixel_related_tonal, pixel_related_impulsive, pixel_related_tonal_short]
    # return [pixel_related_tonal, pixel_related_tonal_short, pixel_related_impulsive2, pixel_related_impulsive3, pixel_related_impulsive4]
    if flag_return
        return (;pixel_related_impulsive, pixel_related_tonal, pixel_related_impulsive2, pixel_related_tonal_short, pixel_related_impulsive3, pixel_related_impulsive4, res)
    else
        return (;pixel_related_impulsive, pixel_related_tonal, pixel_related_impulsive2, pixel_related_tonal_short, pixel_related_impulsive3, pixel_related_impulsive4)
    end

end

function detectNangles(aufname, vidfname; res_dir=nothing)
    processed_skip_flag = false
    @info aufname
    data, fs, nbits, opt, timestamp = readAudio(aufname)
    res = detect_impulseNtonal((aufname, data, fs, timestamp), res_dir; threshold_tonal=nothing, processed_skip_flag=processed_skip_flag, return_datafilt=true);
    # isnothing(res) && (@info("___no results found!..."); return nothing)

    @info "Calculating angles..."
    #~ impulsive to angle to pixel
    res_new = res.res_impulsetrain
    window = window_impulsive
    # detection2angle(res_new.data_filt, res_impulse.pind_good, rx_vect; fs=res_new.fs, return_residual=true, window=window)
    # angs = detection2angle(res_new.data_filt, res_new.pind_good, rx_vect; fs=fs, window=window, return_residual=true)
    angs = detection2angle(res.res_impulse.data_filt, res_new.pind_good, rx_vect; fs=fs, window=window, return_residual=true)
    res = (;  Base.structdiff(res, NamedTuple{(:res_impulse,)})..., res_impulse=Base.structdiff(res.res_impulse, NamedTuple{(:data_filt,)}))
    ang = angs[1][1]
    # plot_ang(res_new, ang; label=["azimuth" "inclination"], type="Power")
    # for list
    # angle_list = map(res_impulse -> detection2angle(res_impulse.data_filt, res_impulse.pind_good, rx_vect; fs=res_new.fs, return_residual=true, window=window), res_new)
    ang, res_new.pind_good_inS, splitext(basename(aufname))[1] *"_Impulse_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist)
    


    res_new = res.res_tonalsegment
    windows_tonal = map( i -> res_new.train_start[i]:res_new.train_end[i], eachindex(res_new.train_start))
    data_filt = filter_simple(data, tonal_band_pass; fs=fs)
    ang_tonal, tdoas_tonal = detection2angle(data_filt, windows_tonal, rx_vect;
        getTDOA_func = get_tdoa_raw_flexi,        
        fs=fs, window=window_impulsive)#, getTDOA_func=get_tdoa_max)

    # plot_ang(res_new, ang_tonal; label=["azimuth" "inclination"], type="Power")

    # convert to pixel
    # p_pixels_tonal = angle2px(ang_tonal, fov_angle)
    # pind_vidframes_tonal = round.(Int, res_new.pind_good_inS * get_fps(vidfname)) .+ 1

    res_new = res.res_tonal
    # writedlm( joinpath(res_dir, splitext(basename(aufname))[1] *"_t"*string(thresh)*"_d"*string(dist)*".csv"), ["p_pixel" "px" "py"], ',')
    open( joinpath(res_dir, splitext(basename(aufname))[1] *"_Tonal_t"*string(res_new.threshold)*"tonal_bp"*string(res_new.band_pass[1])*"_"*string(res_new.band_pass[2])*".csv"), "w") do io
        writedlm(io, ["p_pixel" "px" "py"], ',')
        writedlm(io, [pind_vidframes p_pixels], ',')
    end

    pixel_related_impulsive = [pind_vidframes, p_pixels]
    # pixel_related_tonal = [pind_vidframes_tonal, p_pixels_tonal]

    return [ang, res.res_impulsetrain.pind_good_inS, splitext(basename(aufname))[1] *"_Impulse_t"*string(res.res_impulse.threshold)*"_d"*string(res.res_impulse.dist),
            ang_tonal, res.res_tonal.pind_good_inS, splitext(basename(aufname))[1] *"_Tonal_t"*string(res_new.threshold)*"tonal_bp"*string(res_new.band_pass[1])*"_"*string(res_new.band_pass[2])]
    # [pixel_related_tonal, pixel_related_impulsive]

end

function ang2pixel(ang, pind_good_inS, vidfname, outfname)
    # convert to pixel
    p_pixels = angle2px(ang, fov_angle)
    pind_vidframes = round.(Int, pind_good_inS * get_fps(vidfname)) .+ 1

    # writedlm( joinpath(res_dir, splitext(basename(aufname))[1] *"_t"*string(thresh)*"_d"*string(dist)*".csv"), ["p_pixel" "px" "py"], ',')
    open( joinpath(res_dir, outfname*".csv"), "w") do io
        writedlm(io, ["p_pixel" "px" "py"], ',')
        writedlm(io, [pind_vidframes p_pixels], ',')
    end

    pind_vidframes, p_pixels
end

# angs, tdoas = detection2angle(res_impulse.data_filt, res_impulse.pind_good, rx_vect; fs=res_impulse.fs, return_residual=true, window=window_impulsive)#, ref_channel=ref_channel, channels_relevant=get_relevant_channels(rx_vect),
# # getTDOA_func=get_tdoa_raw, solver_func=default_tdoa2dir_solver, cost_tdoa2ang=cost_tdoa2ang, return_residual=false)

# scatter(res_impulse.pind_good_inS, angs[1].|>rad2deg; markershape=:xcross, alpha=res_impulse.ppeak.^2/maximum(res_impulse.ppeak.^2), labels=["azimuth" "inclination"]); 
# title!(aufname|>basename; xlabel="Time(s)", ylabel="Angle(°)") |> display

