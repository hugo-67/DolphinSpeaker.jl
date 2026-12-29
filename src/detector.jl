include("detector_impulsive.jl")
include("detector_tonal.jl")
include("detector_band.jl")

using DelimitedFiles
function write_csv(fname, input_arr, delim=','; header=["datetime" "num_impulse" "num_impulseINtrain" "num_impulsetrain" "num_tonal" "num_tonalsegment" "num_noise" "filepath"])
    if !isfile(fname)
        writedlm(fname, header, delim)
    end

    if !Sys.islinux()
        open(fname, "a") do io
            writedlm(io, input_arr, delim)
        end
    else
        text = read(fname, String)
        @debug text
        open(fname, "w") do io
            write(io, text)
            writedlm(io, input_arr, delim)
        end
    end
end

# conv_onesided(u,v) = conv(u, v)[length(v):end-(length(v)-1)]
# conv_onesided_centreMID(u,v) = conv(u, v)[ (length(v)+1:end-(length(v)-1)) .- length(v)÷2]

#~ click detection
# aufname = "/Users/abel/Documents/data/Hawaii_2022-09/punnet_red/2022-09-27/2022-09-27_08.05.34__2-1664301934595.wav"
# res_dir = "/Users/abel/Documents/data_res/aspod/Hawaii_2022-09/punnet_red"
# threshold_impulsive = 0.01 #0.21 #0.215
# click_train_minlen = 7 #[n+1]clicks within (click_train_check_interval)seconds
# click_train_check_interval = 1 #seconds has at least (click_train_minlen) clicks
# rx = 0.5/sqrt(3) .* exp.(im.* deg2rad.([-30 90 -150]) )
# rx_vect = [real(rx); imag(rx); zeros(1,3)]

# function skippable_func(fname, res_dir, processed_skip_flag, processed_skip_strict)
#     @debug "processed_skip_flag: ", processed_skip_flag
#     @debug "processed_skip_strict: ", processed_skip_strict
#     @debug "skip_strick: ", any(fname2 -> startswith(fname2, splitext(aufname)[1]*"_"), readdir(res_dir))
#     @debug "startswith: ", splitext(aufname)[1]*"_"
#     return processed_skip_flag && isfile(joinpath(res_dir, fname)) && (@info("___skipped!..."); return true) ||
#            processed_skip_flag && !processed_skip_strict && any(fname2 -> startswith(fname2, splitext(fname)[1]*"_"), readdir(res_dir)) && (@info("___skipped!..."); return true)
# end

function detect_impulseNtonal_dir(aufname, res_dir; processed_skip_flag=false, kwargs...)
    if isdir(aufname)
        _,files = split_vid_au(aufname)
        return process_one_file.(files, Ref(res_dir); magnetic_declination_deg=9, overlay_flag=false, processed_skip_flag=processed_skip_flag, kwargs...)
    else
        return detect_impulseNtonal(aufname, res_dir; processed_skip_flag=processed_skip_flag, kwargs...)
    end
end

"""
    detect_impulseNtonal(path, res_dir; tonal_method=:legacy, tonal_only=false, ...)

Run the existing impulse, tonal and boat pipeline. The experimental Julia
backend is selected with `tonal_method=:ridge`. Use `tonal_only=true` for
bounded-memory filename scanning. The combined call retains the existing
impulse and boat branches and their full-recording inputs.

Ridge operating points are `:review` (score 3.5) and `:recall_first` (score
−1.5). `ridge_score_threshold` explicitly overrides the acoustic rank score.
`ridge_trace=true` returns sparse time/frequency points with support flags.
Ridge uses the available physical channels enabled by `rx_vect`, and
chooses another enabled reference if `ref_channel` is unavailable. Set
`rx_vect=nothing` to analyze only the reference channel.
The fitted April detector missed both thresholds on the independent June
test and is intended for experimental review.
"""
function detect_impulseNtonal(aufname::String, res_dir; processed_skip_flag=false, processed_skip_strict=true,
        tonal_method=:legacy, tonal_only=false, ridge_profile=TonalRidge.DEFAULT_PROFILE,
        ridge_operating_point=:review, ridge_score_threshold=nothing, ridge_trace=false,
        rx_vect=rx_vect, ref_channel=ref_channel, kwargs...)
    if tonal_method === :ridge
        if tonal_only
            fs, nchannels = TonalRidge.audio_metadata(aufname, "ffprobe")
            receivers = ridge_receivers(nchannels, rx_vect, ref_channel)
            settings = ridge_options(ridge_profile, ridge_operating_point, ridge_score_threshold, ridge_trace, receivers)
            fname = splitext(basename(aufname))[1] * settings.suffix * "_tonal-only.jld2"
            if processed_skip_flag && !isnothing(res_dir) && isfile(joinpath(res_dir,fname))
                @info "Skipping existing ridge result" fname
                return nothing
            end
            scan = TonalRidge.scan_file(aufname, fs, nchannels, settings.model;
                channels=settings.channels, threshold=settings.threshold, include_trace=settings.trace)
            return ridge_tonal_only_output(aufname, scan, settings, res_dir)
        end
    elseif tonal_method === :legacy
        tonal_only && throw(ArgumentError("tonal_only requires tonal_method=:ridge"))
        processed_skip_flag && !processed_skip_strict && any(fname2 -> startswith(fname2, splitext(aufname|>basename)[1]*"_") &&
            !occursin("__tonal-ridge-", fname2), readdir(res_dir)) && (@info("___skipped!..."); return nothing)
    else
        throw(ArgumentError("tonal_method must be :legacy or :ridge"))
    end
    data, fs, _, opt, timestamp = readAudio(aufname)
    detect_impulseNtonal((aufname, data, fs, timestamp), res_dir; opt=opt, processed_skip_flag, processed_skip_strict,
        tonal_method, ridge_profile, ridge_operating_point, ridge_score_threshold, ridge_trace,
        rx_vect, ref_channel, kwargs...)
end
function detect_impulseNtonal(aufname_data_fs_timestamp::Tuple, res_dir=nothing;
    threshold_tonal = threshold_tonal, freq_maxbandwidth = freq_maxbandwidth, freq_width_db=freq_width_db,
    percent_quiet = percent_quiet, tonal_band_pass=tonal_band_pass,
    impulsive_band_pass=impulsive_band_pass,
    processed_skip_flag = false, processed_skip_strict=true, opt=nothing,
    rx_vect=rx_vect, ref_channel=ref_channel,
    detect_impulse=detect_impulse, detect_tonal=detect_tonal, detect_boat=detect_boat, detect_impulsetrain=detect_impulsetrain,
    tonal_method=:legacy, tonal_only=false, ridge_profile=TonalRidge.DEFAULT_PROFILE,
    ridge_operating_point=:review, ridge_score_threshold=nothing, ridge_trace=false,
    kwargs...
    )
    aufname, data, fs, timestamp = aufname_data_fs_timestamp
    tonal_method in (:legacy, :ridge) || throw(ArgumentError("tonal_method must be :legacy or :ridge"))
    ridge = if tonal_method === :ridge
        receivers = ridge_receivers(size(data,2), rx_vect, ref_channel)
        ridge_options(ridge_profile, ridge_operating_point, ridge_score_threshold, ridge_trace, receivers)
    end
    if tonal_only
        isnothing(ridge) && throw(ArgumentError("tonal_only requires tonal_method=:ridge"))
        fname = splitext(basename(aufname))[1] * ridge.suffix * "_tonal-only.jld2"
        processed_skip_flag && !isnothing(res_dir) && isfile(joinpath(res_dir,fname)) && return nothing
        scan = TonalRidge.scan_samples(data, fs, ridge.model;
            channels=ridge.channels, threshold=ridge.threshold, include_trace=ridge.trace)
        return ridge_tonal_only_output(aufname, scan, ridge, res_dir)
    end
    @info "-------"*aufname
    fname = splitext(aufname)[1]*"_t"*string(threshold_impulsive)*"_d"*string(dist_impulsive) *"__cps"*string((click_train_minlen+1)/click_train_check_interval)*  ".jld2" |> basename
    if !isnothing(ridge)
        fname = splitext(basename(aufname))[1] * ridge.suffix * "_combined.jld2"
    end
    @debug fname
    @debug "res_dir: ", res_dir

    # # check if already processed
    # skippable_func(fname, res_dir, processed_skip_flag, processed_skip_strict) && return nothing
    
    @debug "processed_skip_flag: ", processed_skip_flag
    @debug "processed_skip_strict: ", processed_skip_strict
    @debug "skip_strict: ", !isnothing(res_dir) && isdir(res_dir) && any(fname2 -> startswith(fname2, splitext(aufname)[1]*"_"), readdir(res_dir))
    @debug "startswith: ", splitext(aufname)[1]*"_"


    isnothing(res_dir) || mkpath(res_dir)
    processed_skip_flag && !isnothing(res_dir) && isfile(joinpath(res_dir, fname)) && (@info("___skipped!..."); return nothing)
    if isnothing(ridge) && processed_skip_flag && !processed_skip_strict
        any(fname2 -> startswith(fname2, splitext(aufname|>basename)[1]*"_") &&
            !occursin("__tonal-ridge-", fname2), readdir(res_dir)) && (@info("___skipped!..."); return nothing)
    end
    
    
    # data, fs, _, opt, timestamp = readAudio(aufname)
    isempty(data) && (@warn("___skipped!^^^^^^^Empty Data..........."); return nothing)
    branch_res_dir = if isnothing(ridge) || isnothing(res_dir)
        res_dir
    else
        # Preserve receivers' ordinary artifact naming inside the ridge result.
        mkpath(joinpath(res_dir, splitext(fname)[1] * "_branches"))
    end
    # res_impulse = detect_impulse((aufname, data, fs), res_dir; ref_channel=ref_channel, threshold=0.21)

    # band_pass = impulsive_band_pass #[60, fs/2*.98]
    data_filt = data;
    # if !iszero(band_pass[1]) || !isinf(band_pass[2])
    #     filter_type = nothing
    #     if iszero(band_pass[1]) 
    #         filter_type = Lowpass(band_pass[2]; fs=fs)
    #     elseif isinf(band_pass[2]) 
    #         filter_type = Highpass(band_pass[1]; fs=fs)
    #     else
    #         filter_type = Bandpass(band_pass[1], band_pass[2]; fs=fs)
    #     end

    #     filter_weight = digitalfilter(filter_type, Butterworth(butterworth_size))
    #     data_filt = mapslices( x -> filtfilt( filter_weight, x), data, dims=1)
    # end

    res_impulse = nothing
    res_impulsetrain = nothing
    impulse_reference = isnothing(ridge) ? ref_channel : ridge.reference
    task_impulsive = @async begin
        res_filt = detect_impulse((aufname, data_filt, fs), branch_res_dir; ref_channel=impulse_reference, kwargs...)
        res_impulse=res_filt
        if isnothing(ridge) && isnothing(threshold_impulsive)
            fname = splitext(aufname)[1]*"_t"*string(res_impulse.threshold)*"_d"*string(dist_impulsive) *"__cps"*string((click_train_minlen+1)/click_train_check_interval)*  ".jld2" |> basename
        end
        # tdoas = get_tdoa_raw(data_filt, res.pind_good ; window=window_impulsive, ref_channel=ref_channel)
        res_impulsetrain = detect_impulsetrain(res_filt, branch_res_dir)
        GC.gc()
    end


    ###################################################################
    #~ whistles/tonal_indices
    # band_pass = [5000, 14001]
    # threshold_tonal = -95#without minusing noise 
    # band_pass = [5000 64000] #[5000 24000] #[5000 28000]
    # threshold_tonal = 24#26# -95#without minusing noise -93# -6# -68 #-90 #-95 #
    # freq_maxbandwidth = 10000 #300
    # freq_width_db=3
    # percent_quiet = 0.001

    res_tonal = nothing
    res_tonalsegment = nothing
    task_tonal = @async begin
        if isnothing(ridge)
            res_tonal = detect_tonal((aufname, @view(data[:,get_relevant_channels(rx_vect)]), fs), res_dir;
                        ref_channel=ref_channel, thresh_tonal=threshold_tonal,
                        band_pass=tonal_band_pass,
                        freq_maxbandwidth=freq_maxbandwidth, freq_width_db=freq_width_db,
                        percent_quiet=percent_quiet)
            res_tonalsegment = combine_detections_conv(data, res_tonal; res_dir=res_dir)
        else
            scan = TonalRidge.scan_samples(data, fs, ridge.model;
                channels=ridge.channels, threshold=ridge.threshold, include_trace=ridge.trace)
            res_tonal, res_tonalsegment = ridge_detector_output(aufname, scan, ridge, res_dir)
        end
        GC.gc()
    end

    # Existing custom boat hooks keep their positional calling convention.
    res_boat = if !isnothing(ridge) && detect_boat === getfield(@__MODULE__, :detect_boat)
        detect_boat((aufname,data,fs), branch_res_dir; ref_channel=ridge.reference)
    else
        detect_boat((aufname,data,fs), branch_res_dir)
    end

    wait(task_impulsive)
    wait(task_tonal)
    # ang_impulsetrain, tdoas = detection2angle(data_filt, res_impulsetrain.pind_good, rx_vect;
    #             fs=fs, window=window_impulsive)#, getTDOA_func=get_tdoa_max)

    if !isnothing(res_dir) && !isnothing(ridge)
        saved_impulse = hasproperty(res_impulse,:data_filt) ?
            Base.structdiff(res_impulse,NamedTuple{(:data_filt,)}) : res_impulse
        save_ridge_result(joinpath(res_dir,fname); aufname, timestamp, res_impulse=saved_impulse,
            res_impulsetrain, res_tonal, res_tonalsegment, res_boat, branch_res_dir,
            threshold_impulsive, dist_impulsive, click_train_check_interval, fs)
    elseif !isnothing(res_dir)
        try #if !Sys.islinux()
            savejld(joinpath(res_dir, fname); aufname, timestamp,
                res_impulse= hasproperty(res_impulse, :data_filt) ? Base.structdiff(res_impulse, NamedTuple{(:data_filt,)}) : res_impulse,
                res_impulsetrain, res_tonal, res_tonalsegment, res_boat,
                threshold_impulsive, dist_impulsive, click_train_check_interval, fs
            )   #,ang_impulsetrain)
        catch err #else
            @info "..Cant directly save jld file"
            jldsave(joinpath("",fname); aufname, timestamp,
            res_impulse= hasproperty(res_impulse, :data_filt) ? Base.structdiff(res_impulse, NamedTuple{(:data_filt,)}) : res_impulse,
            res_impulsetrain, res_tonal, res_tonalsegment, res_boat,
            threshold_impulsive, dist_impulsive, click_train_check_interval, fs
            ) #,ang_impulsetrain)
            isfile(joinpath(res_dir, fname)) && log_warning("A file of an earlier run was replaced"; file=joinpath(res_dir, fname))
            mv( joinpath("", fname), joinpath(res_dir, fname), force=true)
        end
    end
    
    if isnothing(timestamp)
        try
            timestamp = split(basename(aufname),"__")[1]
        catch err
            timestamp = basename(aufname)
        end
    end
    counts_name = isnothing(ridge) ? "counts.csv" : "counts" * ridge.suffix * ".csv"
    isnothing(res_dir) || write_csv(joinpath(res_dir,counts_name),
        [timestamp length(res_impulsetrain.pind) res_impulsetrain.num_click_in_trains res_impulsetrain.num_detection res_tonal.num_detection res_tonalsegment.num_detection res_boat.num_detection aufname])

    result = (;res_impulse, res_impulsetrain, res_tonal, res_tonalsegment, click_train_minlen, res_boat, fname, fs)
    return isnothing(ridge) ? result : merge(result, (;branch_res_dir))
end

"""
    detect_all(aufol::String, res_dir::String; ftype=".flac")

Detects impulses and tonal sounds in audio files within a specified directory and generates a summary of the detections.

# Arguments
- `aufol::String`: The directory containing the audio files to be processed.
- `res_dir::String`: The directory where the results and summary will be saved.
- `ftype::String`: The file type of the audio files to be processed (default is ".flac").

# Description
This function performs the following steps:
1. Creates a summary directory within the specified results directory.
2. Tabulates data from the audio files and saves it as a CSV file in the summary directory.
3. Detects impulses and tonal sounds in each audio file and saves the results in the specified results directory.
4. Generates a summary plot of the detections and saves it as an HTML file in the summary directory.

# Example
```julia
detect_all("/path/to/audio/files", "/path/to/results", ftype=".wav")
```
"""
function detect_all(aufol, res_dir; ftype=".flac")
    dir_summary = joinpath(res_dir, "summary")
    @info dir_summary
    mkpath(dir_summary)
    tabulate_data(aufol, output=joinpath(dir_summary,"files.csv"), fname2timestamp_func=fname2dt_soundtrap, filetype="flac")
    res = detect_impulseNtonal.(readdir(aufol; join=true) |> filter(endswith(ftype)), Ref(res_dir); detect_impulse=detect_impulseNarrowBand, processed_skip_flag=true)
    detectionsfiles2plot(joinpath(res_dir, "counts.csv"); res_dir=dir_summary , plottype=PlotlyJS.bar)
end