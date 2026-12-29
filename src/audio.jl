using WAV
using FileIO
using FLAC
import FLAC
using JSON
using SignalAnalysis, SignalAnalysis.Units
using FFMPEG
# require package MAT for reading .mat file
using MAT
isdefined(@__MODULE__, :attempt) || include("problem_log.jl")
include("utils.jl")
include("media_info.jl")
include("config.jl")
using Dates
include("PAM.jl")


function FLAC.save(f::File{format"FLAC"}, data::Array{T,2}, samplerate; bits_per_sample = 24, compression_level = 3) where T<:Real
    # @info "NEW SAVE FLAC v2023-12-03T15:04:45.469 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"
    
    encoder = StreamEncoderPtr()

    # Set encoder parameters
    FLAC.set_compression_level(encoder, compression_level)
    num_samples = prod(size(data))
    FLAC.set_total_samples_estimate(encoder, num_samples)
    FLAC.set_channels(encoder, size(data)[2])
    FLAC.set_sample_rate(encoder, samplerate)
    FLAC.set_bits_per_sample(encoder, bits_per_sample)

    # Open file, make sure encoder was properly initialized
    initfile!(encoder, f.filename)
    if FLAC.get_state(encoder) != FLAC.EncoderOK
        throw(InvalidStateException("Encoder state after init_file is $(get_state(en))"))
    end

    # Shove interleaved samples into the encoder by transposing, and convert to Int32
    data_t = data'
    if eltype(data) <: AbstractFloat
        data_t = round.(Int32, data'*2^(bits_per_sample - 1))
    elseif eltype(data_t) != Int32
        data_t = Int32.(data_t)
    end

    blocksize = FLAC.get_blocksize(encoder)
    for idx in 1:div(num_samples, blocksize)
        block_idxs = ((idx - 1) * blocksize + 1):(idx * blocksize)
        FLAC.process_interleaved(encoder, data_t[block_idxs])
    end
    FLAC.process_interleaved(encoder, data_t[end - rem(num_samples, blocksize) + 1:end])
    FLAC.finish(encoder)
    return nothing
end

function readAudio(aufname::Array{String,1}; kwargs...)
    d = readAudio.(aufname; kwargs...)
    return vcat(map( x -> x[1], d)...), d[1][2], d[1][3], d[1][4], d[1][5]
end

function readAudio(aufname; fname2timestamp_func=DEFAULT_fname2timestamp_func, 
    channels=DEFAULT_bin_channels, datatype=Float64, fs=500_000,
    filetype = splitext(aufname)[2] |> lowercase)
    opt = nothing; nbits = nothing; timestamp=nothing;
    # filetype = splitext(aufname)[2] |> lowercase
    if ".wav" == filetype 
        data, fs, nbits, opt = wavread(aufname, format="native")
        try
            if !isnothing(opt)
                timestamp = wav_info_read(opt)[:INAM]
            end
        catch
            try
                timestamp = fname2timestamp_func(aufname)
            catch err
                @info "No timestamp in the metadata or the file name of $(basename(aufname))"
            end
        end
    elseif ".mat" == filetype
        d = nothing
        try
            d = load(aufname)
        catch err
            @warn "Normal .mat loading failed:"
            @warn(err)
            d = matread(aufname)
        end
        data = d["data"]
        haskey(d, "fs") ? fs=d["fs"] : fs=500_000
        if length(fs)==1; fs=fs[1]; end
        
        if aufname[end-5:end-4] == "_1"
            if isfile( splitext(aufname)[1][1:end-1]*"2.mat" )
                try
                    @debug("Loading 2nd File: "*splitext(aufname)[1][1:end-1]*"2.mat")
                    d, _, _, _, _ = readAudio(splitext(aufname)[1][1:end-1]*"2.mat") # d = load(splitext(aufname)[1][1:end-1]*"2.mat")
                    data = vcat(data, d)
                catch err
                    @warn "Failed to open 2nd File.............."
                    @warn err
                end
            end
        end
    elseif filetype in [".flac", ".ogg", ".mp3"]
        @info "Reading flac/ogg/mp3 file via ffmpeg..."
        data, fs = get_videos_audiodata_all2(aufname)
    elseif filetype in vidtypes
        @info "Reading audio from video file via ffmpeg..."
        data, fs = get_videos_audiodata(aufname)
    elseif ".bin" == filetype
        data = loadDataBin2(aufname; channels=channels, datatype=datatype, fs=fs)
    else
        data, fs = load(aufname)
    end
    if !isnothing(fname2timestamp_func)
        try
            timestamp = fname2timestamp_func(aufname)
        catch err
            @info "No timestamp in the file name of $(basename(aufname))"
        end
    end
    # retry with ffmpeg if it's empty
    if isempty(data)
        @warn "No data read from file, retrying with ffmpeg..."
        data, fs = get_videos_audiodata_all2(aufname)
    end
    return data, Int(fs), nbits, opt, timestamp
end

FNAME2DT_DATE__TIME_SKIP_FRONT = 0

simple_fname2dt(aufname) = DateTime(basename(aufname)[1:17], dateformat"yyyymmdd_H.M.S")
fname2dt_dashdot(aufname) = DateTime(basename(aufname)[1:19], dateformat"yyyy-mm-dd_H.M.S")
fname2dt_date_time(aufname; skip_front=FNAME2DT_DATE__TIME_SKIP_FRONT) = DateTime(basename(aufname)[(1:15) .+ skip_front], dateformat"yyyymmdd_HHMMSS")
fname2dt_soundtrap(aufname) = DateTime("20"*basename(aufname)[findfirst(".", basename(aufname))[1] .+ (1:12)], dateformat"yyyymmddHHMMSS") #DateTime("20"*basename(aufname)[6:17], dateformat"yyyymmddHHMMSS")
fname2dt_ls1 = fname2dt_date_time
fname2dt_zoomf6(aufname) = DateTime(get_ffmpeg_metadata(aufname)["format"]["tags"]["date"] *"T"* get_ffmpeg_metadata(aufname)["format"]["tags"]["creation_time"]) #, dateformat"yyyy-mm-ddTHH:MM:SS")
fname2dt_goprolocal(vidfname) = DateTime(get_ffmpeg_metadata(vidfname)["format"]["tags"]["creation_time"][1:end-5])

function writeWAV(data, fpath; Fs=1)
    nbits = parse(Int64, string(eltype(data))[end-1:end])
    @debug nbits
    wavwrite(data, fpath; Fs=Fs, nbits=nbits)
end  

#~ matlab files
mat2wav(filepath, Fs, outfilepath=filepath; kwargs...) = mat2wav(filepath; Fs=Fs, outfilepath, kwargs)

function mat2wav(filepath; Fs=500_000, outfilepath=filepath, normalization_factor=nothing, skipdone=false)
    if isdir(filepath)
        @info "Directory! Recursively converting entire directory"
        return mat2wav.(readdir(filepath; join=true) |> skiphiddenfiles; Fs=Fs, outfilepath=outfilepath,  normalization_factor= normalization_factor)
        # broadcast(mat2wav, readdir(filepath; join=true) |> skiphiddenfiles, Fs,  joinpath.(Ref(outfilepath),(readdir(filepath)|> skiphiddenfiles) .*".wav") )
        # mat2wav.(filepath.*readdir(filepath); Fs=Fs, outfilepath=outfilepath)
    end
    
    filepath[end-3:end] != ".mat" && return
    filepath[end-4] == '2' && return
    @info filepath|>basename

    
    mkpath(outfilepath)
    if isnothing(outfilepath)
        outfilepath,_ = splitext(filepath)
        outfilepath = outfilepath*".wav"
    elseif isdir(outfilepath)
        @debug basename(filepath)[1:end-3] *"wav"
        outfilepath = joinpath(outfilepath, basename(filepath)[1:end-3] *"wav")
    end
    @debug outfilepath
    if skipdone && isfile(outfilepath) 
        @info("SKIPPED: "*outfilepath);
        return
    end

    data=nothing;fs=nothing;opt=nothing;timestamp=nothing
    try
        data,fs,_,opt,timestamp = readAudio(filepath);
    catch err
        @error(err)
        return
    end
    # vars = matread(filepath)
    # if haskey(vars, "fs")
    #     Fs = vars["fs"]
    # end

    @info extrema(data, dims=1)
    if !isnothing(normalization_factor)
        data = data ./ normalization_factor
    end
    @debug outfilepath
    wavwrite(data, outfilepath; Fs=fs)
end

# data type
using DataStructures
function find_DataDynamicRange(aufname::String; kwargs...)
    data, fs, nbits, opt, timestamp = readAudio(aufname; kwargs...)
    find_DataDynamicRange(data; kwargs...)
end


function find_DataDynamicRange(data; kwargs...)
    # data, fs, nbits, opt, timestamp = readAudio(aufname; kwargs...)
    dd=OrderedDict() #Dict()
    # Threads.@threads 
    for ele in data
        if isnothing( get(dd, ele, nothing) )
            dd[ele]=1
        else
            dd[ele]+=1
        end
    end

    return dd

    # arr = [x for (x,y) in dd]
    # sort!(arr)
    # dif = vcat(@view(arr[2:end]), 0) .- arr
    # sort(dif)

    # plot(dif)
    # histogram(dif; nbins=1000)|>display

    # # median(dif)
    # # histogram( sort(dd.keys)|>diff; nbins=2^16)
    # return arr
end

function find_DataDynamicRange_multich(aufname::String; kwargs...)
    data, fs, nbits, opt, timestamp = readAudio(aufname; kwargs...)
    find_DataDynamicRange_multich(data; kwargs...)
end

function find_DataDynamicRange_multich(data; kwargs...)
    # data, fs, nbits, opt, timestamp = readAudio(aufname; kwargs...)
    # dd=OrderedDict() #Dict()
    chs = size(data,2)
    dd = [OrderedDict() for i in 1:chs]

    Threads.@threads for ch in 1:chs
        for ele in data[:,ch]
            if isnothing( get(dd[ch], ele, nothing) )
                dd[ch][ele]=1
            else
                dd[ch][ele]+=1
            end
        end
    end

    return dd

    for ch in 1:length(dd)
        histogram( sort(dd[ch].keys)|>diff; nbins=2^16, title=string(ch)) 
        xlims!(0,0.001) |> display
        # title!(string(ch))
    end
end

# 1/2^15 * 10 .* (1:10)' |> collect

using StatsBase
# h = fit(Histogram, sort(dd[1].keys)|>diff, nbins=2^16); 
# h.edges[1][sortperm(h.weights) |> reverse]

using Pipe:@pipe

min_vals(vallist) = [(filter( <(0), vallist) |> sort)[end]; (filter( >(0), vallist) |> sort)[1]]

function voltage2binary_find(vallist; int_type=Int16)#, normal_zero_centered=true)
    try # FIXME: this is a hack to deal with the case where the data is biased from 0, can be improved to do better stats analyzing the best output with the entire data value list
        length(vallist) == 1 && return [1; vallist[1]]
        minval = min_vals(vallist) 
        small_arg = minval .|> abs |> argmin
        bias = minval[small_arg] #median(vallist) #vallist[ (vallist .- (extrema(vallist) |> mean)) .|> abs |> argmin] ]
        # return [diff(minval); (minval[1]-diff(minval)[1]*3)]
        # return [diff(minval); small_arg==1 ? minval[small_arg] : minval[small_arg] ]
        dif = diff(minval)[1]
        min_dif = (vallist |> sort |> diff |> sort)[1]
        @debug dif
        @debug min_dif
        # return [abs(min_dif-dif)<1e-10 ? dif : min_dif;
        #     minval[small_arg] ]
        default_dif = 1/2^15 * 10;
        correction = [ abs(dif-default_dif)/default_dif < 0.11 ? dif : min_dif;
            bias]

        if voltage2binary( extrema(vallist) .|> abs |>maximum, correction)  > 2^(sizeof(int_type)*8 - 1)
            @warn "voltage2binary_find: dynamic range too large, trying to find better correction..."
            @info voltage2binary( extrema(vallist) .|> abs |>maximum, correction) 
            correction[2] = vallist[ (vallist .- (extrema(vallist) |> mean)) .|> abs |> argmin] # = voltage2binary_find( map(x->x.keys,dd[ch_exceed_dynamicrange]); normal_zero_centered=false)
        end
        return correction
    catch err
        # if length(vallist) == 1
        #     return [1; vallist[1]]
        # end
        @warn "bias in data from 0"
        dif = (vallist|> sort |> diff |> sort)[1]#[1:3]
        if sum(dif |> x -> x .- x[1]) == 0
            dif = dif[1]
        end

        return [ dif; vallist[length(vallist)÷2] ]
    end
end

function voltage2binary(vallist, correction)
    (vallist .- correction[2]) ./ correction[1]
end

voltage2binary_round(vallist, correction; int_type=Int16) = round.(int_type,voltage2binary(vallist, correction)) 

binary2voltage(vallist, correction) = vallist .* correction[1] .+ correction[2]

function flac2signal(aufname::String; kwargs...)
    info = @ffmpeg_env read(`ffprobe "$aufname" -loglevel error  -v quiet -print_format json -show_format -show_streams`, String) |> JSON.parse
    
    if haskey(info["format"], "tags")
        correction = JSON.parse(info["format"]["tags"]["comment"])["correction"]
    else
        correction = JSON.parse(info["streams"][1]["tags"]["comment"])["correction"]
    end
    # correction = map(x->(x["tags"]["comment"]|>JSON.parse)["correction"], info["streams"])

    data, fs = get_videos_audiodata_all(aufname);
    hcat(binary2voltage.(eachcol(data), correction)...), fs
end

# a = voltage2binary.(map(x->x.keys, dd), map(x->x.keys, dd) .|> voltage2binary_find)
# ind = 4;
# sort(a[ind]) .- round.(sort(a[ind])) .|> abs |> plot; vline!([argmin(abs.(sort(a[ind])))]); title!(string(ind))
# [filter( <(0), a[ind]) |> sort |> x->x[end-9:end] filter( >=(0), a[ind]) |> sort |> x->x[1:10]]

# binary2voltage(voltage2binary_round(@view(data[:,ind]), correct[ind]), correct[ind]) .- data[:,ind] |> maximum


volt2binary(val, x, nbits_m1) = (val - x[2]) / x[1] * 2^nbits_m1
f_convertQuantization(x,dd, nbits_m1=15) = @pipe (dd.keys .- x[2]) ./ x[1] .* 2^nbits_m1
f_dynamic_cost(x,dd, nbits_m1=15) = @pipe (dd.keys .- x[2]) ./ x[1] .* 2^nbits_m1 .|> _ .- round(_) .|> abs |> sum

# f_dynamic(dd; trial_vrange_offset=[10.0 0.1]) = optimize(x -> f_dynamic_cost(x, dd), trial_vrange_offset, ParticleSwarm()) #, GradientDescent(); autodiff = :forward)

# using Distributed
# @everywhere function f_dynamic(dd; trial_vrange_offset=[10.0 0.01], optimizer=NelderMead())
#     return optimize(x -> f_dynamic_cost(x, dd), trial_vrange_offset, optimizer)
# end


# @time dd = find_DataDynamicRange_multich(data)
# @time correction = voltage2binary_find.(map(x->x.keys,dd))

# # data_new = Array{Int}(undef, size(data))#similar(data)
# # @time Threads.@threads for ind = 1:size(data,2)
# #     data_new[:,ind] = voltage2binary_round(@view(data[:,ind]), correction[ind])
# # end

# @time data_new = hcat( voltage2binary_round.(eachcol(data), correction)...)
# save(joinpath(dirname(aufname), splitext(aufname)[1] * ".flac"), data_new, fs; bits_per_sample=16, raw_Int_data=true)


# @time redo_data = hcat(binary2voltage.(eachcol(data_new), correction)...)
# extrema(redo_data - data; dims=1)

bin2flac(args...; kwargs...) = mat2flac(args...; filetype=".bin", kwargs...)
bin2flac_check(args...; kwargs...) = mat2flac_check(args...; filetype=".bin", kwargs...)

function mat2flac_check(filepath; kwargs...)
    accum_res = [];
    mat2flac(filepath; accum_res=accum_res, kwargs...)
    showall(accum_res)
    return accum_res
end

# using JSON
mat2flac(filepath, Fs, outfilepath=filepath; kwargs...) = mat2flac(filepath; Fs=Fs, outfilepath, kwargs...)

# FIXME: implement reduction of bit-depth if dynamic range is found to be small
# using Base64
function mat2flac(filepath; Fs=500_000, outfilepath=filepath, normalization_factor=nothing, skipdone=false, binary_channel_list=nothing, remove_original=false, remove_original_errortolerance=1.4e-4, accum_res=nothing,
    filetype=".mat", int_type=Int16, metadata=(device_ID=FILE_device_ID, location_ID=FILE_location_ID, gain_setting=FILE_gain_setting, device_location=FILE_device_location), kwargs...)
    @debug "version 2024-01-23T12:00"
    GC.gc()
    if isdir(filepath)
        @info "Directory! Recursively converting entire directory"
        @info "-- " * filepath
        return mat2flac.(readdir(filepath; join=true) |> skiphiddenfiles; Fs=Fs, outfilepath=outfilepath,  normalization_factor= normalization_factor, skipdone=skipdone, binary_channel_list=binary_channel_list, remove_original=remove_original, remove_original_errortolerance=remove_original_errortolerance, accum_res=accum_res, filetype=filetype, kwargs...)
        # broadcast(mat2wav, readdir(filepath; join=true) |> skiphiddenfiles, Fs,  joinpath.(Ref(outfilepath),(readdir(filepath)|> skiphiddenfiles) .*".wav") )
        # mat2wav.(filepath.*readdir(filepath); Fs=Fs, outfilepath=outfilepath)
    end
    
    filepath[end-3:end] != filetype && return
    filepath[end-5:end-4] == "_2" && return
    @info filepath|>basename

    outfilepath == :inplace && (outfilepath=dirname(filepath))
    mkpath(outfilepath)
    if isnothing(outfilepath)
        outfilepath,_ = splitext(filepath)
        outfilepath = outfilepath*".flac"
    elseif isdir(outfilepath)
        @debug basename(filepath)[1:end-3] *"flac"
        outfilepath = joinpath(outfilepath, splitext(basename(filepath))[1] *".flac")
    end
    #~ for ophk when file is split into 2 parts. #FIXME
    if splitext(outfilepath)[1][end-2:end] == "._1"
        splitted = splitext(outfilepath)
        outfilepath = splitted[1][1:end-3] * splitted[2]
        @info "___removed '._1' from output filename"
    end

    @debug outfilepath
    if skipdone && (isfile(outfilepath) || isfile(splitext(outfilepath)[1] * ".ogg") )
        @info("SKIPPED: "*filepath);
        return
    end

    data=nothing;fs=nothing;opt=nothing;timestamp=nothing
    try
        data,fs,_,opt,timestamp = readAudio(filepath; kwargs...);
        @debug size(data), fs
        # plot(signal(data,fs)); title!("1") |> display
    catch err
        @error(err)
        return
    end
    # vars = matread(filepath)
    # if haskey(vars, "fs")
    #     Fs = vars["fs"]
    # end

    data_old=nothing; data_binchan=nothing;
    if !isnothing(binary_channel_list)
        data_old = data;
        data_binchan = @view(data_old[:,binary_channel_list])
        maxi = maximum(data_binchan; dims=1)
        for i in 1:size(data_binchan,2)
            maxi = maximum(data_binchan[:,i])
            data_binchan[:,i] = maxi==0 ? Int16.(data_binchan[:,i]) : (data_binchan[:,i] ./ maxi .|> Int16)
        end
        # data_binchan = maxi==0 ? Int16.(data_binchan) : (data_binchan ./ maxi .|> Int16)
        data = @view(data_old[:, setdiff(1:end, binary_channel_list)])
    end
    
    # @info extrema(data, dims=1)
    @info "Finding Dynamic Range............"
    @time dd = find_DataDynamicRange_multich(data)
    @debug size(dd)
    correction = voltage2binary_find.(map(x->x.keys,dd); int_type=int_type)
    @debug correction
    #~ check correction of dd extrema is still within Nbit range
    # ch_exceed_dynamicrange = findall( >(sizeof(int_type)*8), voltage2binary.( map( x-> extrema(x.keys).|>abs|>maximum, dd), correction))
    # correction[ch_exceed_dynamicrange] = voltage2binary_find.( map(x->x.keys,dd[ch_exceed_dynamicrange]); normal_zero_centered=false)

    # data_new = Array{Int}(undef, size(data))#similar(data)
    # @time Threads.@threads for ind = 1:size(data,2)
    #     data_new[:,ind] = voltage2binary_round(@view(data[:,ind]), correction[ind])
    # end
    try
        data_new = hcat( voltage2binary_round.(eachcol(data), correction)...)
    catch err
        @error "FAILED: Convertion to newdata!! Skipping......"
        @error filepath
        @error exception=(err, catch_backtrace())
        @info extrema(hcat( voltage2binary.(eachcol(data), correction)...); dims=1)
        @info correction
        return
    end
    if !isnothing(binary_channel_list)
        data_new = hcat(data_new, data_binchan)
        data = data_old
        push!(correction, [1;0])
    end
    
    comments = JSON.json(Dict("correction"=>correction)) |> string
    if size(data_new,2) < 9
        isfile(outfilepath) && log_warning("A file of an earlier run was replaced"; file=outfilepath)

        outfilepath_temp = joinpath(tempdir(), basename(outfilepath * "_temp.flac"))
        @debug size(data_new), fs
        @debug typeof(data_new), typeof(fs)
        # plot(signal(data_new,fs)); title!("2") |> display
        if reduce(|, size(data_new,2) .== [5,6,7])
            wavfile_temp = joinpath(tempdir(), basename(splitext(outfilepath_temp)[1] * "_temp.wav"))
            writeWAV(data_new, wavfile_temp; Fs=fs)
            @ffmpeg_env run(`ffmpeg -i $wavfile_temp -acodec flac $outfilepath_temp -loglevel error -y`)
            rm(wavfile_temp)
            # @ffmpeg_env run(`ffmpeg -i $temp_wavfile -metadata comment="$comments" -acodec flac $outfilepath_temp -loglevel error -y`)
        else
            save(outfilepath_temp, data_new, fs; bits_per_sample=16)#, raw_Int_data=true)
        end
        # FIXME: combine the two steps above and below into one
        if isnothing(timestamp)
            if isnothing(metadata)
                @ffmpeg_env run(`ffmpeg -i "$outfilepath_temp" -metadata comment="$comments" -acodec copy "$outfilepath" -loglevel error -y`)
            else
                @ffmpeg_env run(`ffmpeg -i "$outfilepath_temp" -metadata comment="$comments" -metadata artist="$(metadata.device_ID)" -metadata genre="$(metadata.location_ID)" -metadata track="$(metadata.gain_setting)" -metadata album="$(metadata.device_location)" -acodec copy "$outfilepath" -loglevel error -y`)
            end
        else
            if isnothing(metadata)
                @ffmpeg_env run(`ffmpeg -i "$outfilepath_temp" -metadata comment="$comments" -metadata title="$timestamp" -acodec copy "$outfilepath" -loglevel error -y`)
            else
                @ffmpeg_env run(`ffmpeg -i "$outfilepath_temp" -metadata comment="$comments" -metadata title="$timestamp" -metadata artist="$(metadata.device_ID)" -metadata genre="$(metadata.location_ID)" -metadata track="$(metadata.gain_setting)" -metadata album="$(metadata.device_location)" -acodec copy "$outfilepath" -loglevel error -y`)
            end
        end
        # mv(outfilepath*"_meta.flac", outfilepath; force=true)
        try 
            rm(outfilepath_temp)
        catch err
            @warn "Failed to remove temp file"
            @warn err
        end
    else # merge into .ogg file from multiple .flac due to max 8 channels max limit for flac
        fnames = []
        for ind = 1:div(size(data_new,2), 8, RoundUp)
            max_channel = ind*8
            max_channel > size(data_new,2) && (max_channel = size(data_new,2))  

            fname = joinpath(pwd(), splitext(basename(outfilepath))[1]*"_n$ind.flac")  #splitext(outfilepath)[1]*"_n$ind.flac"
            save( fname, data_new[:,((ind-1)*8)+1:max_channel], fs; bits_per_sample=16)#, raw_Int_data=true)
            push!(fnames, fname)
        end
        # join_fnames = join(fnames, "' -i '")
        # join_fnames = join(["$(fname)'" for fname in fnames], " -i ")
        cmds=[]; cmds2=[];
        for fname in fnames
            push!(cmds, "-i")
            push!(cmds, "$fname")

            val = length(cmds2)÷2;
            push!(cmds2, "-map")
            push!(cmds2, val)
        end
        outfilepath = splitext(outfilepath)[1] * ".ogg"
        if !isnothing(timestamp)
            if !isnothing(metadata)
                @ffmpeg_env run(`ffmpeg $cmds $cmds2 -c:a flac -metadata comment="$comments" -metadata title="$timestamp" -metadata artist="$(metadata.device_ID)" -metadata genre="$(metadata.location_ID)" -metadata track="$(metadata.gain_setting)" -metadata album="$(metadata.device_location)" $outfilepath -loglevel error -y`)
            else
                @ffmpeg_env run(`ffmpeg $cmds $cmds2 -c:a flac -metadata comment="$comments" -metadata title="$timestamp" $outfilepath -loglevel error -y`)
            end
        else
            if isnothing(metadata)
                @ffmpeg_env run(`ffmpeg $cmds $cmds2 -c:a flac -metadata comment="$comments" $outfilepath -loglevel error -y`)
            else
                @ffmpeg_env run(`ffmpeg $cmds $cmds2 -c:a flac -metadata comment="$comments" -metadata artist="$(metadata.device_ID)" -metadata genre="$(metadata.location_ID)" -metadata track="$(metadata.gain_setting)" -metadata album="$(metadata.device_location)" $outfilepath -loglevel error -y`)
            end
        end
        rm.(fnames)
    end


    # Convert data_new to a binary string
    # binary_data = base64encode(reinterpret(UInt16, data_new));
    # # Create a pipeline of commands
    # cmds = pipeline(`echo -n $binary_data`, `base64 --decode`, `ffmpeg -f s16le -ar 500000 -ac 1 -i pipe:0 output.flac`);
    # run(cmds);


    redo_data = hcat(binary2voltage.(eachcol(data_new), correction)...)
    conversion_error = extrema(redo_data - data; dims=1)
    @info "Conversion Error:"
    @info conversion_error

    maxi = map( x-> abs.(x) |> maximum, conversion_error) |>  maximum
    print_color = :red; error_word = "FAILED!"
    if maxi < remove_original_errortolerance
        print_color = :green
        error_word = "Passed!"
        printstyled( "$error_word _________________________________________  $remove_original_errortolerance > error: $maxi\n"; color=print_color)
    else
        @warn "Conversion Error too large!!!!"
        printstyled( "$error_word _________________________________________  $remove_original_errortolerance < error: $maxi\n"; color=print_color)
        try
            open(outfilepath * "__error.json", "a") do io
                write(io, "{\"$outfilepath\": $conversion_error }")
            end
            mv(outfilepath, splitext(outfilepath)[1] * "__error" * splitext(outfilepath)[2]; force=true)
        catch err
            @warn "Failed to write error file"
            @warn err
        end
    end

    @debug outfilepath
    @debug "remove_original:    .........    .........."
    @debug remove_original
    if remove_original
        @info "check & Removing original file: $filepath....................."
        
        @info maxi
        if maxi < remove_original_errortolerance
            rm(filepath)
            @info "-- deleted: " * filepath
            # check if _2 file exists and the final file is longer than the duration of the first file #FIXME doesnt work yet
            if filepath[end-5:end-4] == "_1"
                if isfile( splitext(filepath)[1][1:end-1]*"2.mat" ) && (get_duration(outfilepath) - 360) < 0.5 #FIXME not the best implementation, temporary fix just for op hk
                    try
                        rm( splitext(filepath)[1][1:end-1]*"2.mat" )
                        @info "-- deleted: " * splitext(filepath)[1][1:end-1]*"2.mat"
                    catch err
                        @warn "Failed to open 2nd File.............."
                        @warn err
                    end
                else
                    @warn "-- 2nd file was not deleted"
                end
            end #FIXME ends
        else
            @error "Conversion Error > $remove_original_errortolerance, not removing original file: $filepath....................."
        end
    end
    isnothing(accum_res) || push!(accum_res, (filepath, maxi))
    return conversion_error #data_new, correction
end

# """
# Extract audio clips
# """
# function extract_clips(data, timestamps, clip_length, fs)
#     clips = []
#     for i in 1:length(timestamps)
#         start = timestamps[i] - clip_length/2
#         stop = timestamps[i] + clip_length/2
#         start = max(1, start)
#         stop = min(length(data), stop)
#         push!(clips, data[round(Int, start*fs):round(Int, stop*fs)])
#     end
#     return clips
# end

"""
Extract audio clips sample
"""
function extract_clips(data, t_sample, clip_length=100; flag_matrix=false)
    clips = []; starts=[]; stops=[];
    # @info "extrac clips: "
    # @info t_sample
    if ndims(t_sample)==1
        if t_sample[1] isa Number
            clip_length_half = clip_length ÷ 2
            starts = t_sample .- clip_length_half .+ 1
            stops = t_sample .+ clip_length_half
        elseif t_sample[1] isa UnitRange
            starts = map(x-> x[1], t_sample)
            stops = map(x-> x[end], t_sample)
        end
    else
        starts = t_sample[:,1]
        stops = t_sample[:,2]
    end

    for i in 1:size(t_sample,1)
        # start = t_sample[i] - clip_length_half
        # stop = t_sample[i] + clip_length_half
        start = max(1, starts[i])
        stop = min(length(data), stops[i])
        push!(clips, data[start:stop,:])
    end
    if flag_matrix
        return cat(clips...; dims= ndims(first(clips))+1)
        # return hcat(clips...)
    else
        return clips
    end
end

function extract_clips_matrix(data, t_sample, clip_length=100)
    """
    Extract clips and return a preallocated tensor with clips stacked along a new last dimension.

    The returned tensor shape is:
      - (clip_size, num_clips) for 1D data
      - (clip_size, channels, num_clips) for 2D data (samples × channels)

    Clips shorter than clip_size (near boundaries) are left-zero-padded at the end.
    """
    # determine starts/stops and clip_size
    if ndims(t_sample) == 1
        if t_sample[1] isa Number
            clip_half = clip_length ÷ 2
            starts = t_sample .- clip_half .+ 1
            stops = t_sample .+ clip_half
            clip_size = clip_length
        elseif t_sample[1] isa UnitRange
            starts = map(x -> first(x), t_sample)
            stops = map(x -> last(x), t_sample)
            clip_size = length(t_sample[1])
        else
            throw(ArgumentError("Unsupported t_sample element type: $(typeof(t_sample[1]))"))
        end
    else
        starts = t_sample[:,1]
        stops = t_sample[:,2]
        clip_size = stops[1] - starts[1] + 1
    end

    num_clips = length(starts)
    # handle 1D vs 2D data
    if ndims(data) == 1
        result = zeros(eltype(data), clip_size, num_clips)
        Threads.@threads for i in 1:num_clips
            s = max(1, Int(starts[i]))
            e = min(length(data), Int(stops[i]))
            seg = view(data, s:e)
            result[1:length(seg), i] .= seg
        end
    else
        nch = size(data, 2)
        result = zeros(eltype(data), clip_size, nch, num_clips)
        Threads.@threads for i in 1:num_clips
            s = max(1, Int(starts[i]))
            e = min(size(data,1), Int(stops[i]))
            seg = @view data[s:e, :]
            result[1:size(seg,1), :, i] .= seg
        end
    end

    return result
end

# function extract_clips_matrix(data, t_sample, clip_length)
#     clip_length_half = clip_length ÷ 2
    

#     if ndims(t_sample)==1
#         starts = t_sample .- clip_length_half .+ 1
#         stops = t_sample .+ clip_length_half
#         clip_size = clip_length
#         num_clips = length(t_sample)
#     else
#         starts = t_sample[:,1]
#         stops = t_sample[:,2]
#         clip_size = t_sample[1,2] - t_sample[1,1] + 1
#         num_clips = size(t_sample,1)
#     end
#     clips_matrix = zeros(eltype(data), clip_size, num_clips)
#     # @debug size(clips_matrix)
    
#     for i in 1:num_clips
#         # start = t_sample[i] - clip_length_half +1
#         # stop = t_sample[i] + clip_length_half
#         start = max(1, starts[i])
#         stop = min(size(data,1), stops[i])
        
#         clip = data[start:stop]
#         # @debug (start, stop)
#         # @debug size(clip)
#         clips_matrix[1:length(clip), i] = clip
#     end
    
#     return clips_matrix
# end

"""
Extract audio clips sample
"""
function extract_clips2(data, t_sample, clip_length)
    clips = 
    clip_length_half = clip_length ÷ 2
    for i in 1:length(t_sample)
        start = t_sample[i] - clip_length_half
        stop = t_sample[i] + clip_length_half
        start = max(1, start)
        stop = min(length(data), stop)
        push!(clips, data[start:stop,:])
    end
    return clips
end


fftfreq2(siglen, fs=1.0) = (0:div(siglen,2)) .* fs / siglen # 0:(fs/siglen):fs÷2

function audiofft(snip, fs=1.0; type=:linear)
    fft_val = rfft(snip, 1) .|> abs
	freqss =  fftfreq2(size(snip, 1), fs)
    if type == :log
        fft_val = 20 .* log10.(fft_val)
    end
    return fft_val, freqss
end


# dd = find_DataDynamicRange_multich(data)
# extrema(data, dims=1)
# for ch in 1:length(dd)
#     histogram( sort(dd[ch].keys)|>diff; nbins=2^16, title=string(ch)) 
#     xlims!(0,0.001) |> display
#     # title!(string(ch))
# end




# r = f_dynamic.(dd; trial_vrange_offset=[10.0 0.01])
# vrange_offset_sa = Optim.minimizer.(r)

# ddo = find_DataDynamicRange(data)
# histogram( sort(ddo.keys)|>diff; nbins=2^16); xlims!(0,0.001)

# hcat((map(x -> (x.keys |> sort |> diff |> sort)[1:100]', dd))'...)


# quantum = 1/2^15 * 10
# a=map(x -> (x.keys |> sort |> diff |> sort)[1:1000], dd) .|> mean

# delta_quant = a ./ quantum
# data2 = data ./ delta_quant'
# ddo = find_DataDynamicRange(data2)
# histogram( sort(ddo.keys)|>diff; nbins=2^16); xlims!(0,0.001)



# ch=3
# h = fit(Histogram, sort(dd[ch].keys)|>diff, nbins=2^16)
# h.edges[1][sortperm(h.weights; rev=true)]

"""
    extract_audio_segment(aufname, t, outfolder; win_size=1.0)

Extracts audio segments from the input audio file `aufname` and saves them to the specified `outfolder`.

# Arguments
- `aufname::AbstractString`: Path to the input audio file.
- `t`: Specifies the time(s) for extraction. If `t` is a 1D array, each element is treated as the center (in seconds) of a segment of length `win_size`. If `t` is a 2D array, each row specifies `[start, stop]` times (in seconds) for the segment.
- `outfolder::AbstractString`: Directory where the extracted audio segments will be saved.

# Keyword Arguments
- `win_size::Float64=1.0`: Duration (in seconds) of each segment when `t` is 1D.

# Description
- For 1D `t`: Extracts segments centered at each value in `t` with duration `win_size`.
- For 2D `t`: Extracts segments from `t[i,1]` to `t[i,2]` for each row `i`.

The function uses `ffmpeg` to perform the extraction and saves each segment as a new file in `outfolder`. Output filenames include the original base name and the segment time range.

# Returns
- `nothing`

# Example
"""
function extract_audio_segment(aufname, t, outfolder; win_size=1.0)
    mkpath(outfolder)
    base, ext = splitext(basename(aufname))

    if ndims(t) == 1
        # 1D: t is center(s), win_size in seconds
        for i in 1:length(t)
            t_start = t[i] - win_size/2
            t_end = t[i] + win_size/2
            outname = joinpath(outfolder, "$(base)_clip_$(t_start)-$(t_end)s$(ext)")
            cmd = `ffmpeg -hide_banner -loglevel error -y -ss $(round(t_start, digits=6)) -to $(round(t_end, digits=6)) -i $(aufname) -c copy $outname`
            @ffmpeg_env run(cmd)
        end
    else
        # 2D: t[:,1] = start, t[:,2] = stop (seconds)
        for i in 1:size(t,1)
            t_start = t[i,1]
            t_end = t[i,2]
            outname = joinpath(outfolder, "$(base)_clip_$(round(t_start, digits=6))-$(round(t_end, digits=6))s$(ext)")
            cmd = `ffmpeg -hide_banner -loglevel error -y -ss $(t_start) -to $(t_end) -i $(aufname) -c copy $outname`
            @ffmpeg_env run(cmd)
        end
    end
    return nothing
end


function extract_segments_from_ravenlabels(labelfname, aufname, outfolder; timestamp_func=DEFAULT_fname2timestamp_func, kwargs...)
    labels = CSV.read(labelfname, DataFrame)

    if !any(endswith.(autypes, splitext(aufname)[2] |> Ref)) 
        # not an audio file
        data_table_fname = aufname
        dts = timestamp_func(labelfname)
        df_data = CSV.read(data_table_fname, DataFrame)
        idx = findfirst(==(dts), df_data.datetime)
        if isnothing(idx)
            @warn "No matching datetime found for $(dts) in $(data_table_fname)"
            return nothing
        end
        aufname = df_data.filepath[idx]
        @info "Using audio file: $aufname"
    end
    extract_audio_segment(aufname, labels[:,["Begin Time (s)","End Time (s)"]], outfolder; kwargs...)
    return nothing
end
