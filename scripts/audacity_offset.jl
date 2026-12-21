using CSV, DataFrames
function add_offset_to_audacity_file(fname, offset=:auto; edited_suffix="_offset") 
    # fname = "/media/spin/anas/data/calf/upload/results/tmp_20261007/Two-way_2males_06_10_2025/New_device_short/manual/manual_eszter_251006.txt"
    df = CSV.read(fname, DataFrame; delim='\t', header=false)
    ## add offset time to all
    # offset = 5.298125
    if offset == :auto
        offset = joinpath(dirname(fname), "sync_delay.csv")
        @info "Using auto offset from file: $offset"
        return add_offset_to_audacity_file(fname, offset; edited_suffix=edited_suffix) 
    end
    # if !isnumeric(offset)
    if offset isa String
        df_offset = CSV.read(offset, DataFrame)
        offset = -df_offset[1, "delay_s"]
        @info "Using offset: $offset"
    end
    # end
    ## check whether each element is a number, if so add offset then convert back to string
    if eltype(df[:,1]) <: Number
        df[:,1:2] = df[:,1:2] .+ offset
    else
        for ind = 1:size(df, 1)
            s = df[ind, 1]
            try
                x = parse(Float64, s)
                df[ind, 1] = string( round(x + offset, digits=6) )
                df[ind, 2] = df[ind, 2] + offset
            catch
                s
            end
        end
    end
    # Write the modified DataFrame to a new file with "_edited" appended to the original filename
    CSV.write( splitext(fname)[1]*edited_suffix*".txt", df; delim='\t', header=false)
    return splitext(fname)[1]*edited_suffix*".txt"
end


# cli usage
if abspath(PROGRAM_FILE) == @__FILE__
    fname = ARGS[1]
    offset = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : :auto
    add_offset_to_audacity_file(fname, offset)
end