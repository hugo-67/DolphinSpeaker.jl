using Pkg
Pkg.activate(".")

using ProgressMeter
include("detector.jl")
include("plotting.jl"); plotlyjs()
include("tabulate_data.jl")

set_device__hydromoth()
# global tonal_band_pass = [1000, 10_000] #[2000, 22_000]

include("config.jl")
set_device__hydromoth_dugong()
# set_device__hydromoth_dugong(sensitivity=:high_recall) #call_type=:trill, 
set_device__hydromoth_dugong(call_type=:trill)
global tonal_threshold_median = 0.1
global threshold_tonal = nothing           # automatic noise-relative threshold
global tonal_band_pass = [1000, 8_000]      # Hz, recall-oriented search
global nfft_inS = 0.05                      # 20 ms STFT windows
# global window_tonal = 0.02                  # keep the window configuration aligned
global percent_quiet = 0.1                 # existing quiet-frame baseline

# global tonal_threshold_median = 8      # dB, more selective
global freq_width_db = 2
global freq_maxbandwidth = 5_000  

# test
freq_width_db = 4
tonal_threshold_median=20

#### trial one file
res = detect_impulseNtonal("/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/D1_080426/20260411_020000.flac",
"/media/spin/anas2/data_res/dolphin/marecet/drc/D1_dugong_$(Dates.format(Dates.now(), "yyyymmdd_HHMMSS"))")

# annotation file: /media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/D1_080426/20260408_090547.Table.1.selections.txt
####

data_folders = 
[
# "/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/Feb 2023 - LGK/H1",
# "/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/Oct 2021 - LGK/H5 - Teluk Apau/23102021 - 26102021",
# "/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/Hydromoth 2025-LGK/H5"
"/media/spin/anas/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/D1_080426",
"/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/D1_120426",
"/media/spin/anas2/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong/D1_180626"
]
# ftype = ".WAV"
# result_directory = "/media/spin/anas2/data_res/dolphin/marecet/langkawi_hydromoth/20261022_0500"

ftype = ".flac"
result_directory = "/media/spin/anas/data_res/dolphin/marecet/drc/D1_dugong-setting" #"/media/spin/anas/data_res/dolphin/marecet/drc/D1_1kHz-10kHz"

# simple check of file name to configure NAME2DT_DATE__TIME_SKIP_FRONT automatically
files = readdir(data_folders[1]; join=true) |> filter(endswith(ftype))
files[1]
for ind=-1:100
    try
        DEFAULT_fname2timestamp_func(files[1]; skip_front=FNAME2DT_DATE__TIME_SKIP_FRONT)
    catch e
        @warn "Failed to get timestamp from filename: $e; FNAME2DT_DATE__TIME_SKIP_FRONT=$FNAME2DT_DATE__TIME_SKIP_FRONT"
        FNAME2DT_DATE__TIME_SKIP_FRONT = ind
    end
end
if FNAME2DT_DATE__TIME_SKIP_FRONT == 100
    @error "Failed to determine correct FNAME2DT_DATE__TIME_SKIP_FRONT"
else
    @info "Final FNAME2DT_DATE__TIME_SKIP_FRONT: $FNAME2DT_DATE__TIME_SKIP_FRONT\n"
end



# # num_proc_per_run = 2
# # proc_free = true(num_proc_per_run)

# analyse
for aufol in data_folders
    @info "Processing folder: $aufol"
    files = readdir(aufol; join=true) |> filter(endswith(ftype))
    files = vcat(files, readdir(aufol; join=true) |> filter(endswith("wav")))
    res_dir = joinpath(result_directory, Dates.format(DEFAULT_fname2timestamp_func(files[1]), "yyyymmdd_HHMMSS"))
    isnothing(res_dir) || mkpath(res_dir); isfile(joinpath(res_dir, "index.html")) || cp("web/index.html", joinpath(res_dir, "index.html"))
    isnothing(res_dir*"_nbhf") || mkpath(res_dir*"_nbhf"); isfile(joinpath(res_dir*"_nbhf", "index.html")) || cp("web/index.html", joinpath(res_dir*"_nbhf", "index.html"))
    @showprogress for file in files
        fname, ext = splitext(basename(file))
        @info "Processing file: $(dirname(file))/\033[32m$fname\033[0m$ext"
        try
            detect_impulseNtonal(file, res_dir; processed_skip_flag=true, processed_skip_strict=false)
            # GC.gc()
            # detect_impulseNtonal(file, res_dir*"_nbhf"; detect_impulse=detect_impulseNarrowBand, processed_skip_flag=true, processed_skip_strict=false)
        catch e
            @error "Error processing file $file: $e"
        end
        GC.gc() # run garbage collector to free memory
    end
end

run(`send.sh "julia done"`)
run(`send.sh "$result_directory/20260408_090547/counts.csv"`)

sleep(10)
print("Exiting... wait 10 seconds")
exit(0)

#~ multiple processes
# num_proc_per_run = 2
# for aufol in data_folders
#     @info "Processing folder: $aufol"
#     files = readdir(aufol; join=true) |> filter(endswith(ftype))
#     files = vcat(files, readdir(aufol; join=true) |> filter(endswith("wav")))
#     res_dir = joinpath(result_directory, Dates.format(DEFAULT_fname2timestamp_func(files[1]), "yyyymmdd_HHMMSS"))
#     isnothing(res_dir) || mkpath(res_dir)
#     isfile(joinpath(res_dir, "index.html")) || cp("web/index.html", joinpath(res_dir, "index.html"))

#     # Load all files into the channel, then close so workers stop when empty
#     ch = Channel{String}(length(files))
#     foreach(f -> put!(ch, f), files)
#     close(ch)

#     workers = map(1:num_proc_per_run) do _  # exactly 2 worker tasks
#         Threads.@spawn begin
#             for file in ch           # each worker pulls next available file
#                 fname, ext = splitext(basename(file))
#                 @info "Processing file: $(dirname(file))/\033[32m$fname\033[0m$ext"
#                 try
#                     # pause(10) # for testing, to simulate long processing time
#                     detect_impulseNtonal(file, res_dir;
#                         detect_impulse        = detect_impulseNarrowBand,
#                         processed_skip_flag   = true,
#                         processed_skip_strict = false)
#                 catch e
#                     @error "Error processing file $file: $e"
#                 end
#                 GC.gc()
#             end
#         end
#     end

#     foreach(wait, workers)   # block until both workers have drained the channel
#     df = CSV.read(joinpath(res_dir, "counts.csv"), DataFrame)
#     df_new = sort(df, :datetime)
#     # check if there's any repeated rows, if so, remove them
#     # df_new!=unique(df_new) && @warn "Removing repeated rows in counts.csv"# && CSV.write(joinpath(res_dir, "counts.csv"), unique(df_new))
#     df!=df_new && CSV.write(joinpath(res_dir, "counts.csv"), df_new)
# end