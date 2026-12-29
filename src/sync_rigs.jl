#!/usr/bin/env julia
# Lines up the rigs of one session (GoPro rigs A and B, the old device) on one common clock, by the sound they share.
#
#   julia --project=. --threads=auto src/sync_rigs.jl <session folder> <results folder> [options]      (--help lists them)
#
# How it works (tried out and tested in improvements/sync_cross-device_elighter/05_sound_sync):
#   1. Every recording becomes four loudness curves (2-24 kHz, 1000 values per second), all hydrophones added up. While
#      the sound passes, the first and last 4 minutes of a GoPro recorder are searched for the tone of the lighter.
#   2. rough_start: the whole recording is slid along the reference recording.
#   3. link: every 20 s window searches +-20 s around that on its own, then the windows vote -> start and drift.
#   4. The lighter is the second, independent source. A start is accepted when the windows agree clearly, or when lighter
#      and sound, each searched on its own, give the same answer. Anything less is marked "check" or "failed".
#
# The session folder is only read. Results (docs/session_sync_format.md) and the cache go to the results folder.

using Dates, FFTW, HDF5, LinearAlgebra, Printf, Serialization, Statistics
using DSP: FIRWindow, Lowpass, conv, digitalfilter, hamming, hanning
using Zlib_jll: libz

isdefined(@__MODULE__, :plan_runs) || include(joinpath(@__DIR__, "runners.jl"))                          # finds the recordings
isdefined(@__MODULE__, :ClickerCalibration) || include(joinpath(@__DIR__, "clicker_calibration.jl"))     # reads the sound files

const SYNC_USAGE = """
Usage: julia --project=. --threads=auto src/sync_rigs.jl <session folder> <results folder> [options]

  <session folder>  One session, with the recordings of at least two rigs. They are found by their files, as
                    src/runners.jl does. The folder is only read.
  <results folder>  Gets session_sync.csv and session_sync.json (docs/session_sync_format.md); not inside the session
                    folder. Its subfolder sync_rigs_cache makes a second run fast and can be deleted at any time.

Options:
  --dry-run         Show the recordings that would be lined up and what is left out, then stop. Writes nothing.
  --skip-list=FILE  Names of folders and files to leave out (default: config/skip_recordings.txt).
  -h, --help        Show this help.

A recording that could not be lined up is written to error.md in the results folder, one that should be checked to
warning.md. Neither file is made when there is nothing to say.

Exit status: 0 = every recording is ok or check, or there is only one rig; 1 = at least one failed (error.md); 2 = wrong
arguments or nothing to line up.
"""

# ---- settings, chosen on known sessions and then confirmed on others: do not tune them on one session
const CURVE_RATE = 1000                                                    # loudness values per second
const BANDS_HZ = ((2000, 4000), (4000, 8000), (8000, 14000), (14000, 24000))
const LIGHTER_PITCH_HZ = 14000:12.5:23987.5                                # searched; it was 16.1 kHz, now 17.6 kHz
const LIGHTER_SEARCH_S = 240                                               # at the start and at the end of a recording
const LIGHTER_MIN_SCORE = 13.0                                             # to be a candidate at all
const TONE_RATE = 4000                                                     # values per second of the tone, shifted to 0 Hz
const TONE_SKIP = 6                                                        # of them are left out at both ends of a press
# a changed setting makes every cache file invalid; change the first number when the calculation itself changes
const CACHE_SETTINGS = (2, CURVE_RATE, BANDS_HZ, LIGHTER_PITCH_HZ, LIGHTER_SEARCH_S, LIGHTER_MIN_SCORE, TONE_RATE, TONE_SKIP)
const UNCERTAINTY_S = Dict("reference" => 0.0, "sound" => 0.01, "sound+lighter" => 0.01, "lighter" => 0.02, "file_name" => 1.0, "none" => NaN)

const PIECE_S = 10                                                         # sound is read and processed in such pieces
const PIECE_OVERLAP_S = 0.02                                               # each also holds the start of the next one

# ---------------------------------------------------------------------------------------------------------------------
# Which files form a recording

"""One continuous recording: `files` of a rig that follow each other without a gap. `folder`: the rig's data folder, below
the session folder; `number` counts within it."""
struct Take
    rig::String
    folder::String
    number::Int
    files::Vector{String}
end

is_gopro(take::Take) = take.rig != "Old"

"""
The recorder files of a GoPro rig as recordings. The recorder names them date_take_number: the numbers of one take follow
each other without a gap. Another take, a missing number or any other name starts a new recording.
"""
function gopro_takes(files)
    takes = Vector{String}[]; previous = nothing
    for path in sort(files)
        m = match(r"^(\d{6}_\d{3})_(\d{4})$", splitext(basename(path))[1])
        this = m === nothing ? nothing : (joinpath(dirname(path), m[1]), parse(Int, m[2]))
        if this !== nothing && previous !== nothing && this == (previous[1], previous[2] + 1)
            push!(takes[end], path)
        else
            push!(takes, [path])
        end
        previous = this
    end
    return takes
end

"""The date and time in an old-device file name (20261214_15.33.43_log.flac), in seconds; NaN when there is none."""
function name_time(path)
    m = match(r"(\d{8})_(\d\d\.\d\d\.\d\d)", basename(path))
    time = m === nothing ? nothing : tryparse(DateTime, m[1] * m[2], dateformat"yyyymmddHH.MM.SS")
    return time === nothing ? NaN : datetime2unix(time)
end

"""The recordings of the old device, one per date and time in the names. `_1.mat` stands for both halves of a recording; of
copies in several formats one is used, in the runner's order."""
function old_takes(files)
    halves = Set(filter(!isnothing, ClickerCalibration.pg_mat_second_half.(files)))
    order(path) = something(findfirst(==(lowercase(splitext(path)[2])), (".mat", ".flac", ".wav")), 4)
    chosen = Dict{Any,String}()
    for path in sort(files; by=path -> (order(path), path))
        path in halves || get!(chosen, isnan(name_time(path)) ? path : name_time(path), path)
    end
    return [[path] for path in sort!(collect(values(chosen)); by=basename)]
end

"""Every recording (`Take`) of the session in `root`, the GoPro rigs first. Stops when `root` is not a single session, by
its folders or by the days in the GoPro recorders' file names (the old device's can be wrong by days)."""
function session_takes(recordings, root)
    sessions = sort!(unique(session_folder(Recording(named_folder(r, root), r.device), root) for r in recordings))
    # the device folders of one session can lie at two levels: <session>/New_device and <session>/Acoustics/Old_device
    all(s -> s == sessions[1] || startswith(s, joinpath(sessions[1], "")), sessions) || throw(ArgumentError(
        "This folder holds several sessions, give one of them:\n    " * join(sessions, "\n    ")))
    takes = Take[]
    for r in recordings
        rig = string(r.device === :New ? device_of(named_folder(r, root), String[]) : r.device)
        files = recording_files(r.folder)
        # next to a GoPro video, a sound file of the same name is the camera's own sound, not the recorder's
        camera = Set(first(splitext(path)) for path in files if rig != "Old" && is_video(path))
        sounds = filter(path -> is_recorder_file(path) && !(first(splitext(path)) in camera), files)
        folder = replace(relpath(r.folder, root), '\\' => '/')
        append!(takes, [Take(rig, folder, k, group) for (k, group) in enumerate((rig == "Old" ? old_takes : gopro_takes)(sounds))])
    end
    names = [basename(path) for take in takes if is_gopro(take) for path in take.files]
    days = sort!(unique(m[1] for m in match.(r"^(\d{6})_\d{3}", names) if m !== nothing))
    length(days) > 1 && throw(ArgumentError("This folder holds recordings of $(length(days)) days " *
        "($(join(first(days, 5), ", "))$(length(days) > 5 ? ", ..." : "")): give the folder of one session"))
    return sort!(takes; by=take -> (take.rig == "Old", take.rig, take.folder, take.number))
end

# ---------------------------------------------------------------------------------------------------------------------
# Reading sound: any stretch of a recording, as samples x hydrophones

"""One file of a recording; `listed`: the name it has in the results (the halves of a .mat recording share one). `kind`:
`:wav` (integer PCM), `:mat` or `:ffmpeg` (FLAC and everything else)."""
struct SoundFile
    path::String
    listed::String
    kind::Symbol
    samples::Int
    channels::Int
    info::Dict{String,Any}
end

"""A recording as one row of samples: `starts[i]` samples come before file `i`."""
struct Sound
    files::Vector{SoundFile}
    starts::Vector{Int}
    samples::Int
    fs::Int
    hydrophones::UnitRange{Int}
end

function open_sound(paths)
    files = SoundFile[]
    for path in paths
        info = ClickerCalibration.pg_audio_info(path)
        if info["reader"] == "mat"
            for part in ClickerCalibration.pg_mat_parts(path)
                push!(files, SoundFile(part.path, path, :mat, part.samples, part.channels, Dict("fs" => part.fs, "chunk" => mat_chunk(part.path))))
            end
        else
            push!(files, SoundFile(path, path, info["reader"] == "wav_pcm" ? :wav : :ffmpeg, info["samples"], info["channels"], info))
        end
    end
    fs, channels = files[1].info["fs"], files[1].channels
    for file in files
        file.samples > 0 && fs > 0 || error("$(basename(file.path)) holds no sound")
        (file.info["fs"], file.channels) == (fs, channels) || error("its files have different sample rates or channel counts")
    end
    starts = cumsum([0; [file.samples for file in files]])
    # a GoPro rig's recorder has 5 channels, a mix on 1 and 2; the old device has 4, its sync tone on 4
    return Sound(files, starts[1:end-1], starts[end], fs, channels >= 5 ? (3:5) : (1:min(3, channels)))
end

"""`(rows, type)` of the compressed chunks of a .mat file when each holds some rows of all channels, as the recorder writes
them. They are unpacked here on all cores; `nothing`: the HDF5 library must read this file, on one core."""
function mat_chunk(path)
    h5open(path, "r") do file
        data = file["data"]
        filters = HDF5.ischunked(data) ? HDF5.get_create_properties(data).filters : []
        length(filters) == 1 && filters[1] isa HDF5.Filters.Deflate && eltype(data) in (Float64, Float32, Int32, Int16) || return nothing
        rows, channels = HDF5.get_chunk(data)
        return channels == size(data, 2) ? (rows, eltype(data)) : nothing
    end
end

"""Held while reading from the disk: one large block at a time, because a hard disk that jumps between files is slow."""
const DISK = ReentrantLock()

"""The working memory for one piece of sound. There is a fixed number of them, which limits the memory in use."""
struct Slot
    raw::Vector{Vector{UInt8}}      # as read, one per file that the piece touches
    x::Matrix{Float32}              # samples x hydrophones
end
Slot(samples::Int, hydrophones::Int) = Slot(Vector{UInt8}[], Matrix{Float32}(undef, samples, hydrophones))

"""ffmpeg decoding one file. The end of what was read is `kept`, because the next piece starts with it."""
mutable struct Decoder
    process::Base.Process
    next::Int                       # the next sample that comes out
    kept::Vector{UInt8}
end

function open_decoder(sound, file, from)
    ffmpeg = [ClickerCalibration.pg_ffmpeg(); "-v"; "error"; "-threads"; string(Threads.nthreads())]
    pan = "pan=$(length(sound.hydrophones))c|" * join(["c$(k-1)=c$(ch-1)" for (k, ch) in enumerate(sound.hydrophones)], "|")
    output = ["-map", "0:a:0", "-af", pan, "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    if from > 0
        at = @sprintf("%.9f", from / sound.fs)
        return Decoder(open(Cmd([ffmpeg; "-nostdin"; "-ss"; at; "-i"; file.path; output]), "r"), from, UInt8[])
    end
    process = open(Cmd([ffmpeg; "-i"; "pipe:0"; output]), "r+")
    Threads.@spawn try                                                     # feeds it ahead of time, in large blocks
        open(file.path) do io
            block = Vector{UInt8}(undef, 2^24)
            while (bytes = lock(() -> readbytes!(io, block), DISK)) > 0
                write(process, view(block, 1:bytes))
            end
        end
    catch err
        err isa Base.IOError || rethrow()                                  # the decoder was closed early
    finally
        close(process.in)
    end
    return Decoder(process, 0, UInt8[])
end

function Base.close(decoder::Decoder)
    kill(decoder.process, Base.SIGKILL)                                    # so that ffmpeg does not complain
    close(decoder.process)
end

# Each read_* reads samples `a` to `b` (0-based, `b` excluded) of a file into `raw`. It returns how many there were, and a
# function that writes them to samples x hydrophones: the reader only reads, the unpacking runs on another core.

function read_wav!(raw, sound, file, a, b)
    frame = file.info["block_align"]; bits = file.info["bits"]
    resize!(raw, (b - a) * frame)
    bytes = lock(DISK) do
        open(io -> (seek(io, file.info["data_offset"] + a * frame); readbytes!(io, raw)), file.path)
    end
    return bytes ÷ frame, x -> unpack_pcm!(x, raw, frame, Val(bits ÷ 8), sound.hydrophones)
end

function unpack_pcm!(x, raw, frame, ::Val{bytes}, hydrophones) where {bytes}
    for (c, ch) in enumerate(hydrophones)
        @inbounds for i in axes(x, 1)
            at = (i - 1) * frame + (ch - 1) * bytes; value = UInt32(0)
            for k in 1:bytes                                               # to the top of 32 bits, so that the sign is right
                value |= UInt32(raw[at+k]) << (8 * (3 - bytes + k))
            end
            x[i, c] = reinterpret(Int32, value) * 2.0f0^(-31)
        end
    end
end

function read_mat!(raw, sound, file, a, b)
    if file.info["chunk"] === nothing
        part = (; file.path, file.samples, file.channels, sound.fs)
        samples = lock(() -> ClickerCalibration.pg_read_mat(file.path, sound.hydrophones, a + 1, b; parts=[part]), DISK)
        return b - a, x -> copyto!(x, samples)
    end
    rows, type = file.info["chunk"]; chunks = NTuple{3,Int}[]              # first row, place in raw, bytes
    lock(DISK) do
        h5open(file.path, "r") do h5
            data = h5["data"]; used = 0; bytes = Ref{HDF5.API.hsize_t}(); filters = Ref{UInt32}()
            for row in a÷rows*rows:rows:b-1
                at = HDF5.API.hsize_t[0, row]
                HDF5.API.h5d_get_chunk_storage_size(data, at, bytes); n = Int(bytes[])
                length(raw) < used + n && resize!(raw, max(used + n, 3length(raw) ÷ 2, 5n * cld(b - a, rows) ÷ 4))
                GC.@preserve raw HDF5.API.h5d_read_chunk(data, HDF5.API.H5P_DEFAULT, at, filters, pointer(raw, used + 1))
                filters[] == 0 || error("a block of $(basename(file.path)) is stored in an unknown way")
                push!(chunks, (row, used + 1, n)); used += n
            end
        end
    end
    return b - a, x -> inflate!(x, raw, chunks, a, Matrix{type}(undef, rows, file.channels), sound.hydrophones)
end

"""Unpack `chunks` to `x`, which starts at sample `a` of the file. `chunk`: memory for one, rows x channels."""
function inflate!(x, raw, chunks, a, chunk, hydrophones)
    b = a + size(x, 1); bytes = Ref{Culong}()
    for (row, at, n) in chunks
        bytes[] = sizeof(chunk)
        status = GC.@preserve raw ccall((:uncompress, libz), Cint, (Ptr{Cvoid}, Ref{Culong}, Ptr{UInt8}, Culong),
            chunk, bytes, pointer(raw, at), n)
        status == 0 && bytes[] == sizeof(chunk) || error("a damaged block in the .mat file")
        for (c, ch) in enumerate(hydrophones)
            @inbounds for i in max(a, row):min(b, row + size(chunk, 1))-1
                x[i-a+1, c] = chunk[i-row+1, ch]
            end
        end
    end
end

function read_decoded!(raw, sound, decoder, a, b)
    decoder.next < a && return 0, identity                                 # the file ended before this piece
    frame = 4length(sound.hydrophones); kept = decoder.kept
    n_kept = min(decoder.next, b) - a; skip = length(kept) - (decoder.next - a) * frame     # `kept` ends at `next`
    n_new = b > decoder.next ? readbytes!(decoder.process, raw, (b - decoder.next) * frame) ÷ frame : 0
    if n_new > 0
        decoder.next += n_new
        decoder.kept = raw[max(0, n_new - ceil(Int, PIECE_OVERLAP_S * sound.fs))*frame+1:n_new*frame]
    end
    return n_kept + n_new, function (x)
        unpack_float!(view(x, 1:n_kept, :), kept, skip)
        unpack_float!(view(x, n_kept+1:n_kept+n_new, :), raw, 0)
    end
end

function unpack_float!(x, raw, skip)
    values = reinterpret(Float32, view(raw, skip+1:skip+4length(x))); n = size(x, 2)
    @inbounds for i in axes(x, 1), c in 1:n
        x[i, c] = ltoh(values[(i-1)*n+c])
    end
end

"""
Read samples `from` to `to` (0-based, `to` excluded) of a recording into `slot.raw`, for `unpack!`. `decoders`: the open
ffmpeg decoder of each file, when the recording is read from start to end; else `nothing`.
"""
function read_raw!(slot, sound, from, to, decoders=nothing)
    steps = Tuple{UnitRange{Int},Any}[]; done = 0
    for (i, file) in enumerate(sound.files)
        a, b = max(from - sound.starts[i], 0), min(to - sound.starts[i], file.samples)
        a < b || continue
        length(slot.raw) > length(steps) || push!(slot.raw, UInt8[])
        raw = slot.raw[length(steps)+1]
        if file.kind === :ffmpeg
            decoder = decoders === nothing ? open_decoder(sound, file, a) : get!(() -> open_decoder(sound, file, 0), decoders, i)
            n, unpack = read_decoded!(raw, sound, decoder, a, b)
            (decoders === nothing || b == file.samples) && close(decoder)
        else
            n, unpack = (file.kind === :wav ? read_wav! : read_mat!)(raw, sound, file, a, b)
        end
        push!(steps, (done+1:done+n, unpack)); done += n
        n == b - a && continue
        i == length(sound.files) || error("$(basename(file.path)) ends too early, so the time of the next file is not known")
        break
    end
    return steps
end

"""What `read_raw!` read, as samples x hydrophones (a view of `slot.x`, which can be larger)."""
function unpack!(slot, sound, steps)
    columns = 1:length(sound.hydrophones)
    foreach(((rows, unpack),) -> unpack(view(slot.x, rows, columns)), steps)
    return view(slot.x, 1:(isempty(steps) ? 0 : last(steps[end][1])), columns)
end

"""Samples `from` to `to` of a recording, for a few seconds: in memory of their own."""
function read_stretch(sound, from, to)
    from, to = max(from, 0), min(to, sound.samples)
    slot = Slot(max(to - from, 0), length(sound.hydrophones))
    return Matrix(unpack!(slot, sound, read_raw!(slot, sound, from, to)))
end

# ---------------------------------------------------------------------------------------------------------------------
# Parallel work, sized to the computer

"""`map` with up to `tasks` items at a time, on all cores."""
function parallel_map(f, items; tasks=Threads.nthreads())
    items = collect(items); results = Vector{Any}(undef, length(items)); next = Threads.Atomic{Int}(1)
    @sync for _ in 1:min(tasks, length(items))
        Threads.@spawn while (i = Threads.atomic_add!(next, 1)) <= length(items)
            results[i] = f(items[i])
        end
    end
    return [r for r in results]
end

"""The memory that is free now. macOS does not count its file cache as free, so there at least a tenth of all is assumed."""
usable_memory() = max(Int(Sys.free_memory()), Sys.isapple() ? Int(Sys.total_memory()) ÷ 10 : 0)

"""
    work_plan(threads, free, piece_bytes, recording_bytes) -> (; recordings, pieces)

How many recordings are read side by side and how many pieces of sound are in memory at once: enough to keep all
`threads` busy with some pieces read ahead, but not more than fit in 60 % of the `free` memory. At least one of each.
"""
function work_plan(threads, free, piece_bytes, recording_bytes)
    budget = 0.6free
    recordings = clamp(floor(Int, budget / 2 / recording_bytes), 1, cld(threads, 4))
    pieces = clamp(floor(Int, (budget - recordings * recording_bytes) / piece_bytes), 1, threads + 2recordings)
    return (; recordings, pieces)
end

"""An index beyond the ends of `1:n`, mirrored back into it."""
mirrored(i, n) = (j = mod(i - 1, 2n); j < n ? j + 1 : 2n - j)

const PLANS = Dict{Any,Any}()
const PLANS_LOCK = ReentrantLock()
"""The plan for the FFTs of the columns of a real `n` x `columns` matrix; made once. Finding the fastest pays off for short ones."""
columns_fft(T, n, columns) = lock(PLANS_LOCK) do
    get!(() -> plan_rfft(Matrix{T}(undef, n, columns), 1; flags=n < 10_000 ? FFTW.MEASURE : FFTW.ESTIMATE), PLANS, (T, n, columns))
end

# ---------------------------------------------------------------------------------------------------------------------
# One pass over a recording: loudness curves, and the spectrum where the lighter is searched

"""The samples `from` to `to` in which the lighter is searched, and their spectrum: frequency x time x hydrophone, in dB,
in 20 ms windows every 10 ms, up to 96 kHz."""
struct LighterSearch
    part::String
    from::Int
    to::Int
    spectrum::Array{Float32,3}
end
spectrum_window(fs) = round(Int, 0.02fs)
spectrum_step(fs) = round(Int, 0.01fs)

"""The overtone used for timing reaches 48 kHz, and the sound must reduce to `TONE_RATE` in whole steps."""
can_hold_lighter(sound) = sound.fs >= 96000 && sound.fs % TONE_RATE == 0

"""`(name, from, to, size of the spectrum)` of the parts of a recording in which the lighter is searched."""
function lighter_parts(sound)
    fs = sound.fs; n = LIGHTER_SEARCH_S * fs; window = spectrum_window(fs)
    parts = [("start", 0, min(n, sound.samples)), ("end", sound.samples - n, sound.samples)][1:(sound.samples > 2n ? 2 : 1)]
    rows(a, b) = max(0, 1 + (b - a - window) ÷ spectrum_step(fs))
    return can_hold_lighter(sound) ? [(part, a, b, (floor(Int, min(96000, fs / 2) * window / fs), rows(a, b), length(sound.hydrophones)))
        for (part, a, b) in parts] : []
end

"""The first sample of curve value `k` (0-based). Each value is made of the 3 ms that start there."""
curve_sample(k, fs) = k * fs ÷ CURVE_RATE
curve_window(fs) = 3fs ÷ CURVE_RATE

"""
    listen(sound, slots; lighter) -> (; curves, presses)

Read the recording once, from start to end, and work on its pieces on all cores. `curves`: loudness (log10 of the power),
time x band; the time axis runs on across the files. `presses`: the lighter (`find_presses`), when `lighter` is true.
"""
function listen(sound, slots; lighter)
    fs = sound.fs; piece = PIECE_S * fs; overlap = ceil(Int, PIECE_OVERLAP_S * fs)
    n_values = sound.samples < curve_window(fs) ? 0 : fld((sound.samples - curve_window(fs) + 1) * CURVE_RATE - 1, fs) + 1
    curves = fill(NaN32, n_values, length(BANDS_HZ))
    searches = [LighterSearch(part, a, b, fill(-200.0f0, size)) for (part, a, b, size) in (lighter ? lighter_parts(sound) : [])]
    decoders = Dict{Int,Decoder}()
    try
        @sync for from in 0:piece:sound.samples-1
            slot = take!(slots)                                            # waits while all of them are in use
            steps = try
                read_raw!(slot, sound, from, min(from + piece + overlap, sound.samples), decoders)
            catch
                put!(slots, slot); rethrow()
            end
            Threads.@spawn try
                x = unpack!(slot, sound, steps)
                loudness!(curves, x, from, piece, fs)
                foreach(search -> spectrum!(search, x, from, piece, fs), searches)
            finally
                put!(slots, slot)
            end
        end
    finally
        foreach(close, values(decoders))
    end
    heard = something(findfirst(isnan, view(curves, :, 1)), n_values + 1) - 1      # less when the file ends early
    return (; curves=curves[1:heard, :], presses=reduce(vcat, parallel_map(search -> find_presses(sound, search), searches); init=Press[]))
end

"""Calls `use(k, hydrophone, spectrum)` with the spectrum of the `n` samples of `x` that follow sample `starts[k]`."""
function each_spectrum(use, x, starts, n)
    batch = cld(32_000, n); shape = Float32.(hanning(n)); plan = columns_fft(Float32, n, batch)
    frames = zeros(Float32, n, batch); spectra = Matrix{ComplexF32}(undef, n ÷ 2 + 1, batch)
    means = [mean(view(x, :, c)) for c in axes(x, 2)]
    for some in Iterators.partition(eachindex(starts), batch), c in axes(x, 2)
        for (j, k) in enumerate(some)
            at = starts[k]; m = means[c]
            @inbounds @simd for i in 1:n
                frames[i, j] = (x[at+i, c] - m) * shape[i]
            end
        end
        mul!(spectra, plan, frames)
        foreach(((j, k),) -> use(k, c, view(spectra, :, j)), enumerate(some))
    end
end

"""The curve values that start in the piece of `piece` samples at `from`. `x`: its samples and the start of the next piece."""
function loudness!(curves, x, from, piece, fs)
    n = curve_window(fs); last_value = min(cld((from + piece) * CURVE_RATE, fs), size(curves, 1)) - 1
    ks = filter(k -> curve_sample(k, fs) + n <= from + size(x, 1), cld(from * CURVE_RATE, fs):last_value)
    bins = [ceil(Int, lo * n / fs)+1:min(ceil(Int, hi * n / fs), n ÷ 2 + 1) for (lo, hi) in BANDS_HZ]
    power = zeros(Float32, length(ks), length(bins))
    each_spectrum(x, [curve_sample(k, fs) - from for k in ks], n) do j, _, spectrum
        for b in eachindex(bins)
            power[j, b] += sum(abs2, view(spectrum, bins[b]))
        end
    end
    curves[ks .+ 1, :] .= log10.(power .+ 1.0f-20)
end

"""The windows of the lighter search that start in this piece."""
function spectrum!(search, x, from, piece, fs)
    n = spectrum_window(fs); step = spectrum_step(fs); D = search.spectrum
    first_row = max(0, cld(from - search.from, step)); last_row = min(size(D, 2), cld(from + piece - search.from, step)) - 1
    rows = filter(row -> search.from + row * step + n <= from + size(x, 1), first_row:last_row)
    each_spectrum(x, [search.from + row * step - from for row in rows], n) do j, c, spectrum
        for i in axes(D, 1)
            D[i, rows[j]+1, c] = 10log10(abs2(spectrum[i]) + 1.0f-20)
        end
    end
end

# ---------------------------------------------------------------------------------------------------------------------
# The lighter: a steady tone with overtones

"""One press of the lighter in a GoPro recorder: start and end (s), clearness, pitch (Hz), and the tone itself."""
struct Press
    part::String
    score::Float64
    pitch::Float64
    t0::Float64
    t1::Float64
    tone::Vector{ComplexF32}
end

"""
How much every moment of a search sounds like the lighter: `(score, pitch, hydrophone)` per 10 ms. Overwrites
the spectrum. Constant hum is removed by the running background of each frequency, clicks and splashes by what the
neighbouring frequencies do at that moment; then the first four overtones of each pitch are added up over 0.6 s.
"""
function lighter_scores(D, hz_per_bin)
    bins, rows, hydrophones = size(D)
    block = 400; blocks = cld(rows, block); around = min(blocks | 1, 5) ÷ 2            # a block is 4 s
    parts = [(c, b, (b-1)*block+1:min(b * block, rows)) for b in 1:blocks, c in 1:hydrophones]
    medians = Array{Float32}(undef, bins, blocks, hydrophones)
    parallel_map(parts) do (c, b, some)
        by_time = permutedims(view(D, :, some, c))
        for i in 1:bins
            medians[i, b, c] = median!(view(by_time, :, i))
        end
    end
    wide = round(Int, 600 / hz_per_bin); near = round(Int, 150 / hz_per_bin)
    parallel_map(parts) do (c, b, some)
        background = [median(medians[i, clamp(b + k, 1, blocks), c] for k in -around:around) for i in 1:bins]
        sums = zeros(bins + 2wide + 1)                                     # sums[i+wide+1]: up to and with frequency i
        for row in some
            @inbounds for i in 2:length(sums)
                j = clamp(i - 1 - wide, 1, bins)
                sums[i] = sums[i-1] + D[j, row, c] - background[j]
            end
            @inbounds for i in 1:bins                                      # neighbours: 150 to 600 Hz away on both sides
                neighbours = sums[i+2wide+1] - sums[i] - (sums[i+wide+near+1] - sums[i+wide-near])
                D[i, row, c] = clamp(D[i, row, c] - background[i] - neighbours / (2 * (wide - near)), -6, 25)
            end
        end
    end
    overtone = [round(Int, k * pitch / hz_per_bin) + 1 for k in 1:4, pitch in LIGHTER_PITCH_HZ]; smooth = 60
    pieces = parallel_map(parts) do (c, b, some)
        total = zeros(bins); level = zeros(bins); out = Tuple{Float64,Float64}[]
        for row in first(some)-smooth÷2:first(some)+smooth÷2-1
            total .+= view(D, :, mirrored(row, rows), c)
        end
        for row in some
            level .= total ./ smooth
            best = (-Inf, 0.0)
            @inbounds for (p, pitch) in enumerate(LIGHTER_PITCH_HZ)
                score = 0.0
                for k in 1:4
                    j = overtone[k, p]
                    j < bins - 1 && (score += max(level[j], 0.9level[j-1], 0.9level[j+1]))
                end
                score > best[1] && (best = (score, pitch))
            end
            push!(out, best)
            total .+= view(D, :, mirrored(row + smooth ÷ 2, rows), c) .- view(D, :, mirrored(row - smooth ÷ 2, rows), c)
        end
        return out
    end
    scored = [reduce(vcat, column) for column in eachcol(reshape(pieces, blocks, hydrophones))]
    return [(c = argmax(c -> scored[c][row][1], 1:hydrophones); (scored[c][row]..., c)) for row in 1:rows]
end

"""The up to 15 clearest moments: `(score, pitch, hydrophone, first row, last row)`."""
function lighter_events(scores)
    left = first.(scores); events = Tuple{Float64,Float64,Int,Int,Int}[]
    while length(events) < 15 && maximum(left; init=-Inf) >= LIGHTER_MIN_SCORE
        score, i = findmax(left); a = b = i
        same(k) = k in eachindex(scores) && scores[k][1] > max(LIGHTER_MIN_SCORE, score) / 2 && abs(scores[k][2] - scores[i][2]) < 120
        while same(a - 1); a -= 1; end
        while same(b + 1); b += 1; end
        push!(events, (score, scores[i][2], scores[i][3], a, b))
        left[max(1, a - 60):min(end, b + 60)] .= -Inf
    end
    return events
end

"""The candidate presses of one search, timed exactly. Only a few seconds around each are read again."""
function find_presses(sound, search)
    fs = sound.fs; n = spectrum_window(fs); size(search.spectrum, 2) == 0 && return Press[]
    row_time(row) = ((row - 1) * spectrum_step(fs) + n / 2) / fs
    presses = parallel_map(lighter_events(lighter_scores(search.spectrum, fs / n)); tasks=4) do (score, pitch, hydrophone, a, b)
        t0, t1, _ = tone_edges(sound, search.from, search.to, 2pitch, row_time(a), row_time(b))
        t1 - t0 < 0.05 && return nothing
        before = max(0, t0 - 0.05)
        x = read_stretch(sound, search.from + floor(Int, before * fs), min(search.from + floor(Int, (t1 + 0.05) * fs), search.to))
        tone = vec(shift_down(x[:, [hydrophone]], fs, 2pitch)); skip = floor(Int, (t0 - before) * TONE_RATE)
        tone = tone[skip+TONE_SKIP+1:min(skip + floor(Int, (t1 - t0) * TONE_RATE) - TONE_SKIP, end)]
        return Press(search.part, score, pitch, search.from / fs + t0, search.from / fs + t1, tone)
    end
    return Press[p for p in presses if p !== nothing]
end

"""
Start and end (s) of a tone of `frequency` Hz near `t0`..`t1`, and its strength (dB), from all hydrophones together: one
alone fades in and out because of echoes. Times count from sample `from`; only `from`..`to` is looked at.
"""
function tone_edges(sound, from, to, frequency, t0, t1)
    fs = sound.fs; skipped = max(0, floor(Int, (t0 - 1) * fs))
    x = read_stretch(sound, from + skipped, min(to, from + floor(Int, (t1 + 1) * fs)))
    points = 1:fs÷2000:size(x, 1); t = [(skipped + p - 1) / fs for p in points]
    isempty(t) && return t0, t0, 0.0
    inside = [t0 - 0.3 < v < t1 + 0.3 for v in t]; outside = all(inside) ? inside : .!inside
    slow = zeros(length(t)); fast = zeros(length(t))
    for c in axes(x, 2)
        shifted = [x[i, c] * cispi(-2mod(frequency * (i - 1) / fs, 1.0)) for i in axes(x, 1)]
        for (level, ms) in ((slow, 60), (fast, 12))                        # smoothed over so many ms
            shape = hanning(floor(Int, fs * ms / 1000) | 1)
            power = abs2.(every(step(points), shifted, shape))
            level .+= power ./ median(power[outside])
        end
    end
    slow .= 10 .* log10.(slow ./ size(x, 2)); fast .= 10 .* log10.(fast ./ size(x, 2))
    i = argmax(ifelse.(inside, slow, -99.0)); top = maximum(fast[max(1, i - 60):min(end, i + 59)])
    loud = fast .> max(top / 2, top - 14); gap = 200                       # pauses of up to 0.1 s belong to the tone
    l = r = i
    while l > 1 && any(view(loud, max(1, l - gap):l-1)); l -= 1; end
    while r < length(loud) && any(view(loud, r+1:min(length(loud), r + gap))); r += 1; end
    k = findall(view(loud, l:r))
    return isempty(k) ? (t[i], t[i], 0.0) : (t[l+k[1]-1], t[l+k[end]-1], slow[i])
end

"""
`x` (samples x hydrophones) shifted down by `frequency` Hz and reduced to `TONE_RATE` values per second, in two steps to
save work. `turns_before`: turns of the shift before the first sample.
"""
function shift_down(x, fs, frequency, turns_before=0.0)
    step = fs ÷ TONE_RATE; first_step = get(Dict(125 => 25, 48 => 8), step, 1); second_step = step ÷ first_step
    lowpass(n, cutoff, rate) = Float32.(digitalfilter(Lowpass(cutoff; fs=rate), FIRWindow(hamming(n))))
    shift = [ComplexF32(cispi(-2mod(frequency / fs * i + turns_before, 1.0))) for i in 0:size(x, 1)-1]
    return reduce(hcat, map(eachcol(x)) do column
        y = (column .- mean(column)) .* shift
        first_step > 1 && (y = every(first_step, y, lowpass(8first_step + 1, 6000, fs)))
        every(second_step, y, lowpass(20second_step + 1, 0.4TONE_RATE, fs / first_step))
    end)
end

"""Every `step`-th value of `x` after the filter `h`."""
every(step, x, h) = map(1:step:length(x)) do centre
    half = length(h) ÷ 2; total = zero(eltype(x))
    @inbounds @simd for i in max(1, centre - half):min(length(x), centre + half)
        total += x[i] * h[i-centre+half+1]
    end
    total
end

"""`shift_down` of the long stretch `from`..`to` of a recording, read in pieces, on all cores."""
function tone_band(sound, from, to, frequency, slots)
    fs = sound.fs; step = fs ÷ TONE_RATE; edge = 11                        # the filters reach less than 11 values far
    band = zeros(ComplexF32, cld(to - from, step), length(sound.hydrophones))
    parallel_map(Iterators.partition(axes(band, 1), PIECE_S * TONE_RATE)) do rows
        before = max(0, first(rows) - 1 - edge)
        slot = take!(slots)
        try
            x = unpack!(slot, sound, read_raw!(slot, sound, from + before * step, min(from + (last(rows) + edge) * step, to)))
            y = shift_down(x, fs, frequency, mod(frequency / fs * (before * step), 1.0))
            here = first(rows):min(last(rows), before + size(y, 1))        # less when the file ends early
            band[here, :] .= view(y, here .- before, :)
        finally
            put!(slots, slot)
        end
    end
    return band
end

"""How well `tone` fits at every place of `band` (0 to 1), also when its pitch is up to 2.4 Hz off."""
function tone_fit(band, tone)
    n = length(tone); inside = n:length(band); fit = zeros(length(inside))
    for shift in -2.4:0.4:2.4
        shifted = ComplexF64.(tone) .* cispi.(2shift / TONE_RATE .* (0:n-1))
        fit .= max.(fit, abs.(conv(ComplexF64.(band), reverse(conj(shifted)))[inside]))
    end
    energy = cumsum([0.0; abs2.(ComplexF64.(band))])
    return fit ./ sqrt.(max.(energy[inside .+ 1] .- energy[inside .- n .+ 1], 1e-30) .* sum(abs2, ComplexF64.(tone)))
end

"""
Presses heard by both recorders with the same pitch and length: `(offset, score, press in A, press in B)`, best first.
`offset` = time in A minus time in B; `near`: only offsets within 50 ms of this one.
"""
function press_pairs(in_a, in_b, near=nothing)
    pairs = Tuple{Float64,Float64,Press,Press}[]
    for a in in_a, b in in_b
        d0, d1 = a.t0 - b.t0, a.t1 - b.t1; offset = (d0 + d1) / 2
        a.part == b.part && abs(a.pitch - b.pitch) <= 60 && abs(d0 - d1) <= 0.04 || continue
        near === nothing || abs(offset - near) <= 0.05 || continue
        push!(pairs, (offset, a.score + b.score, a, b))
    end
    return sort!(pairs; by=pair -> -pair[2])
end

"""The best pair without any hint, when it is loud and far ahead of every pair that says something else; else `nothing`."""
function lighter_alone(in_a, in_b)
    pairs = press_pairs(in_a, in_b)
    isempty(pairs) && return nothing
    offset, score = pairs[1]
    rival = maximum(p[2] for p in pairs if abs(p[1] - offset) > 0.05; init=0.0)
    return score >= 100 && score > 1.5rival ? pairs[1] : nothing
end

"""
Search a press of a GoPro recorder in `from`..`to` of another recording: near `expected` (s after `from`), or anywhere.
`offset`: its time in the recording minus its time in the GoPro recorder; `exact`: from start and end of the tone, else
only to 0.1 s. `strength`: how much better the tone fits there than at any other moment.
"""
function find_press(press, sound, from, to, slots, expected=nothing)
    band = tone_band(sound, from, to, 2press.pitch, slots); best = (0.0, 0.0)
    len = press.t1 - press.t0; skip = TONE_SKIP / TONE_RATE; t = (0:size(band, 1)-length(press.tone)) ./ TONE_RATE
    for c in (isempty(t) ? () : axes(band, 2))
        fit = tone_fit(view(band, :, c), press.tone)
        i = argmax(expected === nothing ? fit : ifelse.(abs.(t .- expected) .<= 0.15, fit, 0.0))
        others = fit[expected === nothing ? abs.(t .- t[i]) .> 1 : abs.(t .- expected) .> 2]
        isempty(others) || (best = max(best, (fit[i] / maximum(others), t[i])))
    end
    strength, place = best; at = something(expected, place)
    a, b, level = tone_edges(sound, from, to, 2press.pitch, at, at + len)
    exact = level >= 20 && abs(b - a - len) < 0.03 && (expected === nothing || abs(a + skip - expected) < 0.15)
    return (; strength, exact, offset=from / sound.fs + (exact ? (a - press.t0 + b - press.t1) / 2 : place - skip - press.t0))
end

"""The clearest of the `presses` (`find_press`) that fall into an old-device recording which starts at `start`, or `nothing`."""
function lighter_heard(presses, sound, start, slots)
    found = []; fs = sound.fs
    for press in filter(p -> can_hold_lighter(sound) && length(p.tone) >= 300, presses)
        expected = press.t0 + TONE_SKIP / TONE_RATE - start; len = press.t1 - press.t0
        0 <= expected <= sound.samples / fs - len || continue
        from = floor(Int, max(0.0, expected - 25) * fs); to = min(sound.samples, from + floor(Int, (50 + len) * fs))
        push!(found, find_press(press, sound, from, to, slots, expected - from / fs))
    end
    return argmax(f -> f.strength, [found; (; strength=0.0, exact=false, offset=NaN)])
end

"""The clear ones of the `presses` in the first 5 minutes of an old-device recording, searched without any expectation. Hum
next to the tone never reaches strength 2."""
function lighter_places(presses, sound, slots)
    long = filter(p -> can_hold_lighter(sound) && p.t1 - p.t0 > 0.5 && length(p.tone) >= 300, presses)
    return filter(f -> f.strength >= 2, [find_press(p, sound, 0, min(sound.samples, 300 * sound.fs), slots) for p in long])
end

# ---------------------------------------------------------------------------------------------------------------------
# Matching loudness curves

"""Mean over `n` values around each value of `x`, mirrored at the ends."""
function moving_mean(x, n)
    m = length(x); out = zeros(m)
    padded = [Float64(x[mirrored(i, m)]) for i in 1-n÷2:m+n-n÷2]
    total = sum(view(padded, 1:n))
    for i in 1:m
        out[i] = total / n
        total += padded[i+n] - padded[i]
    end
    return out
end

"""The curves without their slow changes, every band on the same scale, and limited so that one bang cannot decide."""
function flatten_curves(curves)
    flat = similar(curves)
    for b in axes(curves, 2)
        size(curves, 1) == 0 && break
        x = curves[:, b] .- moving_mean(curves[:, b], 2CURVE_RATE + 1)
        flat[:, b] .= clamp.(x ./ (1.4826median(abs.(x)) + 1e-9), -3, 10)
    end
    return flat
end

"""Curves to be searched in: their FFT and their running sums."""
struct Searchable
    n::Int
    fft_size::Int
    spectrum::Matrix{ComplexF64}
    sums::Matrix{Float64}
    squares::Matrix{Float64}
end

function Searchable(r)
    n, bands = size(r); fft_size = nextprod((2, 3, 5, 7), n)
    padded = zeros(fft_size, bands); padded[1:n, :] .= r
    running(x) = [zeros(1, bands); cumsum(x; dims=1)]
    return Searchable(n, fft_size, columns_fft(Float64, fft_size, bands) * padded, running(Float64.(r)), running(abs2.(Float64.(r))))
end

"""Normalised match of the curves `o` at every place in `r`, on a scale with spread 1; `nothing` when one of them is silent."""
function match_curves(o, r::Searchable)
    n, bands = size(o)
    padded = zeros(r.fft_size, bands); padded[1:n, :] .= o .- mean(o; dims=1)
    own = sum(abs2, padded); plan = columns_fft(Float64, r.fft_size, bands)
    raw = sum(plan \ (r.spectrum .* conj.(plan * padded)); dims=2)
    q = map(1:r.n-n+1) do i
        energy = 0.0
        @inbounds for b in 1:bands
            energy += r.squares[i+n, b] - r.squares[i, b] - (r.sums[i+n, b] - r.sums[i, b])^2 / n
        end
        raw[i] / sqrt(max(energy, 1e-9) * own)
    end
    spread = std(q; corrected=false)
    return own > 1e-9 && isfinite(spread) && spread > 0 ? q ./ spread : nothing
end

"""Top of the parabola through the values around the maximum `i`, relative to `i`."""
peak_offset(q, i) = i in (1, length(q)) ? 0.0 : 0.5 * (q[i-1] - q[i+1]) / (q[i-1] - 2q[i] + q[i+1])

"""The largest value of `q` further than `n` places from `i`."""
next_peak(q, i, n) = max(maximum(view(q, 1:i-n-1); init=-1.0), maximum(view(q, i+n:length(q)); init=-1.0))

"""
    rough_start(o, r) -> (; start, strength)

The start of recording `o` on the clock of `r` (flattened curves), without any hint: pieces of 2 minutes are searched in
all of `r`, and their results are added up at equal start. A piece may hang over the ends of `r` by up to all but 20 s.
"""
function rough_start(o, r)
    every = 5; rate = CURVE_RATE ÷ every; n = 120rate
    thin(x) = [mean(view(x, (i-1)*every+1:i*every, b)) for i in 1:size(x, 1)÷every, b in axes(x, 2)]
    ours, theirs = thin(o), thin(r); len = size(ours, 1)
    over = max(n ÷ 2, min(n, len) - 20rate); outside = zeros(over, size(theirs, 2))
    everywhere = Searchable([outside; theirs; outside])
    total = zeros(len + size(theirs, 1)); count = zeros(Int, length(total))
    pieces = 0:n:max(1, len - n ÷ 2)-1
    matches = parallel_map(a -> match_curves(view(ours, a+1:min(a + n, len), :), everywhere), pieces)
    for (a, q) in zip(pieces, matches)
        q === nothing || add_match!(total, count, q, len - over - a)      # a start of 0 s is at len + 1
    end
    strength, i = findmax(total ./ sqrt.(max.(count, 1)))
    return (; start=(i - 1 - len) / rate, strength)
end

"""Add `q`, moved by `shift` places, to `total`, and count how many values each place got."""
function add_match!(total, count, q, shift)
    for i in max(1, 1 - shift):min(length(q), length(total) - shift)
        total[i+shift] += q[i]; count[i+shift] += 1
    end
end

"""
    link(o, refs, guess; reach=20.0, window=20.0, step=20.0) -> NamedTuple or nothing

Exact start of recording `o` near `guess` (s). `refs`: recordings already lined up, as `(curves, start)`. Every window of
`o` searches +-`reach` s in every one of them on its own, and the windows vote:

- `start`: median of the windows within 20 ms of the best start of all windows added up (`added`);
- `votes` of `windows`; `rival`: the largest group of windows that agree on another start;
- `ratio`: the peak of all windows added up against the next one; `t`, `l`: time and start of each vote.
"""
function link(o, refs, guess; reach=20.0, window=20.0, step=20.0)
    n, lag, hop = (floor(Int, s * CURVE_RATE) for s in (window, reach, step)); len = size(o, 1)
    n > 0 && hop > 0 || return nothing
    jobs = Tuple{Int,Int,Int}[]
    for (k, (r, start)) in enumerate(refs), a in (len > n + 2000 ? 1000 : 0):hop:len-n
        lo = a + round(Int, (guess - start) * CURVE_RATE) - lag            # searched: values lo .. lo+n+2lag of r
        min(lo + n + 2lag, size(r, 1)) - max(lo, 0) >= n + lag && push!(jobs, (k, a, lo))
    end
    matches = parallel_map(jobs) do (k, a, lo)
        r = refs[k][1]; there = zeros(Float32, n + 2lag, size(r, 2)); rows = max(lo, 0)+1:min(lo + n + 2lag, size(r, 1))
        there[rows .- lo, :] .= view(r, rows, :)
        match_curves(view(o, a+1:a+n, :), Searchable(there))
    end
    heard = findall(!isnothing, matches); isempty(heard) && return nothing
    starts = map(heard) do j
        k, a, lo = jobs[j]; best = argmax(matches[j])
        (lo + best - 1 + peak_offset(matches[j], best) - a) / CURVE_RATE + refs[k][2]
    end
    times = [(jobs[j][2] + n / 2) / CURVE_RATE for j in heard]
    total = sum(matches[heard]); top, i = findmax(total)
    added = (i - 1 + peak_offset(total, i) - lag) / CURVE_RATE + guess
    near = abs.(starts .- added) .<= 0.020; t, l = times[near], starts[near]
    elsewhere = starts[abs.(starts .- added) .> 0.060]                     # sound paths differ by some ms; 60 ms is another answer
    rival = maximum(s -> count(v -> abs(v - s) <= 0.020, elsewhere), elsewhere; init=0)
    return (; start=isempty(l) ? added : median(l), votes=length(l), windows=length(starts), rival, added,
        ratio=top / next_peak(total, i, 150), t, l)
end

"""A clear majority over any other answer, and all windows added up point to the same place."""
accepted(k) = k !== nothing && k.votes >= max(3, 3k.rival) && abs(k.added - k.start) < 0.015 && k.ratio >= 1.3
"""The rule for short files, whose start is already known to 2 s."""
accepted_short(k) = k !== nothing && k.votes >= max(4, 2k.rival) && k.ratio >= 1.5

"""Slope of the straight line through the votes of one or more recordings on one clock, in ppm; 0 with too few of them."""
function drift_ppm(links)
    links = filter(k -> k.votes >= 6, links); isempty(links) && return 0.0
    t = reduce(vcat, [k.t .- mean(k.t) for k in links]); l = reduce(vcat, [k.l .- mean(k.l) for k in links])
    return 1e6sum(t .* l) / sum(abs2, t)
end

"""The start at time 0 of the recording's own clock: the windows measure it at their times `t`, on average in the middle."""
start_at_zero(k, drift) = isempty(k.t) ? k.start : k.start - drift * 1e-6 * median(k.t)

votes_text(k) = k === nothing ? "sound: nothing to compare" :
    @sprintf("sound %d/%d windows, rival %d, peak %.1fx", k.votes, k.windows, k.rival, k.ratio)

# ---------------------------------------------------------------------------------------------------------------------
# The whole session

"""A recording that was read: its flattened curves and the lighter presses in it."""
struct Heard
    take::Take
    sound::Sound
    curves::Matrix{Float32}
    presses::Vector{Press}
end

"""Where a recording lies on the session clock. The words and numbers are explained in docs/session_sync_format.md."""
struct Placed
    start::Float64                  # of its first sample, s; NaN: not known
    drift::Float64                  # ppm
    verdict::String
    source::String
    uncertainty::Float64
    evidence::String
end
Placed(start, drift, verdict, source, evidence) = Placed(start, drift, verdict, source, UNCERTAINTY_S[source], evidence)
not_placed(evidence) = Placed(NaN, 0.0, "failed", "none", evidence)

"""`rough_start` on the reference clock, from the one of `refs` with the clearest match."""
function rough_start_in(refs, o)
    matches = [(rough_start(o, r), start) for (r, start) in refs]
    match, start = argmax(m -> m[1].strength, matches)
    return match.start + start
end

"""
Line up one GoPro recording. Returns where it lies, its start in the middle of the recording for matching others with it
(`nothing` unless the verdict is ok), and the presses in the reference that it also heard.
"""
function line_up_gopro(rec, reference, refs)
    k = link(rec.curves, refs, rough_start_in(refs, rec.curves); step=size(rec.curves, 1) > 600CURVE_RATE ? 30.0 : 10.0)
    alone = lighter_alone(reference.presses, rec.presses)
    known = alone === nothing ? Press[] : [alone[3]]
    # A lighter time measured in the pictures (LED finder) can join here, as one more independent source.
    if accepted(k)
        drift = drift_ppm([k]); start = start_at_zero(k, drift)
        both = filter(pair -> pair[2] >= 40, press_pairs(reference.presses, rec.presses, k.start))
        if !isempty(both)
            agree = @sprintf("; lighter agrees (%d press%s, %+.0f ms)", length(both), length(both) > 1 ? "es" : "", 1000 * (median(first.(both)) - k.start))
            return Placed(start, drift, "ok", "sound+lighter", votes_text(k) * agree), k.start, [pair[3] for pair in both]
        end
        alone === nothing && return Placed(start, drift, "ok", "sound", votes_text(k) * "; lighter not used"), k.start, known
        # one of the two is wrong, and nobody knows which: the uncertainty is not known
        return Placed(start, drift, "check", "sound", NaN, votes_text(k) * "; lighter DISAGREES"), nothing, known
    elseif alone === nothing
        return not_placed("no clear match; " * votes_text(k)), nothing, known
    elseif k !== nothing && abs(alone[1] - k.added) < 0.05
        agree = @sprintf("lighter and sound agree (%+.0f ms), each found on its own; ", 1000 * (k.added - alone[1]))
        return Placed(alone[1], 0.0, "ok", "sound+lighter", agree * votes_text(k)), alone[1], known
    end
    return Placed(alone[1], 0.0, "check", "lighter", "lighter only; " * votes_text(k)), nothing, known
end

"""
Where the recordings of the old device lie. `refs`: the GoPro recordings already lined up; `presses`: the lighter, on the
reference clock. All its recordings share one clock, so they share one drift, and the times in their names help with the
short ones.
"""
function line_up_old(recs, refs, presses, slots)
    anywhere = parallel_map(recs) do rec                                   # the match, and what the lighter says when it is needed
        k = link(rec.curves, refs, rough_start_in(refs, rec.curves))
        accepted(k) && return (; k, evidence=votes_text(k), lighter=nothing)
        places = lighter_places(presses, rec.sound, slots)
        # A lighter time measured in the pictures (LED finder) can join `places` here.
        isempty(places) && return (; k=nothing, evidence="", lighter=nothing)
        best = argmax(place -> place.strength, places)
        k !== nothing && abs(k.added + best.offset) < (best.exact ? 0.05 : 0.25) || return (; k=nothing, evidence="", lighter=best)
        agree = @sprintf("lighter (%.0fx) and sound agree (%+.0f ms%s), each found on its own; ", best.strength,
            1000 * (k.added + best.offset), best.exact ? "" : ", lighter timed roughly")
        return (; k, evidence=agree * votes_text(k), lighter=best)
    end
    named = [name_time(rec.take.files[1]) for rec in recs]
    known = [f.k.start - time for (f, time) in zip(anywhere, named) if f.k !== nothing && !isnan(time)]
    expected = (isempty(known) ? NaN : median(known)) .+ named; hint = length(known) >= 2
    found = parallel_map(eachindex(recs)) do i                             # short files: search only +-2 s around the name's time
        (anywhere[i].k !== nothing || !hint || isnan(expected[i])) && return anywhere[i]
        len = size(recs[i].curves, 1) / CURVE_RATE
        k = link(recs[i].curves, refs, expected[i]; reach=2.0, window=min(20.0, len / 3), step=min(20.0, len / 6))
        return accepted_short(k) ? (; k, evidence="near the file-name time: " * votes_text(k), lighter=nothing) : anywhere[i]
    end
    drift = drift_ppm([f.k for f in found if f.k !== nothing])
    return parallel_map(eachindex(recs)) do i
        (; k, evidence, lighter) = found[i]
        if k === nothing
            lighter === nothing || return Placed(-lighter.offset, drift, "check", "lighter", lighter.exact ? 0.02 : 0.25,
                @sprintf("lighter only (%.0fx)", lighter.strength))
            isnan(expected[i]) && return not_placed("no clear match")
            return Placed(expected[i], drift, "check", "file_name", "NO sound match; only an estimate from the file-name time, +-1 s")
        end
        start = start_at_zero(k, drift); far = abs(k.start - expected[i]) > 2
        heard = lighter_heard(presses, recs[i].sound, start, slots); audible = heard.strength >= 1.3
        if heard.strength > 0                                              # 0: no press falls into this recording
            evidence *= !audible ? "; lighter not audible" : @sprintf("; lighter heard (%.1fx, %s)", heard.strength,
                heard.exact ? @sprintf("%+.0f ms", 1000 * (heard.offset + start)) : "too faint for exact timing")
        end
        return Placed(start, drift, far ? "check" : "ok", audible || lighter !== nothing ? "sound+lighter" : "sound",
            evidence * (far ? "; far from the file-name time" : ""))
    end
end

"""
    line_up(takes; cache=nothing) -> (; rows, reference, warnings)

Where every recording lies on the clock of the reference: the longest recording of rig A, or of the first GoPro rig when
there is no A (`nothing` when none can be read). `rows`: `(take, sound, placed)` in the order of the table, `sound` is
`nothing` when it cannot be opened. `cache`: folder for what was heard in each recording; `nothing`: keep nothing.
"""
function line_up(takes; cache=nothing)
    FFTW.set_num_threads(1)                                                # every core has its own piece or window
    placed = Dict(take => not_placed("no GoPro recording to compare with") for take in takes)
    sounds = Dict{Take,Sound}(); warnings = String[]
    for take in takes
        try
            sounds[take] = open_sound(take.files)
        catch err
            err isa InterruptException && rethrow()
            throw_if_drive_gone()
            placed[take] = not_placed("cannot be read: $(plain_error(err))")
        end
    end
    finished(reference=nothing) = (; reference, warnings, rows=[(take, get(sounds, take, nothing), placed[take]) for take in
        sort(takes; by=take -> take !== reference)])                        # the reference first, the others stay in order
    isempty(sounds) && return finished()

    recs = Heard[]; opened = filter(take -> haskey(sounds, take), takes); slots, plan = make_slots(collect(values(sounds)))
    for (take, result) in zip(opened, parallel_map(take -> listen_or_error(take, sounds[take], slots, cache), opened; tasks=plan.recordings))
        if result isa String
            placed[take] = not_placed("cannot be read: $result")
            continue
        end
        missing_s = sounds[take].samples / sounds[take].fs - size(result.curves, 1) / CURVE_RATE
        missing_s < 0.1 || push!(warnings, @sprintf("%s ends %.1f s too early. Is it damaged?", basename(take.files[end]), missing_s))
        push!(recs, Heard(take, sounds[take], flatten_curves(result.curves), result.presses))
    end
    gopro = filter(rec -> is_gopro(rec.take), recs); old = filter(rec -> !is_gopro(rec.take), recs)
    isempty(gopro) && return finished()

    rig, folder = gopro[1].take.rig, gopro[1].take.folder                  # two rigs called New are told apart by the folder
    reference = argmax(rec -> rec.sound.samples, filter(rec -> rec.take.rig == rig && (rig == "A" || rec.take.folder == folder), gopro))
    placed[reference.take] = Placed(0.0, 0.0, "ok", "reference", "reference")
    refs = [(reference.curves, 0.0)]; presses = Press[]
    # the reference rig's other recordings come last: only another rig that ran through can link them to the reference
    for rec in sort(filter(rec -> rec !== reference, gopro); by=rec -> rec.take.rig == reference.take.rig)
        placed[rec.take], start, known = line_up_gopro(rec, reference, refs)
        append!(presses, known)
        start === nothing || push!(refs, (rec.curves, start))
    end
    presses = isempty(presses) ? filter(press -> press.score >= 40, reference.presses) : unique(presses)
    foreach((rec, p) -> placed[rec.take] = p, old, line_up_old(old, refs, presses, slots))
    return finished(reference.take)
end

"""The working memory for these recordings, as much as fits in this computer."""
function make_slots(sounds)
    samples = maximum(ceil(Int, (PIECE_S + PIECE_OVERLAP_S) * sound.fs) for sound in sounds)
    hydrophones = maximum(length(sound.hydrophones) for sound in sounds)
    searches(sound) = sum(4prod(size) for (_, _, _, size) in lighter_parts(sound); init=0)
    free = usable_memory()
    plan = work_plan(Threads.nthreads(), free, 2 * 4samples * hydrophones, 200_000_000 + maximum(searches, sounds))
    slots = Channel{Slot}(plan.pieces)
    foreach(_ -> put!(slots, Slot(samples, hydrophones)), 1:plan.pieces)
    @printf("%d recordings, %.0f min of sound. %d threads, %.0f GB free: up to %d recordings side by side, %d pieces of %d s in memory\n",
        length(sounds), sum(s -> s.samples / s.fs, sounds) / 60, Threads.nthreads(), free / 1e9, plan.recordings, plan.pieces, PIECE_S)
    return slots, plan
end

"""`listen`, or its earlier result from the folder `cache` when files (size, time) and settings are still the same; the
error as text when the recording cannot be read, so that the others go on."""
function listen_or_error(take, sound, slots, cache)
    label = @sprintf("%s %d: %s, %.1f min", take.rig, take.number, basename(take.files[1]), sound.samples / sound.fs / 60)
    path = joinpath(something(cache, ""), replace("$(take.folder)_$(basename(take.files[1])).jls", r"[^\w.-]+" => "_"))
    stamp = (CACHE_SETTINGS, [(file.path, filesize(file.path), mtime(file.path)) for file in sound.files])
    kept = try
        cache !== nothing && isfile(path) ? deserialize(path) : nothing
    catch err
        err isa InterruptException && rethrow()
        nothing                                                            # damaged, or written by another Julia version
    end
    kept isa NamedTuple && get(kept, :stamp, nothing) == stamp && (print("  from the cache: $label\n"); return kept.result)
    print("  reading $label\n"); flush(stdout)                              # in one go: others print at the same time
    try
        result = listen(sound, slots; lighter=is_gopro(take))
        throw_if_drive_gone()                                              # ffmpeg gives less sound then, and no error
        if cache !== nothing
            mkpath(cache)
            serialize(path * ".part", (; stamp, result)); mv(path * ".part", path; force=true)
        end
        return result
    catch err
        err isa InterruptException && rethrow()
        throw_if_drive_gone()
        @error "Failed: $(take.files[1])" exception=(err, catch_backtrace()) _group=:problem_log          # the caller logs it
        return plain_error(err)
    end
end

"""The first line of an error, without the layers that parallel tasks put around it."""
function plain_error(err)
    err isa CompositeException && return plain_error(first(err.exceptions))
    err isa TaskFailedException && return plain_error(err.task.exception)
    return String(first(split(sprint(showerror, err), '\n')))
end

# ---------------------------------------------------------------------------------------------------------------------
# Results: docs/session_sync_format.md

"""The rows of session_sync.csv for one recording, one per file, as text."""
function file_rows(take, sound, placed)
    quoted(text) = occursin(r"[\",\r\n]", text) ? "\"" * replace(text, "\"" => "\"\"") * "\"" : text
    number(x, digits) = isnan(x) ? "" : @sprintf("%.*f", digits, round(x; digits) + 0.0)                    # never -0.0000
    return map(take.files) do path
        parts = sound === nothing ? Int[] : findall(file -> file.listed == path, sound.files)
        duration = isempty(parts) ? NaN : sum(sound.files[i].samples for i in parts) / sound.fs
        start = isempty(parts) ? placed.start : placed.start + (1 + placed.drift * 1e-6) * sound.starts[parts[1]] / sound.fs
        [take.rig, string(take.number), quoted(basename(path)), quoted(take.folder), number(duration, 4), number(start, 4), number(placed.drift, 3), "0",
            placed.verdict, placed.source, isnan(placed.uncertainty) ? "" : @sprintf("%g", placed.uncertainty), quoted(placed.evidence)]
    end
end

"""Write session_sync.csv and session_sync.json to `output`. The camera's picture lag is taken as 0 for now."""
function write_sync(output, session, (; rows, reference, warnings), left_out)
    lines = ["rig,recording,recorder_file,rig_folder,duration_s,start_s,drift_ppm,picture_lag_s,verdict,source,uncertainty_s,evidence"]
    foreach(row -> append!(lines, join.(file_rows(row...), ",")), rows)
    version = try
        readchomp(pipeline(`git -C $(@__DIR__) describe --always --dirty`; stderr=devnull))
    catch
        "unknown"
    end
    verdicts = [placed.verdict for (_, _, placed) in rows]
    info = (; format="session_sync", format_version=1, created_utc=Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SS") * "Z",
        program="sync_rigs.jl", program_version=version, session_folder=session,
        reference=reference === nothing ? nothing : (; reference.rig, recording=reference.number, rig_folder=reference.folder),
        verdict=verdicts[argmax(indexin(verdicts, ["ok", "check", "failed"]))],
        left_out=[(; path, reason) for (path, reason) in left_out], warnings)
    mkpath(output)
    for (name, text) in ("session_sync.csv" => join(lines, "\n") * "\n", "session_sync.json" => JSON.json(info, 2))
        path = joinpath(output, name)
        write(path * ".part", text); mv(path * ".part", path; force=true)
    end
end

"""Remove the table of an earlier run before lining up again: when that fails now, nothing old is taken for new."""
remove_earlier_sync(output) = foreach(name -> rm(joinpath(output, name); force=true), ("session_sync.csv", "session_sync.json"))

function sync_main(args)
    any(in(("-h", "--help")), args) && (print(SYNC_USAGE); return 0)
    local takes, left_out, input, output, options
    try
        folders, options = parse_runner_args(args)
        unknown = setdiff(keys(options), ("dry-run", "skip-list"))
        isempty(unknown) || throw(ArgumentError("Unknown option: --$(first(unknown))"))
        haskey(options, "skip-list") && (SKIP_LIST[] = abspath(options["skip-list"]))
        recordings, _, left_out = plan_runs(folders...; mirror=true)       # checks the folders too
        isempty(recordings) && throw(ArgumentError("No recording was found in $(folders[1])"))
        input, output = plain_path.(folders); takes = session_takes(recordings, input)
    catch err
        err isa ArgumentError || rethrow()
        println(stderr, "Error: ", err.msg, "\n(--help shows the options)")
        return 2
    end
    for take in takes
        println(rpad(take.rig, 4), lpad(take.number, 3), "  ", take.files[1])
        foreach(path -> println(" "^9, path), take.files[2:end])
    end
    isempty(left_out) || println("\nLeft out:")
    foreach(((path, reason),) -> println("    ", path, " (", reason, ")"), left_out)
    if allequal(take.rig for take in takes)
        println("\nOnly one rig with sound was found (", takes[1].rig, "), so there is nothing to line up.")
        return 0
    end
    haskey(options, "dry-run") && return 0

    Threads.nthreads() == 1 && Sys.CPU_THREADS > 1 && println("\nThis runs on one core. Start Julia with --threads=auto to use all of them.")
    println(); flush(stdout)                                               # in a log file the plan stands before the rest
    ClickerCalibration.FAILURE_HOOK[] = note_handled
    try
        mkpath(output)
    catch err
        println(stderr, "Error: the results folder cannot be made: ", plain_error(err))
        return 2
    end
    return with_problem_log(output; command="src/sync_rigs.jl " * join(Base.shell_escape.(args), ' ')) do
        nothing_readable = false
        try
            attempt("lining up the rigs"; session=input, skipped="session_sync.csv", needs=[input, output]) do
                nothing_readable = false                                   # it may be the second try, after the drive came back
                try
                    remove_earlier_sync(output)
                    sync_takes(takes, input, output, left_out)
                catch err
                    nothing_readable = err isa ArgumentError
                    rethrow()
                end
            end
        catch err
            err isa DriveGone || rethrow()                                 # it is in error.md already
        end
        print_problems(stdout)
        return nothing_readable ? 2 : isempty(PROBLEMS.errors) ? 0 : 1
    end
end

"""Line up `takes` (from at least two rigs), write the two files to `output`, print the table and return the verdicts.
What is not ok goes to error.md or warning.md (problem_log.jl)."""
function sync_takes(takes, session, output, left_out)
    threads = FFTW.get_num_threads()
    result = try
        line_up(takes; cache=joinpath(output, "sync_rigs_cache"))
    finally
        FFTW.set_num_threads(threads)                                      # line_up changes it, other code may come after
    end
    if result.reference === nothing
        reasons = ["$(take.rig) $(basename(take.files[1])): $(p.evidence)" for (take, _, p) in result.rows]
        throw(ArgumentError("no recording of a GoPro rig can be read, so there is nothing to line up. " * join(reasons, "; ")))
    end
    write_sync(output, session, result, left_out)
    println("\nrig  rec file                               start (s)      ppm  verdict evidence")
    for (rig, number, file, _, _, start, drift, _, verdict, _, _, evidence) in (row for rec in result.rows for row in file_rows(rec...))
        println(rpad(rig, 5), rpad(number, 4), rpad(file, 32), lpad(start, 12), lpad(drift, 9), "  ", rpad(verdict, 8), strip(evidence, '"'))
    end
    foreach(warning -> log_warning(warning; session), result.warnings)
    for (take, _, placed) in result.rows
        placed.verdict == "failed" && log_error("lining up a recording", placed.evidence; session, file=take.files[1],
            skipped="where this recording lies on the common clock")
        placed.verdict == "check" && log_warning("Not sure where this recording lies on the common clock, please check: $(placed.evidence)";
            session, file=take.files[1])
    end
    println("\nWritten: ", joinpath(output, "session_sync.csv"))
    return [p.verdict for (_, _, p) in result.rows]
end

"""
    sync_session(folder, output, recordings, left_out=[]) -> verdicts, or `nothing` when only one rig has sound

Line up the recordings (`folder => device`) of the session in `folder`; what the runner calls after each session.
"""
function sync_session(folder, output, recordings, left_out=Pair{String,String}[])
    remove_earlier_sync(output)
    takes = session_takes([Recording(path, device) for (path, device) in recordings], folder)
    length(unique(take.rig for take in takes)) < 2 && return nothing
    GC.gc()                                                                # the work is sized to the memory that is free
    return sync_takes(takes, folder, output, left_out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(sync_main(ARGS))
end
