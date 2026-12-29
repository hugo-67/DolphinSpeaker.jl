# Pixel status reasons (T17, plan item "pixel status reasons"; status names: docs/calibrate_rig_contract.md §5.4).
# The calibrated runtime writes `nonfinite` for every invalid detection pixel, because the reason is lost between
# calibrated_tdoa2dir (angles) and angle2px. These functions recompute the reason per click from the delays (or the
# angles) with the same projection code, write a status CSV that names it, and summarise validity over time.
# Included inside ClickerCalibration (needs project_tdoas, project_angles, CSV, DataFrames, read_json, write_json).
# Definitions only; loading does no I/O. Usable per click and on N×k matrices (T23's generic runner).

"""
    pixel_in_image_2(x, y, width, height) -> Bool

The image test shared by the projector, the CSV writers and the spot-check gallery (T28/M03): zero-origin pixel
coordinates, half-open bounds, `0 <= x < width` and `0 <= y < height` (x = width is outside).
"""
pixel_in_image_2(x, y, width, height) = isfinite(x) && isfinite(y) && 0 <= x < width && 0 <= y < height

"""Status names of contract §5.4, in display order (best first)."""
const CLICKER_PIXEL_STATUSES_2 = ("ok", "outside_image", "outside_image_circle", "invalid_distortion", "behind_camera",
    "impossible_tdoa", "invalid_reference", "nonfinite_tdoa")

# projection-record status -> §5.4 name. Anything not listed is passed through unchanged.
const _PS2_MAP = Dict(
    "nonfinite_projection" => "invalid_distortion",   # finite ray, lens returned a non-finite pixel
    "nonfinite_direction" => "nonfinite_tdoa",
    "nonfinite_angle" => "nonfinite_tdoa",
    "back_array_branch" => "impossible_tdoa",         # angles input only: a ray behind the planar array
    "invalid_elevation" => "impossible_tdoa")

"""
    pixel_status_name_2(raw_status) -> String

Map a projection record's `status` (`project_tdoas`, `project_angles`, `_pf_project_direction`, image circle) to the
contract §5.4 name: `ok`, `outside_image`, `outside_image_circle`, `invalid_distortion`, `behind_camera`,
`impossible_tdoa`, `invalid_reference`, `nonfinite_tdoa`.
"""
pixel_status_name_2(raw) = get(_PS2_MAP, string(raw), string(raw))

"""
    pixel_status_from_records_2(records) -> Vector{String}

§5.4 status of each projection record (anything with a `status` field, e.g. the output of `project_tdoas`, or of
T20's `project_tdoas_2_1`).
"""
pixel_status_from_records_2(records) =
    records isa NamedTuple && haskey(records, :status) && records.status isa AbstractVector ?
        [pixel_status_name_2(x) for x in records.status] :      # column form (T20's project_tdoas_2_1)
        [pixel_status_name_2(r.status) for r in records]

_ps2_is_v2_1(calibration) = string(get(calibration, "schema_version", "")) == "clicker-physical-calibration/2.1"

"""Default reference column: the profile's `array.reference_index` (2.1, sensor order), else the last column (2.0, D3)."""
function _ps2_reference_column(calibration, ncols)
    if _ps2_is_v2_1(calibration)
        a = get(calibration, "array", nothing)
        a isa AbstractDict && get(a, "reference_index", nothing) isa Integer && return Int(a["reference_index"])
    end
    return ncols
end

"""
    pixel_status_reasons_2(calibration, tdoas::AbstractMatrix; fs, reference_column=<profile reference>) -> Vector{String}
    pixel_status_reasons_2(calibration, tdoas::AbstractVector; fs, reference_column=<profile reference>) -> String

The §5.4 status of every click, from the same delays the runtime gives `tdoa2dir` (one row per click, samples at
`fs`, one column per sensor in sensor order). The delays are re-referenced to `reference_column` exactly as
`calibrated_tdoa2dir` does (`tdoas .- tdoas[:, ref]`); the default reference is the profile's
`array.reference_index` for schema 2.1 and the last column (D3 channel 5) for 2.0. Then they are projected with
`project_tdoas` (2.0) or T20's `project_tdoas_2_1` (2.1; it takes the N columns with a zero reference).
`calibration` is the ACTIVE calibration (the copy with the runtime sound speed), so the result is the reason the
runtime's pixel is NaN, or `ok`/`outside_image`.
"""
function pixel_status_reasons_2(calibration, tdoas::AbstractMatrix; fs, reference_column::Integer=_ps2_reference_column(calibration, size(tdoas, 2)))
    1 <= reference_column <= size(tdoas, 2) || throw(ArgumentError("reference_column out of range"))
    relative = Float64.(tdoas) .- Float64.(tdoas[:, reference_column:reference_column])
    if _ps2_is_v2_1(calibration)
        isdefined(@__MODULE__, :project_tdoas_2_1) || error("A schema-2.1 profile needs calibration_v2_1.jl (T20) to be loaded.")
        records = getfield(@__MODULE__, :project_tdoas_2_1)(calibration, relative; fs=fs, units="samples")
    else
        records = project_tdoas(calibration, relative; fs=fs, units="samples")
    end
    return pixel_status_from_records_2(records)
end

pixel_status_reasons_2(calibration, tdoas::AbstractVector; fs, reference_column::Integer=_ps2_reference_column(calibration, length(tdoas))) =
    only(pixel_status_reasons_2(calibration, reshape(collect(tdoas), 1, :); fs=fs, reference_column=reference_column))

"""
    pixel_status_from_angles_2(calibration, angles::AbstractMatrix; units="radians") -> Vector{String}

Status from the runtime's azimuth/elevation (N×2, as `calibrated_tdoa2dir` returns them) when the delays were not
kept. Finite angles are re-projected with `project_angles`, which gives `ok`, `outside_image`, `outside_image_circle`,
`invalid_distortion` or `behind_camera`. A NaN angle means `calibrated_tdoa2dir` found no direction: the delays were
impossible, non-finite or wrongly referenced, which cannot be told apart without them, so the status is `no_direction`.
"""
function pixel_status_from_angles_2(calibration, angles::AbstractMatrix; units::AbstractString="radians")
    size(angles, 2) == 2 || throw(ArgumentError("angles must be N×2"))
    if _ps2_is_v2_1(calibration)
        isdefined(@__MODULE__, :project_angles_2_1) || error("A schema-2.1 profile needs calibration_v2_1.jl (T20) to be loaded.")
        st = pixel_status_from_records_2(getfield(@__MODULE__, :project_angles_2_1)(calibration, Float64.(angles); units=units))
        return [all(x -> x isa Real && isfinite(x), angles[i, :]) ? st[i] : "no_direction" for i in axes(angles, 1)]
    end
    out = Vector{String}(undef, size(angles, 1))
    for i in axes(angles, 1)
        a = angles[i, :]
        out[i] = all(x -> x isa Real && isfinite(x), a) ? pixel_status_name_2(project_angles(calibration, collect(a); units=units).status) :
            "no_direction"
    end
    return out
end

_ps2_finite(x) = !ismissing(x) && x isa Real && isfinite(x)

"""
    write_valid_detection_pixels_2(csv_path, reasons; out_path=*_valid.csv, status_path=*_status.csv,
                                   imsize, kinds=nothing) -> NamedTuple

Like `write_valid_detection_pixels` (T6), but the status CSV names the reason. `reasons[i]` is the §5.4 status of data
row `i` of `csv_path` (from `pixel_status_reasons_2` / `pixel_status_from_angles_2`; `missing` when unknown).
- The valid CSV is the same as T6's: every row whose `frame`, `px` and `py` are finite (outside-image rows kept).
- The status CSV has `row,frame,status,projection_status[,kind]`. `status` is `ok`/`outside_image` for finite
  pixels (T6's frame rule, `imsize = (height, width)`), otherwise the reason. A non-finite pixel whose reason is
  missing, `ok` or `outside_image` (inconsistent input) gets `nonfinite`, as before, and is counted in `n_inconsistent`.
- `kinds` (optional, one label per row, e.g. "impulsive"/"tonal") is written as a column.
Returns `(; out_path, status_path, n_input, n_written, counts::Dict{String,Int}, n_inconsistent)`.
"""
function write_valid_detection_pixels_2(csv_path::AbstractString, reasons::AbstractVector;
        out_path::AbstractString=replace(csv_path, ".csv" => "_valid.csv"),
        status_path::AbstractString=replace(csv_path, ".csv" => "_status.csv"), imsize, kinds=nothing)
    df = CSV.read(csv_path, DataFrame)
    for col in ("frame", "px", "py")
        col in names(df) || throw(ArgumentError("write_valid_detection_pixels_2: column '$col' missing in $csv_path"))
    end
    n = nrow(df)
    length(reasons) == n || throw(DimensionMismatch("$(length(reasons)) reasons for $n detection rows in $csv_path"))
    kinds === nothing || length(kinds) == n || throw(DimensionMismatch("kinds must have one label per row"))
    height, width = imsize[1], imsize[2]
    status = Vector{String}(undef, n); n_bad = 0
    for i in 1:n
        f, x, y = df.frame[i], df.px[i], df.py[i]
        r = reasons[i]; r = ismissing(r) || r === nothing ? missing : string(r)
        if _ps2_finite(f) && _ps2_finite(x) && _ps2_finite(y)
            status[i] = pixel_in_image_2(x, y, width, height) ? "ok" : "outside_image"
        elseif !ismissing(r) && !(r in ("ok", "outside_image")) && _ps2_finite(f)
            status[i] = r
        else
            status[i] = "nonfinite"; n_bad += 1
        end
    end
    keep = [_ps2_finite(df.frame[i]) && _ps2_finite(df.px[i]) && _ps2_finite(df.py[i]) for i in 1:n]
    CSV.write(out_path, df[keep, :])
    st = DataFrame(row=collect(1:n), frame=df.frame, status=status,
        projection_status=[ismissing(r) || r === nothing ? "" : string(r) for r in reasons])
    kinds === nothing || (st.kind = string.(kinds))
    CSV.write(status_path, st)
    counts = Dict{String,Int}()
    for s in status; counts[s] = get(counts, s, 0) + 1; end
    return (; out_path, status_path, n_input=n, n_written=count(keep), counts, n_inconsistent=n_bad)
end

"""
    validity_summary_2(status_path; fps, bin_s=10.0, out_csv=<dir>/validity_summary.csv,
                       out_png=<dir>/validity_summary.png, title="") -> DataFrame

Time-binned validity of one run's detection pixels. Time = `frame / fps` (the 0-based overlay-video frame of the
status CSV). One row per (bin, kind): `kind` is "all", plus each value of the status CSV's `kind` column when present.
Columns: `bin_start_s, bin_end_s, kind, n_total`, `n_<status>` for every §5.4 status (plus `n_no_direction`,
`n_nonfinite`, `n_other`), and `frac_ok`, `frac_outside_image`, `frac_no_pixel` (fraction of rows without a pixel).
The PNG (stacked fractions over time) is drawn by src/validity_plot.jl; `out_png=nothing` skips it.
"""
function validity_summary_2(status_path::AbstractString; fps::Real, bin_s::Real=10.0,
        out_csv=joinpath(dirname(abspath(status_path)), "validity_summary.csv"),
        out_png=joinpath(dirname(abspath(status_path)), "validity_summary.png"),
        title::AbstractString="")
    fps > 0 && bin_s > 0 || throw(ArgumentError("fps and bin_s must be positive"))
    st = CSV.read(status_path, DataFrame)
    st = st[_ps2_finite.(st.frame), :]
    t = Float64.(st.frame) ./ fps
    bins = floor.(Int, t ./ bin_s)
    known = [CLICKER_PIXEL_STATUSES_2..., "no_direction", "nonfinite"]
    kinds = "kind" in names(st) ? ["all"; sort(unique(string.(st.kind)))] : ["all"]
    rows = Dict{String,Any}[]
    for b in (isempty(bins) ? Int[] : collect(minimum(bins):maximum(bins))), k in kinds
        sel = (bins .== b) .& (k == "all" ? trues(nrow(st)) : string.(st.kind) .== k)
        s = string.(st.status[sel]); n = length(s)
        k != "all" && n == 0 && continue
        row = Dict{String,Any}("bin_start_s" => b * bin_s, "bin_end_s" => (b + 1) * bin_s, "kind" => k, "n_total" => n)
        for name in known; row["n_" * name] = count(==(name), s); end
        row["n_other"] = count(x -> !(x in known), s)
        row["frac_ok"] = n == 0 ? NaN : row["n_ok"] / n
        row["frac_outside_image"] = n == 0 ? NaN : row["n_outside_image"] / n
        row["frac_no_pixel"] = n == 0 ? NaN : (n - row["n_ok"] - row["n_outside_image"]) / n
        push!(rows, row)
    end
    cols = ["bin_start_s", "bin_end_s", "kind", "n_total", ["n_" * x for x in known]..., "n_other", "frac_ok", "frac_outside_image", "frac_no_pixel"]
    df = DataFrame([c => [r[c] for r in rows] for c in cols])
    out_csv === nothing || (mkpath(dirname(abspath(out_csv))); CSV.write(out_csv, df))
    if out_png !== nothing && out_csv !== nothing
        isdefined(@__MODULE__, :plot_validity_summary) || Base.include(@__MODULE__, joinpath(@__DIR__, "..", "validity_plot.jl"))
        draw = Base.invokelatest(getglobal, @__MODULE__, :plot_validity_summary)
        Base.invokelatest(draw, String(out_csv), String(out_png); title=String(title))
    end
    return df
end
