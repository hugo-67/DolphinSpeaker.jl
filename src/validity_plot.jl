# The summary plot of a run: how many detections fall inside the picture, and why the others do not, over time.
# Drawn with Plots.jl from validity_summary.csv, so that a normal run needs no Python; works without a display.
# Julia version of tools/plot_validity_summary_2.py, which stays as it is.
import Plots
using CSV

const VALIDITY_STATUSES = (     # (column, label, colour), good first
    (:n_ok, "in frame (ok)", "#2e7d32"),
    (:n_outside_image, "outside the frame", "#9ccc65"),
    (:n_outside_image_circle, "outside the image circle", "#ffb74d"),
    (:n_invalid_distortion, "beyond the lens model", "#ff8a65"),
    (:n_behind_camera, "behind the camera", "#8d6e63"),
    (:n_impossible_tdoa, "impossible delays", "#c62828"),
    (:n_no_direction, "no direction (delays not kept)", "#ad1457"),
    (:n_invalid_reference, "bad reference channel", "#6a1b9a"),
    (:n_nonfinite_tdoa, "no delay", "#424242"),
    (:n_nonfinite, "unknown (nonfinite)", "#9e9e9e"),
    (:n_other, "other", "#bdbdbd"),
)

"""
    plot_validity_summary(csv, png; title="") -> png

Draws the table of `validity_summary_2`: one panel per kind of sound ("all" first) with the share of each status per time
bin as stacked bars, and the number of rows per bin as a black line (right axis).
"""
function plot_validity_summary(csv::AbstractString, png::AbstractString; title::AbstractString="")
    table = CSV.File(csv)
    kinds = sort!(unique(String.(table.kind)); by=k -> (k != "all", k))
    return Plots.with(:gr) do                               # and back to the backend that was set before
        span = isempty(kinds) ? (0.0, 1.0) : Float64.((minimum(table.bin_start_s), maximum(table.bin_end_s)))
        panels = [_validity_panel([row for row in table if string(row.kind) == kind], kind, span,
            kind == last(kinds) ? "time in the overlay video (s)" : "") for kind in kinds]
        isempty(panels) && (panels = [Plots.plot(; framestyle=:box)])
        n = length(panels)
        # the legend is a panel of its own, beside all the others
        seen = [s for s in VALIDITY_STATUSES if hasproperty(table, s[1]) && any(>(0), getproperty(table, s[1]))]
        legend = Plots.plot(; framestyle=:none, legend=:topleft, legendfontsize=8, foreground_color_legend=nothing, grid=false)
        for (_, label, colour) in seen
            Plots.plot!(legend, [NaN], [NaN]; seriestype=:shape, color=colour, linewidth=0, label=label)
        end
        Plots.plot!(legend, [NaN], [NaN]; color=:black, label="rows per bin (right axis)")
        layout = Plots.@layout [Plots.grid(n, 1) a{0.2w}]
        figure = Plots.plot(panels..., legend; layout=layout, size=(1210, 286n + 66), plot_title=title,
            plot_titlefontsize=11, left_margin=8Plots.mm, right_margin=4Plots.mm, bottom_margin=4Plots.mm)
        Plots.savefig(figure, png)
        png
    end
end

function _validity_panel(rows, kind, span, xlabel)
    left = [Float64(r.bin_start_s) for r in rows]; right = [Float64(r.bin_end_s) for r in rows]
    total = [Int(r.n_total) for r in rows]
    panel = Plots.plot(; ylims=(0, 1), ylabel="$kind\nfraction of rows", legend=false, grid=false, framestyle=:box,
        xlims=span, xlabel=xlabel, guidefontsize=9)
    bottom = zeros(length(rows))
    for (column, _, colour) in VALIDITY_STATUSES
        share = [Float64(coalesce(get(r, column, 0), 0)) for r in rows] ./ max.(total, 1)
        any(>(0), share) || continue
        bars = [Plots.Shape([l, r, r, l], [b, b, b + s, b + s]) for (l, r, b, s) in zip(left, right, bottom, share) if s > 0]
        Plots.plot!(panel, bars; color=colour, linewidth=0.5, linecolor=colour, label="")      # a thin edge: no gaps
        bottom .+= share
    end
    Plots.plot!(Plots.twinx(panel), (left .+ right) ./ 2, total; color=:black, linewidth=1, legend=false, grid=false,
        ylabel="rows per bin", guidefontsize=9, xlims=span, xlabel="", xticks=false)
    return panel
end
