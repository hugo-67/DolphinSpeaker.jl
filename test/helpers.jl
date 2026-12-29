# Shared by the test files that read recordings. No fixed paths in the test files: they ask here.
#   DOLPHIN_DATA_ROOT  folder with the data folders (calf/, marecet/)
#   CALF_ROOT          the calf data alone, if it lies elsewhere
#   DOLPHIN_TEST_DATA  "0" (set by runtests.jl without "data"): leave recordings alone

data_root() = get(ENV, "DOLPHIN_DATA_ROOT", "/media/spin/anas2/data")
calf_root() = get(ENV, "CALF_ROOT", joinpath(data_root(), "calf"))

"True when tests may read recordings and all of `paths` exist; else says why not."
function have_data(paths...)
    if get(ENV, "DOLPHIN_TEST_DATA", "1") == "0"
        @info "SKIPPED: needs recordings; run with \"data\"" paths
        return false
    end
    absent = filter(!ispath, collect(paths))
    isempty(absent) && return true
    @info "SKIPPED: data missing; set DOLPHIN_DATA_ROOT or CALF_ROOT" absent
    false
end
