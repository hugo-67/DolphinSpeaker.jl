# Python for --click-trains: which one is used, what happens when packages are missing, and no Python at all
# (src/python_environment.jl). Uses made-up programs in the place of Python and uv; nothing is installed.
#   julia --project=. --startup-file=no test/test_click_train_python.jl
using Test
include(joinpath(@__DIR__, "..", "src", "python_environment.jl"))
const DIR = mktempdir()

program(path, text) = (mkpath(dirname(path)); write(path, "#!/bin/sh\n" * text); chmod(path, 0o755); path)
message(f) = try f(); "" catch err; sprint(showerror, err) end
const NOWHERE = ("CLICKER_PYTHON" => nothing, "HOME" => joinpath(DIR, "home"))

@testset "Python for the click trains" begin
    root = mkpath(joinpath(DIR, "project")); own = project_python(root)
    withenv(NOWHERE...) do
        @test default_python(root) in (Sys.which("python3"), Sys.which("python"), "python3")
        withenv("CLICKER_PYTHON" => "/my/python") do; @test default_python(root) == "/my/python" end
        withenv("PATH" => joinpath(DIR, "empty")) do; @test default_python(root) == "python3" end
    end
    @test python_lacks(joinpath(DIR, "none")) == "it does not exist"
    real = something(Sys.which("python3"), Sys.which("python"), Some(nothing))
    if real === nothing
        @test_skip "python3 is not installed"
    else
        @test python_lacks(real; packages=("json", "csv")) === nothing
        @test occursin("no_such_package_x", python_lacks(real; packages=("json", "no_such_package_x")))
    end

    if Sys.iswindows()
        @test_skip "the made-up programs are shell scripts"
    else
        ready = "exit 0\n"; not_ready = "echo 'these packages do not load: numba (gone)' >&2; exit 1\n"
        path(bin) = join((bin, dirname(Sys.which("bash")), dirname(Sys.which("sh"))), ':')
        withenv(NOWHERE...) do
            # the packages are missing: uv puts them there, once
            bin = joinpath(DIR, "bin"); program(own, not_ready); calls = joinpath(DIR, "calls")
            program(joinpath(bin, "uv"), "echo \"\$PWD \$*\" >> $calls\nprintf '#!/bin/sh\\nexit 0\\n' > $own\n")
            withenv("PATH" => path(bin)) do
                @test click_train_python(; root) == own && click_train_python(; root) == own
                @test readlines(calls) == ["$(realpath(root)) sync --frozen --inexact"]
                # uv fails: its words are in the message, and what to do
                empty!(PYTHON_CHECKED); program(own, not_ready); program(joinpath(bin, "uv"), "echo 'no network' >&2; exit 2\n")
                text = message(() -> click_train_python(; root))
                @test all(part -> occursin(part, text), ("no network", "numba (gone)", "What to do: run `uv sync --inexact` in $root"))
                # a Python that the user chose is left alone
                other = program(joinpath(DIR, "other", "python"), not_ready); rm(calls)
                program(joinpath(bin, "uv"), "echo called >> $calls\n")
                for text in (message(() -> click_train_python(other; root)), withenv(() -> message(() -> click_train_python(; root)), "CLICKER_PYTHON" => other))
                    @test occursin("install them there", text) && !isfile(calls)
                end
                @test click_train_python(program(other, ready); root) == other
                cd(() -> (@test click_train_python(joinpath("other", "python"); root) == realpath(other)), realpath(DIR))      # used from another folder later
            end
            # no uv
            rm(joinpath(bin, "uv")); program(own, not_ready)
            withenv("PATH" => path(bin)) do
                find_uv() === nothing || return                       # one in /usr/bin
                @test occursin("What to do: install uv", message(() -> click_train_python(; root)))
            end
            # no bash
            withenv("PATH" => joinpath(DIR, "empty")) do
                @test occursin("bash", message(() -> click_train_python(; root)))
            end
        end
        # Windows line ends are taken out, the exit status stays
        noisy = program(joinpath(DIR, "noisy python"), "printf 'work\\r\\nauto\\r\\n'; echo \"\$1\"; exit \$2\n")
        wrapped = python_without_carriage_returns(noisy, DIR)
        @test read(`$wrapped "a b" 0`, String) == "work\nauto\na b\n" && !success(`$wrapped a 3`)
    end
end
