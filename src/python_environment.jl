# The Python and the bash that --click-trains needs; nothing else in a normal run does. See docs/python_environment.md.
# Base only.

const PYTHON_PACKAGES = ("numpy", "pandas", "numba", "tabulate")          # of src/python/clicktrain
const PYTHON_PROJECT = normpath(joinpath(@__DIR__, ".."))     # the folder with pyproject.toml and uv.lock
const PYTHON_CHECKED = Set{String}()                          # found to be complete in this Julia

"Where uv puts the project's own Python; the file may not exist."
project_python(root=PYTHON_PROJECT) =
    joinpath(root, ".venv", (Sys.iswindows() ? ("Scripts", "python.exe") : ("bin", "python"))...)

"The Python to use: `CLICKER_PYTHON`, else the project's own, else the one on the PATH."
function default_python(root=PYTHON_PROJECT)
    chosen = get(ENV, "CLICKER_PYTHON", "")
    isempty(chosen) || return chosen
    isfile(project_python(root)) && return project_python(root)
    return something(Sys.which("python3"), Sys.which("python"), "python3")
end

"What stops this Python from being used, in words, or `nothing`."
function python_lacks(python; packages=PYTHON_PACKAGES)
    Sys.which(python) === nothing && return "it does not exist"
    code = """
        import importlib, sys
        if sys.version_info < (3, 11):
            sys.exit("it is version %d.%d, at least 3.11 is needed" % sys.version_info[:2])
        bad = []
        for name in sys.argv[1:]:
            try:
                importlib.import_module(name)
            except Exception as problem:
                bad.append("%s (%s)" % (name, problem))
        if bad:
            sys.exit("these packages do not load: " + ", ".join(bad))
        """
    said = IOBuffer()
    ok = success(pipeline(ignorestatus(`$python -I -c $code $(collect(String, packages))`); stdin=devnull, stdout=devnull, stderr=said))
    ok && return nothing
    text = strip(String(take!(said)))
    return isempty(text) ? "it does not start" : String(last(split(text, '\n')))
end

"uv, also where its installer puts it when that folder is not on the PATH (e.g. in a service)."
function find_uv()
    own = joinpath(homedir(), ".local", "bin", Sys.iswindows() ? "uv.exe" : "uv")
    return something(Sys.which("uv"), Sys.which(own), Some(nothing))
end

"Installs the packages of uv.lock into the project's `.venv`, removes nothing. Returns what went wrong, or `nothing`."
function install_python_packages(root=PYTHON_PROJECT)
    uv = find_uv()
    uv === nothing && return "uv, which installs them, is missing"
    said = IOBuffer()
    ok = success(pipeline(ignorestatus(Cmd(`$uv sync --frozen --inexact`; dir=root)); stdin=devnull, stdout=said, stderr=said))
    ok && return nothing
    return "`uv sync --frozen --inexact` failed: " * join(last(split(strip(String(take!(said))), '\n'), 5), "\n")
end

"""
    find_bash() -> path or nothing

On Windows the bash of Git for Windows; never the one in System32, which starts a Linux (WSL) that sees other paths.
"""
function find_bash()
    Sys.iswindows() || return Sys.which("bash")
    git = Sys.which("git")
    places = [get(ENV, "ProgramFiles", ""), joinpath(get(ENV, "LOCALAPPDATA", ""), "Programs")]
    folders = [joinpath.(filter(!isempty, places), "Git"); git === nothing ? String[] : [dirname(dirname(git)), dirname(dirname(dirname(git)))]]
    paths = joinpath.(folders, "bin", "bash.exe")
    k = findfirst(isfile, paths)
    return k === nothing ? nothing : paths[k]
end

"""
    click_train_python(python=nothing) -> path

The Python for the click trains, checked: version, packages, and the bash that starts them. When packages are missing in the
project's own Python they are installed (docs/python_environment.md); a Python that the user chose is left alone. An error
says what is missing and what to do.
"""
function click_train_python(python=nothing; root=PYTHON_PROJECT)
    find_bash() === nothing && error("The click trains need the program bash. What to do: " *
        (Sys.iswindows() ? "install Git for Windows (winget install Git.Git)." : "install bash."))
    exe = String(something(python, default_python(root)))
    isempty(dirname(exe)) || (exe = abspath(exe))              # the scripts start in another folder
    exe in PYTHON_CHECKED && return exe
    ours = python === nothing && isempty(get(ENV, "CLICKER_PYTHON", "")) || abspath(exe) == abspath(project_python(root))
    lacks = python_lacks(exe); failed = nothing
    if lacks !== nothing && ours
        @info "Python for the click trains is not ready ($exe: $lacks). Installing the project's Python packages with uv"
        failed = install_python_packages(root)
        failed === nothing && (exe = project_python(root); lacks = python_lacks(exe))
    end
    if lacks !== nothing
        todo = !ours ? "install them there, or do not set CLICKER_PYTHON (or clicktrain_python)" :
            find_uv() === nothing ? "install uv (docs/python_environment.md), then start the run again" :
            "run `uv sync --inexact` in $root and read what it says"
        error("The click trains need Python 3.11 or newer with $(join(PYTHON_PACKAGES, ", ", " and ")). $exe: $lacks." *
            (failed === nothing ? "" : " " * failed * ".") * " What to do: $todo.")
    end
    push!(PYTHON_CHECKED, exe)
    return exe
end

"""
For Windows: a small bash script that runs `python` and takes the carriage returns out of what it prints. Windows Python ends
its lines with them, and run_pipeline.sh would read them as part of a folder name or a setting.
"""
function python_without_carriage_returns(python, folder)
    path = joinpath(folder, "python.sh")
    write(path, "#!/usr/bin/env bash\nset -o pipefail\n\"$(replace(python, '\\' => '/'))\" \"\$@\" | tr -d '\\r'\n")
    chmod(path, 0o755)
    return replace(path, '\\' => '/')
end
