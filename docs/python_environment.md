# Python environment (uv)

**Processing recordings needs no Python**, except for the click trains (`--click-trains`). The calibration app and the tools in `tools/` need it always.

The environment is the folder `.venv/` in this repository. `pyproject.toml` says what is in it, `uv.lock` the exact versions. Set it up, or bring it up to date, in the repository's folder with one command, the same on Linux, Mac and Windows:

```
uv sync --inexact
```

This also downloads the right Python (3.12). `--inexact` keeps packages you added yourself. If uv is missing:

| | |
|---|---|
| Linux, Mac | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `winget install astral-sh.uv` |

For `--click-trains` you can skip this command: the runner does it when packages are missing ([session_runner.md](session_runner.md#click-trains-need-python)).

## Which Python the Julia code uses

| Used for | Python |
|---|---|
| the click trains (`src/python_environment.jl`) | `CLICKER_PYTHON` when set, else `.venv`, else `python3` on the PATH |
| preparing a calibration (`prepare_generic.jl`) | `CLICKER_V2_PYTHON` when set, else `.venv`, else `python3` |
| the older annotation and review steps, diagnostic plots | `CLICKER_PYTHON`, `CLICKER_PLOT_PYTHON`, else `python3` |

For the last row activate the environment before starting Julia, or set both variables:

| | Linux, Mac | Windows (PowerShell) |
|---|---|---|
| activate | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| or set | `export CLICKER_PYTHON="$PWD/.venv/bin/python"` | `$env:CLICKER_PYTHON = "$PWD\.venv\Scripts\python.exe"` |

A Python that you chose with `CLICKER_PYTHON` is never changed. For the click trains it must be 3.11 or newer with numpy, pandas, numba and tabulate.

The click trains are started by a bash script. On Windows this is the bash of Git for Windows (`winget install Git.Git`), not the one of WSL. The Windows parts have not been tried on a Windows computer yet.

## Tests and extras

Tests: `julia --project=. test/runtests.jl python` (see [testing.md](testing.md)).

- `uv sync --extra synth` adds `scaper`, `pyroomacoustics` and `soundfile` for `synth_bioacoustic.py`. It needs the system library `libsox-dev` first (`sudo apt install libsox-dev`).
- cuML (`test_cuml_direct.py`) is not included; it needs the RAPIDS conda channel.

The Julia `CondaPkg.toml` environment (`.CondaPkg/`, used by PythonCall) is separate and unchanged.
