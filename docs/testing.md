# Testing

One runner, `test/runtests.jl`, runs all tests. It needs Julia 1.12 and ffmpeg. The Python tests also need
`uv sync` ([python_environment.md](python_environment.md)). Without it they are skipped.

## Run

All tests that need no recordings:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

On Windows (PowerShell or cmd) use double quotes: `-e "using Pkg; Pkg.test()"`.

`Pkg.test()` first builds a fresh environment. That takes about 2 minutes and may need the network. To skip
this, call the runner itself. It is also the easy way to pass words, because it needs no quoting. It is the
same on Linux, Mac and Windows:

```sh
julia --project=. test/runtests.jl                 # the same tests
julia --project=. test/runtests.jl runner sync     # files with "runner" or "sync" in their path
julia --project=. test/runtests.jl data            # plus the tests on local recordings
julia --project=. test/runtests.jl python          # only the Python tests
julia --project=. test/test_tdoa.jl                # one Julia file, alone
```

With `Pkg.test` the words go in `test_args`:

```sh
julia --project=. -e 'using Pkg; Pkg.test(test_args=["data"])'
```

```powershell
julia --project=. -e 'using Pkg; Pkg.test(test_args=[\"data\"])'    # Windows PowerShell 5
```

One Python file, alone: `.venv/bin/python -I -m pytest test/clicker_calibration/test_job_launcher.py`
(Windows: `.venv\Scripts\python.exe`).

## What you see

Each file runs in its own process. Several run at once. One line is printed per finished file. A failing
file also prints its output. The other files still run. A summary ends the run. The exit status is 1 when a
file failed. The logs of all files stay in the temporary folder named at the start.

A full run takes about 15 to 20 minutes on a 32-thread computer. With `data` it takes about 25 and needs about
13 GB for its largest file.

| Variable | Meaning |
|---|---|
| `DOLPHIN_TEST_JOBS` | most files at once (default: a quarter of the threads, at most 8) |
| `DOLPHIN_TEST_MEMORY_GB` | memory the run may plan with (default: 80 % of the free memory) |
| `DOLPHIN_DATA_ROOT` | folder with `calf/` and `marecet/` (default `/media/spin/anas2/data`) |
| `CALF_ROOT` | the calf data alone |
| `DOLPHIN_TEST_OUTPUT` | keep large test output here, not in a temporary folder |
| `DOLPHIN_TEST_PYTHON` | another Python for the Python tests |
| `CLICKER_DATA_HEAVY=1` | also the real folder sync (about 13 minutes) |
| `CALIBRATE_RIG_E2E=<folder>` | also the slow synthetic end-to-end test |

On Linux, the data folder can be made read-only for a run:

```sh
bwrap --dev-bind / / --ro-bind /media/spin /media/spin julia --project=. test/runtests.jl data
```

## Add a test

1. Make `test/test_<topic>.jl` (or in a topic folder). The runner finds it by its name.
2. Start with `using Test`. Put every check in a `@testset`.
3. It must also run alone. Include what it needs itself.
4. Write only to temporary folders (`mktempdir()`).
5. Use no fixed paths of your computer. For recordings, `include` `test/helpers.jl` and use `calf_root()`,
   `data_root()` and `have_data(path)`. Skip with `@test_skip` when the data is missing.
6. If needed, add comment lines near the top:

```julia
# test-group: data     needs recordings or outputs of real runs; runs only with "data"
# test-group: excluded known not to work; runs only with "excluded"; add the reason to test/README.md
# test-memory: 8       GB of memory it may use (default 3)
# test-threads: 1      number of Julia threads it must have
# test-minutes: 8      a slow file; started first
```

A package used by a test must be in `[deps]` or `[extras]` of `Project.toml`, or be part of Julia.

## Known limits

- `test/test_synchronization.jl` is excluded, see `test/README.md`.
- Some tests expect `/usr/bin/ffmpeg`, so they work on Linux only.
