# Tests

Run all tests that need no recordings:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'      # Windows: -e "using Pkg; Pkg.test()"
```

More ways to run them, and how to add one: [docs/testing.md](../docs/testing.md).

## Excluded tests

These files stay here but do not run. The first line of such a file is `# test-group: excluded`, and the summary of every
run lists it.

| File | Why |
|---|---|
| `test_synchronization.jl` | It never worked: it calls `find_vid_vs_audio_syncdiff_timesegment`, which the package does not export, with an empty file as video. The function itself is tested in `dolphin_whisper_domain/`. |

Run it anyway: `julia --project=. test/runtests.jl excluded test_synchronization`.
To bring it back, repair it and remove the marker line.

## Good to know

- `dolphin_whisper_domain/` compares nothing with `source_hashes.toml` any more, it only reports which files changed since the
  comparison with the Python port. What the code computes is still checked.
- `calibrate_rig/runtime/test_tutti_equivalence.jl` (only with `data`) compares a real recording with results of 28 November
  2026. Keep that reference: a new one would only confirm what the code does today.
