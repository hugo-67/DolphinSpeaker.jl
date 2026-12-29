# marine-sound

Finds dugong calls and dolphin whistles in underwater recordings, and writes tables that open in Raven Pro. It lists dugong chirps and trills, and names two dolphins: humpback dolphin and Irrawaddy dolphin.

## Quickstart

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It fetches Python and everything else by itself.
2. Open a terminal in this folder and test the installation. The first time this downloads up to 3 GB.

   ```
   uv run marine-sound check
   ```

3. Find the calls in your recordings (`.wav` or `.flac`, subfolders included). Your recordings are never changed. Keep the results folder outside the recordings folder.

   ```
   uv run marine-sound run "PATH/TO/RECORDINGS" "PATH/TO/RESULTS"
   ```

4. Make a page that answers: were there dugongs, would they have been heard, what else is there?

   ```
   uv run marine-sound report "PATH/TO/RECORDINGS" "PATH/TO/RESULTS"
   ```

| In the results folder | |
|---|---|
| `report.html` | the page, open it with your web browser |
| `summary.csv` | one line per recording |
| `calls.csv` | every listed sound |
| `....Table.1.selections.txt` | Raven table, one per recording |

## More commands

| | |
|---|---|
| Fewer mistakes, or fewer missed calls | add `--setting clean` or `--setting complete` to `run` |
| The most dugong-like sounds in one file, for a quick listen | `uv run marine-sound best "RECORDINGS" "RESULTS"` |
| The pitch of every call over time, and measurements of its shape, as tables for R or Excel | add `--export` to `run`, or afterwards `uv run marine-sound export "RESULTS"`, see the [manual](docs/MANUAL.md#8-export-the-trace-of-every-call) |
| Teach it a new trip or species. Needs the private folder `local/` | `uv run marine-sound train --trial`, see the [manual](docs/MANUAL.md#9-teaching-a-new-place-trip-or-species) |

## Before you trust a result

- Look at the spectrograms. About a third of the listed dugong calls in the test month were not real.
- **Irrawaddy whistles are often taken for dugongs**, about one in three.
- It knows only these two dolphins, and does not find clicks, barks or buzzes.
- Tested on Linux. Windows and Macs with an Apple chip should work but were never tried. Macs with Intel processors cannot be used.
- Never run `git clean -x` here. It deletes `local/`, which cannot be made again completely.

## Documents

| | |
|---|---|
| [docs/MANUAL.md](docs/MANUAL.md) | everything in detail: installing, results, settings, teaching, error messages |
| [docs/PROGRESS.md](docs/PROGRESS.md) | what was done and found, newest first |
| [docs/PLAN.md](docs/PLAN.md) | decisions, how the training works, what the trials showed |
| [proposals](proposals/20261229_next_moves.md) | what could come next, in order |
| [HANDOFF.md](HANDOFF.md) | for whoever goes on with the development |
| [sources.toml](sources.toml) | what the tool is taught with |
