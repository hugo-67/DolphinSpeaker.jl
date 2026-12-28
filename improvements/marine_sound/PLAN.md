# Marine sound: one tool for several species, trained by one command

28 December 2026. Agreed with Abel. Steps 1 and 2 are done, see [PROGRESS.md](PROGRESS.md). Step 3 is next. This file is all that is needed to go on. The dugong tool it grows from is described in its [handoff](../dugong_reviews/20261227_progress_review/HANDOFF.md) and [manual](../dugong_reviews/20261212_signal_machine/USAGE.md).

## Goal

**One command, run by a person, no LLM in the loop.** It takes recordings, and Raven tables where there are any. It trains the naming step, tests itself on trips it has not heard, and stores the new model only if it is not worse. The first run adds two dolphin species. No new annotation.

## Decided by Abel

| | |
|---|---|
| Folder | `improvements/marine_sound`, self-contained, with [uv](https://docs.astral.sh/uv/) as package manager |
| Old folder | `dugong_reviews/` stays as it is, with versions 1 to 3 and the column `Type` |
| Private and large files | only in `local/`, which git ignores. Copy the whole folder to take everything along |
| Raven tables | the column is `Label`. Marks are read from `Notes`, `Label` or `Types of sound`. `audio_annotatorv2.html` writes `Notes` and stays as it is |
| Types in the first run | `chirp`, `trill`, `humpback dolphin`, `Irrawaddy dolphin`, and `dolphin` when it cannot tell which |
| Other species | later, one by one |
| Speed | **the whole computer by default, on any computer, without crashing it.** How much runs side by side follows from the cores and the memory that are free when the work starts. No limits that only suit one computer or one day. Helpers for this are in `computer.py` |
| Reports | in `PROGRESS.md` here. **Stop and report after step 1 and after step 4** |

## Steps

1. **Set up the folder and reproduce version 3. Done.** Copy only the code and weights that are needed. `pyproject.toml`, `uv.lock`, pinned at first to the versions in use now (Python 3.12, torch 2.11.0, numpy 2.3.5, scipy 1.18.1, numba 0.65.0, scikit-learn 1.9.1). `uv run` must give version 3's tables on the same recordings, and work in a copy of the folder with the old folder and the drive hidden. **Report.**
2. **The training data in `local/`. Done.** [copy_old_data.py](trials/copy_old_data.py) copies it to `local/old/` (about 70 MB) and lists it in `local/old/WHAT.md`: what was heard in April, in June (only for the exam) and in the 138 other recordings, the added calls, marks and ratings. No sound. So teaching again needs no recording. Nothing from Perlis-Kedah is in it.
3. **The training command.** A sources file, marks from any Raven table, the recipe, held-out tests, the gate. First test: version 3 again from a sources file, as close as the last rebuild came.
4. **Both dolphin species.** Then the same with the upper limit at 23 kHz, see below. **Report.**
5. **The manual**, for a person who has never seen the code.

## Notes for step 3

- **Read what the tool itself keeps.** `local/old/tool/` (April and June) and `local/old/other_places/` have the format of `RESULTS/heard`, and so will every new source. The old `local/old/april/table.pkl` is needed only once: the ratings name a sound by its row there. Turn them into a plain table first: recording, start, end, verdict, weight.
- **The recipe** is in the old `scripts/recipe.py` (`VERSION3`). Who is held out stands in `scripts/teach.py` (`GROUPS`, `NO_TRIPS`, `everywhere`).
- **A new model also needs** new cuts, a new curve for the chance (`scripts/versions.py make`) and a new `compared.json` for the report (`scripts/compared.py`).
- **Order:** version 3 again, compared with `tests/compare.py`. Then the limits of the gate. Only then new classes.
- **All cores:** the models for the held-out tests can be taught side by side.

## The sources file

| Entry | Example |
|---|---|
| `recordings` | a folder |
| `species` | what lives there and is marked. A new species is a new entry, not new code |
| `group` | sources of the same trip or days are held out together |
| `marks`, `column`, `labels` | Raven tables, and which text means which class |
| `unmarked` | what the other sounds may be: `unknown`, or `not dugong` where none live |

**Every species needs at least two groups.** With one, the command says "not tested" instead of a number.

In the old scripts, folders and groups stand in `more_places.py` and `teach.py`, April's marks in `common.py` and `data.py`. In the code here, `name.chances` can hold more classes. `name.who`, `calls`, `whole` and `remarks` in `find.py`, `report.whistled` and `selftest.judge` assume three: neither, dugong, dolphin.

## What the trials showed

**Irrawaddy whistles** (`irrawaddy.py` in the old folder). 392 are marked in two trips, 1.3 hours. The tool hears 91% of them. A model that never heard the trip lists half of them (193) as dugongs: 7 of 73 on 7 July 2023, 186 of 319 on 19 August 2023. Hearing is good, naming fails.

**Species can be told apart** ([species.py](trials/species.py)). A simple model learned from the marks alone, each trip judged without itself, only sounds that are marked and heard:

| Sounds from | Named correctly |
|---|---:|
| Dugong, April, four groups of dates | 93 to 97% |
| Humpback, seven trips, 2,556 marked whistles without harmonics | 96 to 100% |
| Irrawaddy, 7 July 2023 | 100% |
| Irrawaddy, 19 August 2023 | 60%, 30% called dugong |

It is an easier test than real use. No unmarked sounds took part, and dugongs and dolphins come from different recorders. Leaving out loudness changes nothing. August is weak because only the 48 sounds of July teach the species then.

**The upper limit** ([higher.py](trials/higher.py)). The sound goes to 24 kHz, but the hearing part looks only at 0.56 to 14 kHz (`BINS` in `sound.py`, chosen for dugongs). Irrawaddy whistles fit in. Of the humpback whistles 14 to 42% fit in whole, and 90 to 100% begin there. The same hearing part, not trained again, with the limit at 23 kHz:

| Humpback recording | Marked whistles heard | Pitch range followed, median | False lines per hour in scrambled sound |
|---|---:|---:|---:|
| 14 May 2024 | 65 → 89% | 36 → 46% | 423 → 1,268 |
| 16 March 2022 | 96 → 96% | 55 → 66% | 83 → 109 |
| 10 February 2023 | 96 → 96% | 63 → 69% | 388 → 743 |

So the limit becomes a setting. Take 23 kHz only if dugongs do not get worse. If the false lines are too many, train the hearing part for the whole band. That needs no annotation and about an hour. All sounds must be heard again then.

**About the marks.** They lie as Raven tables beside the recordings. `Har 1`, `harmonics 2` are harmonics. `BP`, quacks, barks, clicks and buzzes are not whistles, and the tool cannot hear them. Some marks are on channel 2, while the tool heard channel 1. One humpback trip (9 February 2020) has no whistle marked. One of its recordings is a cut-out of another: leave it out.

## The gate

Not worse in any check of the old `scorecard.py`: April and June marks found, false dugongs at places never heard, calls added among dolphins, fish and people, high runs, faint calls, scrambled sound. **Fix the limits before the first new model is trained.** Teaching version 3 again from slightly rounded numbers gives the size of chance: up to 2 marks, 3% more false dugongs in all, up to about 7% in a single group of places, 1 to 6% of the entries different. That is no difference.

For the species, by models that never heard the trip: fewer than 193 of 392 Irrawaddy whistles listed as dugongs, humpback whistles not called dugong or Irrawaddy more often than now, and dugong calls added among either species still listed. For Irrawaddy that last check has to be made. A store never replaces an existing file.

## What must not go wrong

- **Heavier teaching with other places makes the model go by company**, and dugongs calling during a chorus are lost. Only the checks with added calls show it.
- **Never teach with June** (the exam) **or Perlis-Kedah** (nobody knows whether dugongs live there).
- **Unmarked is not "no".** At the dugong site unmarked sounds are partly calls. On a dolphin trip they are partly whistles, but never dugongs.
- **The chance in percent** is fitted to Abel's ratings of dugong calls. Fit it again for a new model. Other types get none.
- **No new annotation and no rating round.**
- **No recording may be missing from the teaching without a word.** A full graphics card no longer costs one: the tool goes on with less at a time, then on the processor. But a file that cannot be read is still only named. The training command has to stop there, or say it in its result.
- **`git clean -x` deletes `local/`.** Abel's verdicts cannot be made again. The old folder keeps the original.
- **Tests that fail on purpose** wrote into the tracked `docs/error.log`. The new tool writes its log into `local/`.
- **Commit by explicit path, never push.** Abel pushes.

## Not now

Species for more dolphins or whales, clicks, barks and buzzes (they need another hearing part), whistles above 24 kHz (the same hearing part at half speed found 87% of marked humpback whistles once), Apple's graphics chips (prepared, never run on a Mac).
