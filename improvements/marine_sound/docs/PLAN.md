# Marine sound: one tool for several species, trained by one command

28 December 2026. Agreed with the owner. Steps 1 to 4 are done, see [PROGRESS.md](PROGRESS.md). The new model is version 4 and the default. Step 5, the manual, is [MANUAL.md](MANUAL.md). What else a new session has to know stands in [HANDOFF.md](../HANDOFF.md). The dugong tool it grows from is described in its [handoff](../../dugong_reviews/20261227_progress_review/HANDOFF.md) and [manual](../../dugong_reviews/20261212_signal_machine/USAGE.md).

## Goal

**One command, run by a person, no LLM in the loop.** It takes recordings, and Raven tables where there are any. It trains the naming step, tests itself on trips it has not heard, and stores the new model only if it is not worse. The first run adds two dolphin species. No new annotation.

## Decided by the owner

| | |
|---|---|
| Folder | `improvements/marine_sound`, self-contained, with [uv](https://docs.astral.sh/uv/) as package manager |
| Old folder | `dugong_reviews/` stays as it is, with versions 1 to 3 and the column `Type` |
| Private and large files | only in `local/`, which git ignores. Copy the whole folder to take everything along |
| Raven tables | the column is `Label`. Marks are read from `Notes`, `Label` or `Types of sound`. `audio_annotatorv2.html` writes `Notes` and stays as it is |
| Types in the first run | `chirp`, `trill`, `humpback dolphin`, `Irrawaddy dolphin`, and `dolphin` when it cannot tell which |
| Other species | later, one by one |
| Speed | **the whole computer by default, on any computer, without crashing it.** How much runs side by side follows from the cores and the memory that are free when the work starts. No limits that only suit one computer or one day. Helpers for this are in `computer.py` |
| Reports | in `docs/PROGRESS.md`. **Stop and report after step 1 and after step 4** |

## Steps

1. **Set up the folder and reproduce version 3. Done.** Report given.
2. **The training data in `local/`. Done.** [copy_old_data.py](../trials/copy_old_data.py) copied what version 3 was taught and tested with to `local/old/`, [old_data_as_sources.py](../trials/old_data_as_sources.py) put it where the training command looks for it.
3. **The training command. Done.** `uv run marine-sound train`, see below. It gives version 3 again, within chance.
4. **Both dolphin species**, then the same with the upper limit at 23 kHz, see [What step 4 showed](#what-step-4-showed). **Done, report given, stored as version 4.** The limit stays at 14 kHz.
5. **The manual**, for a person who has never seen the code: [MANUAL.md](MANUAL.md). **Done**, and followed once in a fresh copy.

## The training command

**[sources.toml](../sources.toml) says what the tool is taught with** and explains its entries. A new place, trip or species is a new entry, not new code. `uv run marine-sound train` then

1. listens to what is new and keeps it in `local/training/NAME`, so recordings are needed only once. It also adds June's known dugong calls to pieces of these recordings (the self-test of the report). So every new place and species gets the check "are dugongs still listed there?" by itself,
2. reads the marks from Raven tables of any kind and prints how it understood every text,
3. teaches a model with everything, and one more without each group of places or dates, side by side on all cores,
4. runs all checks. Every place, trip and date is judged by a model that never heard it. That is no matter of labels: each model carries the fingerprints of the recordings it was taught with,
5. compares each check with the model in use, and stores the new one as `weights/names_vN.npz` only if none is worse by more than chance. From then on it is the default. Nothing is ever replaced. `--trial` never stores.

| File | What is in it |
|---|---|
| `src/marine_sound/sources.py` | the sources file, what is heard, the marks |
| `src/marine_sound/teach.py` | the recipe |
| `src/marine_sound/gate.py` | cuts, the curve for the chance, the checks, the comparison |
| `src/marine_sound/train.py` | the command that joins them, and the store |
| `spread.tsv` | how much each check changes by chance, measured with [spread.py](../trials/spread.py) on the model in use. Measure again when a new one is stored |
| `trials/version3.toml` | the sources of version 3, with which it is taught again as the one to compare with |
| `local/models/names_v4/` | version 4 and its eight test models. The next model is compared with them |

**The recipe is version 3's**, with a second step for any number of species. Without marks of dolphins, and with `DRAWS` at 1, it gives version 3's model bit for bit. New in it:

- Five times as many examples are drawn (`DRAWS`), because with fewer it was luck how a model does where people talk.
- The first step knows families only: neither, dugong, dolphin. The second step (`apart`) says which dolphin. It cannot change what is listed as a dugong.
- Marks of dolphins count, all together as much as their number, but no more than the marked dugong calls. Each is also taught up to a third of an octave higher and lower (`up_and_down`).
- The more the dolphin marks weigh, the more the copies of dugong calls among dolphins, fish and people do, up to twice as much.

**The gate** checks the marked calls found in April and June and how many listed sounds are real, false dugongs at places never heard, added calls among dolphins, fish and people, high runs, faint calls, June's calls added to every place, scrambled sound, and for each species with marks: how many of its whistles are listed as dugongs, under their name, or as another dolphin. A check passes if it is worse than the model in use by at most three times the spread of a difference by chance. One of 700 equally good results fails. For a species that the model in use does not know, at most 5% of its marked whistles may get the name of another dolphin (`CONFUSED` in `gate.py`, set before the first model was taught).

## What the trials showed

**Irrawaddy whistles** (`irrawaddy.py` in the old folder). 392 are marked in two trips, 1.3 hours. The tool hears 91% of them. A model that never heard the trip lists half of them (193) as dugongs: 7 of 73 on 7 July 2023, 186 of 319 on 19 August 2023. Hearing is good, naming fails.

**Species can be told apart** ([species.py](../trials/species.py)). A simple model learned from the marks alone, each trip judged without itself, only sounds that are marked and heard:

| Sounds from | Named correctly |
|---|---:|
| Dugong, April, four groups of dates | 93 to 97% |
| Humpback, seven trips, 2,556 marked whistles without harmonics | 96 to 100% |
| Irrawaddy, 7 July 2023 | 100% |
| Irrawaddy, 19 August 2023 | 60%, 30% called dugong |

It is an easier test than real use. No unmarked sounds took part, and dugongs and dolphins come from different recorders. Leaving out loudness changes nothing. August is weak because only the 48 sounds of July teach the species then.

**The upper limit** ([higher.py](../trials/higher.py)). The sound goes to 24 kHz, but the hearing part looks only at 0.56 to 14 kHz (`BINS` in `sound.py`, chosen for dugongs). Irrawaddy whistles fit in. Of the humpback whistles 14 to 42% fit in whole, and 90 to 100% begin there. The same hearing part, not trained again, with the limit at 23 kHz:

| Humpback recording | Marked whistles heard | Pitch range followed, median | False lines per hour in scrambled sound |
|---|---:|---:|---:|
| 14 May 2024 | 65 → 89% | 36 → 46% | 423 → 1,268 |
| 16 March 2022 | 96 → 96% | 55 → 66% | 83 → 109 |
| 10 February 2023 | 96 → 96% | 63 → 69% | 388 → 743 |

So the limit becomes a setting. Take 23 kHz only if dugongs do not get worse. If the false lines are too many, train the hearing part for the whole band. That needs no annotation and about an hour. All sounds must be heard again then.

**About the marks.** They lie as Raven tables beside the recordings. `Har 1` or `harmonics 2` means that the whistle has so many harmonics. The box is around the whistle itself: its pitch is the same as without that word. (The trial above took them for harmonics and left out a third of the humpback whistles.) The two pinger trips are marked as well, in the column `Note`: 24 May 2024 is a third trip with Irrawaddy dolphins, 20 March 2025 one more with humpback dolphins. `BP`, quacks, barks, clicks and buzzes are not whistles, and the tool cannot hear them. Some marks are on channel 2, while the tool heard channel 1. One humpback trip (9 February 2020) has no whistle marked. One of its recordings is a cut-out of another: leave it out.

## What step 4 showed

Nine recipes were tried at 14 kHz. The numbers are from trips and dates that the models never heard, with the same random draw (seed 0). "In company" means dugong calls that were added among dolphins and fish.

| Recipe | Checks failed, of 42 | Irrawaddy whistles as dugongs | with the right name | False dugongs per hour, places | What was lost |
|---|---:|---:|---:|---:|---|
| Version 3, mean of eight draws | | 39% | | 2.1 | |
| One step for all species, as planned | 8 | 44% | 13% | 1.7 | marked trills in April, faint trills, in company |
| the same, each species at least half as heavy as the dugong calls | not run | 38% | 18% | | |
| the same, as heavy | not run | 39% | 21% | | |
| the same, and whistles higher and lower | 14 | 33% | 28% | 1.0 | trills everywhere |
| the same, with less weight | 12 | 38% | 24% | 1.3 | trills everywhere |
| All dolphins one class | 4 | 37% | | 1.1 | in company |
| the same, and whistles higher and lower | 6 | 32% | | 0.9 | in company |
| One class, twice the weight for calls in company | 2 | 38% | | 1.5 | high runs. More listed as dugongs on Irrawaddy trips |
| **the same, and whistles higher and lower, then a second step for the species** | **0** | **34%** | **17%** | **1.3** | |

- **Splitting the dolphins costs calls at the dugong site. The marks cost calls in company.** So species are told apart in a second step, and calls in company weigh more.
- **The last one passes with seed 0, on which it was chosen, and fails 2 to 4 checks with seeds 1 to 4**, always the marked trills in April (89.9% on average with those seeds, the limit is 90.2%). So it was not stored at first. The owner then decided to take it, as version 4: a little is lost there, more is gained elsewhere. The means of five draws are in `local/models/names_v4/five_draws.txt`.
- **The second step looked easy, but it goes by the company of a whistle, not by the whistle** (found on 29 December, [model_card_company.py](../trials/model_card_company.py)). With the whistle's own measurements shuffled it is still right in 99.5%, with those of its company shuffled in 50%, and a whistle without company is always called Irrawaddy dolphin. A small model with nothing but the whistle itself is right in 93%. Taught with the marks alone, the step is sure and right for 98 to 100% of the marked and heard humpback whistles, trip by trip, and for 97, 99 and 75% of the Irrawaddy ones.
- **Irrawaddy whistle or dugong call is hard.** A specialist taught only for this question, by the marks, recognised 44% of the whistles of 19 August 2023 at the price of 2% of the dugong calls, the main model 32%. Not worth a third step. That trip has 275 of the 367 heard whistles, so its test model learns from 92.

**23 kHz** (`MARINE_SOUND_BINS=480`), the last recipe, with version 3 taught again at the same limit. It passes its 24 checks:

| | Version 3, 14 kHz | Version 3, 23 kHz | New, 14 kHz | New, 23 kHz |
|---|---:|---:|---:|---:|
| Marked humpback whistles with the right name | | | 63% | 80% |
| Irrawaddy whistles as dugongs | 39% | 51% | 34% | 45% |
| Listed as dugongs per hour, Irrawaddy trips | 72 | 92 | 68 | 96 |
| the same, places without dugongs | 2.0 | 1.5 | 1.3 | 1.6 |
| Marked chirps and trills found in April | 92, 92% | 92, 92% | 92, 91% | 92, 91% |

So the limit stays at 14 kHz. The hearing part was not trained again for the higher band, which might change this.

## What must not go wrong

- **Heavier teaching with other places makes the model go by company**, and dugongs calling during a chorus are lost. Only the checks with added calls show it.
- **Never teach with June** (the exam) **or Perlis-Kedah** (nobody knows whether dugongs live there).
- **Unmarked is not "no".** At the dugong site unmarked sounds are partly calls. On a dolphin trip they are partly whistles, but never dugongs.
- **The chance in percent** is fitted to the owner's ratings of dugong calls. Fit it again for a new model. Other types get none.
- **No new annotation and no rating round.**
- **No recording may be missing from the teaching without a word.** A full graphics card no longer costs one: the tool goes on with less at a time, then on the processor. But a file that cannot be read is still only named. The training command has to stop there, or say it in its result.
- **`git clean -x` deletes `local/`.** The owner's verdicts cannot be made again. The old folder keeps the original.
- **Tests that fail on purpose** wrote into the tracked `docs/error.log`. The new tool writes its log into `local/`.
- **Commit by explicit path, never push.** The owner pushes.

## Not now

Species for more dolphins or whales, clicks, barks and buzzes (they need another hearing part), whistles above 24 kHz (the same hearing part at half speed found 87% of marked humpback whistles once), Apple's graphics chips (prepared, never run on a Mac).
