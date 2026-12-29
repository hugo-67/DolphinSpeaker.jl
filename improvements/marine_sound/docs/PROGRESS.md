# Progress

Newest entry first. The steps are those of [PLAN.md](PLAN.md).

## 29 December 2026: what could come next, 21 proposals in order

**[proposals/20261229_next_moves.md](../proposals/20261229_next_moves.md)** explains every idea and ranks them by how promising they are. Twelve were tried in a quick form today, with models that never heard the recordings. Nothing in the tool has changed.

- **Nearly sure, without new recordings:** a stricter list as a fourth setting, telling the tool which animals cannot be there, the name of the dolphin by the whistle itself, and leaving out the tones of the recorder. Together they could become version 5.
- **June's precision will not get better by more teaching with what we have.** Three attempts brought nothing. The mistakes per hour are the same as in April, but there are fewer calls, and a third of the judged sounds were unsure. Two recorders at the next deployment would give the truth that is missing.

**Two corrections.** I had recommended to teach with the April verdicts first. In the real recipe that changes June's precision from 63.8 to 64.4%, so nothing that can be measured. And I had written that sounds which look like calls are partly taught as calls, and that this may keep the precision low. A rejected sound in the list counted as 17% of a call, and setting that to 0 did not help.

## 29 December 2026: the traces of the calls can be exported

**`uv run marine-sound export "RESULTS"`** writes the pitch of every listed call over time (`traces.csv`), and 12 measurements of its shape (`shapes.csv`). `run ... --export` does it right after the run. It needs only the results folder and takes seconds: June's 769 calls in 3 s. How to use it is in the [manual](MANUAL.md#8-export-the-trace-of-every-call).

It works the calls out again from what was heard and compares them with `calls.csv` row by row, so a trace cannot end up with the wrong call. **The measured lengths are about 30 ms too long**, because the windows smear the ends.

## 29 December 2026: a model card for version 4, and a correction

**The card is `docs/MODEL_CARD_v4.md`**, private and not in git, with its figures and sounds in `docs/model_card/`. The scripts `trials/model_card*.py` make all numbers, figures and sounds again. All four versions were run on the same recordings, each with models that never heard them.

**Correction: telling the two dolphins apart is not solved.** I had written that it was easy, 98 to 100% right. That holds for whole trips. But the model goes by what surrounds a whistle: a single whistle is always called Irrawaddy dolphin. The whistle alone would be enough for 93%.

**Also new**

- **At the dugong site itself nothing has improved since version 2**: real calls against other sounds, AUC 0.86 in versions 2, 3 and 4. The progress was made at places without dugongs, from 80 false calls per hour to 1.3.
- **Company also hurts with Irrawaddy whistles.** Judged by the sound alone, a small model recognises 66 instead of 45% of them, at the same price in dugong calls.
- **299 of the 306 "humpback dolphins" of Langkawi 2021 are one level tone at 11.7 kHz**, probably the recorder.
- **Very loud whistles are often not heard.** The hearing part was taught with calls up to 18 dB above the noise. Of the humpback whistles above 24 dB a third is missed, and 94% of the missed loud ones are heard once noise is added. A dugong close to the recorder could be missed in the same way. (I first blamed their steepness. That matters only for faint sounds, and a little for the loudest.)

- **The limit of 14 kHz is a setting and was not learned.** The same hearing part, not taught again, hears artificial sweeps up to 22 kHz on a wider grid, and 60% of the high humpback whistles that are missed now (80% with a second try with more noise). What stands in the way is the naming.

What I would do next is in the [proposals](../proposals/20261229_next_moves.md).

## 29 December 2026: step 5 is done, the manual

**The manual is [MANUAL.md](MANUAL.md)**, for a person who has never seen the code: installing, the first run, what the tables and the report mean, teaching a new trip or species, and what to do when something goes wrong.

It was followed in a fresh copy that holds only what git holds, on Linux, with one recording of the dugong site and one of an Irrawaddy trip. Installing, `check`, `run` with all settings, `report`, `best` and going back to version 3 work as written. Teaching stops with a clear message if the marks in `local/` are missing.

**Not tested: Windows and Mac.** The manual says what the packages allow there, but nobody has run the tool on either.

**The settings with version 4**, June's deployment: `clean` lists 226 dugong calls, `balanced` 718, `complete` 845 (version 3: 218, 730, 863).

## 28 December 2026, night: version 4 is stored and is the default

You said yes, so the model with both dolphins is now `weights/names_v4.npz`, and all commands use it by themselves. It is exactly the model of the report below. Version 3 is still there: add `--names weights/names_v3.npz` to use it.

- **Tests:** all pass (139 rules, 22 for the use of the whole computer, 11 for the training command), and June's deployment gives the same tables and report as with the trial model.
- **One test failed at first, and the mistake was in the test.** It plays the training through in a small made-up world, and compared that with version 4, which was taught with the real recordings. It now always starts from version 3.
- **The limits of the checks were measured again, with version 4** taught eight times. Version 3 cannot name species, so the old limits left no room for chance there: seven models that are as good as version 4 would all have been turned down. With the new limits all seven pass. This has to be done after every new model, half an hour: `uv run trials/spread.py`.

Eight draws instead of five do not change what the report below says about the new recipe. The largest difference is at April's chirps, 91.7 instead of 91.9% (version 3: 92.2%).

**Next is step 5, the manual.**

## 28 December 2026: step 4 is done, a model that knows both dolphins. You decide whether it becomes the default

**The tool can now name humpback and Irrawaddy dolphins. It is good at humpback dolphins. Irrawaddy whistles are still often taken for dugongs, 34% instead of 39%.** The new model is not stored: version 3 stays the default until you decide, see below.

### On trips it never heard

| Marked whistles | Marked | Not heard | Right name | As dugong | Dolphin or dugong? | Heard, not listed |
|---|---:|---:|---:|---:|---:|---:|
| Humpback, eight trips | 6,586 | 2,200 | 4,169 | 14 | 115 | 14 |
| Irrawaddy, 7 July 2023 | 73 | 14 | 47 | 1 | 5 | 6 |
| Irrawaddy, 19 August 2023 | 319 | 25 | 16 | 144 | 65 | 69 |
| Irrawaddy, 24 May 2024, pinger | 61 | 24 | 14 | 8 | 11 | 4 |

The other 74 humpback whistles are listed as "dolphin" (71) or as Irrawaddy dolphins (3). No Irrawaddy whistle is listed as a humpback dolphin.

**Why Irrawaddy is hard:** three of four marked Irrawaddy whistles are from 19 August 2023. When that trip is held out, only 92 whistles are left to learn from, and they are higher (around 6 kHz) than those of August (around 5 kHz, down to 4). There they look like dugong trills. The final model has learned from all three trips, so it should do better on a trip like that of August. That cannot be tested without another trip. **One or two more trips with marked Irrawaddy whistles would help more than any change of the recipe.**

### Compared with version 3

Both recipes were taught several times with other random draws, version 3 eight times, the new one five times. These are the averages:

| | Version 3 | New |
|---|---:|---:|
| False dugongs per hour at places without dugongs | 2.1 | **1.5** |
| Listed as dugongs per hour, humpback trips | 42 | **37** |
| the same, Irrawaddy trips | 72 | 74 |
| Irrawaddy whistles listed as dugongs | 39% | **34%** |
| Added dugong trills found among people | 79% | **85%** |
| Marked chirps found in April | **92.2%** | 91.9% |
| Marked trills found in April | **91.4%** | 90.1% |
| Marked calls found in June: chirps, trills | 93.5%, 96.8% | 93.5%, 96.5% |

### Your decision

The model that the command teaches passes all 42 checks. **But I do not trust that pass enough to store it:** I chose this recipe out of nine with the same random draw, and with four other draws it fails, each time narrowly, always at April's trills. So it really loses a little there, about 3 of 239 marked trills, and gains more than a quarter fewer false dugongs at places without dugongs, and the names of the dolphins.

I would take it. If you want it, too, this stores it as version 4 and makes it the default, in about ten minutes:

```bash
uv run marine-sound train
```

To try it first, without changing the default: `uv run marine-sound run "MY_RECORDINGS" "MY_RESULTS" --names local/models/both_species/names.npz`

### What changed in the recipe

- **Two steps instead of one.** The first step decides between dugong, dolphin and neither. The second one says which dolphin, and cannot change what is listed as a dugong. With everything in one step, dugong calls were lost.
- **Whistles are also taught a little higher and lower.** This is what helped with Irrawaddy dolphins.
- **Dugong calls among dolphins and fish weigh more**, now that the dolphin marks count, too. Otherwise those were lost.

Without marks of dolphins it is still version 3's recipe, bit for bit.

### The upper limit stays at 14 kHz

With 23 kHz, 80% instead of 63% of the marked humpback whistles get the right name, and at the dugong site nothing gets worse. But 45% instead of 34% of the Irrawaddy whistles are taken for dugongs. Version 3's recipe shows the same (51 instead of 39%). For work with humpback dolphins only, 23 kHz would be the better choice.

### Good to know

- **It knows only these two dolphins.** A third species would get one of their names, or "dolphin". So 40 sounds of Langkawi 2021 are now called Irrawaddy dolphins and 306 humpback dolphins, and nobody has checked that.
- **What you marked as "Whistle" at the dugong site** is still listed as dugong calls: 25 of the 28 heard lines, as in version 3. Most are around 2 to 3 kHz.
- **The dugong site hardly changes:** 97% of version 3's dugong calls in April and 98% in June are still there. June has 34 sounds called humpback dolphin, 28 of them on 22 June at 7h.

### Two corrections of my report on step 3

- **The number to beat was not 205 of 453** Irrawaddy whistles. That is the stored version 3. Taught again with today's data its recipe gives about 178 on average, because places are now heard in whole hours. I had written that this changes nothing visible. For Irrawaddy trips it does.
- **The limits of the checks were measured with the old data.** I measured them again, and the reference model was taught again, too, because its sources had one recording twice.

**Next is step 5, the manual**, after your decision.

## 28 December 2026: step 3 is done, one command teaches the tool

**`uv run marine-sound train` listens to new places and trips, teaches a model, tests it, and stores it only if it is as good as the one in use.** No LLM is needed. What it learns from stands in one file, [sources.toml](../sources.toml): a new place, trip or species is a few lines there. It takes about ten minutes on 16 cores, plus the time to listen to what is new.

### Does it give version 3 again?

| | |
|---|---|
| The recipe, from the same numbers | the same model, bit for bit |
| Naming, now for any number of species | the same tables for all 248 recordings of the dugong site |
| The checks, with version 3's own models | the old numbers for all 18 places |
| Version 3 taught again by the command | passes all 33 checks. Of the entries at the dugong site 2.6 to 2.9% are other ones, as when the old code taught it again |
| The whole command in a small made-up world, without private data | 11 of 11 rules, in two minutes |

### How a new model is judged

Every place, trip and date is judged by a model that never heard it. A new model has to be as good as the one in use in every check. How much a check may differ by chance was measured before any new model was taught: version 3 was taught eight times.

The checks are those of the plan, and one more that comes by itself with every new place and species: June's dugong calls are added to its recordings, and the tool has to find them there.

**One limit I had to set myself:** version 3 cannot mix up two dolphins, because it does not know them apart. So of the marked whistles of a new species, at most 5% may get the name of another dolphin.

### What I found

- **Version 3 was a lucky draw.** The recipe picks some examples of voices and fish at random. Where people talk on the boat, that decided a lot: over 30 draws, a model listed 281 to 519 sounds of one trip as dugongs, and version 3 was the lowest of all. It also found the fewest of the dugong calls added there, 45%, while others found up to 72%. So its few false dugongs at places it never heard look better than they are: 1,362 on these recordings, while the recipe gives about 1,570 on average. The command now draws five times as many examples. That halves the luck.
- **There are more dolphin marks than the plan knew.** Both pinger trips are marked, too: 24 May 2024 is a third trip with Irrawaddy dolphins, 20 March 2025 one more with humpback dolphins.
- **"Har 2" in a mark means that the whistle has two harmonics.** I had read it as "this is the second harmonic" and left out a third of the humpback whistles in an earlier trial. The boxes show it: they lie at the same pitch as those without that word. If this is wrong, please tell me.
- **The number to beat in step 4:** on trips it never heard, version 3 lists 205 of 453 marked Irrawaddy whistles as dugongs, and 19 of 6,586 humpback whistles.
- **A higher limit helps with humpback dolphins.** Up to 23 kHz the tool hears 84% of their marked whistles, up to 14 kHz only 67%. For Irrawaddy dolphins it changes nothing. Whether dugongs get worse with it is part of step 4.
- **All places without dugongs were heard again**, by the tool itself. Version 3 had been taught with pieces of ten minutes, while the tool takes an hour. That changes some measurements a little, not the results.

**Next is step 4, both dolphin species.** Everything for it is ready.

## 28 December 2026: step 2 is done, the training data is here

**Teaching again needs no recording and nothing from the old folders any more.** `local/old/` holds 70 MB: what was heard in April, June and 138 other recordings, the calls added for the checks, your marks and your ratings. June is only for the exam. Git ignores the folder. What each file is stands in `local/old/WHAT.md`, and [copy_old_data.py](../trials/copy_old_data.py) made the copies. The originals are where they were.

Two things are different from what you were told:

- **32 MB were left out.** They are not June, as written in the plan before, but April heard by a second hearing part that nothing needs.
- **Four recordings from Perlis-Kedah stayed out on purpose.** They were in an old folder that version 3 did not use either.

**Next is step 3, the training command.**

## 28 December 2026: step 1 is done, the new folder gives version 3's tables

**I had all 248 recordings of the dugong site heard again from the start: every table is the same as version 3's**, 3,737 entries. Only the column is now called `Label`. The folder needs nothing outside of it, uses the whole computer, and takes about half the time.

### Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), nothing else. Open a terminal in this folder:

```bash
uv run marine-sound check
uv run marine-sound run "MY_RECORDINGS" "MY_RESULTS"
uv run marine-sound report "MY_RECORDINGS" "MY_RESULTS"
uv run marine-sound best "MY_RECORDINGS" "MY_RESULTS"
```

The first command also fetches Python and all packages, about 3 GB. That took a little over a minute here. Until step 5 the [old manual](../../dugong_reviews/20261212_signal_machine/USAGE.md) explains the results.

### Compared with the old tool

| What | Result |
|---|---|
| 248 recordings of the dugong site, 205 hours | all tables the same. Of 12,416 heard sounds, 12,413 have the same numbers to the last digit |
| Recordings with 96 kHz and two channels, and with 384 kHz, WAV and FLAC | the same to the last digit |
| `clean`, `complete`, a chance of 70%, another name for the column | the same |
| The page about a deployment with its self-test, the best sounds | the same, pictures and sound included |
| The 82 rules of the old tool | all pass |
| A new computer: only the files that are in git, no old folder, no drive, no network after the installation | works and gives the same tables |

### It uses the whole computer

| Old and new in turns, on this computer while it had other work, too | Old | New |
|---|---:|---:|
| 2.5 hours in four files, with the graphics card | 24 s | 14 s |
| 144 files of one minute | 29 s | 16 s |
| The page about June with its self-test | 64 to 82 s | 35 to 37 s |
| Two busy minutes without a graphics card | 53 to 70 s | 31 s |
| Ten busy minutes without a graphics card | 112 to 140 s | 75 to 84 s |
| 55 busy seconds on four threads, as on a small laptop | 34 s | 26 s |
| Memory of the graphics card for a recording of 50 minutes | 6.9 GB | 4.2 GB |

- **Nothing waits.** While the network hears one recording, all cores read the next ones. Without a graphics card, every core hears its own ten seconds.
- **It takes what is free, and not more.** How much runs side by side follows from the cores and the memory that are free when the work starts. It also respects a limit that was set from outside, as for your long runs.
- **A full graphics card no longer costs a recording.** The tool goes on with less at a time, and if there is no room at all, on the processor. With 3.5 GB of graphics memory three recordings gave the same tables, with 1.8 GB one of their 137 entries was another one.
- **There is nothing to set.** `--batch` is gone, and `--minutes` is only there for trials.

[whole_computer.py](../tests/whole_computer.py) checks all of this, also with a card that fills up on the way.

### Different from the old tool

- The Raven tables have the column `Label`. `--label-column` still changes it.
- Errors go into `local/error.log`, not into the repository's log.
- Versions 1 and 2 stayed in the old folder, and so did the listening test, because you want no more rating rounds. The old `test` and `count` also work on the new results.
- The weights are the same files, so they add nothing to the size of the repository.

### Found on the way

- **Three sounds have other late digits.** All three are cut off by the end of their recording. There the old tool read a few numbers beyond the end of its data. The new numbers are right, and no table changes.
- **A nearly full graphics card can change late digits**, in the old tool as in the new one. In my tests no table changed.
- **uv brings its own Python.** Otherwise an active conda environment would have got in the way.
- By the list of packages it can also be installed on Windows and on Macs with Apple chips, not on Macs with Intel processors. I could only try Linux. On Windows it would use the processor, not the graphics card.
