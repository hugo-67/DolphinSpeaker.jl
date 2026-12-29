# Handoff: where marine sound stands

State on 29 December 2026, about 10:30. Read [PLAN.md](docs/PLAN.md) first (decisions, steps, how the training command works, what step 4 showed), then [PROGRESS.md](docs/PROGRESS.md) (what was reported to the owner). This file holds the rest.

**Steps 1 to 5 are done and reported. Version 4, with both dolphins, is stored and is the default** (the owner's decision). No job is running. Everything is committed, nothing is pushed.

## What to do next

All five steps are done. The manual is [MANUAL.md](docs/MANUAL.md), its short form [README.md](README.md): keep both right when a command, a column or a message changes. After a new model is stored, run `trials/spread.py`, and change the numbers in section 1 of the manual and in the README.

**What could come next** is in [proposals/20261229_next_moves.md](proposals/20261229_next_moves.md): 21 ideas in order, thirteen of them tried, most in a quick form ([scripts](trials/next_moves)). Nothing is started, the owner decides. The model card is `docs/MODEL_CARD_v4.md`, private and only on the owner's computer.

**Three traps found on the way.** A judge that knows only the sound itself must not decide dugong or dolphin alone: false dugongs elsewhere rise from 1.5 to 11 to 98 per hour. June's exam has 44 verdicts, so a gain of less than about 10 points can hardly be shown. And areas under the curve of several held-out models must be taken within each group of dates, because pooling their scores makes every trained model look worse.

**The model card** is made again by `uv run trials/model_card_all.py`: all numbers, figures and sounds, byte for byte the same (tried on 29 December 2026). Its text is written by hand.

## Waiting for the owner

- **Shall version 5 be built from proposals 1, 2, 3 and 7?** Asked on 29 December, not answered yet. Do not start without a yes.
- **Two recorders at the next deployment (no. 4)**, because it depends on the next trip.
- How many whistles of a known species may get another name when a third species is taught (`CONFUSED`, 5% for a new one).
- What the owner makes of Perlis-Kedah, and of the high chirps of 13 April at 17h and 20h: dugongs or dolphins?
- Pushing. Only the owner pushes.

**The vision transformer is tried: not much better than version 4** (no. 13 of the proposals, and [research/20261229_vit](research/20261229_vit/HANDOFF.md)). Its [four ideas](research/20261229_vit/IDEAS.md) are not started, the owner decides. The files there belong to another session (`dugong_vit`).

## If version 5 is wanted: what to know before writing code

Version 4 stays the default until a new model passes all checks. Take three or more draws and compare the means. Also lay the dugong calls into the water of other places and see how many are still recognised (version 4: 96%): `moved` in `research/20261229_vit/crops.py`, `new_water` in `evaluate.py` there. The checks of the training command do not have this yet.

- **No. 1, the stricter setting.** Score -2 of version 4 is a chance of 58%, and 20.8 heard lines per hour in April. So `lines_per_hour` would get a fourth number, 21. **Add it at the end:** the code takes cuts by their place (`cuts[1]` is the default in `gate.py`, `cuts[:2]` are strict and default in `report.py`), `sources.py` wants as many numbers as `find.SETTINGS`, `trials/version3.toml` has three, and stored models have three cuts. Old models need a way out, for example the cut for a chance of 58%. `export.py` tries the settings by name.
- **No. 2, animals that cannot be there.** Set their columns of `p` to 0, divide by the sum, and take the score from the new `p[:, 1]`, as in `trials/next_moves/possible.py`. The best place is `find.whole`, before `N.who`. `report` and `export` have to do the same, and the tables have to say it.
- **No. 3, the species by the whistle itself.** Only `teach.apart` changes: teach it with `teach.own(x)` (34 measurements: the 32 of `describe` and the 2 of `beside`), and use the same columns in `name.chances`. The whistles moved up and down should go in, too. The trial (`own_judge.py`) used three seeds of one forest each, and gave every species the same weight. It cannot change a dugong number. **On whole trips the names get no better,** so the gate needs a new check: whistles judged as if alone (`find.alone`).
- **No. 7, tones of the recorder.** A level line (less than 150 Hz high) with at least 20 level lines within 60 Hz in the same folder of recordings, and five times as many as around (`tones.py`). It needs all recordings of a deployment, but `find.find` works on one after the other. So it is a second pass at the end of `run`.
- **No. 17, April's verdicts,** can go along: `verdicts_recipe.py` shows the change in `teach.py`.
- Afterwards: `trials/spread.py`, the numbers in the manual (section 1) and the README, a new model card (`VERSIONS` in `trials/model_card.py`), and a word in PROGRESS.md.

## Things learned while computing

- **Stopping a trial leaves its helpers behind.** `pkill` on the main program does not stop the processes that it started. They slowed everything down for a quarter of an hour once. Look with `ps` for `multiprocessing` in this folder, and stop only your own.
- Set `OMP_NUM_THREADS=2` for trials that teach small trees side by side, otherwise they fight for the cores.
- Reading single pieces of many recordings from the drive is slow (443 pieces: 7 minutes), more so if another session reads as well.
- `local/card/predictions.pkl` holds what versions 1 to 4 make of every recording, always by a model that never heard it. Most questions can be answered from it in seconds.
- **Check an explanation by a trial before writing it down.** Four of mine were wrong at first: steepness (it was loudness), "the species is easy" (it was the company), look-alikes taught as calls, and the verdicts of April as the best next step.

## What is in `local/` (ignored by git, never use `git clean -x`)

| Folder | What | Can it be made again? |
|---|---|---|
| `old/` | step 2: data of the old folders, with `WHAT.md` | no: the owner's June answers. The original is in the old folder |
| `marks/`, `ratings/`, `checks/` | what [old_data_as_sources.py](trials/old_data_as_sources.py) made of it: Raven tables of all sources, his ratings as plain tables, added calls | yes, seconds, with the drive |
| `training/NAME/heard/`, `selftest.npz` | what the tool heard in each source, and June's calls added to it | yes, about an hour with the drive |
| `training_480/` | the same with the upper limit at 23 kHz | yes, the same |
| `models/names_v4/` | **the model in use** and its 8 test models. The training command compares with them. `five_draws.txt`: the means of five draws against version 3 | yes, the command does it if they are missing |
| `models/names_v4_again_1/` to `_7/` | the same recipe with other random draws, for `spread.tsv` | yes, `trials/spread.py` |
| `models/names_v3/` | version 3 taught again with `trials/version3.toml`, and its 8 test models | yes, ten minutes |
| `card/` | predictions of all versions, and all numbers of the model card | yes, `trials/model_card_all.py`, 15 to 25 minutes |
| `models_480/` | version 3 and the new recipe with the upper limit at 23 kHz | yes, half an hour |

## Known, but not in the plan

**The naming step works on any number of species.** `name.who` gives words instead of numbers: `neither`, `dugong`, an animal, a family, or `dolphin or dugong?`. A model without the entry `species` is version 3's kind: neither, dugong, dolphin. Version 3's tables stayed the same for all 248 recordings, its report page too, apart from the sentence about Irrawaddy dolphins.

**The recipe is exact.** Without marks of dolphins, with `DRAWS = 1`, seed 0 and the inputs of the old folder it gives the old code's models bit for bit (tried with the final one, and one without a group of places). The number of threads does not matter. One model takes 5 to 9 minutes on one core, depending on what else the computer does. More threads per model hardly help, so the command teaches the models side by side.

**The checks are exact, too.** With the original models of version 3 (old folder, `artifacts/taught/names_version3_*.npz`) `gate.card` gives the old numbers for all 18 places.

**Fingerprints.** Each model lists what it was taught with (`heard`): a hash of the source's name, the path in its folder and the length in seconds. A recording may be heard anew, but a source that gets another name counts as new. `gate.judge` takes the first model that does not have the fingerprint, the final one first.

**Luck in version 3's recipe.** Which voices and fish are drawn as examples decides how a model does where people talk. Over 30 draws, the model without the pinger trip of 24 May 2024 listed 281 to 519 of its sounds as dugongs and 45 to 72% of the dugong calls added there. The original version 3 was the lowest of all, 281 and 45%. So its false dugongs at places never heard (1,362 at the default setting, on today's recordings) are not what the recipe gives on average (about 1,570). It was not the inputs, their order, or the groups: all were tried crosswise. With `DRAWS = 5` the spread is half as large at the same average, for 50% more time.

**Pieces of ten minutes or an hour.** What is measured beside a line (`comb`, `beside`) differs by up to 0.2 dB between them, because the noise level is taken from the piece. Version 3 was taught with places heard in pieces of ten minutes, the tool takes an hour. On most checks this changed nothing. **On trips with Irrawaddy dolphins it did**: version 3's recipe lists 72 instead of 87 dugongs per hour there and takes 39 instead of 44% of the marked whistles for dugongs. Now everything is heard by the tool itself, and `spread.tsv` was measured again with it. If the way of hearing changes, or the sources of the reference, run `trials/spread.py` again before judging any model. The same after a new model was stored: measured with version 3, the limits had turned down seven of seven models that are as good as version 4, because version 3 has no names of species.

**A third species may fail at "listed as another dolphin".** Version 4 calls 0.05% of the humpback whistles Irrawaddy dolphins, always about the same, so the limit is close to that. A new species that takes a few more whistles would not pass, although `CONFUSED` allows a new species 5%. Decide with the owner what is acceptable before teaching it, not after.

**One draw is not enough to judge a recipe.** The recipe of step 4 was chosen with seed 0 and passes with it, but fails narrowly with seeds 1 to 4. To compare recipes, teach several seeds (`teach.with_tests(recordings, seeds)`) and compare the means with `spread.tsv`.

**The cuts** come from April's list: 10, 28 and 40 heard lines per hour, by models that never heard the date. Of the marked calls 65%, 98% and 99.7% reach them, in April as in June (70%, 98%, 100%), while the lines per hour are very different (28 and 11 at the default). So the rates only make sense for April, and `lines_per_hour` stays with that source.

**The marks** say "with two harmonics", not "this is the second harmonic". Texts like `w. upsweep. harmonic 1.` are whistles, the box is around the whistle itself. About 11,000 heard lines are marked as humpback dolphins, 370 as Irrawaddy dolphins.

## Tests

```bash
uv run tests/rules.py              # seconds. Naming, joining, report, sources, marks, gate
uv run tests/training.py           # two minutes. The whole training command in a small made-up world, no private data
uv run tests/whole_computer.py     # listening uses the whole computer
uv run tests/compare.py A B        # do two results folders hold the same?
```

## Working rules that are easy to forget

- Commit only own files, by explicit path. Never push, the owner does that. End messages with the attribution lines of the session.
- Another session works in `sync_xdevice/` and `src/sync_rigs.jl`. The owner allowed all cores on 28 December in the evening. All programs together stay below 70 GB of memory.
- No recording with sounds of June or Perlis-Kedah may teach. No new annotation, no rating round.
- `docs/MODEL_CARD_v4.md` and `docs/model_card/` are private: never commit them. Their text is only on this computer.
- Published studies of whistles from the same coast are to be compared with, not relied on. Our own recordings may correct them (owner, 29 December). Write down the sources of everything that comes from outside.
- Reports for the owner go into docs/PROGRESS.md, newest first, in plain words. No names of people in documents.

## To go on in a new session

> Go on with improvements/marine_sound. Read HANDOFF.md, proposals/20261229_next_moves.md and docs/PROGRESS.md there first, and docs/MODEL_CARD_v4.md if you need numbers. If I say yes to version 5, build it from proposals 1, 2, 3 and 7 as HANDOFF.md describes. Commit by explicit path, never push.
