# How to reproduce every run of this trial

For somebody who was not there. The notebook shows results, this file says how they came about: every run, in order, with commands, settings and the version of the code. All paths are relative to this folder, `improvements/marine_sound/research/20261229_vit`.

## 1. All of it with one command

```bash
uv run run.py            # keeps what is there
uv run run.py --again    # everything anew, about four hours
```

The order is `crops.py`, `embed.py`, `tune.py`, `evaluate.py`, `figures.py`, then the notebook. Each can be run alone with `uv run NAME.py`. **To check a result without old files, delete `artifacts/` and `results/` first.**

### What has to be there

| | Where | If it is missing |
|---|---|---|
| Recordings | the paths in `../../sources.toml` (`drive = ...`) | nothing works without the drive |
| What was heard, marks, verdicts, scores of version 4 | `../../local/card/predictions.pkl` | `run.py` calls `uv run trials/model_card.py` in `../..` (two minutes). That needs `local/training`, `local/marks`, `local/ratings`, `local/models/names_v3` and `names_v4`, and the old folder `dugong_reviews` with its artifacts |
| Known calls added to real sound | `../../local/training/NAME/selftest.npz` | `uv run marine-sound train --trial` in `../..` |
| Networks | Hugging Face, fixed versions in `pictures.py` (`PHOTO`) and `bird.py` (`NAME`, `VERSION`) | downloaded once. DINOv3: accept the licence there and run `uv run hf auth login` |
| Python and packages | `pyproject.toml`, `uv.lock` | uv installs them |
| Computer | made on an RTX 4090 (24 GB), 28 cores, 93 GB memory, Linux | 16 GB on the card should do, not tried |

**Only one job at a time on the graphics card.**

## 2. What each step does, with its settings

### crops.py (13 minutes) → `artifacts/crops.npy`, `rows.pkl`

16,087 crops from 297 recordings, random numbers from seed 0.

| Role | Number | Chosen how |
|---|---:|---|
| `call` | 1,205 | all marked chirps and trills of April and June |
| `irrawaddy` | 367 | all marked and heard |
| `humpback` | 800 | 100 of each of eight trips |
| `place` | 3,643 | up to 60 of each recording from places without dugongs |
| `unmarked` | 2,834 | up to 20 of each April recording |
| `judged` | 443 | every heard line that the owner judged (391 April, 52 June) |
| `background` | 5,047 | 2 to 9 s beside a call, an Irrawaddy whistle or a `place` sound, nothing heard within 0.85 s |
| `moved` | 1,934 | 600 calls and 367 whistles, each laid over background of its own and of the other kind of water |

- **A crop:** 288 x 288 points, 1.54 s (5.33 ms each) and 0.56 to 14 kHz (46.9 Hz each), the sound in the middle. Channels 2, 5 and 6 of our ear (windows of 21, 11 and 43 ms). Logarithms from -1 to 5 are stored as 0 to 255.
- **Laying a sound over other water** (`pictures.laid`): points within 6 points of the line whose power is above 3 times the noise, minus the noise, are added to the background.
- Each row also keeps our 34 and 51 measurements (`own`, `x`) and what version 4 says without having heard the place (`p4`: neither, dugong, Irrawaddy, humpback).

### Who judges what (`pictures.folds`)

Four models. Model 1 never hears April group A and trip group 1, model 2 B and 2, model 3 C and 3, model 4 D and 4. The groups are those of `../../sources.toml`. June teaches nothing, its score is the mean of the four.

### embed.py (18 minutes) → `artifacts/frozen_*.npy`

Ready-made networks, not changed.

| Network | Layers kept | Views |
|---|---|---|
| DINOv3 ViT-S/16 | 4, 6, 8, 10, 12 | whole crop, only the line (6 points on each side, the rest is even noise 0.125), close-up (twice as near) |
| DINOv3 ViT-L/16 | 8, 12, 16, 20, 24 | the same |
| DINOv3 ConvNeXt-Tiny | stages 3 and 4 | the same |
| Bird-MAE ViT-B/16 | 4, 6, 8, 10, 12 | as recorded, slowed down 1.875 times |

DINOv3 gets 576 x 576 pixels, Bird-MAE 512 x 128 on the mel scale. Of each layer three things are joined: the first token, the mean over the patches on the line, the mean over all patches. Calculated in bfloat16. **float16 gives only invalid numbers for ViT-L.**

### tune.py (three hours) → `artifacts/tuned_NETWORK_WAY.npz`

All weights learn. The runs are in `JOBS`, a file that exists is kept:

| Run | Way | Draw | Minutes |
|---|---|---:|---:|
| ViT-S, ConvNeXt, Bird-MAE | mixed | 1 | 25, 22, 8 |
| ViT-S, Bird-MAE | swapped | 1 | 29, 10 |
| ConvNeXt | swapped | 1 | 25 |
| ViT-S | swapped | 2 and 3 | 26 each |

- **Settings:** 1,000 steps of 48 crops (25% calls, 15% Irrawaddy, 15% humpback, 20% unmarked, 25% elsewhere), AdamW, learning rate 5e-5 for the last layer of the network and 0.8 times less for each layer before it, 1e-3 for the new head, weight decay 0.05, 100 steps of warm-up, then a cosine to zero, label smoothing 0.05, gradients cut at 1. Crops are moved by up to 24 points in time and 8 in pitch.
- **mixed:** in 60% of the crops the background of another place is added, 0.2 to 1 times as strong.
- **swapped:** only the line and its harmonics (0.5, 1, 2, 3 times the pitch) are laid over the background of any place, for every kind of sound.
- **Seeds:** model number + 10 x (draw - 1). Not the same to the last digit each time, because the graphics card is not.
- All crops are judged after 250, 500 and 1,000 steps. The last counts. The swapped ones are judged once more in neutral water.

### evaluate.py (6 minutes alone on the card) → `results/answers.json`, `artifacts/scores.npz`

- **Our own measurements:** `marine_sound.teach.trees`, mean of three seeds.
- **Ready-made networks:** a logistic regression for each layer and for strengths 1e-4, 1e-3 and 1e-2, length and pitch on top. The best setting in the exam itself is taken, all are in `tried`.
- **Lessons:** calls against Irrawaddy whistles, humpback against Irrawaddy, calls against all from elsewhere, marked against unmarked sounds of the site, April's verdicts.
- **Intervals:** 400 draws of whole recordings, seed 0.
- **In new water:** the border keeps 95% of the calls as recorded. Networks: the 600 moved calls. Our measurements and version 4: June's calls mixed into real sound at 0 and -3 dB (`selftest.npz`), only those that were heard.

`figures.py` and `examples.py` only show things. `run.notebook()` turns `vit_trial.ipynb` into `vit_trial_real.ipynb`.

## 3. Every run that I made, in order

To repeat an early one, take the code of its commit: `git worktree add /tmp/vit_old COMMIT`, and give it a copy of or a link to `../../local`.

| Time, 29 December | Code | What | Result |
|---|---|---|---|
| 04:58 to 05:23 | `extra/abandoned_crops.py` | crops, three files read at once, in the conda Python with `PYTHONPATH=src:trials` | stopped after 180 of 234 recordings, too slow. Nothing of it was used |
| 05:23 to 05:35 | `cd2147a` | `crops.py`: 12,443 crops, 234 recordings, no `unmarked`, no `moved`, background also beside the other roles | used for the first look only |
| 05:30 | `cd2147a` | dry run with random pictures | found: float16 breaks ViT-L |
| 05:36 | `cd2147a` | `embed.py` | stopped: out of memory, a dry run was still on the card |
| 05:39 to 05:47 | `cd2147a` with `extra/first_look.py` | ViT-S as it is, three views, layers 8 and 12, strengths 1e-3 and 1e-2, 100 draws | table "first look" in section 6 of the notebook. Lesson for the site: calls against elsewhere |
| 05:52 to 07:25 | `1ce46f7`, `5c2f6e4`, `465a2e7` | `run.py --again`: 16,087 crops, four networks as they are, three taught (`mixed`) | sections 8 to 10. A copy is in `artifacts/first_run/` |
| 07:26 | `extra/in_use.py` | from `scores.npz`: calls in other water, second opinion for version 4, single trips | now part of `evaluate.py` |
| 07:29 to 08:08 | `116b615` | `tune.py`: ViT-S and Bird-MAE, `swapped` | section 11 |
| 08:08 to 08:14 | `116b615` | `evaluate.py`, best of three stages | replaced, see next |
| 08:15 | `extra/how_solid.py` | whistles recognised if 1, 2 or 5% of the calls are lost, for every stage, with intervals of the lead | section 2d |
| 08:16 | `b4afd9e` | from here on the last stage counts | |
| 08:26 | `extra/quick_evaluate.py` | the same as `evaluate.py`, but with the old scores of what had not changed | the numbers in the notebook of `f402946` |
| 08:44 to 10:08 | `b4afd9e` | service `vit-repeats`: `tune.py` for ConvNeXt `swapped` and ViT-S draws 2 and 3, then `evaluate.py` | the final numbers, section 11 |
| 10:10 | `extra/by_recording.py` | whistles recognised in each of the five recordings | the lead is in one of them, section 11 |

The service was started like this:

```bash
systemd-run --user --unit=vit-repeats --collect -p MemoryMax=30G -p WorkingDirectory=$PWD -E HOME=$HOME -E PATH=$PATH \
  bash -c '.venv/bin/python tune.py > artifacts/tune_repeats.log 2>&1 && .venv/bin/python evaluate.py > artifacts/evaluate.log 2>&1; echo "exit $?" >> artifacts/tune_repeats.log'
```

## 4. The scripts in `extra/`

Kept as they were run, for the record. Start them in this folder with `.venv/bin/python extra/NAME.py`. They read `artifacts/`.

| Script | Works with today's files? |
|---|---|
| `in_use.py`, `how_solid.py`, `by_recording.py`, `show.py` | yes, after `evaluate.py` |
| `quick_evaluate.py` | yes. **It overwrites `results/answers.json` and `artifacts/scores.npz`** |
| `first_look.py` | only with the code of `cd2147a` |
| `abandoned_crops.py` | no, only to see what was given up |

## 5. How to tell that it worked

Without draws of chance (should fit to about 0.002): our 34 measurements 0.972, 0.994, 0.983, 0.824, 0.609 for the first five questions, version 4 0.950, 0.998, 0.993, 0.861, 0.661, ViT-L as it is with the whole crop 0.994 for Irrawaddy whistles and 0.15 with swapped water.

Taught networks differ from draw to draw. Three draws of ViT-S `swapped` gave 84.5, 83.4 and 84.7% of the Irrawaddy whistles, 84, 82 and 82% of the dugong calls in other water, 0.855, 0.849 and 0.867 for April, 0.666, 0.707 and 0.674 for June. What must come out again: taught with `mixed` they lose about half to four fifths of the dugong calls in other water, with `swapped` they keep more than 80%.

This file was written from the record of the session. The complete way from an empty `artifacts/` with the final code has not been run in one go yet: crops and ready-made networks were made at 05:52, the later steps with later commits. `uv run run.py --again` would be that test.
