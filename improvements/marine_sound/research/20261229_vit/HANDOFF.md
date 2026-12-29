# Handoff: the trial with vision transformers

State: 29 December 2026, 10:15. **The trial is finished, nothing is running.** The report is [vit_trial.ipynb](vit_trial.ipynb) (text and code, in git) and `vit_trial_real.ipynb` (the same with results, real pictures and sounds, ignored by git). Nothing is pushed, the owner does that.

- **How every run was made:** [REPRODUCE.md](REPRODUCE.md)
- **What could come next:** [IDEAS.md](IDEAS.md), four ideas without new recordings or annotation, none tested. No. 1 first. Nothing is started before the owner says so.

## What is left

- **If the owner agrees:** `uv run run.py --again` once, from start to end with the final code (about four hours, the graphics card must be free). It would be the last test that everything can be made again.
- Nothing else. The temporary folder of the trial is deleted, its scripts are in `artifacts/temporary_scripts/`.

## What the repetitions showed

- The training of ViT-S with swapped water gives 84, 83 and 85% of the Irrawaddy whistles in three draws, the conventional network 83%. So it was not luck, and has nothing to do with being a transformer.
- **But the whole lead over our measurements comes from one recording** (263 of the 367 whistles: 60% ours, 81 to 82% ViT-S). In the other four together ours have 90%, ViT-S 88 to 93%. So a second judge for whistles can wait.

## If the text is changed

Edit `vit_trial.ipynb` directly, with nbformat and without output. Leave sections 1, 2, 2b, 2c and 2d as they are, they were committed before the results. Then `.venv/bin/python -c "import run; run.notebook()"` makes `vit_trial_real.ipynb` (15 seconds). `artifacts/builder/` holds the scripts that first made the notebook, their paths point to a temporary folder.

## The results in short

| | Irrawaddy whistles recognised (2% of the calls lost) | Dugong calls recognised in other water | April, June: real or wrong (AUC) | False from elsewhere (95% of calls kept) |
|---|---:|---:|---:|---:|
| Version 4 | 41% | 96% | 0.86, 0.66 | 3.9% |
| Our 34 measurements | 69% | 95% | 0.82, 0.61 | 9.6% |
| ViT-S, taught, sees the place | 98% | 36% | 0.88, 0.67 | 0.7% |
| Bird-MAE, the same | 98% | 21% | 0.87, 0.68 | 0.2% |
| ConvNeXt, the same | 95% | 53% | 0.86, 0.68 | 1.2% |
| ViT-S, swapped water | 84% | 84% | 0.86, 0.67 | 9.3% |
| Bird-MAE, swapped water | 81% | 83% | 0.88, 0.64 | 9.7% |
| ConvNeXt, swapped water | 83% | 88% | 0.83, 0.63 | 11.3% |
| Our 34 and ViT-S swapped | 84% | | 0.85, 0.63 | 5.9% |

The lead of ViT-S for the whistles goes from -5 to +30 points (five recordings, all of it from one). ViT-S with swapped water is draw 1 here.

## Good to know

- **The large ViT gives only invalid numbers in float16.** bfloat16 works, `embed.py` stops otherwise.
- **One job at a time on the graphics card.** Two at once ran out of memory once, and make `evaluate.py` four times slower.
- `evaluate.py` takes a quarter of an hour, nearly all of it for the trees and the regressions. `extra/quick_evaluate.py` takes the unchanged scores from `artifacts/scores.npz` and needs half a minute. It is only for a first look: the official numbers come from `evaluate.py`.
- For the networks that were taught, the last stage counts, not the best of three (changed on the way, see 2d).
- **Pictures, sounds and tables made from recordings do not go into git.** `results/views.png` shows artificial sounds.
- No names of people in documents. Outside facts need their source, see the end of the notebook.
- The owner asked for: a folder of its own under `research/`, everything reproducible by code, one notebook as log and report with expectations, discussion and conclusion, and real examples in a notebook that git ignores. No separate worktree.
