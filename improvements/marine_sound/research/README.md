# Research

Questions about the tool that are answered by a trial, each in a folder of its own. Nothing here is needed to use the tool.

| Folder | Question | Answer |
|---|---|---|
| [20261229_vit](20261229_vit/vit_trial.ipynb) | Would a vision transformer (ViT) do much better than our own model? | No, not much better. Networks that see the whole picture recognise the water, not the animal. Taught without it they are as good as our measurements, and better for Irrawaddy whistles in one of five recordings only. [How to reproduce it](20261229_vit/REPRODUCE.md), [what could come next](20261229_vit/IDEAS.md) |

Every folder has one command that makes its results again. Large files and everything made from recordings stay in `artifacts/`, which git ignores.
