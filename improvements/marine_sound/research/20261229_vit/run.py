"""The whole trial with one command.

    uv run run.py            # about four hours, with the drive and an NVIDIA card. Steps whose results are there already are left out
    uv run run.py --again    # everything anew

At the end it runs the notebook. vit_trial.ipynb holds the text and the code, without any output, and is in git. vit_trial_real.ipynb is the same with all results, and with
pictures, sounds and names of real recordings. Git ignores it.

It needs what trials/model_card.py heard and stored in local/card, and makes that first if it is missing. The models come from Hugging Face, once. For the two of
DINOv3 you have to accept their licence there and log in with `uv run hf auth login`.
"""
import subprocess
import sys
import time

from nbclient import NotebookClient
import nbformat

from marine_sound import HOME, LOCAL
from pictures import ARTIFACTS, HERE, RESULTS

STEPS = (("crops.py", ARTIFACTS / "rows.pkl"), ("embed.py", ARTIFACTS / "frozen_B_slowed_down.npy"), ("tune.py", ARTIFACTS / "tuned_S_swapped_3.npz"), ("evaluate.py", RESULTS / "answers.json"), ("figures.py", RESULTS / "answers.png"))


def notebook():
    """vit_trial.ipynb with everything that its cells show, as vit_trial_real.ipynb."""
    nb = nbformat.read(HERE / "vit_trial.ipynb", 4)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, HERE / "vit_trial_real.ipynb")


def main():
    t, anew = time.time(), "--again" in sys.argv
    if not (LOCAL / "card" / "predictions.pkl").exists():
        print("What was heard is not there. trials/model_card.py makes it, some minutes:", flush=True)
        subprocess.run(["uv", "run", "trials/model_card.py"], cwd=HOME, check=True)
    for script, result in STEPS:
        if result.exists() and not anew:
            print(f"{script}: is there already")
            continue
        print(f"\n{script}", flush=True)
        if subprocess.run([sys.executable, script, *["--again"] * anew], cwd=HERE).returncode:
            sys.exit(f"{script} failed")
        anew = True                                                  # what comes after a new step has to be made again, too
    notebook()
    print(f"\n{(time.time() - t) / 60:.0f} minutes. The answers are in {RESULTS}")


if __name__ == "__main__":
    main()
