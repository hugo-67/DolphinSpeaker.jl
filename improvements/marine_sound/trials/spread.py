"""How much do the checks of the gate change by chance? The model in use is taught several times with other examples drawn at random, and every time all checks are run.

    uv run trials/spread.py [8]           # half an hour. Writes spread.tsv, which the training command uses

Run it again when another model is in use: a new one may have checks that the last one did not have, such as the names of species.
The models stay in local/models/names_vN, which are those that a new model is compared with, and names_vN_again_1 and so on.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import time

import numpy as np

from marine_sound import HOME, computer, find, gate, sources, teach, train

folder = lambda seed: train.MODELS / (find.NAMES.stem + (f"_again_{seed}" if seed else ""))
quiet = lambda *a: None


def cards(seed):
    s, words = sources.read(HOME / "sources.toml")
    recordings, tests = sources.material(s, words, find.EAR, quiet), sources.selftests(s, find.EAR, quiet)
    return gate.card(gate.finish(train.kept(folder(seed)), recordings), recordings, tests)[0]


if __name__ == "__main__":
    seeds, t = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8), time.time()
    train.in_use(find.NAMES, find.EAR, quiet)                        # teaches the first ones if they are not here
    new = [k for k in seeds if not (folder(k) / "names.npz").exists()]
    if new:
        recordings = sources.material(*sources.read(folder(0) / "sources.toml"), find.EAR, quiet)
        for k, models in zip(new, teach.with_tests(recordings, new, lambda n, of: print(f"taught {n} of {of} models, {time.time() - t:.0f} s", flush=True))):
            train.keep(folder(k), models)
    with ProcessPoolExecutor(min(len(seeds), computer.workers(3)), mp_context=multiprocessing.get_context("spawn")) as pool:
        got = list(pool.map(cards, seeds))
    with (HOME / "spread.tsv").open("w", encoding="utf-8") as f:
        print("check", "better", "mean", "spread", *(f"again_{k}" for k in seeds), sep="\t", file=f)
        for check, (_, better, unit, _) in got[0].items():
            v = np.array([c[check][0] for c in got])
            print(check, better, f"{v.mean():.3f}", f"{v.std(ddof=1):.3f}", *v, sep="\t", file=f)
    print((HOME / "spread.tsv").read_text(), f"{time.time() - t:.0f} s")
