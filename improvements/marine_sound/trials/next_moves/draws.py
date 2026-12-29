"""One model out of the eight draws of version 4, against each of them.    uv run trials/next_moves/draws.py    # five minutes, after trials/spread.py"""

from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import numpy as np, time, csv, pickle, multiprocessing
from concurrent.futures import ProcessPoolExecutor
from marine_sound import find, gate, sources, train

S = str(PUT)
quiet = lambda *a: None


def merged(ms):
    out = dict(ms[0])
    for st in ("", "which_"):
        if st + "tree_start" not in out:
            continue
        n = len(out[st + "base"])
        start = [np.array([0])]
        off = 0
        for m in ms:
            start.append(m[st + "tree_start"][1:] + off)
            off += m[st + "tree_start"][-1]
        out[st + "tree_start"] = np.concatenate(start)
        out[st + "tree_bag"] = np.concatenate([m[st + "tree_bag"] + n * k for k, m in enumerate(ms)])
        for k in ("feature", "threshold", "left", "right", "leaf", "value", "base"):
            out[st + k] = np.concatenate([m[st + k] for m in ms])
    return out


def load(ks):
    sets = [{m["without"].item() if hasattr(m["without"], "item") else m["without"]: m for m in train.kept(train.MODELS / ("names_v4" + (f"_again_{k}" if k else "")))} for k in ks]
    return [merged([s[g] for s in sets]) for g in sets[0]]


def card(ks):
    s, w = sources.read(HOME / "sources.toml")
    rec, tests = sources.material(s, w, find.EAR, quiet), sources.selftests(s, find.EAR, quiet)
    ms = gate.finish(load(ks), rec)
    c, table, wh = gate.card(ms, rec, tests)
    return ks, {k: v[0] for k, v in c.items()}, wh


if __name__ == "__main__":
    t = time.time()
    jobs = [(0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7)]
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as p:
        got = list(p.map(card, jobs))
    pickle.dump(got, open(S + "/draws.pkl", "wb"))
    print("seconds", round(time.time() - t))
    for r in csv.DictReader(open(HOME / "spread.tsv"), delimiter="\t"):
        k = r["check"]
        m, sd = float(r["mean"]), float(r["spread"])
        b = 1 if r["better"] == "more" else -1
        v = [g[1][k] for g in got]
        z = b * (v[0] - m) / sd if sd else 0
        print(
            f"{k[:76]:76} stored {float(r['again_0']):7.2f}  mean {m:7.2f} ± {sd:5.2f}  | all 8: {v[0]:7.2f}  first 4: {v[1]:7.2f}  last 4: {v[2]:7.2f}  {'+' if z > 1 else '-' if z < -1 else ' '}{abs(z):.1f}"
        )
