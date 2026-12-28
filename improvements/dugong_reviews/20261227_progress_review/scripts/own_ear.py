"""Would an ear that was trained on a place's own background hear more there? That would be step 8 of the plan. The dugong site can answer it, because two
ears exist: one was trained on April's background, its twin on June's.

    python scripts/own_ear.py hear       # both ears on 24 pieces of each deployment, with the same added calls. Needs the GPU, 5 GB, about 5 minutes
    python scripts/own_ear.py report     # data/own_ear.tsv

The two are compared at the same number of other sounds heard in the same pieces. The naming step plays no part.
"""
import sys

from common import *
from answers import SITE, deployment, half
from compared import load
import selftest

EARS = {"April": SM / "weights" / "ear_april.pt", "June": SM / "weights" / "ear_june.pt"}
OUT = WORK / "own_ear"


def hear(name):
    import calls
    import ear
    import hear as H
    import torch
    import voice
    kept = deployment(name)[1]
    files, nets, front = list(kept), {k: ear.load(p) for k, p in EARS.items()}, ear.Front()
    out = {f"{k}_{what}": [] for k in EARS for what in ("added", "other", "noise")} | dict(kind=[], fainter=[])
    seconds = 0.0
    for n, (_, _, long, w, add, added) in enumerate(selftest.mixed(files, selftest.spread([float(load(kept[p])["seconds"]) for p in files]))):
        out["kind"] += [k for _, q in added for k, _ in q]
        out["fainter"] += [db for db, q in added for _ in q]
        for k, net in nets.items():
            ev = calls.group(H.hear(net, front, w + add, batch=4))
            score, used = np.array([e["score"] for e in ev]), set()
            for _, q in added:
                for _, c in q:
                    on = selftest.along(ev, c)
                    used |= set(on)
                    out[f"{k}_added"].append(max(score[on], default=-np.inf))
            out[f"{k}_other"] += [s for i, s in enumerate(score) if i not in used]
            out[f"{k}_noise"] += [e["score"] for e in calls.group(H.hear(net, front, voice.scramble(w, selftest.SR, period=0.0007, seed=n), batch=4))]
        seconds += long
        del w, add
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", hours=seconds / 3600, **{k: np.array(v) for k, v in out.items()})
    print(name, flush=True)


def report():
    table = []
    for name in SITE:
        z = load(OUT / f"{name}.npz")
        n = min(len(z[f"{k}_other"]) for k in EARS)                   # as many other sounds as the quieter of the two ears hears
        for k in EARS:
            cut = np.sort(z[f"{k}_other"])[::-1][n - 1]
            heard = [100 * float((z[f"{k}_added"][z["fainter"] == db] >= cut).mean()) for db in selftest.FAINTER]
            table.append(dict(recordings=name, ear=k, own_background=name.startswith(k), other_sounds_per_hour=round(n / float(z["hours"]), 1), noise_per_hour=round(float((z[f"{k}_noise"] >= cut).sum() / z["hours"]), 1),
                              **{f"heard_at_{db}_dB": round(v, 1) for db, v in zip(selftest.FAINTER, heard)}, half_heard_until_dB=half(heard)))
            print("  ", table[-1])
    save("own_ear.tsv", table)


if __name__ == "__main__":
    if sys.argv[1] == "hear":
        for name in sys.argv[2:] or SITE:
            if not (OUT / f"{name}.npz").exists():
                hear(name)
    else:
        report()
