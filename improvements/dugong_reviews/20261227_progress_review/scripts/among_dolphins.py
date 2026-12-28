"""Is a dugong still listed when others are heard at the same time: whistling dolphins, a chorus of fish, or people talking?

Known June calls are added to such recordings, and each place is judged by a model that never heard it. The calls are redrawn as in
how_loud.py, alone and in runs of six, wherever they fall, also on top of the others. No annotation of the others is used.

    python scripts/among_dolphins.py hear 0 1 2     # any of the parts 0-21, each 13 minutes of sound. Needs the GPU, about 20 s each
    python scripts/among_dolphins.py report         # writes data/among_dolphins.tsv and data/among_fish_and_people.tsv
"""
import sys

from added import *
from more_places import every
from other_places import files as recorded
from teach import DOLPHINS, LGK25, never_heard

LOUD, PIECE = [10, 12, 15, 18, 21], 780.0
OUT = KEPT / "among_dolphins"
# company, recording, first seconds: the busiest stretches of the fish choruses at Langkawi, and of people talking on two trips
OTHERS = (("fish", "LGK2025__H5_20250504_220000", (600, 1400)), ("fish", "LGK2023__H1_H1_20230216_130000", (600, 1400)),
          ("people", "Pinger20240524__Ob3_H8_20240524_140143", (1000, 4260)), ("people", "Pinger20250320__Sc1b_20250320_140639", (3400,)))


def parts():
    """(company, place, recording, first second): both meetings with dolphins of 2024, the Langkawi recording with dolphins, then fish and people."""
    out = []
    for heard, p in recorded():
        where = heard.name.split("__")[0]
        if where in DOLPHINS or (where == LGK25 and p.stem == "20250504_030000"):
            seconds = float(np.load(heard)["seconds"])
            out += [("dolphins", where, p, a) for a in np.arange(0, max(1, seconds - PIECE + 200), PIECE)]
    path = {k.stem: p for k, p in every()}
    return out + [(company, name.split("__")[0], path[name], a) for company, name, firsts in OTHERS for a in firsts]


def run(which):
    d, todo = june(), parts()
    known, listen = bank(d), Listener()
    for n in [n for n in which if n < len(todo)]:
        company, where, path, first = todo[n]
        rng, notes, w = np.random.default_rng(500 + n), Notes(), ear.whitened(sound(path, first, PIECE))
        base, bx = listen(w)
        for mode, size in (("alone", 1), ("in a run", 6)):
            for k in KINDS:
                add, groups = scatter(rng, len(w), known[k], d, size, LOUD)
                notes.groups(f"{k}|{mode}", groups, base, bx, *listen(w + torch.as_tensor(add, device=w.device)))
        notes.save(OUT / f"{n}.npz", company=company, place=where, others=len(base))
        print(n, company, where, path.name, int(first), "sounds of others:", len(base), flush=True)


def report():
    paths = sorted(OUT.glob("*.npz"), key=lambda p: int(p.stem))
    company = {p: str(np.load(p)["company"]) for p in paths}
    for file, kinds in (("among_dolphins.tsv", ("dolphins",)), ("among_fish_and_people.tsv", ("fish", "people"))):
        rows = []
        for kind in kinds:
            some = [p for p in paths if company[p] == kind]
            one, two, three = judge(some, *tool(1)), *(judge(some, lambda z: never_heard(f"version{v}", str(z["place"])), tool(v)[1]) for v in (2, 3))
            for t, (n, heard, dugong, either, dolphin) in three.items():
                call, where, db = t.split("|")
                rows.append(dict(among=kind, call=call, where=where, level_db=int(db), added=int(n), heard=round(heard / n, 3), listed_by_version_1=round(one[t][2] / n, 3), listed_by_version_2=round(two[t][2] / n, 3),
                                 listed_by_version_3=round(dugong / n, 3), dolphin_or_dugong=round(either / n, 3), dolphin=round(dolphin / n, 3)))
        rows.sort(key=lambda r: (r["among"], r["call"], r["where"], r["level_db"]))
        save(file, rows)
        for r in rows:
            print("  ", r)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run([int(v) for v in sys.argv[2:]] or range(22))
