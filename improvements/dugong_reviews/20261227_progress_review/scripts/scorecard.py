"""Every check of a version on one card, at the shortest April list that finds 90% of the marked chirps and 90% of the marked trills.

At their own settings the versions list different numbers of sounds, and a longer list always finds more. At the same share of
marked calls found they can be compared. Every April date, place and trip is judged by a model that never heard it.

    python scripts/scorecard.py [version2 version3]      # half a minute. Writes data/scorecard.tsv
"""
from concurrent.futures import ProcessPoolExecutor
import sys

from added import KEPT, judge
from common import *
import find_calls2 as F2
import fixes
from june_verdicts import real
import teach
from teach import never_heard, on_april

PEOPLE = ("Pinger20240524", "Pinger20250320", "Porpoise2025", "NoAnimals2025")                       # people talk there most of the time
HUMPBACK = ("Sc1", "Sc6", "Dolphin20200209", "Dolphin20220316", "Dolphin20220618", "Dolphin20230207", "Dolphin20230210", "Dolphin20230603")
KINDS_OF_PLACES = {"trips with people talking": PEOPLE, "Langkawi and Datai": ("LGK2021", "LGK2023", "LGK2025", "Datai2024"), "humpback dolphins": HUMPBACK, "Irrawaddy dolphins": ("Irrawaddy20230707", "Irrawaddy20230819")}
COMPANY = {"dolphins": range(15), "fish": range(15, 19), "people": range(19, 22)}                       # parts of among_dolphins.py
SCRAMBLED = sorted((KEPT / "scrambled").glob("*.npz"))
percent = lambda w, *of: "+".join(f"{100 * w[i] / w[0]:.0f}" for i in of)


def shortest(arm, a):
    """How many heard lines of April must be listed so that 90% of chirps and of trills are found."""
    d, lo, hi = april("april_b"), 2000, 5000
    need = {k: int(np.ceil(0.9 * sum(r[4] == k for v in marks("april").values() for r in v))) for k in KINDS}
    while hi - lo > 10:
        n = (lo + hi) // 2
        _, lead, span, g, ev = fixes.by_tool("april", fixes.nth(a, n), arm=arm)
        found = count(marks("april"), d["rec"][lead], span, g, ev)[1]
        lo, hi = (lo, n) if all(found[k] >= need[k] for k in KINDS) else (n, hi)
    return hi


def card(arm):
    a, out = on_april(arm), {}
    n = shortest(arm, a)
    cut = fixes.nth(a, n)
    out["April: heard lines listed per hour"] = round(n / HOURS["april"], 1)
    for month, d in (("april", april("april_b")), ("june", june())):
        rows, lead, span, g, ev = fixes.by_tool(month, cut, arm=arm)
        found, name = count(marks(month), d["rec"][lead], span, g, ev)[1], month.capitalize()
        out[f"{name}: entries"], out[f"{name}: marked chirps + trills found"] = len(lead), f"{found['chirp']}+{found['trill']}"
        out[f"{name}: real, %"] = round(100 * (real_share(d, lead, half=("P", "U")) if month == "april" else real(rows, g, lead, span))[0])
    places = defaultdict(lambda: np.zeros(3, int))
    for f in sorted((WORK / "more").glob("*.npz")):
        h, p = dict(np.load(f)), f.name.split("__")[0]
        if len(h["start"]):
            kinds = [c["type"] for c in F2.whole(dict(never_heard(arm, p), chance=np.zeros((1, 2))), h, cut)[0]]
            places[p] += [sum(k in F2.DUGONG for k in kinds), kinds.count(F2.EITHER), kinds.count(F2.DOLPHIN)]
    for name, ps in KINDS_OF_PLACES.items():
        out[f"never heard, {name}: dugong / either / dolphin"] = " / ".join(str(sum(int(places[p][i]) for p in ps)) for i in range(3))
    out["never heard, all: dugong"] = sum(int(v[0]) for v in places.values())
    for company, parts in COMPANY.items():
        got, both = judge([KEPT / "among_dolphins" / f"{i}.npz" for i in parts], lambda z: never_heard(arm, str(z["place"])), cut), defaultdict(lambda: np.zeros(5))
        for t, w in got.items():
            if int(t.split("|")[2]) in (15, 18):
                both[t.split("|")[0]] += w
        for k in KINDS:
            out[f"added {k}s among {company}, 15 and 18 dB, %: heard, dugong+either, dolphin"] = f"{percent(both[k], 1)}, {percent(both[k], 2, 3)}, {percent(both[k], 4)}"
    final, runs = N.load(teach.TAUGHT / f"names_{arm}_final.npz"), defaultdict(lambda: np.zeros(5))
    for t, w in judge(sorted((KEPT / "high_runs").glob("*.npz")), final, cut).items():
        runs[t.split("|")[0]] += w
    for k, name in (("1.5", "5-7"), ("2.1", "7-10"), ("2.6", "8.6-12")):
        out[f"runs of chirps moved to {name} kHz, %: dugong+either"] = percent(runs[k], 2, 3)
    quiet = judge(sorted((KEPT / "june").glob("*.npz")), final, cut)
    for t, name, levels in (("chirp|in a run", "faint chirps in runs", (10, 12, 14)), ("chirp|alone", "faint chirps alone", (12, 14, 16)), ("trill|alone", "faint trills alone", (8, 10, 12))):
        out[f"{name}, {', '.join(map(str, levels))} dB, %: dugong"] = ", ".join(percent(quiet[f"{t}|{v}"], 2) for v in levels)
    noise = np.concatenate([np.load(p)["rows"] for p in SCRAMBLED])
    out["scrambled sound: listed"] = int((N.who(N.chances(final, given(final, noise)), cut) == N.DUGONG).sum())
    return out


if __name__ == "__main__":
    arms = sys.argv[1:] or ["version2", "version3"]
    april("april_b"), june()                                          # shared by the processes
    with ProcessPoolExecutor(len(arms)) as pool:
        cards = dict(zip(arms, pool.map(card, arms)))
    rows = [dict(check=k, **{a: c[k] for a, c in cards.items()}) for k in cards[arms[0]]]
    if arms == ["version2", "version3"]:
        save("scorecard.tsv", rows)
    for r in rows:
        print("  ".join([f"{r['check']:84s}", *(f"{str(r[a]):>22s}" for a in arms)]))
