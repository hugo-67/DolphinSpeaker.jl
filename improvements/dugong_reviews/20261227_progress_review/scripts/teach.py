"""Teach the naming step, and compare what it is taught with. Everything is judged on dates or places the model never saw.

    python scripts/teach.py run           # about six minutes, one small process per part. Name an arm to run only that one and its without_X
    python scripts/teach.py report

ratings     your clear calls and no-calls added to the marks
places      everything heard at Langkawi in three years counts as "not a dugong". Perlis-Kedah is left out: nobody can say
            whether dugongs live there (Abel, 27 December)
dolphins    the same, plus everything heard in two meetings with dolphins. No mark of any dolphin is used
around      the same material, and the model also learns how high the sounds around each sound are (the tool's around.py).
            This was version 2 on 27 December. It lost runs of high dugong chirps
version2    the tool's version 2: dolphins are a class of their own, see recipe.py
version3    the tool's version 3: every recording of more_places.py, and what sounds beside each line (the tool's beside.py)
places_ratings   places and ratings together

A name ending in without_X never heard X, so X can test it. For version 3, X is one of the four GROUPS of places.
"""
import subprocess
import sys

from common import *
import recipe

TAUGHT = WORK / "taught"
LGK21, LGK23, LGK25, PERLIS, SC1, SC6 = "LGK2021", "LGK2023", "LGK2025", "PerlisKedah2022", "Sc1", "Sc6"
FREE, DOLPHINS = (LGK21, LGK23, LGK25), (SC1, SC6)                    # no dugongs there
without = {p: f"places_without_{p}" for p in FREE}                     # models that never heard one of the three years
unheard = {p: f"version2_without_{p}" for p in (*FREE, *DOLPHINS)}
less = lambda names, p: tuple(q for q in names if q != p)
# name: (places taught, weight), (dolphin encounters taught, weight)
ARMS = {"places": ((FREE, 400), ((), 0)), **{name: ((less(FREE, p), 400), ((), 0)) for p, name in without.items()},
        "dolphins": ((FREE, 400), (DOLPHINS, 400)), **{f"dolphins_without_{p}": ((less(FREE, p), 400), (less(DOLPHINS, p), 400)) for p in (*DOLPHINS, LGK25)},
        **{a + q: ((less(FREE, p), 400), (less(DOLPHINS, p), 400)) for a in ("around", "version2") for p, q in ((None, ""), *((p, f"_without_{p}") for p in unheard))},
        "ratings": None, "places_ratings": ((FREE, 400), ((), 0))}
PARTS = [(a, "final") for a in ARMS if a != "ratings"] + [(a, h) for a in ("places", "dolphins", "around", "version2", "ratings", "places_ratings") for h in "ABCD"]
# Version 3 learns from every recording of more_places.py. Four more models each leave out one group of places, so that every place can be judged by a
# model that never heard it. Trips and recorders of the same days are in one group: the same people, boats and weather
GROUPS = {"1": (LGK21, SC1, "Pinger20240524", "Irrawaddy20230707"), "2": (LGK25, "Porpoise2025", "Pinger20250320", "Irrawaddy20230819", "Dolphin20220316"),
          "3": (LGK23, "Datai2024", SC6, "Dolphin20230207", "Dolphin20230210"), "4": ("NoAnimals2025", "Dolphin20200209", "Dolphin20220618", "Dolphin20230603")}
NO_TRIPS = (LGK21, LGK23, LGK25, "Datai2024", "NoAnimals2025", "Porpoise2025")                         # no dolphins were followed there. The others are trips to dolphins
LEFT_OUT = {"version3": (), **{f"version3_without_{g}": v for g, v in GROUPS.items()}}
PARTS += [(a, "final") for a in LEFT_OUT] + [("version3", h) for h in "ABCD"]
place = lambda f: f.name.split("__")[0]
files = lambda: sorted([*(WORK / "elsewhere").glob("*.npz"), *(WORK / "dolphins").glob("*.npz")])


def heard(f, pitch_around=False, side=False):
    h = np.load(f)
    return np.concatenate((h["x"], h["near"], *([around.surroundings(h["x"], h["start"], h["end"])] if pitch_around else []), *([h["beside"], beside.company(h["beside"][:, 0], h["start"], h["end"])] if side else [])), 1)


def matrix(d, pitch_around=False, side=False):
    """The same measurements for a month at the dugong site."""
    return np.concatenate((N.matrix(d["t"]), *([d["t"]["around"]] if pitch_around else []), *([d["t"]["beside"]] if side else [])), 1)


def negatives(names, total, pitch_around=False):
    """Each recording counts with the square root of what was heard in it, so that one chorus cannot own the model."""
    x = [heard(f, pitch_around) for f in files() if place(f) in names]
    x = [v for v in x if len(v)]
    if not x:
        return np.zeros((0, len(N.describe.NAMES) + len(T.NEAR) + len(around.NAMES) * pitch_around)), np.zeros(0)
    w = np.concatenate([np.full(len(v), len(v) ** -0.5) for v in x])
    return np.concatenate(x), w * total / w.sum()


def elsewhere(*groups):
    """The same recordings one by one, for recipe.py. groups: (places, their weight), then (meetings with dolphins, their weight)."""
    out = []
    for meeting, (names, total) in enumerate(groups):
        rows = [(dict(np.load(f)), heard(f, True)) for f in files() if place(f) in names]
        rows = [(h, m) for h, m in rows if len(m)]
        out += [(h, m, np.full(len(m), len(m) ** -0.5) * total / sum(len(q) ** 0.5 for _, q in rows), bool(meeting)) for h, m in rows]
    return out


def everywhere(out=(), total=1200):
    """Every recording of more_places.py for recipe.py, without the places `out`. All places together have this weight, and all trips together the same.

    Within a place or a trip, a recording counts with the square root of what was heard in it. Every trip counts the same, however long it was.
    """
    rows = [(place(f), dict(np.load(f)), heard(f, True, True)) for f in sorted((WORK / "more").glob("*.npz")) if place(f) not in out]
    rows, size = [r for r in rows if len(r[2])], defaultdict(float)
    for p, _, m in rows:
        size[p] += len(m) ** 0.5
    trips = [p for p in size if p not in NO_TRIPS]
    share = lambda p: 1 / size[p] / len(trips) if p in trips else 1 / sum(v for q, v in size.items() if q in NO_TRIPS)
    return [(h, m, np.full(len(m), len(m) ** 0.5 * share(p) * total / len(m)), trip) for trip in (False, True) for p, h, m in rows if (p in trips) == trip]


def never_heard(arm, p):
    """The naming model of this version that never heard this place or trip."""
    if arm.startswith("version3"):
        arm = next(f"{arm}_without_{g}" for g, v in GROUPS.items() if p in v)
    elif p in unheard:
        arm = f"{arm}_without_{p}"
    return N.load(TAUGHT / f"names_{arm}_final.npz")


def fit(x, y, w, fold, xn, wn, known=None):
    """The tool's own recipe (name.unlabelled) with extra rows that are certainly not calls. `known` marks such rows inside x."""
    known = np.zeros(len(y), bool) if known is None else known
    first = np.full(len(y), np.nan)
    for f in np.unique(fold):
        a = fold != f
        first[~a] = N.apply(N.fit(np.r_[x[a], xn], np.r_[y[a], np.zeros(len(xn), int)], np.r_[w[a], wn], bags=2), x[~a])
    p = 1 / (1 + np.exp(-first))
    m, u = y == 1, (y == 0) & ~known
    rate = np.median(p[m])
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[u]
    rows = np.concatenate((x[m], x[u], x[u], x[known], xn))
    side = np.r_[np.ones(m.sum() + len(share)), np.zeros(len(share) + known.sum() + len(xn))]
    load = np.r_[w[m], share, 1 - share, w[known], wn]
    use = load > 1e-3
    return N.fit(rows[use], side[use], load[use])


def part(arm, held):
    d, side = april("april_b"), arm in LEFT_OUT
    wide = side or arm.startswith(("around", "version2"))
    x, y, g = matrix(d, wide, side), N.target(d["t"]), d["group"]
    if side:
        m, kind, marked = recipe.teach(held, everywhere(LEFT_OUT[arm]), **recipe.VERSION3)
    elif arm.startswith("version2"):
        m, kind, marked = recipe.teach(held, elsewhere(*ARMS[arm]), **recipe.VERSION2)
    else:
        known = None
        if "ratings" in arm:
            known = np.isin(d["code"], ("N", "O"))
            y = np.where(d["code"] == "C", 1, np.where(known, 0, y))
        (p, wp), (e, we) = ARMS[arm] or (((), 0), ((), 0))
        a, b = negatives(p, wp, wide), negatives(e, we, wide)
        w, tr = N.weights(d["t"], y), (y >= 0) & (g != held)
        m = fit(x[tr], y[tr], w[tr], g[tr], np.concatenate((a[0], b[0])), np.concatenate((a[1], b[1])), known[tr] if known is not None else None)
        kind, q = N.logistic(), np.isin(d["word"], KINDS) & (g != held)
        kind.fit(x[q], d["word"][q] == "trill")
        marked = int(q.sum())
    TAUGHT.mkdir(exist_ok=True)
    if wide:                                                          # as plain arrays, for the tool
        N.save(TAUGHT / f"names_{arm}_{held}.npz", dict(N.pack(m, kind), marks=marked, features=np.array(MEASURED[:x.shape[1]])))
    if held == "final":
        out = {"june": N.apply(m, matrix(june(), wide, side))}
        out |= {f.name.removesuffix(".npz").removesuffix(".ch1"): N.apply(m, v) if len(v) else np.zeros(0) for f in files() for v in [heard(f, wide)]} if not side else {}
        np.savez(TAUGHT / f"{arm}.npz", **out)
    else:
        np.save(TAUGHT / f"{arm}_{held}.npy", N.apply(m, x[g == held]))


def on_april(arm):
    d = april("april_b")
    s = np.full(len(d["score"]), np.nan)
    for h in "ABCD":
        s[d["group"] == h] = np.load(TAUGHT / f"{arm}_{h}.npy")
    return s


def report():
    d, u, table = april("april_b"), june(), []
    refs, now = marks("june"), dict(np.load(WORK / "elsewhere_scores.npz"))
    now["june"] = u["score"]
    print("Rows listed at the score that gives 923 rows in June. * the model was taught with this one")
    for arm in ("now", *[a for a, h in PARTS if h == "final" and a in ARMS]):
        z = now if arm == "now" else np.load(TAUGHT / f"{arm}.npz")
        cut = np.sort(z["june"])[::-1][922]
        f = listed(refs, u, np.flatnonzero(z["june"] >= cut))[1]
        seen = () if arm == "now" else (*ARMS[arm][0][0], *ARMS[arm][1][0])
        row = dict(taught_with=arm, june_chirps=f["chirp"], june_trills=f["trill"])
        for q in (*FREE, PERLIS, SC1, SC6):
            row[q] = f"{sum(int((z[k] >= cut).sum()) for k in now if k.split('__')[0] == q)}{'*' if q in seen else ''}"
        table.append(row)
        print("  ", row)
    save("teaching_places.tsv", table)
    table = []
    print("April, dates held out, best 2,959 rows")
    for arm in ("now", "ratings", "places", "places_ratings", "dolphins", "around", "version2"):
        e = d if arm == "now" else dict(d, score=on_april(arm))
        for n in (1850, 2466, 2959):
            rows = top(e, n)
            f = listed(marks("april"), e, rows)[1]
            p, lo, hi, k = real_share(e, rows)
            table.append(dict(taught_with=arm, rows=n, chirps_found=round(f["chirp"] / 834, 3), trills_found=round(f["trill"] / 240, 3), clear_call=round(p, 3), low90=round(lo, 3), high90=round(hi, 3), ratings=k))
            if n == 2959:
                print("  ", table[-1])
    save("teaching_april.tsv", table)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "run":
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        waiting, running = [p for p in PARTS if len(sys.argv) < 3 or p[0].split("_without_")[0] in sys.argv[2:]], []
        while waiting or running:
            while waiting and len(running) < 10:
                running.append(subprocess.Popen([sys.executable, __file__, "part", *waiting.pop(0)], env=env))
            if running.pop(0).wait():
                sys.exit("a part failed")
    elif what == "part":
        part(*sys.argv[2:4])
    else:
        report()
