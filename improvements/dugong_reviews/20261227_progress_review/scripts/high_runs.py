"""Does the tool take a dugong that calls high for a dolphin? Runs of June chirps at their own pitch and moved up, added to
quiet June recordings, 14 to 18 dB above the background. No annotation needed.

    python scripts/high_runs.py hear 0 1 2     # any of the rounds 0-2, twelve recordings each. Needs the GPU, a minute each
    python scripts/high_runs.py report         # writes data/high_runs.tsv, and data/high_sounds.tsv: what April's own high sounds look like

In high_sounds.tsv every date is judged by the model that never saw its marks, and so are the moved chirps next to it.
"""
import sys

from added import *

MOVED = {1.0: "own, 3.3-4.7 kHz", 1.5: "5-7 kHz", 2.1: "7-10 kHz", 2.6: "8.6-12 kHz"}
OUT = KEPT / "high_runs"


def run(which):
    d = june()
    ids = [i for i, _ in bank(d, ("chirp",))["chirp"] if 3300 < 2 ** d["t"]["x"][i, around.PITCH] < 4700]
    moved = lambda i, k: dict(d["ev"][i], freq=np.asarray(d["ev"][i]["freq"]) * k)
    known = {k: [(moved(i, k), redraw(moved(i, k), d["t"]["env"][i])) for i in ids] for k in MOVED}
    listen, names = Listener(), quiet(d)
    import data
    for round_ in which:
        notes = Notes()
        for n in range(12):
            w = ear.whitened(data.read(names[n], 300, 780.0))
            for k in MOVED:
                for size in (6, 40):
                    rng, add, g, at = np.random.default_rng([n, round_, int(10 * k), size]), np.zeros(len(w), np.float32), [], 200.0
                    for _ in range(size):
                        e, s = known[k][rng.integers(len(ids))]
                        g.append(put(add, at, s, rng.choice([14, 16, 18]), e))
                        at += len(s) / SR + rng.uniform(0.35, 0.6)
                    ev, fx = listen(w + torch.as_tensor(add, device=w.device))
                    m = measurements(ev, fx)
                    for c in g:
                        notes.add(f"{k}|{size}", m[along(ev, c)])
        notes.save(OUT / f"{round_}.npz")
        print("round", round_, flush=True)


def report():
    first, old, new = (judge(sorted(OUT.glob("*.npz")), *tool(v)) for v in (1, 2, 3))
    rows = []
    for t, (n, heard, dugong, either, dolphin) in sorted(new.items(), key=lambda q: [float(v) for v in q[0].split("|")]):
        k, size = t.split("|")
        rows.append(dict(moved_to=MOVED[float(k)], chirps_in_the_run=int(size), added=int(n), heard=round(heard / n, 3), listed_by_version_1=round(first[t][2] / n, 3), listed_by_version_2=round(old[t][2] / n, 3),
                         listed_by_version_3=round(dugong / n, 3), dolphin_or_dugong=round(either / n, 3), dolphin=round(dolphin / n, 3)))
    save("high_runs.tsv", rows)
    print((DATA / "high_runs.tsv").read_text())
    at_the_site()


def at_the_site(low=7000, high=10000, many=15):
    """Recordings of April with so many listed sounds at this pitch, and how many of these look like dolphins. Next to it the same for the moved chirps."""
    import find_calls2 as F2
    from answers import SITE, deployment, like_the_tool, load
    from teach import TAUGHT
    group, rows = __import__("data").inventory(), []
    held = {g: like_the_tool(N.load(TAUGHT / f"names_version3_{g}.npz")) for g in "ABCD"}
    moved = {g: judge(sorted(OUT.glob("*.npz")), m, float(m["cuts"][1]))["2.1|40"] for g, m in held.items()}
    for name in ("April2026_first", "April2026_second"):
        for p, kept in deployment(name)[1].items():
            g = group[f"{SITE[name]}/{p.name}"]["group"]
            found = [c["type"] for c in F2.whole(held[g], load(kept), float(held[g]["cuts"][1]))[0] if low <= (c["low"] + c["high"]) / 2 < high]
            if len(found) >= many:
                like, (_, _, dugong, either, dolphin) = sum(t in (F2.DOLPHIN, F2.EITHER) for t in found), moved[g]
                rows.append(dict(day=int(p.stem[6:8]), hour=int(p.stem[9:11]), sounds=len(found), look_like_dolphins=round(like / len(found), 2), moved_chirps_look_like_dolphins=round((either + dolphin) / (dugong + either + dolphin), 2)))
    save("high_sounds.tsv", rows)
    print((DATA / "high_sounds.tsv").read_text())


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run([int(v) for v in sys.argv[2:]] or range(3))
