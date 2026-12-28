"""How loud must a call be before the tool lists it? Alone, and inside a run of calls.

June calls, which neither the ear nor the names have ever used, are redrawn from their own contour and loudness curve,
set to a known level and added to recordings that hold no marked call. Level: signal-to-noise ratio of one
21 ms look at the loudest point of the call. This is the recall check that needs no annotation.

    python scripts/how_loud.py hear 0 1 2                          # quiet June recordings 0-13, any split. Needs the GPU, about 15 s each
    python scripts/how_loud.py hear RECORDINGS RESULTS 0 1 2       # the same in any folder that find_calls2.py has been run on
    python scripts/how_loud.py report                              # each version: data/how_loud.tsv (the first), how_loud_v2.tsv, how_loud_v3.tsv
    python scripts/how_loud.py report RESULTS [TABLE]              # version 3: writes RESULTS/how_loud/how_loud.tsv, or this table
"""
import sys

from added import *

LEVELS = [4, 6, 8, 10, 12, 14, 16, 18]


def fewest(recordings, results):
    """The 14 recordings with the fewest voices, at least 45 minutes long."""
    seen = []
    for p in sorted((results / "heard").rglob("*.npz")):
        with np.load(p) as h:
            stem = p.relative_to(results / "heard").as_posix().rsplit(".ch", 1)[0]
            if float(h["seconds"]) > 2700:
                seen.append((len(h["start"]), next(f"{stem}{e}" for e in (".flac", ".wav", ".WAV", ".FLAC") if (recordings / f"{stem}{e}").exists())))
    return [k for _, k in sorted(seen)[:14]]


def run(which, recordings=None, results=None):
    d = june()
    known, listen = bank(d), Listener()
    if results:
        names, out, read = fewest(recordings, results), results / "how_loud", lambda k, a, n: sound(recordings / k, a, n)
    else:
        import data
        names, out, read = quiet(d), KEPT / "june", data.read
    for n in [n for n in which if n < len(names)]:
        rng, notes = np.random.default_rng(100 + n), Notes()
        for part in range(3):
            w = ear.whitened(read(names[n], 300 + 800 * part, 780.0))
            base, bx = listen(w)
            busy = [(e["start"], e["end"]) for e in base]
            for mode, size in (("alone", 1), ("in a run", 6)):
                for k in KINDS:
                    add, groups = scatter(rng, len(w), known[k], d, size, LEVELS, busy)
                    notes.groups(f"{k}|{mode}", groups, base, bx, *listen(w + torch.as_tensor(add, device=w.device)))
        notes.save(out / f"{n}.npz")
        print(names[n], flush=True)


def table(paths, names, cut):
    out = judge(paths, names, cut)
    rows = []
    for t, (n, heard, dugong, either, dolphin) in out.items():
        call, where, db = t.split("|")
        rows.append(dict(call=call, where=where, level_db=int(db), added=int(n), heard=round(heard / n, 3), listed=round(dugong / n, 3), dolphin_or_dugong=round(either / n, 3), dolphin=round(dolphin / n, 3)))
    rows.sort(key=lambda r: (r["call"], r["where"], r["level_db"]))
    return rows


def report(results=None, to=None):
    paths = sorted((results / "how_loud" if results else KEPT / "june").glob("*.npz"))
    new = table(paths, *tool(3))
    if results:
        with (to or results / "how_loud" / "how_loud.tsv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(new[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(new)
    else:
        save("how_loud.tsv", [{k: v for k, v in r.items() if "dolphin" not in k} for r in table(paths, *tool(1))])          # version 1 knows no dolphins
        save("how_loud_v2.tsv", table(paths, *tool(2)))
        save("how_loud_v3.tsv", new)
        d = june()
        kind = on_marks(d)
        level = {k: np.round(np.percentile(d["t"]["x"][kind == k][:, COL["peak_db"]], [5, 25, 50, 75, 95]), 1).tolist() for k in KINDS}
        (DATA / "level_of_marked_june_calls.json").write_text(json.dumps(level))
        print("level of June's marked calls, 5/25/50/75/95%:", level)
    print(len(paths), "recordings, version 3")
    for r in new:
        print("  ", r)


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    folders = [Path(v) for v in more if not v.isdigit()]
    if what == "hear":
        run([int(v) for v in more if v.isdigit()] or range(14), *folders)
    else:
        report(*folders)
