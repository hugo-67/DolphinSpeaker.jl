"""Are the doubtful sounds chance patterns? The same minutes with every tone destroyed, through the same tool.

Random sign flips every 0.7 ms on average destroy any tone and keep every snap, splash and swell. What the tool still lists
is what noise alone can do. For each month: the ten recordings with the most listed calls that nobody had marked.

    python scripts/scrambled.py hear june [0 1 2]     # any of the recordings 0-9. Needs the GPU, about 12 s each
    python scripts/scrambled.py hear april
    python scripts/scrambled.py report                # writes data/scrambled.tsv
"""
import sys

from added import *

OUT = KEPT / "scrambled"


def picked(month):
    d, refs = (april("april_b"), marks("april")) if month == "april" else (june(), marks("june"))
    free = [str(d["rec"][i]) for i in np.flatnonzero(d["score"] >= d["cut"]) if not any(a < d["end"][i] and b > d["start"][i] for a, b, *_ in refs.get(d["rec"][i], []))]
    names, n = np.unique(free, return_counts=True)
    return d, names[np.argsort(-n, kind="stable")[:10]]


def run(month, which):
    import data
    import voice
    (d, chosen), listen = picked(month), Listener()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in which:
        w, q, rows = ear.whitened(data.read(chosen[n])), d["rec"] == chosen[n], []
        for seed in (1, 2):
            ev, x = listen(voice.scramble(w, SR, period=0.0007, seed=seed))
            rows.append(measurements(ev, x) if ev else np.zeros((0, len(MEASURED)), np.float32))
            torch.cuda.empty_cache()
        np.savez_compressed(OUT / f"{month}_{n}.npz", hours=len(w) / SR / 3600, heard=int(q.sum()), listed=int((d["score"][q] >= d["cut"]).sum()), rows=np.concatenate(rows).astype(np.float32))
        print(chosen[n], flush=True)


def report():
    table, listed_by = [], lambda v, rows: int((N.who(N.chances(tool(v)[0], given(tool(v)[0], rows)), tool(v)[1]) > 0).sum())
    for month in ("april", "june"):
        z = [dict(np.load(p)) for p in sorted(OUT.glob(f"{month}_*.npz"))]
        rows = np.concatenate([q["rows"] for q in z])
        table.append(dict(month=month, recordings=len(z), **{k: round(float(sum(q[k] for q in z)), 1) if k == "hours" else int(sum(q[k] for q in z)) for k in ("hours", "heard", "listed")}, heard_scrambled=len(rows),
                          **{f"listed_by_version_{v}": listed_by(v, rows) for v in (1, 2, 3)}, times_scrambled=2))
        print("  ", table[-1])
    save("scrambled.tsv", table)


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    report() if what == "report" else run(more[0], [int(v) for v in more[1:]] or range(10))
