"""Import only the completed April line geometry from the independent signal-machine run."""
import importlib.util
import csv
from collections import Counter
import numpy as np

from listen import HERE, OUT, ARCHIVE, SR, read, save, digest

MACHINE = HERE.parent / "20261212_signal_machine"
ORIGINAL = MACHINE / "artifacts/heard/june_a/real"
DT = 256 / SR


def read_record(path, frames):
    with np.load(path, allow_pickle=False) as z:
        assert abs(float(z["seconds"]) - frames/SR) < 1e-6
        data = {k: z[k] for k in z.files}
    events = []
    for i, score in enumerate(data["score"]):
        a, b = data["offset"][i:i+2]
        e = {name: data[name][a:b] for name in ("frame", "freq", "odds", "slope")}
        e.update(id=i, score=float(score), order=data["order"][i],
                 start=float((e["frame"][0]-.5)*DT), end=float((e["frame"][-1]+.5)*DT))
        events.append(e)
    return events


def snapshot():
    # The worker's grouping procedure receives only the oscillator trajectories.
    path = MACHINE / "calls.py"
    spec = importlib.util.spec_from_file_location("group_april_lines", path)
    calls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calls)
    inv = read(ARCHIVE / "inventory.json")["recordings"]
    rows, source, rec = [], {}, []
    for key, meta in sorted(inv.items()):
        if not meta["frames"]:
            continue
        p = ORIGINAL / (key + ".npz")
        source[key] = digest(p)
        items = calls.group(read_record(p, meta["frames"]))
        rows += items
        rec.extend([key]*len(items))
    assert len(rows) == 11112
    arrays = {k: np.concatenate([e[k] for e in rows]) for k in ("frame", "freq", "odds", "slope")}
    arrays.update({k: np.array([e[k] for e in rows]) for k in
                   ("score", "line_score", "lines", "harmonic", "order")})
    dest = OUT / "lines.npz"
    np.savez_compressed(dest, **arrays, rec=np.array(rec),
                        offset=np.cumsum([0] + [len(e["frame"]) for e in rows]))
    save(OUT / "line_inputs.json", dict(source=source, grouping_sha256=digest(path),
         weights_sha256=digest(MACHINE / "artifacts/ears/june_a.pt"), output=digest(dest),
         origin="dugong_opus_sig-mach, june_a, grouped April real predictions only",
         training="6000 steps, 10 h of unlabelled June background plus synthetic voices"))


def load_lines():
    dest = OUT / "lines.npz"
    assert digest(dest) == read(OUT / "line_inputs.json")["output"]
    with np.load(dest, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    records = {k: [] for k in read(ARCHIVE / "inventory.json")["recordings"]}
    for i, key in enumerate(data["rec"]):
        a, b = data["offset"][i:i+2]
        e = {name: data[name][a:b] for name in ("frame", "freq", "odds", "slope")}
        e.update({k: data[k][i] for k in ("score", "line_score", "lines", "harmonic", "order")})
        # Fixed margin for a quantized, sometimes horizontal dominant line.
        freq = e["freq"]
        width = max(150., .08 * np.median(freq))
        e.update(start=(e["frame"][0]-.5)*DT, end=(e["frame"][-1]+.5)*DT,
                 low=max(0., freq.min()-width), high=freq.max()+width, index=i)
        records[str(key)].append(e)
    return records


def diagnose():
    from evaluate import reference, measure, top_mask, Scored, match, intervals
    files = []
    cases = []
    for key, ev in load_lines().items():
        rec = reference()[key]
        rows = np.array([[e["start"], e["end"], e["low"], e["high"], 0., 0.,
                          .5*(e["start"]+e["end"]), 0.] for e in ev]).reshape(-1, 8)
        score = np.array([e["odds"].mean()*min(1, (e["frame"][-1]-e["frame"][0]+1)/8)
                          for e in ev])
        files.append(Scored(rec, rows[:0], rows[:0], rows, score))
        matched = {i for i, _, _ in match(intervals(rec.targets), rows[:, :2], .30)}
        for i, r in enumerate(rec.targets):
            compatible = [e for e in ev if e["start"] < r.end and e["end"] > r.start
                          and e["low"] < r.high and e["high"] > r.low]
            def coverage(e):
                overlap = min(e["end"], r.end)-max(e["start"], r.start)
                return overlap / min(r.end-r.start, e["end"]-e["start"])
            best = max(compatible, key=coverage, default=None)
            status = "hit"
            if i not in matched:
                if best is None or coverage(best) < .5:
                    status = "no_piece"
                elif best["end"]-best["start"] > r.end-r.start:
                    status = "longer"
                else:
                    status = "shorter"
            cases.append(dict(recording=key, selection=r.selection, kind=r.kind, status=status,
                              nearest=best["index"] if best else -1))
    report = {str(n): measure(files, top_mask(files, n)) for n in (247, 1233, 6166, 11112)}
    assert [report[str(n)]["tp"] for n in (247, 1233, 6166, 11112)] == [161, 549, 923, 932]
    report["association"] = {k: Counter(r["status"] for r in cases if r["kind"] == k)
                             for k in ("chirp", "trill")}
    print(report["association"], flush=True)
    save(OUT / "line_check.json", report)
    with (OUT / "line_cases.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    snapshot()
    diagnose()
