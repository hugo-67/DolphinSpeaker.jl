"""Versions 2 and 3 of the tool: put the naming model together, then check that the tool itself gives the measured numbers.

    python scripts/teach.py run version3               # a few minutes: teaches with April's marks and every place without dugongs
    python scripts/versions.py make 3                  # writes artifacts/version3/names_v3.npz and compares it with the tool's own
    python scripts/versions.py make 3 store            # and puts it into the tool's weights/
    python scripts/versions.py accept 3 [RESULTS]      # RESULTS holds D1_080426, D1_120426, D1_180626 from find_calls2.py run

April is always scored by a model that never saw the marks of that date.
"""
import sys

from common import *
from fixes import LABEL, by_tool, lines_at, named, nth, on_april
from june_verdicts import on_mark, verdicts
import vetting as V

CREDIT = dict(C=1.0, P=0.5, U=0.5, N=0.0, O=0.0)
DRIVE = recordings().parents[4] / "data_res/dolphin/marecet/drc"
RUNS = {2: DRIVE / "dugong_calls_20261227_v2", 3: DRIVE / "dugong_calls_20261228_v3"}                 # on the drive, or in artifacts/version3/runs, made by rebuild.py
PERLIS = DRIVE.parent / "perlis" / "dugong_calls_20261228_v3"
weights = lambda v: SM / "weights" / f"names_v{v}.npz"


def curve(score, y, w):
    """(a, b) of 1 / (1 + exp(-(a + b * score))), fitted to verdicts between 0 and 1."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6).fit(np.r_[score, score][:, None], np.r_[np.ones(len(y)), np.zeros(len(y))], sample_weight=np.r_[w * y, w * (1 - y)])
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def rated(month, score, cut, arm):
    """Score of the call a rated sound belongs to, your verdict, and how many listed calls it stands for."""
    rows, lead, span, g, _ = by_tool(month, cut, arm=arm)
    if month == "april":
        d = april("april_b")
        i = lead[d["code"][lead] != ""]
        return score[i], np.array([CREDIT[c] for c in d["code"][i]]), d["weight"][i]
    said, stands = verdicts()
    touch, handling = on_mark(lead, span)
    m = lead[touch & ~handling]
    v = [(score[lead[n]], y, stands[band]) for n, q in enumerate(g) for i in q for band, y in [said.get(int(rows[i]), (None, None))] if band]
    s, y, w = map(np.array, zip(*v))
    return np.r_[score[m], s], np.r_[np.full(len(m), V.MARKED_ARE_REAL), y], np.r_[np.ones(len(m)), w]


def make(v, store=False):
    arm, out = f"version{v}", WORK / f"version{v}"
    a, j = named("april", arm)[2], named("june", arm)[2]
    assert max(np.abs(a - on_april(arm)).max(), np.abs(j - np.load(WORK / "taught" / f"{arm}.npz")["june"]).max()) < 1e-9       # stored as plain arrays, the models give the same scores
    names, cuts = N.load(WORK / "taught" / f"names_{arm}_final.npz"), [nth(a, n) for n in lines_at(arm).values()]
    fits = []
    for month, s in (("april", a), ("june", j)):
        x, y, w = rated(month, s, cuts[1], arm)
        fits.append(curve(x, y, w))
        p = 1 / (1 + np.exp(-(fits[-1][0] + fits[-1][1] * x)))
        part = [(lo, hi, (x >= lo) & (x < hi)) for lo, hi in ((cuts[1], -1), (-1, cuts[0]), (cuts[0], 99))]
        print(f"{month}: curve {fits[-1]}, {len(x)} rated or marked. Said and predicted by score:", [(round(lo, 1), round((w * y)[q].sum() / w[q].sum(), 2), round((w * p)[q].sum() / w[q].sum(), 2)) for lo, hi, q in part])
    made = out / weights(v).name
    out.mkdir(exist_ok=True)
    N.save(made, dict(names, cuts=np.array(cuts), chance=np.array(fits)))
    print("cuts", cuts)
    for_weights(made, store)


def accept(v, results=None):
    """The tool's own run, judged like the measurements in fixes.py. Keeps one row per call for the diary.

    The measurements come from the model that `make` put together here. In the folder where the tool's model was taught that is the same file. Taught again from
    an empty copy, version 3 is not: `beside` is off by up to 0.005 dB, because it was once kept in half precision, and one in thirty borderline sounds changes sides.
    """
    import find_calls2 as F2
    arm, out = f"version{v}", WORK / f"version{v}"
    results = Path(results) if results else next(p for p in (RUNS[v], out / "runs") if (p / "D1_180626" / "calls.csv").exists())
    print("reading", results)
    tools, final, inv, ok, kept = N.load(weights(v)), N.load(out / weights(v).name), __import__("data").inventory(), True, []
    held = {g: dict(N.load(WORK / "taught" / f"names_{arm}_{g}.npz"), cuts=final["cuts"], chance=final["chance"]) for g in "ABCD"}
    want = {(r["month"], r["list"]): r for r in csv.DictReader((DATA / "before_after.tsv").open(), delimiter="\t")}
    for month, folders in (("april", ("D1_080426", "D1_120426")), ("june", ("D1_180626",))):
        rec, span, members, ev, seen, hours = [], [], [], [], 0, 0.0
        for folder in folders:
            files = sorted((results / folder / "heard").glob("*.npz"))
            with (results / folder / "calls.csv").open() as f:
                by_tool_ = [r["type"] for r in csv.DictReader(f)]
            again = []
            for n, p in enumerate(files):
                key = f"{folder}/{p.name.split('.ch')[0]}.flac"
                h = dict(np.load(p))
                hours += float(h["seconds"]) / 3600
                seen += len(h["start"])
                again += [c["type"] for c in F2.whole(tools, h, float(tools["cuts"][1]))[0]]
                for c in F2.whole(final if month == "june" else held[inv[key]["group"]], h, float(final["cuts"][1]))[0]:
                    if c["type"] not in F2.DUGONG or n == 0 and c["start"] < 180:          # people talk while the recorder goes in, left out in all measurements
                        continue
                    rec.append(key)
                    span.append((c["start"], c["end"]))
                    members.append(range(len(ev), len(ev) + len(c["lines"])))
                    ev += [dict(start=h["start"][i], end=h["end"][i], frame=h["frame"][h["at"][i]:h["at"][i + 1]], freq=h["freq"][h["at"][i]:h["at"][i + 1]]) for i in c["lines"]]
                    kept.append((key, c["start"], c["end"], c["type"], c["score"]))
            # the rule for "dolphin or dugong?" became stricter after version 2 had run, so there only the dugong calls must agree
            compared = [sum(v == 3 or t in F2.DUGONG for t in ts) for ts in (by_tool_, again)]
            ok &= compared[0] == compared[1]
            print(f"{folder}: {len(files)} recordings, {compared[0]} {'entries' if v == 3 else 'dugong calls'} in calls.csv, {compared[1]} when counted again from what was heard")
        found = count(marks(month), rec, span, members, ev)[1]
        w = want[month, LABEL[arm]]
        same = abs(len(rec) - int(w["rows"])) <= 0.01 * int(w["rows"]) and all(abs(found[k] - int(w[f"{k}s_found"])) <= 2 for k in KINDS)
        ok &= same
        print(f"{month}: {hours:.1f} h, the tool lists {len(rec)} calls and finds {found['chirp']} chirps and {found['trill']} trills. Measured: {w['rows']}, {w['chirps_found']}, {w['trills_found']}. {'SAME' if same else 'DIFFERENT'}")
    out.mkdir(exist_ok=True)
    (out / "calls.json").write_text(json.dumps(kept))
    print("ACCEPTED" if ok else "NOT ACCEPTED")
    return ok


if __name__ == "__main__":
    what, v, *more = sys.argv[1:]
    if what == "make":
        make(int(v), "store" in more)
    elif not accept(int(v), *more):
        sys.exit(1)
