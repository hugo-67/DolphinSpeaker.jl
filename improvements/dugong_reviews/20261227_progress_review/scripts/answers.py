"""The tool's report about every deployment and trip on the drive: is it right, and would the tool have heard dugongs there? Step 7 of the plan.

    python scripts/answers.py hear [NAME...]     # the self-test of each, kept in artifacts/answers/. Needs the GPU, 5 GB and about a minute each
    python scripts/answers.py report             # the pages, into the same folder, data/answers.tsv, and data/dolphin_company.tsv

Places and trips without dugongs are judged by models that never heard them (teach.GROUPS). The dugong site and Perlis-Kedah are judged by the finished
model. It never learned from June or from Perlis-Kedah. April it was taught with, so April's answer is no test.

dolphin_company.tsv is why recordings are left out by their share of dolphin-like sounds (`whistled` in the tool's report.py): every recording with three or
more strict entries, and how many sounds in it look like dolphins. There, April is judged by models that never saw that date.
"""
from concurrent.futures import ProcessPoolExecutor
import sys

from common import *
from compared import like_the_tool, load
from more_places import MORE, every
import report as R
import selftest
from teach import TAUGHT, never_heard
from versions import PERLIS, RUNS, weights

OUT = WORK / "answers"
SITE = {"June2026": "D1_180626", "April2026_first": "D1_080426", "April2026_second": "D1_120426"}
NAMES = (*SITE, "PerlisKedah2022", *MORE)
SAID = {"yes": "Dugongs very likely called here", "perhaps": "Perhaps, look at the pictures", "no": "No sign of dugongs", "short": "No sign, but too few hours to be sure", "open": "Cannot answer"}


def deployment(name):
    """Its folder, {recording: file with what was heard in it}, and the naming model that may judge it."""
    if name in MORE:
        return MORE[name], {p: kept for kept, p in every(name) if kept.exists()}, like_the_tool(never_heard("version3", name))
    runs = next(p for p in (RUNS[3], WORK / "version3" / "runs") if (p / "D1_180626" / "calls.csv").exists())
    folder, results = (recordings() / SITE[name], runs / SITE[name]) if name in SITE else (recordings().parent / "June 2022 - Perlis-Kedah", next(p for p in (PERLIS, WORK / "version3" / "runs" / "perlis") if (p / "calls.csv").exists()))
    kept = {p: results / "heard" / p.relative_to(folder).with_suffix(".ch1.npz") for p in sorted(folder.rglob("*")) if p.suffix.lower() in (".flac", ".wav")}
    return folder, {p: f for p, f in kept.items() if f.exists()}, N.load(weights(3))


def half(percent):
    """How much fainter than June's marked calls, in dB, a call can be until only half of them are left."""
    return round(float(np.interp(-50, -np.asarray(percent), [-db for db in selftest.FAINTER])), 1)


def recut(rows, minutes):
    """The same sound as if the recorder had written files of this length."""
    at, strict, whistles, crowd, out = 0.0, [], [], [], []
    for r in rows:
        strict += [dict(c, start=c["start"] + at) for c in r["strict"]]
        whistles += [t + at for t in r["whistles"]]
        crowd += [60 * m + 30 + at for m in r["crowd"]]
        at += 3600 * r["hours"]
    for a in np.arange(0, at, 60 * minutes):
        b = min(a + 60 * minutes, at)
        w = [t - a for t in whistles if a <= t < b]
        out.append(dict(hours=(b - a) / 3600, strict=[dict(c, start=c["start"] - a) for c in strict if a <= c["start"] < b], whistles=w, crowd=[int((t - a) // 60) for t in crowd if a <= t < b]))
    return out


def judged(name):
    folder, kept, names = deployment(name)
    z, site = load(OUT / f"{name}.npz"), json.loads(R.COMPARED.read_text())
    rows, (listed, noise) = R.gather(list(kept), folder, lambda p: load(kept[p]), names), R.shares(z, names)
    (OUT / f"{name}.html").write_text(R.compose(name, rows, listed, noise, float(z["noise_hours"]), site, [], 1), encoding="utf-8")
    use, usable, n = R.counted(rows)
    highest = max(p["strict"] / p["hours"] for p in site["places without dugongs"]["by_place"].values())
    said = R.answer(rows, highest)
    default, unheard = listed["default"]["all"], listed["unheard"]["all"]
    return dict(name=name, answer=SAID[said], same_with_files_of_5_minutes_to_24_hours=all(R.answer(recut(rows, m), highest) == said for m in (5, 10, 25, 60, 120, 360, 1440)), recordings=len(rows), hours=round(sum(r["hours"] for r in rows), 1), recordings_that_count=len(use), hours_that_count=round(usable, 1),
                strict=sum(len(r["strict"]) for r in rows), strict_that_count=sum(n), recordings_with_three_strict=sum(k >= R.STRONG for k in n), default=sum(len(r["default"]) for r in rows),
                added_calls=int((z["fainter"] == 0).sum()), listed_percent=default[0], in_strict_list_percent=listed["strict"]["all"][0], not_heard_percent=unheard[0], half_listed_until_dB=half(default), half_heard_until_dB=half([100 - v for v in unheard]),
                noise_hours=round(float(z["noise_hours"]), 1), listed_in_noise=noise)


def company(todo):
    """Strict entries of a recording outside the minutes with people or fish, and the sounds in it that look like dolphins."""
    name, kept, names = todo
    r = R.gather([kept], kept.parent, load, names)[0]
    return dict(name=name, strict_entries=sum(not c["crowd"] for c in r["strict"]), dolphin_like_sounds=len(r["whistles"]))


def every_recording():
    group, held = __import__("data").inventory(), {g: like_the_tool(N.load(TAUGHT / f"names_version3_{g}.npz")) for g in "ABCD"}
    for name in NAMES:
        _, kept, names = deployment(name)
        for p, f in kept.items():
            yield name, f, held[group[f"{SITE[name]}/{p.name}"]["group"]] if name.startswith("April") else names


if __name__ == "__main__":
    if sys.argv[1] == "hear":
        OUT.mkdir(parents=True, exist_ok=True)
        for name in sys.argv[2:] or NAMES:
            if not (OUT / f"{name}.npz").exists():
                kept = deployment(name)[1]
                z = selftest.run(list(kept), lambda p: load(kept[p]), say=lambda _: None)
                np.savez_compressed(OUT / f"{name}.tmp.npz", **z)
                (OUT / f"{name}.tmp.npz").replace(OUT / f"{name}.npz")
            print(name, flush=True)
    else:
        with ProcessPoolExecutor(6) as pool:
            table = list(pool.map(judged, NAMES))
            busy = [dict(r, for_each_strict_entry=round(r["dolphin_like_sounds"] / r["strict_entries"], 2)) for r in pool.map(company, every_recording(), chunksize=8) if r["strict_entries"] >= R.STRONG]
        save("answers.tsv", table)
        save("dolphin_company.tsv", sorted(busy, key=lambda r: (r["name"] not in SITE, r["for_each_strict_entry"])))
        for where, v in (("dugong site", [r["for_each_strict_entry"] for r in busy if r["name"] in SITE]), ("elsewhere", [r["for_each_strict_entry"] for r in busy if r["name"] not in SITE])):
            print(f"{where}: {len(v)} recordings with three or more strict entries, dolphin-like sounds for each: smallest {sorted(v)[:3]}, largest {sorted(v)[-3:]}")
        for r in table:
            print(f"{r['name']:18s} {r['answer']:38s} {r['hours']:5} h, count {r['hours_that_count']:5}  strong {r['recordings_with_three_strict']:2d} of {r['recordings_that_count']:3d}  listed {r['listed_percent']:5}%, strict {r['in_strict_list_percent']:5}%  not heard {r['not_heard_percent']:4}%"
                  f"  half listed {r['half_listed_until_dB']:4} heard {r['half_heard_until_dB']:4} dB fainter  noise {r['listed_in_noise']}")
