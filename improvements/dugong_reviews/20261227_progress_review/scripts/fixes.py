"""Before and after: the first list, then one repair at a time, up to versions 2 and 3.

April with dates held out, June at the score carried over from April. Versions 2 and 3 are sorted and joined by the tool's own code
(`by_tool`). Places without dugongs are in more_places.py.

    python scripts/fixes.py        # a minute. Writes data/before_after.tsv
"""
from common import *
import find_calls2 as F2                                                           # noqa: E402
import one_call                                                                    # noqa: E402
from repeats import as_calls
import teach
from teach import matrix, on_april

BEFORE, LABEL = "+ dolphins left out (27 December)", dict(version2="+ dolphins named, high calls taught = version 2", version3="+ taught by every other place, and by what sounds beside a line = version 3")
nth = lambda s, n: float(np.sort(s)[::-1][n - 1])
# the settings: heard lines per hour in April that reach the cut
RATES = dict(version2=dict(clean=10, balanced=26, complete=40), version3=dict(clean=10, balanced=28, complete=40))
lines_at = lambda arm: {k: int(v * HOURS["april"]) for k, v in RATES[arm].items()}


def tidy(d, cut, drop=True):
    """Listed rows without the almost level machine tones."""
    return np.flatnonzero((d["score"] >= cut) & ~(one_call.flat(d["low"], d["high"], d["start"], d["end"]) & drop))


def plain(d, score, cut, drop=True, merged=True):
    """A list with one score, as before version 2 knew dolphins: rows, and for each call its best row, span, members (positions in rows), lines."""
    e = dict(d, score=score)
    rows = tidy(e, cut, drop)
    return rows, *as_calls(e, rows, merged)


@lru_cache
def named(month, arm="version3"):
    """Chances, score, and chirp or trill of every sound at the dugong site by the tool's naming model. April by models that never saw the marks of that date."""
    d = april("april_b") if month == "april" else june()
    m, held = matrix(d, True, True), d["group"] if month == "april" else np.full(len(d["rec"]), "final")
    p, score, trill = np.zeros((len(m), 3)), np.zeros(len(m)), np.zeros(len(m), bool)
    for h in np.unique(held):
        q, names = held == h, N.load(teach.TAUGHT / f"names_{arm}_{h}.npz")
        p[q] = N.chances(names, given(names, m[q]))
        score[q], trill[q] = N.score(names, given(names, m[q]), p[q])
    return d, p, score, trill


def by_tool(month, cut, types=F2.DUGONG, arm="version3"):
    """The same as `plain`, sorted and joined by the tool. Only calls of these types."""
    d, p, score, trill = named(month, arm)
    kind, got = N.who(p, cut), []
    for r in np.unique(d["rec"]):
        q = np.flatnonzero(d["rec"] == r)
        lines = [(np.asarray(d["ev"][i]["frame"]), np.asarray(d["ev"][i]["freq"], float)) for i in q]
        got += [(q[c["best"]], (c["start"], c["end"]), q[c["lines"]]) for c in F2.calls({k: d[k][q] for k in ("start", "end", "low", "high")}, lines, kind[q], score[q], trill[q], p[q, 2]) if c["type"] in types]
    rows = np.unique(np.concatenate([np.zeros(0, int), *(g for _, _, g in got)]))
    return rows, np.array([b for b, _, _ in got], int), [s for _, s, _ in got], [np.searchsorted(rows, g).tolist() for _, _, g in got], [d["ev"][i] for i in rows]


def line(month, label, d, got, other=None):
    """One row of the table. other: the list with the sounds that could be either as well, and the number of dolphins.

    `real` leaves out the minutes in June when people handled the recorder. How many entries lie in them is a column of its own.
    """
    from june_verdicts import on_mark, real
    rows, lead, span, g, ev = got
    refs = marks(month)
    n = {k: sum(r[4] == k for v in refs.values() for r in v) for k in KINDS}
    f = count(refs, d["rec"][lead], span, g, ev)[1]
    row = dict(month=month, list=label, rows=len(lead), per_hour=round(len(lead) / HOURS[month], 1), chirps_found=f["chirp"], trills_found=f["trill"], chirps=round(f["chirp"] / n["chirp"], 3), trills=round(f["trill"] / n["trill"], 3))
    if month == "april":                                              # by your ratings of 18 December, unsure as half
        p, lo, hi, k = real_share(d, lead, half=("P", "U"))
        sure = real_share(d, lead)[0]
    else:                                                             # by your verdicts of 27 December
        p, lo, hi, sure, _, k = real(rows, g, lead, span)
    row |= dict(real=round(p, 3), low90=round(lo, 3), high90=round(hi, 3), sure_only=round(sure, 3), ratings=k, while_people_handled_it=int(on_mark(lead, span)[1].sum()) if month == "june" else "", dolphin_or_dugong="", dolphins="", chirps_found_with_these="", trills_found_with_these="")
    if other:
        (_, lead, span, g, ev), dolphins = other
        f = count(refs, d["rec"][lead], span, g, ev)[1]
        row |= dict(dolphin_or_dugong=len(lead) - row["rows"], dolphins=dolphins, chirps_found_with_these=f["chirp"], trills_found_with_these=f["trill"])
    print("  ", row)
    return row


def main():
    table, d, u = [], april("april_b"), june()
    arms = ("places", "dolphins", "around")
    taught, final = {k: on_april(k) for k in (*arms, *LABEL)}, {k: np.load(WORK / "taught" / f"{k}.npz") for k in arms}
    for month, q in (("april", d), ("june", u)):
        old, new = q["score"], {k: taught[k] if month == "april" else final[k]["june"] for k in arms}
        table += [line(month, "version 1", q, plain(q, old, q["cut"], False, False)), line(month, "+ one entry per call", q, plain(q, old, q["cut"], False)), line(month, "+ flat tones dropped", q, plain(q, old, q["cut"])),
                  line(month, "+ taught by place", q, plain(q, new["places"], nth(taught["places"], 2959))),
                  line(month, "tried: also taught with dolphins", q, plain(q, new["dolphins"], nth(taught["dolphins"], 2959))),
                  line(month, BEFORE, q, plain(q, new["around"], nth(taught["around"], 2959)))]
        for arm, label in LABEL.items():
            for setting in ("balanced", "clean", "complete"):
                cut = nth(taught[arm], lines_at(arm)[setting])
                table.append(line(month, label if setting == "balanced" else f"version {arm[-1]}, {setting}", q, by_tool(month, cut, arm=arm),
                                  (by_tool(month, cut, (*F2.DUGONG, F2.EITHER), arm), len(by_tool(month, cut, (F2.DOLPHIN,), arm)[1]))))
        table.append(line(month, "version 1, clean", q, plain(q, old, CLEAN if month == "june" else nth(d["score"], 1233), False, False)))
    for r in table:
        if "complete" in r["list"]:                                   # its weakest sounds were never rated
            r |= dict(real="", low90="", high90="", sure_only="", ratings="")
    save("before_after.tsv", table)


if __name__ == "__main__":
    main()
