"""Is a new naming model good enough? Every place, trip and group of dates is judged by a model that never heard it.

`finish` gives a model its cuts, and the curve for the chance in percent. `card` runs all checks, `compare` holds them against those of the model in use, and
`compared` is what the report about a deployment compares with.

Models always come as a list: the final one, and one for each group that was held out. What each has heard is written down in it.
"""
from collections import Counter, defaultdict

import numpy as np

from . import LOCAL, find, name as N, selftest
from .sound import FRAME

CHECKS = LOCAL / "checks"                                            # known calls that were added to recordings, and scrambled sound: what was heard then
AROUND = 0.25                                                        # seconds between a listed call and a mark that still belong together
LOUD = -3                                                            # dB against June: of the calls in the self-tests, those that are not fainter are counted
MORE, LESS = "more", "less"                                          # which is better
CONFUSED = 5.0                                                       # % of the marked whistles of a new species that may get the name of another dolphin

dugongs = lambda calls: [c for c in calls if c["type"] in N.KINDS]


def judge(models, r):
    """The first of these models that never heard this recording."""
    m = next((m for m in models if r["id"] not in m["heard"]), None)
    if m is None:
        raise SystemExit(f"{r['source']}: every model has heard {r['name']}, so nothing can test them there")
    return m


def judged(models, recordings):
    """The recordings, each with what a model says of its sounds that never heard it: chances (p), score, chirp or trill."""
    out = []
    for r in recordings:
        m = judge(models, r)
        p = N.chances(m, r["x"])
        score, trill = N.score(m, r["x"], p)
        out.append(dict(r, species_known=m["species"], p=p, score=score, trill=trill, lines=find.lines(r["h"])))
    return out


def listed(r, cut):
    """What the tool lists in a judged recording at this cut, without the time when people handled the recorder."""
    if not len(r["p"]):
        return []
    found = find.calls(r["h"], r["lines"], N.who(r["p"], cut, r["species_known"]), r["score"], r["trill"], r["p"], r["species_known"])
    return [c for c in found if r["use"][c["best"]]]


def found(r, calls):
    """(kind, is it in the list?) for each marked dugong call: matched one to one with a listed call that shares at least 30% of the time, or the lines of one call run inside the box for at least half of the mark."""
    from scipy.optimize import linear_sum_assignment
    marks, lines = [m for m in r["marks"] if m[4] in N.KINDS], r["lines"]
    hit, share = np.zeros(len(marks), bool), np.zeros((len(marks), max(1, len(calls))))
    for i, (a, b, *_) in enumerate(marks):
        for k, c in enumerate(calls):
            both = min(b, c["end"]) - max(a, c["start"])
            q = both / (max(b, c["end"]) - min(a, c["start"])) if both > 0 else 0
            share[i, k] = 1000 + q if q >= 0.3 else 0
    i, k = linear_sum_assignment(-share)
    hit[i] = share[i, k] > 0
    for i, (a, b, low, high, _) in enumerate(marks):
        grid = np.linspace(a, b, 40)
        for c in () if hit[i] else calls:
            inside = np.zeros(len(grid), bool)
            for f, y in (lines[j] for j in c["lines"] if a < c["end"] and b > c["start"]):
                v = np.interp(grid, f * FRAME, y, left=-1, right=-1)
                inside |= (v > low - 150) & (v < high + 150)
            hit[i] |= inside.mean() >= 0.5
    return [(m[4], bool(q)) for m, q in zip(marks, hit)]


def on_mark(r, c):
    return any(a < c["end"] + AROUND and b > c["start"] - AROUND for a, b, *_, means in r["marks"] if means in N.KINDS)


def opinions(r, calls):
    """(score, verdict, weight) of every listed dugong call that somebody has judged.

    Either single lines were drawn from everything that was heard, marked or not: then only a verdict about the strongest line of a call counts for the call.
    Or whole calls without a mark were drawn, and those on a mark count as `marked`: then the verdict counts wherever the judged line is in a call.
    """
    h, out, calls_judged = r["h"], [], r["marked_are"] is not None
    of = {j: c for c in calls for j in (c["lines"] if calls_judged else [c["best"]])}
    for a, b, low, high, verdict, weight in r["ratings"]:
        both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
        like = np.where((h["low"] <= high) & (h["high"] >= low), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
        if len(like) and like.max() >= 0.5 and int(like.argmax()) in of:
            out.append((of[int(like.argmax())]["score"], verdict, weight))
    return out + [(c["score"], r["marked_are"], 0.0) for c in calls if calls_judged and on_mark(r, c)]


def real(rs, calls):
    """Share of the listed dugong calls of a source that are real, by the verdicts."""
    v = np.array([o for r, c in zip(rs, calls) for o in opinions(r, c)]).reshape(-1, 3)
    share = float((v[:, 1] * v[:, 2]).sum() / max(v[:, 2].sum(), 1e-9))
    if rs[0]["marked_are"] is None:
        return share
    n, m = sum(map(len, calls)), sum(on_mark(r, q) for r, c in zip(rs, calls) for q in c)
    return (m * rs[0]["marked_are"] + (n - m) * share) / max(n, 1)


def curve(v):
    """(a, b) of 1 / (1 + exp(-(a + b * score))), fitted to verdicts between 0 and 1. v: rows of score, verdict, weight. Those on a mark weigh 1."""
    from sklearn.linear_model import LogisticRegression
    score, y, w = np.array(v).T
    w = np.where(w == 0, 1, w)
    m = LogisticRegression(C=1e6).fit(np.r_[score, score][:, None], np.r_[np.ones(len(y)), np.zeros(len(y))], sample_weight=np.r_[w * y, w * (1 - y)])
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def by_source(rs):
    out = defaultdict(list)
    for r in rs:
        out[r["source"]].append(r)
    return out


def finish(models, recordings):
    """Give all these models the same cuts and curves: the cuts by how many lines reach them in the source with `lines_per_hour`, the curves by the verdicts there and in the exam."""
    rs = judged(models, [r for r in recordings if r["home"]])
    where = [r for r in rs if r["lines_per_hour"]]
    scores, hours = np.sort(np.concatenate([r["score"][r["use"]] for r in where]))[::-1], sum(r["seconds"] for r in where) / 3600
    cuts = [float(scores[min(int(n * hours), len(scores)) - 1]) for n in where[0]["lines_per_hour"]]
    chance = [curve([o for r in v for o in opinions(r, dugongs(listed(r, cuts[1])))]) for v in by_source(rs).values() if any(r["ratings"] for r in v)]
    return [dict(m, cuts=np.array(cuts), chance=np.array(chance)) for m in models]


def added(models, recordings, cut):
    """{check: [added, listed as a dugong, listed as something or a dugong]} for the known calls in local/checks, and the dugongs heard in scrambled sound. Each place is judged by a model that never heard it."""
    out, noise, of, ear = defaultdict(lambda: np.zeros(3, int)), 0, {r["source"]: r for r in recordings}, str(recordings[0]["h"]["ear"])
    for z in map(find.kept, sorted(CHECKS.glob("*.npz"))):
        if str(z["ear"]) != ear:                                     # another hearing model would have heard something else
            continue
        m = judge(models, of[str(z["source"])]) if str(z["source"]) in of else models[0]
        kind, n, call = N.who(N.chances(m, z["rows"]), cut, m["species"]) if len(z["rows"]) else np.zeros(0, "U9"), len(z["check"]), z["call"]
        noise += int(((call < 0) & (kind == N.DUGONG)).sum())
        dugong, either = (np.isin(np.arange(n), call[those & (call >= 0)]) for those in (kind == N.DUGONG, find.either(kind)))
        for c in np.unique(z["check"]):
            q = z["check"] == c
            out[str(c)] += [q.sum(), (dugong & q).sum(), (either & ~dugong & q).sum()]
    return out, noise


def taken_for(r, calls):
    """(what it is, what it is taken for) for each mark of another animal. "dugong" if any call there is listed as one, else its own name if any call there has it, else the first type listed there, "" if nothing is, None if nothing was heard."""
    h, out = r["h"], []
    for a, b, low, high, means in r["marks"]:
        if N.family(means) == N.DOLPHIN:
            on = lambda s, e, lo, hi: (np.minimum(b, e) - np.maximum(a, s) > 0.3 * (b - a)) & (np.minimum(high + 300, hi) > np.maximum(low - 300, lo))
            types = [c["type"] for c in calls if on(c["start"], c["end"], c["low"], c["high"])]
            out.append((means, None if not on(h["start"], h["end"], h["low"], h["high"]).any() else N.DUGONG if any(t in N.KINDS for t in types) else means if means in types else types[0] if types else ""))
    return out


def card(models, recordings, tests):
    """All checks at the default setting: {check: (number, which is better, how much one sound changes it, how it comes about)}.

    Also two tables: what is listed in each source, and what the marked whistles of each source are taken for. tests: {source: its self-test}.
    """
    cut, rs, out, table, whistles, groups = float(models[0]["cuts"][1]), judged(models, recordings), {}, [], [], defaultdict(set)
    calls = [listed(r, cut) for r in rs]
    share = lambda k, n, better=MORE, how=None: (round(100 * k / max(n, 1), 2), better, 100 / max(n, 1), how or f"{k:,} of {n:,}")
    marked, wrong, hours, of = Counter(), Counter(), Counter(), by_source([dict(r, calls=c) for r, c in zip(rs, calls)])
    for source, some in of.items():
        n, d, long = Counter(c["type"] for r in some for c in r["calls"]), [dugongs(r["calls"]) for r in some], sum(r["seconds"] for r in some) / 3600
        table.append(dict(source=source, hours=round(long, 1), dugongs=sum(map(len, d)), **{t: k for t, k in n.items() if t not in N.KINDS}))
        if some[0]["home"]:
            hit = [q for r, v in zip(some, d) for q in found(r, v)]
            for k in N.KINDS:
                out[f"{source}: marked {k}s found, %"] = share(sum(q for w, q in hit if w == k), sum(w == k for w, _ in hit))
            if any(r["ratings"] for r in some):
                n = sum(o[2] > 0 for r, v in zip(some, d) for o in opinions(r, v))
                out[f"{source}: real calls in the list, %"] = round(100 * real(some, d), 2), MORE, 100 / max(n, 1), f"by {n} verdicts"
            continue
        kind = f"on trips with {some[0]['species']}s" if some[0]["species"] else "at places without dugongs or trips"
        wrong[kind] += table[-1]["dugongs"]
        hours[kind] += long
        own = Counter(v for r in some for v in taken_for(r, r["calls"]))
        marked.update(own)
        for species in sorted({m for m, _ in own}):
            groups[species] |= {r["group"] for r in some}
            n = {t: k for (m, t), k in own.items() if m == species}
            whistles.append({"marked whistles in": source, "of": species, "marked": sum(n.values()), "not heard": n.pop(None, 0), "heard, not listed": n.pop("", 0), "right name": n.pop(species, 0), **{f"as {t}": k for t, k in sorted(n.items())}})
    for kind in sorted(wrong):
        out[f"listed as dugongs per hour, {kind}"] = round(wrong[kind] / hours[kind], 3), LESS, 1 / hours[kind], f"{wrong[kind]:,} in {hours[kind]:.1f} hours"
    got, noise = added(models, recordings, cut)
    for source, z in tests.items():
        r = of[source][0]
        said, n = selftest.judge(z, judge(models, r), cut)
        noise += n
        for k in N.KINDS:
            q = (z["fainter"] >= LOUD) & (z["kind"] == k)
            name = f"{k}s as in June, " + ("June itself" if r["home"] else f"on trips with {r['species']}s" if r["species"] else "at places without dugongs or trips")
            got[name] += [q.sum(), (said[q] == "dugong").sum(), (said[q] == "either").sum()]
    for check, (n, dugong, either) in sorted(got.items()):
        out[f"added calls listed, {check}, %"] = share(int(dugong + either), int(n), how=f"{dugong:,} and perhaps {either} of {n:,}")
    out["scrambled sound listed as dugongs"] = noise, LESS, 1, "sounds"
    for species in sorted({m for m, _ in marked} - {N.DOLPHIN}):      # a mark that says only "dolphin" cannot tell whether the species is right
        n = {t: k for (m, t), k in marked.items() if m == species}
        total, name = sum(n.values()), f"marked {species} whistles"
        other = sum(k for t, k in n.items() if t and t not in (species, N.DUGONG, N.DOLPHIN) and not t.endswith(N.OR_DUGONG))
        if len(groups[species]) < 2:
            out[f"{name}: cannot be tested, because all are from one group"] = float("nan"), LESS, 1, "a species needs marks in two groups"
            continue
        for what, k, better in (("listed as dugongs", n.get(N.DUGONG, 0), LESS), ("listed under their name", n.get(species, 0), MORE), ("listed as another dolphin", other, LESS)):
            out[f"{name} {what}, %"] = share(k, total, better)
    return out, table, whistles


def compared(models, recordings, tests, card):
    """What the report about a deployment compares with: how much is listed at places of which it is known whether dugongs live there, each judged by a model that never heard it.

    Places without dugongs count from report.FEWEST hours on, unless all are shorter. The exam also gives how well its own calls are found again (its self-test).
    """
    from pathlib import Path
    from . import report
    rows = defaultdict(list)
    for r in recordings:
        if r["home"] or not r["species"]:
            rows[r["source"]] += report.gather([Path(r["name"])], Path(), lambda p, r=r: r["h"], judge(models, r))

    def total(v):
        n = report.counted(v)[2]
        return dict(hours=round(sum(r["hours"] for r in v), 2), recordings=len(v), counted=len(n), strict=sum(len(r["strict"]) for r in v), default=sum(len(r["default"]) for r in v), strong=sum(k >= report.STRONG for k in n))

    homes, exams = {r["source"] for r in recordings if r["home"]}, {r["source"] for r in recordings if r["exam"]}
    places = {k: v for k, v in rows.items() if k not in homes}
    places = {k: v for k, v in places.items() if sum(r["hours"] for r in v) >= report.FEWEST} or places
    sites = {k: dict(total(rows[k]), **(dict(listed={n: v for n, v in report.shares(tests[k], models[0])[0].items() if n != "unheard"}) if k in exams & set(tests) else {})) for k in rows if k in homes}
    wrong = [total(v)["default"] / total(v)["hours"] for v in places.values()] + [s["default"] / s["hours"] * (1 - card[f"{k}: real calls in the list, %"][0] / 100) for k, s in sites.items() if f"{k}: real calls in the list, %" in card]
    confused = {k.removeprefix("marked ").removesuffix(" whistles listed as dugongs, %"): v[0] for k, v in card.items() if k.endswith(" whistles listed as dugongs, %")}
    return {"places without dugongs": dict(total([r for v in places.values() for r in v]), by_place={k: total(v) for k, v in places.items()}), "dugong sites": sites, "mistakes per hour": [round(min(wrong), 1), round(max(wrong), 1)], "taken for dugongs": confused}


def compare(new, old, spread, known):
    """Is each check of a new card as good as that of the model in use, within chance? spread: how much each check changes when the same model is taught again, by check.

    Rows: check, in use, limit, new, passed, how the new number comes about. Two models that are equally good differ by more than the limit allows in one check of 700.
    known: the species that the model in use can name. It cannot mix up the others, so for them there is a fixed limit, CONFUSED.
    """
    rows = []
    for check, (value, better, unit, how) in new.items():
        was = old[check][0]
        slack = 3 * 2 ** 0.5 * max(spread.get(check, 0.05 * was), unit / 2)
        limit = was + (slack if better == LESS else -slack)
        if check.endswith(" whistles listed as another dolphin, %") and check.removeprefix("marked ").split(" whistles")[0] not in known:
            limit = CONFUSED
        rows.append(dict(check=check, in_use=was, limit=round(limit, 2), new=value, passed=bool(value <= limit if better == LESS else value >= limit), how=how))         # nothing compares with nan, so it never passes
    return rows
