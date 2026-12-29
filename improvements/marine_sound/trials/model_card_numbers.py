"""Metrics from the predictions that model_card.py stored.    uv run trials/model_card_numbers.py    # prints them and writes local/card/numbers.json"""
from collections import Counter, defaultdict
import json
import pickle

import numpy as np

from marine_sound import HOME, find, gate, name as N
from model_card import CUTS_V1, H, I, OUT, SWEEP, VERSIONS, auc, between, flat

rounded = lambda v: json.loads(json.dumps(v, default=float), parse_float=lambda s: round(float(s), 4))
of = lambda recordings, source: [i for i, r in enumerate(recordings) if r["source"] == source]


def average_precision(pos, neg):
    s, y = np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind="stable")
    y = y[o]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y == 1].mean())


def judged_lines(recordings, rows, source):
    """(score, verdict, weight, recording) of every heard line that the owner has judged."""
    out = []
    for i in of(recordings, source):
        r, h = recordings[i], recordings[i]["h"]
        for a, b, low, high, verdict, weight in r["ratings"]:
            both = np.minimum(b, h["end"]) - np.maximum(a, h["start"])
            like = np.where((h["low"] <= high) & (h["high"] >= low), both / (np.maximum(b, h["end"]) - np.minimum(a, h["start"])), 0)
            if len(like) and like.max() >= 0.5:
                out.append((rows[i]["score"][int(like.argmax())], verdict, weight, i))
    return np.array(out)


def at_cut(d, v, cut, stored):
    """Counts of calls at one cut: marks found, real share, false dugongs per hour."""
    rec, got, out = d["recordings"], d["listed"][v], {}
    for source in ("April 2026", "June 2026"):
        i = of(rec, source)
        c = [got[k][cut] for k in i]
        hit = Counter((w, q) for x in c for w, q in x["found"])
        o = np.array([q for x in c for q in x["opinions"]]).reshape(-1, 3)
        n, on = sum(x["n"] for x in c), sum(x["on"] for x in c)
        share = float((o[:, 1] * o[:, 2]).sum() / max(o[:, 2].sum(), 1e-9))
        real = share if rec[i[0]]["marked_are"] is None else (on * rec[i[0]]["marked_are"] + (n - on) * share) / max(n, 1)
        a = {k: hit[k, True] / (hit[k, True] + hit[k, False]) for k in N.KINDS}
        recall = sum(hit[k, True] for k in N.KINDS) / sum(hit.values())
        out[source] = dict(listed=n, per_hour=n / d["hours"][source], chirps=a["chirp"], trills=a["trill"], recall=recall, precision=real, f1=2 * real * recall / max(real + recall, 1e-9), verdicts=int((o[:, 2] > 0).sum()))
    for name, those in (("places", lambda r: not r["home"] and not r["species"]), ("humpback trips", lambda r: r["species"] == H), ("Irrawaddy trips", lambda r: r["species"] == I)):
        i = [k for k, r in enumerate(rec) if those(r)]
        if cut in got[i[0]]:
            out[name] = dict(false_per_hour=sum(got[k][cut]["n"] for k in i) / sum(rec[k]["seconds"] for k in i) * 3600, n=sum(got[k][cut]["n"] for k in i))
    return out


def main():
    d = pickle.load((OUT / "predictions.pkl").open("rb"))
    rec, x, out = d["recordings"], flat(d["recordings"], d["predictions"]), {}
    marked, use = np.isin(x["word"], N.KINDS) & x["home"], x["use"]
    april, june = (use & marked & (x["source"] == s) for s in ("April 2026", "June 2026"))
    negatives = {"places": ~x["home"] & (x["species"] == ""), "humpback trips": x["species"] == H, "Irrawaddy trips": x["species"] == I, "marked humpback whistles": x["word"] == H, "marked Irrawaddy whistles": x["word"] == I}
    negatives["all of these places and trips"] = ~x["home"]
    out["size"] = dict(recordings=len(rec), hours=sum(d["hours"].values()), sounds=len(use), marked_dugong=int((april | june).sum()), **{k: int(v.sum()) for k, v in negatives.items()})
    # areas under the curves, heard lines
    table = {}
    for v in VERSIONS:
        s = x[f"dug{v}"]
        for name, pos in (("June", june), ("April", april)):
            if v == 1 and name == "April":                           # version 1 was taught with all of April, and its test models are gone
                continue
            for k, neg in negatives.items():
                table[f"v{v} {name} against {k}"] = dict(auc=auc(s[pos], s[neg]), ci=between(s[pos], s[neg], x["rec"][pos], x["rec"][neg], 200), ap=average_precision(s[pos], s[neg]))
    out["auc"] = table
    # by source, version 3 and 4
    out["auc by source"] = {k: {f"v{v}": auc(x[f"dug{v}"][april | june], x[f"dug{v}"][x["source"] == k]) for v in (3, 4)} for k in d["hours"] if "2026" not in k}
    # within the dugong site, by the owner's verdicts
    out["judged"] = {}
    for v in VERSIONS[1:]:
        for s in ("April 2026", "June 2026"):
            j = judged_lines(rec, d["predictions"][v][0], s)
            q, y, w = j[:, 0], j[:, 1], j[:, 2]
            out["judged"][f"v{v} {s}"] = dict(n=len(j), auc=auc(q, q, w * y, w * (1 - y)), ci=between(q, q, j[:, 3], j[:, 3], 300, w * y, w * (1 - y)), sure=int((y == 1).sum()), no=int((y == 0).sum()), doubt=int(((y > 0) & (y < 1)).sum()))
    # dolphins
    dol, which = x["dol4"] - x["dug4"], x["which"]
    hump, irr = x["word"] == H, x["word"] == I
    calls = april | june
    out["dolphins"] = {"any marked whistle against marked dugong calls": dict(auc=auc(dol[hump | irr], dol[calls]), ci=between(dol[hump | irr], dol[calls], x["rec"][hump | irr], x["rec"][calls])),
                       "humpback whistles against marked dugong calls": dict(auc=auc(dol[hump], dol[calls])), "Irrawaddy whistles against marked dugong calls": dict(auc=auc(dol[irr], dol[calls]), ci=between(dol[irr], dol[calls], x["rec"][irr], x["rec"][calls])),
                       "humpback against Irrawaddy": dict(auc=auc(which[hump], which[irr]), ci=between(which[hump], which[irr], x["rec"][hump], x["rec"][irr])),
                       "second step alone, right": {H: float((which[hump] > 0.5).mean()), I: float((which[irr] < 0.5).mean())}}
    # settings and curves
    stored = {v: d["predictions"][v][1] for v in VERSIONS}
    out["settings"] = {f"v{v} {n}": at_cut(d, v, c, True) for v in VERSIONS for n, c in zip(find.SETTINGS, stored[v])}
    out["sweep"] = {f"v{v}": [dict(cut=c, **at_cut(d, v, c, False)) for c in sorted({*SWEEP, *stored[v]})] for v in VERSIONS}
    # what is listed where, at the default setting
    out["by source"] = {}
    for s in d["hours"]:
        i = of(rec, s)
        row = dict(hours=d["hours"][s], recordings=len(i), heard=int(sum(len(rec[k]["x"]) for k in i)))
        for v in VERSIONS:
            row[f"v{v}"] = sum(d["listed"][v][k][stored[v][1]]["n"] for k in i)
        row["types"] = dict(sum((d["listed"][4][k][stored[4][1]]["types"] for k in i), Counter()))
        out["by source"][s] = row
    # whistles
    out["whistles"] = {}
    for v in VERSIONS:
        for s in d["hours"]:
            got = Counter(w for k in of(rec, s) for w in d["listed"][v][k][stored[v][1]]["whistles"])
            for sp in (H, I):
                n = {str(t): k for (m, t), k in got.items() if m == sp}
                if n:
                    out["whistles"][f"v{v} {s}"] = dict(species=sp, marked=sum(n.values()), **n)
    # confusion matrix by marks
    m, detail = defaultdict(Counter), []
    for k, r in enumerate(rec):
        for means, said, a, b, low, high in d["listed"][4][k][stored[4][1]]["taken"]:
            m[means][said] += 1
            detail.append((means, said, r["source"], k, a, b, low, high))
    out["confusion"] = {k: dict(c) for k, c in m.items()}
    rows = [N.KINDS[0], N.KINDS[1], H, I]
    total = {k: sum(m[k].values()) for k in rows}
    scores = {}
    for k in rows:
        tp, col = m[k][k], sum(m[j][k] for j in rows)
        scores[k] = dict(recall=tp / total[k], recall_of_heard=tp / (total[k] - m[k]["not heard"]), precision_among_marks=tp / col, f1=2 * tp / (total[k] + col), n=total[k])
    out["by class"] = scores
    y, z = zip(*[(a, b) for a in rows for b, n in m[a].items() for _ in range(n)])
    y, z = np.array(y), np.array(z)
    out["overall"] = dict(accuracy=float((y == z).mean()), balanced_accuracy=float(np.mean([scores[k]["recall"] for k in rows])), macro_f1=float(np.mean([scores[k]["f1"] for k in rows])), heard=float((z != "not heard").mean()), accuracy_of_heard=float((y == z)[z != "not heard"].mean()))
    c = np.array([[int(((y == a) & (z == b)).sum()) for b in rows + ["rest"]] for a in rows], float)
    c[:, -1] = [total[a] - c[i, :-1].sum() for i, a in enumerate(rows)]
    s, t, p = c.sum(), c.sum(1), c.sum(0)
    out["overall"]["matthews"] = float((np.trace(c[:, :4]) * s - (t * p[:4]).sum()) / np.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum())))
    # dugong or not, for marks: the question that matters most
    dug = lambda t: np.isin(t, N.KINDS)
    tp, fn, fp, tn = ((dug(y) & dug(z)).sum(), (dug(y) & ~dug(z)).sum(), (~dug(y) & dug(z)).sum(), (~dug(y) & ~dug(z)).sum())
    out["dugong or dolphin, marks"] = dict(tp=tp, fn=fn, fp=fp, tn=tn, sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), matthews=(tp * tn - fp * fn) / np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    # strata
    out["strata"] = {}
    for name, value, edges in (("pitch, kHz", lambda q: (q[6] + q[7]) / 2000, (0, 2, 3, 4, 5, 6, 8, 10, 14, 24)), ("length, s", lambda q: q[5] - q[4], (0, 0.08, 0.12, 0.2, 0.4, 0.8, 1.5, 99))):
        for lo, hi in zip(edges[:-1], edges[1:]):
            for who, those in (("dugong", N.KINDS), (H, (H,)), (I, (I,))):
                q = [r for r in detail if r[0] in those and lo <= value(r) < hi]
                if q:
                    right = sum((r[1] in N.KINDS) if who == "dugong" else r[1] == who for r in q)
                    out["strata"][f"{who} | {name} | {lo}-{hi}"] = dict(n=len(q), right=right / len(q), not_heard=sum(r[1] == "not heard" for r in q) / len(q), as_dugong=sum(r[1] in N.KINDS for r in q) / len(q))
    # chance in percent against verdicts
    model = N.load(HOME / "weights/names_v4.npz")
    out["calibration"] = {}
    points = {s: np.array([q for k in of(rec, s) for q in d["listed"][4][k][stored[4][1]]["opinions"]]) for s in ("April 2026", "June 2026")}
    chance = lambda a, s: (1 / (1 + np.exp(-(a[:, :1] + a[:, 1:] * s)))).mean(0)
    a = model["chance"]
    for s, curve in (("April 2026", a), ("June 2026", a), ("April by the curve of June", a[1:]), ("June by the curve of April", a[:1])):
        q = points["April 2026" if s.startswith("April") else "June 2026"].copy()
        n = int((q[:, 2] > 0).sum())
        q[:, 2] = np.where(q[:, 2] == 0, 1, q[:, 2])                  # June: only sounds without a mark were judged. Those on a mark count as 95% real, as in gate.curve
        p, y, w = chance(curve, q[:, 0]), q[:, 1], q[:, 2] / q[:, 2].sum()
        edges = np.quantile(p, np.linspace(0, 1, 6 if len(q) > 100 else 4))
        bins = np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)
        rel = [dict(said=float((p[b] * w[b]).sum() / w[b].sum()), real=float((y[b] * w[b]).sum() / w[b].sum()), n=int(b.sum()), weight=float(w[b].sum())) for b in (bins == k for k in range(len(edges) - 1)) if b.any()]
        e = np.clip(p, 1e-6, 1 - 1e-6)
        base = (w * y).sum()
        out["calibration"][s] = dict(n=n, with_marked=len(q), brier=float((w * (p - y) ** 2).sum()), brier_of_a_constant=float((w * (base - y) ** 2).sum()), log_loss=float(-(w * (y * np.log(e) + (1 - y) * np.log(1 - e))).sum()), ece=sum(r["weight"] * abs(r["said"] - r["real"]) for r in rel), mean_said=float((w * p).sum()), mean_real=float(base), bins=rel)
    base = d["importance"][""]
    out["importance"] = dict(base=base, drop={g: {k: base[k] - v[k] for k in base} for g, v in d["importance"].items() if g})
    q = defaultdict(Counter)
    for r in d["sensitivity"]:
        where = "dugong site, June" if r["home"] else f"{r['species'].split()[0]} trips" if r["species"] else "other places"
        for w in ("n", "dugong", "either", "dolphin", "heard", "missed"):
            q[f"v{r['version']} | {where} | {r['kind']} | {r['db']}"][w] += r[w]
    out["sensitivity"] = {k: dict(c) for k, c in q.items()}
    out = rounded(out)
    (OUT / "numbers.json").write_text(json.dumps(out, indent=1))
    for k in ("size", "auc", "auc by source", "judged", "dolphins", "settings", "by source", "whistles", "confusion", "by class", "overall", "dugong or dolphin, marks", "strata", "calibration", "importance"):
        print("==", k)
        for a, b in out[k].items():
            print("  ", a, json.dumps(b))
    print({k: v for k, v in out["sensitivity"].items() if k.startswith("v4")})


if __name__ == "__main__":
    main()
