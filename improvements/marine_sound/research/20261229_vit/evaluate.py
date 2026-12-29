"""The same questions to every method, always answered by a model that never heard that date, trip or place.    uv run evaluate.py    # a quarter of an hour. Writes results/answers.json

Every method is taught with the same sounds, and June only serves as an exam. The number for each question is the area under the ROC curve (AUC): the chance that a
sound of the first kind gets a higher score than one of the second. 0.5 is guessing, 1 is perfect. Intervals are 95%, from drawing whole recordings again.

The frozen networks are read by a logistic regression. Of their layers and three strengths the combination that does best IN THIS EXAM is taken, which favours them. Those
that were taught end to end count as they are after the last step. All tries are written down.
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from embed import LAYERS, VIEWS, file
from marine_sound import LOCAL, name as N, teach
from pictures import ARTIFACTS, RESULTS, data, folds, numbers
from tune import JOBS, KINDS, file as tuned_file

STRENGTHS, DRAWS, SEEDS = (1e-4, 1e-3, 1e-2), 400, 3                 # of the logistic regression (the larger, the freer), draws for the intervals, tree models whose mean is taken
VERSION_4, OURS, WITH_COMPANY = "version 4 as it is", "our 34 measurements of the sound itself", "our 34 measurements and 17 of its company"
NAMES = {"S": "DINOv3 ViT-S", "L": "DINOv3 ViT-L", "C": "DINOv3 ConvNeXt", "B": "Bird-MAE ViT-B"}

rows, _ = data()
role = lambda name: np.array([name in r["roles"] for r in rows])
call, irrawaddy, humpback, place, unmarked, judged, background = map(role, ("call", "irrawaddy", "humpback", "place", "unmarked", "judged", "background"))
fold, rec = folds(rows), np.array([r["rec"] for r in rows])
source, home, of = np.array([r["source"] for r in rows]), np.array([r["home"] for r in rows]), lambda kind: np.array([kind in r.get("of", ()) for r in rows])
verdict, weight = (np.array([r.get(k, 0.0) for r in rows], float) for k in ("verdict", "weight"))
april, june, ones = source == "April 2026", source == "June 2026", np.ones(len(rows))
real = np.array(["own" in r for r in rows])                          # sounds as they were recorded, for which there are measurements


def lessons():
    """{name: (rows, 1 or 0, weight)}. Both sides weigh the same, nothing is from June."""
    may, even = fold >= 0, lambda *parts: np.concatenate([np.full(len(p), share / len(p)) for p, share in parts])
    c, i, h, p, u, j = (np.flatnonzero(q & may) for q in (call, irrawaddy, humpback, place, unmarked & ~call, judged))
    y = lambda a, *b: np.r_[np.ones(len(a)), np.zeros(sum(map(len, b)))]
    good, wrong = weight[j] * verdict[j], weight[j] * (1 - verdict[j])
    return {"irrawaddy": (np.r_[c, i], y(c, i), even((c, 0.5), (i, 0.5))),
            "species": (np.r_[h, i], y(h, i), even((h, 0.5), (i, 0.5))),
            "elsewhere": (np.r_[c, p, i, h], y(c, p, i, h), even((c, 0.5), (p, 0.25), (i, 0.125), (h, 0.125))),
            "site": (np.r_[c, u], y(c, u), even((c, 0.5), (u, 0.5))),                                    # marked against unmarked sounds of the same site. Some of these are calls, too, but on average they are less
            "verdicts": (np.r_[j, j], y(j, j), np.r_[good / good.sum(), wrong / wrong.sum()] / 2)}       # a doubtful one counts half on each side


# question: (lesson, weight of each row on the first side, on the second)
site = lambda month, y: judged * month * weight * y
QUESTIONS = {"Dugong call or Irrawaddy whistle?": ("irrawaddy", call * ones, irrawaddy * ones),
             "Humpback or Irrawaddy dolphin?": ("species", humpback * ones, irrawaddy * ones),
             "Dugong call or a sound from a place without dugongs?": ("elsewhere", call * ones, place * ones),
             "At the dugong site in April: real or wrong?": ("site", site(april, verdict), site(april, 1 - verdict)),
             "At the dugong site in June: real or wrong?": ("site", site(june, verdict), site(june, 1 - verdict)),
             "April, taught with the owner's verdicts": ("verdicts", site(april, verdict), site(april, 1 - verdict)),
             "June, taught with April's verdicts": ("verdicts", site(june, verdict), site(june, 1 - verdict))}
# for networks that see a picture: do they know the sound or the place?
within, into = role("moved within its water"), role("moved into other water")
CHECKS = {"Only background: is it the dugong site or another place?": ("elsewhere", (background & home) * ones, (background & of("place")) * ones),
          "Only background: is it the dugong site or an Irrawaddy trip?": ("irrawaddy", (background & home) * ones, (background & of("irrawaddy")) * ones),
          "Dugong call or Irrawaddy whistle, both moved within their water?": ("irrawaddy", (within & of("call")) * ones, (within & of("irrawaddy")) * ones),
          "Dugong call or Irrawaddy whistle, each moved into the other's water?": ("irrawaddy", (into & of("call")) * ones, (into & of("irrawaddy")) * ones)}
LESSONS = lessons()


def auc(s, first, second):
    """Area under the curve of the scores s, with a weight for each row on both sides."""
    q = np.flatnonzero((first > 0) | (second > 0))
    _, k = np.unique(s[q], return_inverse=True)
    a, b = (np.bincount(k, w[q], k.max() + 1) for w in (first, second))
    return float((a * (np.cumsum(b) - b / 2)).sum() / a.sum() / b.sum())


def held_out(fit):
    """{lesson: score of every row}: by the model that never heard its group, for June by the mean of all four. fit(rows, y, weight) gives the scores of all rows."""
    out = {}
    for name, (idx, y, w) in LESSONS.items():
        s = np.stack([fit(idx[q], y[q], w[q]) for q in (fold[idx] != k for k in range(4))])
        out[name] = np.where(fold >= 0, s[fold.clip(0), np.arange(len(rows))], s.mean(0))
    return out


def measured(name, wide):
    """The measurements that crops.py kept under this name, one row for each crop. Nothing for crops that are only pictures."""
    return np.stack([r.get(name, np.zeros(wide, np.float32)) for r in rows])


def grown(x, idx, y, w):
    """Our own way of naming, boosted trees: a function that scores rows of measurements."""
    q = w > 0
    some = [teach.trees(s).fit(x[idx[q]], y[q], sample_weight=w[q] / w[q].mean()) for s in range(SEEDS)]
    return lambda z: np.mean([t.decision_function(z) for t in some], 0)


def trees(x):
    def fit(idx, y, w):
        out = np.zeros(len(rows))
        out[real] = grown(x, idx, y, w)(x[real])
        return out
    return fit


def straight(x, strength):
    """Logistic regression on the graphics card. Length and pitch come on top, with hardly any penalty. x: what a network says of all rows."""
    extra = 10 * torch.as_tensor(numbers(rows), device="cuda")

    def fit(idx, y, w):
        q = w > 0
        idx, t = idx[q], torch.as_tensor(y[q], device="cuda", dtype=torch.float32)
        v, some = torch.as_tensor(w[q] / w[q].sum(), device="cuda", dtype=torch.float32), x[idx]
        z = torch.cat(((x - some.mean(0)) / (some.std(0) + 1e-4), extra), 1)
        b = torch.zeros(z.shape[1] + 1, device="cuda", requires_grad=True)
        step, a = torch.optim.LBFGS([b], max_iter=80, line_search_fn="strong_wolfe"), z[idx]

        def loss():
            step.zero_grad()
            e = (F.binary_cross_entropy_with_logits(a @ b[1:] + b[0], t, reduction="none") * v).sum() + b[1:].square().sum() / (2 * strength * len(idx))
            e.backward()
            return e
        step.step(loss)
        with torch.no_grad():
            return (z @ b[1:] + b[0]).double().cpu().numpy()
    return fit


def tuned(size, way, draw=1):
    """({steps of teaching: scores}, scores in neutral water) of a network that was taught end to end, from what it says of the kinds."""
    k = {name: n for n, name in enumerate(KINDS)}

    def answers(s):
        s = np.where((fold >= 0)[:, None], s[fold.clip(0), np.arange(len(rows))], s.mean(0))
        return {"irrawaddy": s[:, k["call"]] - s[:, k["irrawaddy"]], "species": s[:, k["humpback"]] - s[:, k["irrawaddy"]], "site": s[:, k["call"]] - s[:, k["unmarked"]],
                "elsewhere": s[:, k["call"]] - np.logaddexp.reduce(s[:, [k["place"], k["irrawaddy"], k["humpback"]]], 1)}
    with np.load(tuned_file(size, way, draw)) as f:
        return {f"{n} steps": answers(s) for n, s in zip(f["stages"], f["scores"].astype(float))}, answers(f["neutral"].astype(float)) if way == "swapped" else None


def version_4():
    """What the stored version says of each sound, by its test models that never heard it."""
    p = np.stack([r.get("p4", np.full(4, 0.25)) for r in rows]).clip(1e-7, 1 - 1e-7)                  # neither, dugong, Irrawaddy, humpback
    dugong = np.log(p[:, 1]) - np.log(1 - p[:, 1])
    return {"irrawaddy": np.log(p[:, 1]) - np.log(p[:, 2] + p[:, 3]), "species": np.log(p[:, 3]) - np.log(p[:, 2]), "elsewhere": dugong, "site": dugong}


def together(a, b):
    """Both opinions, half and half."""
    even = lambda s: np.where(real, (s - s[real].mean()) / s[real].std(), 0)
    return {k: even(a[k]) + even(b[k]) for k in a if k in b}


def removed(s, good, wrong, lost=0.1):
    """Share of the wrong sounds in percent that go if the list is cut where this share of the good ones is lost. good, wrong: weight of each row."""
    j = np.flatnonzero(good > 0)
    j = j[np.argsort(s[j])]
    border = s[j][np.searchsorted(np.cumsum(good[j]) / good[j].sum(), lost)]
    return 100 * float(wrong[s < border].sum() / wrong.sum())


def report(scores):
    """{method: {question: AUC, its interval, and by how much it is better than our measurements and than version 4, with intervals}}"""
    rng, out, sees = np.random.default_rng(0), {}, lambda m: m.startswith(tuple(NAMES.values()))
    names, where = np.unique(rec, return_inverse=True)
    draws = [np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[where] for _ in range(DRAWS)]
    for question, (lesson, first, second) in (QUESTIONS | CHECKS).items():
        got = {m: np.array([auc(s[lesson], first * n, second * n) for n in (ones, *draws)]) for m, s in scores.items() if lesson in s and (question in QUESTIONS or sees(m))}
        for m, v in got.items():
            e = dict(auc=v[0], between=np.nanpercentile(v[1:], (2.5, 97.5)).tolist())
            for name, other in (("ours", OURS), ("version 4", VERSION_4)):
                if other in got and m != other:
                    e[f"better than {name} by"] = [v[0] - got[other][0], *np.nanpercentile(v[1:] - got[other][1:], (2.5, 97.5)).tolist()]
            out.setdefault(m, {})[question] = e
    for m, s in scores.items():                                      # what the first and the third question mean in use
        a, limit = s["irrawaddy"], np.quantile(s["irrawaddy"][call], 0.02)
        out[m]["in use"] = {"Irrawaddy whistles recognised if 2% of the dugong calls may be lost, %": 100 * float((a[irrawaddy] < limit).mean()),
                            "the same, only 19 August 2023, %": 100 * float((a[irrawaddy & (source == "Irrawaddy 2023-08-19")] < limit).mean()),
                            "sounds from places without dugongs taken for one if 95% of the calls are kept, %": 100 * float((s["elsewhere"][place] >= np.quantile(s["elsewhere"][call], 0.05)).mean())}
        for month in ("April", "June"):
            _, good, wrong = QUESTIONS[f"At the dugong site in {month}: real or wrong?"]
            out[m]["in use"][f"wrong sounds of {month} that go if 10% of the real ones may be lost, %"] = removed(s["site"], good, wrong)
    return out


def new_water(scores):
    """What the swap test means in use. Of the dugong calls that were laid over other water, how many are still taken for one, if the border keeps 95% of the calls as recorded?
    And how many Irrawaddy whistles in the water of the dugong site are taken for dugongs, if the border keeps 98% of the calls?

    For our measurements the same with real sound: June's calls, as loud as they were, mixed into recordings by marine_sound.selftest. Only those that were heard count."""
    out = {}
    for m, s in scores.items():
        if m.startswith(tuple(NAMES.values())):
            e, i = s["elsewhere"], s["irrawaddy"]
            a, b = np.quantile(e[call], 0.05), np.quantile(i[call], 0.02)
            out[m] = {"calls recognised, moved within their water, %": 100 * float((e[within & of("call")] >= a).mean()), "calls recognised, in the water of Irrawaddy trips, %": 100 * float((e[into & of("call")] >= a).mean()),
                      "whistles taken for dugongs, as recorded, %": 100 * float((i[irrawaddy] >= b).mean()), "whistles taken for dugongs, in the water of the dugong site, %": 100 * float((i[into & of("irrawaddy")] >= b).mean())}
    idx, y, w = LESSONS["elsewhere"]
    own = measured("own", 34)
    grove = [grown(own, idx[q], y[q], w[q]) for q in (fold[idx] != k for k in range(4))]
    stored = {g: N.load(LOCAL / "models" / "names_v4" / (f"without_{g}.npz" if g else "names.npz")) for g in ("", "1", "2", "4")}
    for where, sources in (("calls recognised, moved within their water, %", ["June 2026"]), ("calls recognised, in the water of Irrawaddy trips, %", sorted(set(source[irrawaddy])))):
        got = {OURS: [], VERSION_4: []}
        for name in sources:
            with np.load(LOCAL / "training" / name / "selftest.npz") as f:
                z = {k: f[k] for k in f.files}
            use = (z["call"] >= 0) & (z["fainter"][z["call"]] >= -3)
            x, which, g = z["rows"][use], z["call"][use], next(r["group"] for r in rows if r["source"] == name)
            p = N.chances(stored[g], x)[:, 1].clip(1e-7, 1 - 1e-7)
            mine = np.mean([t(teach.own(x)) for t in (grove if not g else [grove[int(g) - 1]])], 0)
            for m, s in ((OURS, mine), (VERSION_4, np.log(p) - np.log(1 - p))):
                border = np.quantile(scores[m]["elsewhere"][call], 0.05)
                got[m] += [s[which == c].max() >= border for c in np.unique(which)]                       # the best of its lines counts
        for m, v in got.items():
            out.setdefault(m, {})[where] = 100 * float(np.mean(v))
    return out


def second_opinion(scores):
    """The dugong site again: version 4 together with one more method, and how much that is better than version 4 alone."""
    rng, out = np.random.default_rng(0), {}
    names, where = np.unique(rec, return_inverse=True)
    draws = [np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[where] for _ in range(DRAWS)]
    for question in ("At the dugong site in April: real or wrong?", "At the dugong site in June: real or wrong?"):
        _, first, second = QUESTIONS[question]
        look = lambda s: np.array([auc(s, first * n, second * n) for n in (ones, *draws)])
        alone = look(scores[VERSION_4]["site"])
        for m, s in scores.items():
            if m != VERSION_4 and not m.startswith("ours and"):
                both = together(scores[VERSION_4], s)["site"]
                v = look(both)
                out.setdefault(m, {})[question] = dict(auc=v[0], removed=removed(both, first, second), lead=[v[0] - alone[0], *np.nanpercentile(v[1:] - alone[1:], (2.5, 97.5)).tolist()])
    return out


def main():
    t, scores, tried, chosen = time.time(), {}, {}, {}

    def take(name, tries, last=False):
        """Of all tries the one with the best mean over the questions, or simply the last. All are written down."""
        every = {k: {q: auc(s[l], a, b) for q, (l, a, b) in QUESTIONS.items() if l in s} for k, s in tries.items()}
        best = list(every)[-1] if last else max(every, key=lambda k: np.mean(list(every[k].values())))
        scores[name], tried[name], chosen[name] = tries[best], every, best
        print(f"{name}: {best}, {time.time() - t:.0f} s", flush=True)

    scores[VERSION_4] = version_4()
    scores[OURS] = held_out(trees(measured("own", 34)))
    scores[WITH_COMPANY] = held_out(trees(measured("x", 51)))
    print(f"our own, {time.time() - t:.0f} s", flush=True)
    for size, views in VIEWS.items():
        for view in views:
            x, tries = np.load(file(size, view)), {}
            for k, layer in enumerate(LAYERS[size]):
                z = torch.as_tensor(x[:, k], device="cuda").float()
                tries |= {f"layer {layer}, strength {c:g}": held_out(straight(z, c)) for c in STRENGTHS}
            take(f"{NAMES[size]}, frozen, {view}", tries)
    draws = {}
    for size, way, draw in JOBS:
        if not tuned_file(size, way, draw).exists():
            print(f"{size}, {way}, draw {draw} is missing")
            continue
        stages, neutral = tuned(size, way, draw)
        name = f"{NAMES[size]}, taught end to end" if way == "mixed" else f"{NAMES[size]}, taught with swapped water"
        take(name + (f", draw {draw}" if draw > 1 else ""), stages, last=True)
        if draw == 1 and neutral:
            take(f"{name}, judged in neutral water", {"1000 steps": neutral})
        draws.setdefault(name, []).append(list(stages.values())[-1])
    for name, some in draws.items():
        if len(some) > 1:                                            # the opinions of all draws together
            take(f"{name}, {len(some)} draws together", {"1000 steps": {k: np.mean([s[k] for s in some], 0) for k in some[0]}})
    for m in list(scores):
        if m.startswith(tuple(NAMES.values())):
            scores[f"ours and {m}"] = together(scores[OURS], scores[m])
    np.savez_compressed(ARTIFACTS / "scores.npz", **{f"{m}|{lesson}": v.astype(np.float32) for m, s in scores.items() for lesson, v in s.items()})             # of every sound, for the examples in the notebook
    count = lambda q: int(q.sum())
    out = dict(sounds=dict(call=count(call), irrawaddy=count(irrawaddy), humpback=count(humpback), place=count(place), unmarked=count(unmarked), judged_april=count(judged & april), judged_june=count(judged & june), background=count(background), moved=count(within | into)),
               recordings=len(np.unique(rec)), methods=report(scores), chosen=chosen, tried=tried, new_water=new_water(scores), second_opinion=second_opinion(scores))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "answers.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for question in (*QUESTIONS, *CHECKS):
        print("\n" + question)
        for m, v in out["methods"].items():
            if question in v:
                e = v[question]
                d = e.get("better than ours by")
                print(f"  {m:75} {e['auc']:.3f}  {e['between'][0]:.2f} to {e['between'][1]:.2f}" + (f"   against ours {d[0]:+.3f} ({d[1]:+.2f} to {d[2]:+.2f})" if d else ""))
    print("\nin use")
    for m, v in out["methods"].items():
        print(f"  {m:75}", *(f"{n:6.1f}" for n in v["in use"].values()))
    print("\nin new water")
    for m, v in out["new_water"].items():
        print(f"  {m:75}", *(f"{n:6.1f}" for n in v.values()))
    print("\na second opinion for version 4, April and June")
    for m, v in out["second_opinion"].items():
        print(f"  {m:75}", *(f"{e['auc']:.3f} {e['lead'][0]:+.3f} ({e['lead'][1]:+.2f} to {e['lead'][2]:+.2f}) {e['removed']:3.0f}%  " for e in v.values()))
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
