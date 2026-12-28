"""Is the naming step the best it can be? Other kinds of models, a class of its own for dolphins, and dugong calls moved up in pitch.

Same measurements, same marks, same dates and places held out as version 2 of 27 December. Nothing here needs new annotation. CPU only.
This test led to recipe.py, which goes further than "both, first test".

    python scripts/learners.py            # about five minutes. Writes data/learners.tsv
    python scripts/learners.py dolphins   # half a minute. Writes data/dolphin_class.tsv: how well dolphins are recognised, and
                                          # data/like_dolphins.tsv: which sounds of the dugong site are like dolphins
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
import joblib                                                                      # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression                                # noqa: E402
from sklearn.pipeline import make_pipeline                                         # noqa: E402
from sklearn.preprocessing import QuantileTransformer                              # noqa: E402

from common import *
from fixes import tidy
from repeats import as_calls
from teach import *

A, J = april("april_b"), june()
XA, XJ, Y, G, W = matrix(A, True), matrix(J, True), N.target(A["t"]), A["group"], N.weights(A["t"], N.target(A["t"]))
H = {f: heard(f, True) for f in files()}
INDEX = {n: i for i, n in enumerate((*N.describe.NAMES, *T.NEAR, *around.NAMES))}
OTHER, DUGONG, DOLPHIN = 0, 1, 2
ARMS_ = {"as on 27 December": ("trees", False), "four times larger trees": ("large trees", False), "random forest": ("forest", False), "logistic regression": ("logistic", False), "neural network": ("network", False),
         "dolphins as a class": ("three", False), "high dugongs taught": ("trees", True), "both, first test": ("three", True)}
key = lambda f: f.name.removesuffix(".npz").removesuffix(".ch1")
ranks = lambda: QuantileTransformer(output_distribution="normal", n_quantiles=200, subsample=None)


def higher(x, rng):
    """The same calls 0.8 to 1.25 octaves up, together with everything around them."""
    z, d = x.copy(), rng.uniform(0.8, 1.25, len(x)).astype(x.dtype)
    for n in ("log_f", "log_fmin", "log_fmax", "pitch60", "pitch600"):
        z[:, INDEX[n]] += d
    for s in (60, 600):
        h, up = z[:, INDEX[f"high{s}"]], z[:, INDEX[f"pitch{s}"]] > around.HIGH
        z[:, INDEX[f"high{s}"]] = np.where(up, np.maximum(h, rng.uniform(0.6, 1, len(x))), h)
    return z


def material(places, dolphins, held):
    """Rows, class and weight, as version 2 was taught on 27 December: marks, unmarked sounds split by their chance, Langkawi, dolphins."""
    tr = (Y >= 0) & (G != held)
    x, y, w, g, (a, wa), (b, wb) = XA[tr], Y[tr], W[tr], G[tr], negatives(places, 400, True), negatives(dolphins, 400, True)
    xn, wn, first = np.concatenate((a, b)), np.r_[wa, wb], np.full(len(y), np.nan)
    for f in np.unique(g):
        q = g != f
        first[~q] = N.apply(N.fit(np.r_[x[q], xn], np.r_[y[q], np.zeros(len(xn), int)], np.r_[w[q], wn], bags=2), x[~q])
    p, m = 1 / (1 + np.exp(-first)), y == 1
    rate = np.median(p[m])
    s = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[~m]
    rows, load = np.concatenate((x[m], x[~m], x[~m], a, b)), np.r_[w[m], s, 1 - s, wa, wb]
    kind = np.r_[np.full(m.sum() + len(s), DUGONG), np.full(len(s) + len(a), OTHER), np.full(len(b), DOLPHIN)]
    use = load > 1e-3
    return rows[use], kind[use], load[use], np.repeat(x[m], 2, 0), np.repeat(w[m], 2) / 2


def network(x, y, w):
    import torch
    torch.set_num_threads(1)
    r, out = ranks().fit(x), []
    z, t, l = (torch.tensor(v, dtype=torch.float32) for v in (r.transform(x).clip(-4, 4), y, w / w.mean()))
    for seed in range(4):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(64, 1))
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
        for _ in range(25):
            for i in torch.randperm(len(z)).split(256):
                opt.zero_grad()
                (torch.nn.functional.binary_cross_entropy_with_logits(net(z[i])[:, 0], t[i], reduction="none") * l[i]).mean().backward()
                opt.step()
        out.append(net.eval())
    return lambda v: np.mean([torch.sigmoid(n(torch.tensor(r.transform(v).clip(-4, 4), dtype=torch.float32))[:, 0]).detach().numpy() for n in out], 0)


def learn(how, x, c, w):
    """A function that gives the chance of a dugong."""
    y = (c == DUGONG).astype(int)
    if how == "network":
        return network(x, y, w)
    if how == "forest":
        m = [RandomForestClassifier(600, min_samples_leaf=5, max_features=0.3, random_state=0).fit(x, y, sample_weight=w)]
    elif how == "logistic":
        m = [make_pipeline(ranks(), LogisticRegression(C=0.05, max_iter=2000)).fit(x, y, logisticregression__sample_weight=w)]
    else:
        m = [N.trees(s) for s in range(6)]
        for q in m:
            q.set_params(**(dict(max_iter=500, max_leaf_nodes=24) if how == "large trees" else {})).fit(x, c if how == "three" else y, sample_weight=w)
    return lambda v: np.mean([q.predict_proba(v)[:, list(q.classes_).index(DUGONG)] for q in m], 0)


def one(places, dolphins, held):
    x, c, w, up, wu = material(places, dolphins, held)
    out = {}
    for name, (how, high) in ARMS_.items():
        more = (np.concatenate((x, higher(up, np.random.default_rng(1)))), np.r_[c, np.full(len(up), DUGONG)], np.r_[w, 0.05 * wu]) if high else (x, c, w)
        f = learn(how, *more)
        out[name] = f(XA[G == held]) if held != "final" else dict(june=f(XJ), **{key(q): f(v) if len(v) else np.zeros(0) for q, v in H.items()})
    return out


def compare():
    from june_verdicts import real
    jobs = [(FREE, DOLPHINS, h) for h in (*"ABCD", "final")] + [(less(FREE, p), less(DOLPHINS, p), "final") for p in (*FREE, *DOLPHINS)]
    got = dict(zip([j[2] for j in jobs[:5]] + [*FREE, *DOLPHINS], joblib.Parallel(10)(joblib.delayed(one)(*j) for j in jobs)))
    table, bout = [], A["rec"] == "D1_120426/20260413_170000.flac"
    for name in ARMS_:
        s = np.full(len(XA), np.nan)
        for h in "ABCD":
            s[G == h] = got[h][name]
        cut, row = np.sort(s)[::-1][2958], dict(learner=name)
        for month, d, z in (("april", A, s), ("june", J, got["final"][name]["june"])):
            e = dict(d, score=z)
            rows = tidy(e, cut)
            lead, span, g, ev = as_calls(e, rows)
            f = count(marks(month), d["rec"][lead], span, g, ev)[1]
            share = real(rows, g, lead, span)[0] if month == "june" else real_share(e, lead, half=("P", "U"))[0]
            row |= {f"{month}_entries": len(lead), f"{month}_chirps": f["chirp"], f"{month}_trills": f["trill"], f"{month}_real": round(share, 2)}
        never = {p: sum(int((v >= cut).sum()) for k, v in got[p][name].items() if k.split("__")[0] == p) for p in (*FREE, *DOLPHINS)}
        table.append(row | never | dict(all_never_heard=sum(never.values()), high_run_of_13_april=int((s[bout] >= cut).sum())))
        print("  ", table[-1], flush=True)
    save("learners.tsv", table)


def recognise():
    """A model of dolphins from one meeting, whole and without marks, tried on the marked whistles of the other. By the sound alone."""
    from other_places import ACOUSTICS, DOLPHINS as FOLDER
    own, table = len(N.describe.NAMES), []
    for p in DOLPHINS:
        marked = defaultdict(list)
        for t in (ACOUSTICS / "SoundTrap - PAM & towed" / "Indo-Pacific humpback dolphins" / FOLDER[p]).glob("*selections_Sc*.txt"):
            with t.open(encoding="utf-8-sig", errors="replace") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    if re.match("concave|upsweep|downsweep|sine|constant|convex", r["Notes"].strip().lower()) or "whistle" in r["Notes"].lower():
                        a = float(r["File Offset (s)"])
                        marked[r["Begin File"][:-4]].append((a, a + float(r["End Time (s)"]) - float(r["Begin Time (s)"]), float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"])))
        (a, wa), (b, wb) = negatives(less(DOLPHINS, p), 1000, True), negatives((LGK21, LGK23), 200, True)
        x, w = np.concatenate((a, XA, b))[:, :own], np.r_[wa, np.full(len(XA), 1000 / len(XA)), wb]
        m = [N.trees(s).fit(x, np.r_[np.ones(len(a), int), np.zeros(len(XA) + len(b), int)], sample_weight=w) for s in range(4)]
        quiet = np.sort(N.apply(m, XJ[:, :own]))[::-1]                # June at the dugong site, never used here
        for rate in (0.1, 1.0):
            cut, n = quiet[int(rate * HOURS["june"])], [0, 0, 0]
            for f, v in H.items():
                g = marked.get(key(f).split("__")[1], []) if place(f) == p else []
                if g:
                    h, s = np.load(f), N.apply(m, v[:, :own])
                    on = np.array([[min(e, k[1]) - max(q, k[0]) > 0.5 * (e - q) and lo < k[3] + 300 and hi > k[2] - 300 for k in g] for q, e, lo, hi in zip(h["start"], h["end"], h["low"], h["high"])])
                    n = [n[0] + len(g), n[1] + int(on.any(0).sum()), n[2] + int(on[s >= cut].any(0).sum())]
            table.append(dict(taught_with=less(DOLPHINS, p)[0], tested_on=p, wrong_per_hour_at_the_dugong_site=rate, marked_whistles=n[0], heard=n[1], recognised=n[2], share_of_heard=round(n[2] / n[1], 2)))
            print("  ", table[-1], flush=True)
    save("dolphin_class.tsv", table)


def alike():
    """Sounds of the dugong site in April, by the sound alone: more like the two meetings with dolphins, or like the site? The date is held out."""
    own, (a, wa), (b, wb), p = len(N.describe.NAMES), negatives(DOLPHINS, 1000, True), negatives((LGK21, LGK23), 200, True), np.full(len(XA), np.nan)
    for h in "ABCD":
        site = np.concatenate((XA[G != h], XJ))
        x, w = np.concatenate((a, site, b))[:, :own], np.r_[wa, np.full(len(site), 1000 / len(site)), wb]
        m = [N.trees(s).fit(x, np.r_[np.ones(len(a), int), np.zeros(len(site) + len(b), int)], sample_weight=w) for s in range(6)]
        p[G == h] = N.apply(m, XA[G == h][:, :own])
    f, mark, bout = 2 ** XA[:, INDEX["log_f"]], np.isin(A["word"], KINDS), A["rec"] == "D1_120426/20260413_170000.flac"
    groups = {"13 April 17h, above 7 kHz": bout & (f > 7000), "marked dugong calls above 7 kHz": mark & (f > 7000), "marked dugong calls at 3 to 5 kHz": mark & (f > 3000) & (f < 5000), "sounds marked Whistle": A["word"] == "whistle"}
    save("like_dolphins.tsv", [dict(sounds=k, number=int(q.sum()), more_like_dolphins=round(float((p[q] > 0).mean()), 2)) for k, q in groups.items()])
    print((DATA / "like_dolphins.tsv").read_text())


if __name__ == "__main__":
    if "dolphins" in sys.argv[1:]:
        recognise()
        alike()
    else:
        compare()
