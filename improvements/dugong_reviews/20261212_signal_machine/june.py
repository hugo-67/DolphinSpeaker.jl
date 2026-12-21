"""The June exam. Settings are frozen and committed before any June label is read.

    python june.py freeze heard/april_b heard/april_b_on_june    # uses April marks and June sound only
    git commit results/june_frozen.json
    python june.py test                                          # opens the June labels

June (D1_180626, 82.17 h, 123 chirps, 63 trills) is the benchmark earlier
detectors were scored on once. The ear has heard no June sound in training.
"""
import argparse
from hashlib import sha256
import json
import sys

import numpy as np

import data
import describe
import evaluate as E
import name as N
import score as S
import table as T

FROZEN = data.HERE / "results" / "june_frozen.json"
RATES = (10, 24, 40)                                                 # April calls per hour whose cut is carried over


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(april, june):
    t = N.settled(T.load(april))
    s = np.sort(N.held_out(N.matrix(t), t))[::-1]
    model = N.learn(T.load(april))
    names = T.ART / "names" / "june_exam.npz"
    names.parent.mkdir(exist_ok=True)
    N.save(names, model)
    u = N.settled(T.load(june))
    scores, trill = N.score(model, u)
    np.savez(T.ART / june / "exam.npz", score=scores, trill=trill)
    ear_file = T.ART / "ears" / (april.split("/")[-1] + ".pt")
    FROZEN.write_text(json.dumps(dict(
        ear=ear_file.name, ear_sha256=digest(ear_file), names_sha256=digest(names), marks=model["marks"],
        april=april, june=june, june_calls_heard=len(scores), june_scores_sha256=sha256(scores.tobytes()).hexdigest(),
        cuts={f"{r}/h": float(s[int(r * S.HOURS) - 1]) for r in RATES}), indent=1))
    print(FROZEN.read_text())


def labels():
    """June chirps and trills in score.TRUTH form, and the recorded hours."""
    old = data.IMPROVEMENTS / "dugong_chirp_trill_20261201"
    sys.path[:0] = [str(old), str(data.IMPROVEMENTS / "tonal_ridge_20261128")]
    import batch
    batch.ROOT = data.ROOT                                           # the disk may have come up elsewhere
    from corpus import JUNE, full
    records, _, _ = full((JUNE,))
    truth = {}
    for key, r in records.items():
        rows = [x for x in r.targets]
        if rows:
            truth[key] = (np.array([(x.start, x.end) for x in rows]), np.array([x.kind for x in rows]),
                          np.array([(x.low, x.high) for x in rows]))
    return truth, sum(r.frames for r in records.values()) / data.SR / 3600


def test():
    frozen = json.loads(FROZEN.read_text())
    u = N.settled(T.load(frozen["june"]))
    s = np.load(T.ART / frozen["june"] / "exam.npz")["score"]
    assert sha256(s.tobytes()).hexdigest() == frozen["june_scores_sha256"] and len(s) == len(u["ev"])
    S.TRUTH, hours = labels()
    total = {k: sum((v[1] == k).sum() for v in S.TRUTH.values()) for k in data.KINDS}
    through = E.reach(u)
    order = np.sort(s)[::-1]
    out = dict(hours=round(hours, 3), references={k: int(v) for k, v in total.items()}, frozen=frozen, results={})
    cuts = {f"frozen at April {k}": c for k, c in frozen["cuts"].items()}
    cuts |= {f"June top {r}/h": order[int(r * hours) - 1] for r in (2, 7.3, 10, 24, 50) if r * hours <= len(order)}
    cuts["everything heard"] = -np.inf
    for k, c in cuts.items():
        f, n, _ = S.hits(N.ranked(u, s), c)
        g = E.found(u, s, c, through)
        out["results"][k] = dict(calls=n, per_hour=round(n / hours, 1), matched=f, found=g,
                                 recall={q: round(g[q] / total[q], 3) for q in total}, unmatched=n - sum(f.values()))
        print(f"{k:22s} {n:5d} calls ({n / hours:5.1f}/h)  matched {f['chirp']}+{f['trill']}  "
              f"found {g['chirp']}/{total['chirp']} chirps, {g['trill']}/{total['trill']} trills")
    (data.HERE / "results" / "june_exam.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("freeze"); a.add_argument("april"); a.add_argument("june")
    sub.add_parser("test")
    args = ap.parse_args()
    freeze(args.april, args.june) if args.what == "freeze" else test()
