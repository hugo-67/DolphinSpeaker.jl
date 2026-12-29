"""What changes if the tool is told that an animal cannot be there?    uv run trials/next_moves/possible.py    # seconds"""

import sys
from marine_sound import HOME, LOCAL

PUT = LOCAL / "card/next"
PUT.mkdir(parents=True, exist_ok=True)
import pickle, numpy as np

sys.path.insert(0, str(HOME / "trials"))
from collections import Counter
from marine_sound import find, gate, name as N
from model_card import OUT, H, I

d = pickle.load((OUT / "predictions.pkl").open("rb"))
rec = d["recordings"]
pred, cuts = d["predictions"][4]
cut = cuts[1]


def run(which, exclude):
    names = Counter()
    marks = Counter()
    hours = 0
    for r, q in zip(rec, pred):
        if not which(r):
            continue
        p = q["p"].copy()
        if len(p) and exclude:
            sp = list(q["species_known"])
            p[:, [sp.index(e) for e in exclude]] = 0
            p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
        score = N.odds(p[:, 1]) if len(p) else np.zeros(0)
        hours += r["seconds"] / 3600
        c = gate.listed(dict(r, p=p, score=score, trill=q["trill"], species_known=q["species_known"], lines=find.lines(r["h"])), cut)
        names.update(x["type"] for x in c)
        marks.update(t for _, t in gate.taken_for(r, c))
    n = sum(marks.values())
    return hours, dict(names), {("not heard" if k is None else "not listed" if k == "" else k): f"{100 * v / n:.0f}%" for k, v in marks.most_common()}, n


for t, w in (("Irrawaddy trips", lambda r: r["species"] == I), ("humpback trips", lambda r: r["species"] == H)):
    for ex in ([], ["dugong"], ["dugong", H if t.startswith("Irr") else I]):
        h, names, m, n = run(w, ex)
        print(f"{t}, impossible: {ex or 'nothing'}\n    marked whistles ({n}): {m}\n    listed: {names}")
for s in ("Irrawaddy 2023-08-19",):
    for ex in ([], ["dugong"]):
        print(s, ex or "nothing", run(lambda r: r["source"] == s, ex)[2])
