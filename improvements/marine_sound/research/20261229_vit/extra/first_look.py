"""First look with the small DINOv3 alone, not part of the study."""
import sys; sys.path.insert(0, ".")
import evaluate as e, json
e.VIEWS = {"S": ("whole crop", "only the line", "close-up")}; e.DRAWS = 100
import numpy as np
from pathlib import Path
real = e.tuned
def main():
    s = {e.VERSION_4: e.version_4(), e.OURS: e.held_out(e.trees(np.stack([r.get("own", np.zeros(34, np.float32)) for r in e.rows]))), e.WITH_COMPANY: e.held_out(e.trees(np.stack([r.get("x", np.zeros(51, np.float32)) for r in e.rows])))}
    import torch
    points = lambda v: np.mean([e.auc(v[l], a, b) for l, a, b in e.QUESTIONS.values()])
    for view in e.VIEWS["S"]:
        x, tries = np.load(e.file("S", view)), {}
        for k in (2, 4):
            z = torch.as_tensor(x[:, k], device="cuda").float()
            for c in (1e-3, 1e-2): tries[k, c] = e.held_out(e.straight(z, c))
        best = max(tries, key=lambda q: points(tries[q])); print(view, best, {k: round(points(v), 3) for k, v in tries.items()})
        s[f"DINOv3 ViT-S, frozen, {view}"] = tries[best]
    r = e.report(s)
    for q in (*e.QUESTIONS, e.PLACES):
        print("\n" + q)
        for m, v in r.items():
            if q in v: print(f"  {m:50} {v[q]['auc']:.3f}  {np.round(v[q]['between'], 2).tolist()}")
    print(); [print(f"  {m:50}", {k[:40]: round(n, 1) for k, n in v["in use"].items()}) for m, v in r.items()]
main()
