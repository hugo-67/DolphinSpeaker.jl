"""From single lines to calls: harmonics of one oscillator become one event."""
import numpy as np

RATIOS = sorted({(p, q) for q in range(1, 5) for p in range(q + 1, 8) if np.gcd(p, q) == 1}, key=lambda r: r[0] / r[1])
VALUES = np.array([p / q for p, q in RATIOS])


def _harmonic(a, b, tolerance=0.025, spread=0.02):
    """(n_a, n_b) if two lines move as harmonics n_a and n_b of one fundamental, else None."""
    _, i, j = np.intersect1d(a["frame"], b["frame"], return_indices=True)
    if len(i) < max(4, 0.5 * min(len(a["frame"]), len(b["frame"]))):
        return None
    r = np.log(b["freq"][j] / a["freq"][i])
    swap = np.median(r) < 0
    r = np.abs(np.median(r)), np.median(np.abs(r - np.median(r)))
    if r[1] > spread:
        return None
    k = int(np.argmin(np.abs(np.log(VALUES) - r[0])))
    if abs(np.log(VALUES[k]) - r[0]) > tolerance:
        return None
    p, q = RATIOS[k]
    return (p, q) if swap else (q, p)


def group(events):
    """Merge harmonic lines. The strongest line lends its contour, the others add evidence."""
    order = np.argsort([e["start"] for e in events])
    ev = [events[i] for i in order]
    parent = list(range(len(ev)))
    number = [1] * len(ev)

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    live = []
    for i, e in enumerate(ev):
        live = [j for j in live if ev[j]["end"] > e["start"]]
        for j in live:
            if find(i) != find(j):
                h = _harmonic(ev[j], e)
                if h:
                    a, b = find(i), find(j)
                    parent[a if ev[a]["score"] < ev[b]["score"] else b] = b if ev[a]["score"] < ev[b]["score"] else a
                    number[j], number[i] = max(number[j], h[0]), max(number[i], h[1])
        live.append(i)
    families = {}
    for i in range(len(ev)):
        families.setdefault(find(i), []).append(i)
    out = []
    for root, members in families.items():
        lead = max(members, key=lambda i: ev[i]["score"])
        e = dict(ev[lead])
        e["lines"] = len(members)
        e["line_score"] = e["score"]
        e["harmonic"] = number[lead]
        e["others"] = [ev[i] for i in members if i != lead]
        e["score"] = float(e["score"] + sum(ev[i]["score"] for i in members if i != lead))
        out.append(e)
    return sorted(out, key=lambda e: e["start"])
