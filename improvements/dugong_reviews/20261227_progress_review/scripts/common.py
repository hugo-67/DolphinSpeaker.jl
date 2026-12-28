"""Everything the review scripts share: the saved detections, the marks, your ratings, and how they are counted.

Reads the earlier folders, never writes to them. Working files go to artifacts/, small tables to data/.
"""
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import re
import sys
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[1]
REVIEWS = HERE.parent
SM = REVIEWS / "20261212_signal_machine"
RATED = REVIEWS / "20261213_contour_identity" / "results"
WORK, DATA = HERE / "artifacts", HERE / "data"
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba"))
sys.path.insert(0, str(SM))
import around             # noqa: E402  how high the sounds around a sound are
import beside             # noqa: E402  what sounds beside a line at the same moment
import name as N          # noqa: E402  the naming step of the packaged tool
import table as T         # noqa: E402

HOP = 256 / 48000
HOURS = dict(april=123.32, june=82.17)
KINDS = ("chirp", "trill")
MEASURED = (*N.describe.NAMES, *T.NEAR, *around.NAMES, *beside.NAMES, *beside.COMPANY)                      # version 2 was taught with the first 48
OWN, BEFORE_3 = len(N.describe.NAMES), 48
SIDE = slice(BEFORE_3, BEFORE_3 + len(beside.NAMES))                 # what sounds beside the line itself
CUTS = json.loads((SM / "results" / "june_frozen.json").read_text())["cuts"]          # clean, balanced, complete
BALANCED, CLEAN = CUTS["24/h"], CUTS["10/h"]


def recordings():
    for m in ("anas2", "anas"):
        p = Path(f"/media/spin/{m}/data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong")
        if p.exists():
            return p
    raise FileNotFoundError("the drive with the recordings is not connected")


@lru_cache
def _tables():
    out = defaultdict(list)
    for p in sorted(recordings().glob("D1_*/*.selections.txt")):
        with p.open(encoding="utf-8-sig", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                a, b, at = float(r["Begin Time (s)"]), float(r["End Time (s)"]), float(r["File Offset (s)"])
                if b > a:
                    out[f"{p.parent.name}/{r['Begin File']}"].append((at, at + b - a, float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]), (r["Notes"] or "").strip()))
    return out


def raven(key):
    """The annotator's boxes in one recording, straight from the Raven table. Boat and checkpoint rows left out."""
    return [r for r in _tables().get(key, []) if not re.search("boat|check|complete", r[4], re.I)]


def marks(month):
    """{recording: [(start, end, low, high, kind)]}, chirps and trills only."""
    if month == "april":
        import data
        return {k: [(r["start"], r["end"], r["low"], r["high"], r["kind"]) for r in v] for k, v in data.references().items() if v}
    out = defaultdict(list)
    for k, rows in _tables().items():
        for a, b, lo, hi, note in rows if "180626" in k else ():
            kind = "chirp" if re.search("chirp", note, re.I) else "trill" if re.search("trill", note, re.I) else None
            if kind:
                out[k].append((a, b, lo, hi, kind))
    return dict(out)


def _pack(t, score, cut, **more):
    ev = t["ev"]
    return dict(more, t=t, ev=ev, rec=t["rec"], score=score, cut=cut, **{k: np.array([e[k] for e in ev]) for k in ("start", "end", "low", "high")})


def _heard(folder):
    """Every sound heard at the dugong site with its measurements. The first minutes of a deployment are dropped after measuring, so that each sound has the same surroundings as in the tool.

    What sounds beside each line comes from beside_site.py, because the lines are older than that measurement.
    """
    t = T.load(folder)
    a, b = (np.array([e[k] for e in t["ev"]]) for k in ("start", "end"))
    t["around"] = np.zeros((len(a), len(around.NAMES)), np.float32)
    for r in np.unique(t["rec"]):
        q = t["rec"] == r
        t["around"][q] = around.surroundings(t["x"][q], a[q], b[q])
    side = WORK / "beside" / f"{Path(folder).name}.npy"
    side, t["beside"] = np.load(side) if side.exists() else np.full((len(a), len(beside.NAMES)), np.nan, np.float32), np.zeros((len(a), len(beside.NAMES) + 1), np.float32)
    for r in np.unique(t["rec"]):
        q = t["rec"] == r
        t["beside"][q] = np.concatenate((side[q], beside.company(side[q, 0], a[q], b[q])), 1)
    return N.settled(t)


@lru_cache
def june():
    """The frozen June list: April ear, names learned from all April marks."""
    t = _heard("heard/april_b_on_june")
    z = np.load(T.ART / "heard/april_b_on_june/exam.npz")
    return _pack(t, z["score"], BALANCED, trill=z["trill"])


@lru_cache
def april(ear="april_b"):
    """April detections with a score from a model that never saw that date, the marks, and your ratings with their sampling weight.

    april_b is the ear in the packaged tool. june_b2 is its twin trained on June noise.
    """
    t = _heard("heard/" + ear)
    p = np.load(RATED / f"rank/{ear}/predictions.npz")
    assert (p["rec"] == t["rec"]).all()
    kept = WORK / f"held_{ear}.npy"
    if not kept.exists():                                             # a few minutes
        np.save(kept, N.held_out(N.matrix(t), t))
    s = np.load(kept)
    code, note = np.full(len(s), "", "U1"), np.full(len(s), "", "U60")
    left, frame = np.ones(len(s)), np.zeros(len(s), bool)
    with gzip.open(RATED / "audit_route/private/frame.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["name"].startswith(ear):
                frame[int(r["j"])] = True
                left[int(r["j"])] *= 1 - float(r["pi"])
    said = json.loads((REVIEWS / "20261226_owner_audit/inputs/owner-20261218.json").read_text())["ratings"]
    for r in json.loads((RATED / "audit_route/private/key.json").read_text()):
        if r["name"].startswith(ear) and r["source"] == "sample":
            code[r["j"]], note[r["j"]] = said[str(r["number"])]["code"], said[str(r["number"])]["note"].strip()[:60]
    w = np.where(code != "", 1 / np.maximum(1 - left, 1e-9), 0)       # how many listed calls each rated one stands for
    return _pack(t, s, np.sort(s)[::-1][2958], code=code, note=note, weight=w, frame=frame, word=t["word"], group=N.groups(t["rec"]),
                 trill=p["type_p"] > 0.5)


def measurements(ev, x):
    """All measurements of sounds heard together. x: those of each sound itself, with what sounds beside it at the end."""
    a, b = (np.array([e[k] for e in ev]) for k in ("start", "end"))
    return np.concatenate((x[:, :OWN], T.setting(ev, x), around.surroundings(x, a, b), x[:, OWN:], beside.company(x[:, OWN], a, b)), 1)


def given(names, m):
    """Those of the measurements that this naming model was taught with, as the tool wants them."""
    own = len(N.describe.NAMES)
    return dict(x=m[:, :own], near=m[:, own:len(names["features"])])


def top(d, n):
    """The n best-scored rows."""
    return np.flatnonzero(d["score"] >= np.sort(d["score"])[::-1][n - 1])


def real_share(d, rows, good=("C",), half=(), draws=4000):
    """Share of these rows that you would call a clear call: estimate, 90% interval over recordings, number of ratings."""
    m = np.zeros(len(d["score"]), bool)
    m[rows] = True
    q = m & (d["code"] != "")
    w, y = d["weight"][q], np.isin(d["code"][q], good) + 0.5 * np.isin(d["code"][q], half)
    recs = np.unique(d["rec"])
    a = np.zeros((len(recs), 2))
    np.add.at(a, np.searchsorted(recs, d["rec"][q]), np.stack((w * y, w), 1))
    rng = np.random.default_rng(0)
    b = np.array([a[rng.integers(0, len(recs), len(recs))].sum(0) for _ in range(draws)])
    lo, hi = np.nanpercentile(b[:, 0] / b[:, 1], [5, 95])
    return (w * y).sum() / w.sum(), lo, hi, int(q.sum())


def count(refs, rec, spans, members, ev, shift=0.0):
    """Marked calls matched one to one (time overlap of at least 0.30), and found.

    Found: matched, or the lines of one listed call run inside the marked band for at least half of the mark.
    spans: (start, end) of each listed row. members: the contours that belong to the row.
    """
    by = defaultdict(list)
    for i, r in enumerate(rec):
        by[r].append(i)
    matched, found, missed = dict(chirp=0, trill=0), dict(chirp=0, trill=0), []
    for k, rr in refs.items():
        ids = by.get(k, [])
        W = np.zeros((len(rr), max(1, len(ids))))
        for a, r in enumerate(rr):
            for b, i in enumerate(ids):
                s, e = spans[i]
                inter = min(r[1] + shift, e) - max(r[0] + shift, s)
                if inter > 0:
                    iou = inter / (max(r[1] + shift, e) - min(r[0] + shift, s))
                    if iou >= 0.3:
                        W[a, b] = 1000 + iou
        x, y = linear_sum_assignment(-W)
        got = {a for a, b in zip(x, y) if W[a, b] > 0}
        for a, r in enumerate(rr):
            hit = a in got
            grid = np.linspace(r[0] + shift, r[1] + shift, 40)
            for i in ids if not hit else ():
                inside = np.zeros(len(grid), bool)                    # by any line of this call
                for j in members[i]:
                    if ev[j]["end"] > grid[0] and ev[j]["start"] < grid[-1]:
                        c = np.interp(grid, np.asarray(ev[j]["frame"]) * HOP, ev[j]["freq"], left=-1, right=-1)
                        inside |= (c > r[2] - 150) & (c < r[3] + 150)
                hit = hit or inside.mean() >= 0.5
            matched[r[4]] += int(a in got)
            found[r[4]] += int(hit)
            if not hit:
                missed.append((k, r))
    return matched, found, missed


def listed(refs, d, rows):
    """`count` for a plain list of detections."""
    ev = [d["ev"][i] for i in rows]
    return count(refs, d["rec"][rows], [(e["start"], e["end"]) for e in ev], [[i] for i in range(len(ev))], ev)


def save(name, rows):
    """A small tab-separated table in data/."""
    DATA.mkdir(exist_ok=True)
    with (DATA / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def for_weights(made, store=False):
    """Compare a file with the one in the tool's weights/. store: put it there first and note its checksum."""
    from hashlib import sha256
    target, sums = SM / "weights" / made.name, SM / "weights" / "SHA256SUMS"
    if store:
        target.write_bytes(made.read_bytes())
        keep = [q for q in sums.read_text().splitlines() if not q.endswith(f"  {made.name}")]
        sums.write_text("\n".join([*keep, f"{sha256(target.read_bytes()).hexdigest()}  {made.name}"]) + "\n")
    print(f"the tool's {made.name} is", "the same file" if target.exists() and target.read_bytes() == made.read_bytes() else "DIFFERENT")
