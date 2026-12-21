"""One blind session with four window lengths per sound: vetted calls, the April and June samples, and scrambled controls.

    python reread.py draw
    python reread.py count         # after writing results/blind_reread/judgements.json

Why: the person who vetted April 14 05:00 needed several window lengths to see
the faint calls. The earlier audits showed one (1024 samples), and on calls
that person confirmed the reader then recognised 49/54, 33/43 and 6/17 in the
three score bands.

Fixed before reading. T is the share of confirmed calls the reader calls clear
in the same score range, F the same for scrambled noise, A for unannotated
detections, O the share of A's panels judged a clear sound of something else.
Real calls among unannotated detections: (A - F) / (T - F), at most 1 - O.
Detections at an annotation count as calls. Intervals resample all counts.
"""
import argparse
from collections import Counter, defaultdict
import json

import numpy as np

import blind
import calibrate as C
import calls
import data
import decode
import hear
import june
import name as N
import table as T

OUT = data.HERE / "results" / "blind_reread"
RES = data.HERE / "results"
FIRST, LAST = "D1_180626/20260618_080058.flac", "D1_180626/20260622_100000.flac"
TRUST = {"0-1233": (0, 1233), "1233-2467": (1233, 2467), "2467-3453": (2467, 3453),     # April bands
         "0-251": (0, 1233), "251-923": (1233, 2959)}                # June bands, cut at April's 10 and 24 per hour


def handled(k):
    """Deployment and retrieval in June. Kept apart here, to be dealt with by the detector later."""
    return (k["recording"] == FIRST and k["start"] < 600) or (k["recording"] == LAST and k["start"] >= 1500)


def item(rec, e, tag, **more):
    return dict(recording=str(rec), start=e["start"], end=e["end"], freq=e["freq"], low=e["low"], high=e["high"], tag=tag, **more)


def draw(controls=65, easy=20, seed=21):
    rng = np.random.default_rng(seed)
    t, rank = C.ranks()
    note = C.notes(t)
    items = []
    sure = [i for i, n in note.items() if n != "?"]
    top = [i for i in sure if rank[i] < 1233]
    for i in [*rng.choice(top, easy, replace=False), *(i for i in sure if rank[i] >= 1233)]:
        items.append(item(C.REC, t["ev"][i], "vetted", rank=int(rank[i])))
    frozen = json.loads(june.FROZEN.read_text())
    u = N.settled(T.load(frozen["june"]))
    for name, tab in (("blind3", t), ("blind_june", u)):
        at = {(r, round(e["start"], 6), round(e["end"], 6)): e for r, e in zip(tab["rec"], tab["ev"])}
        for k in json.loads((RES / name / "sheet_key.json").read_text()):
            if k["tag"] in TRUST and not handled(k):
                items.append(item(k["recording"], at[k["recording"], round(k["start"], 6), round(k["end"], 6)], k["tag"], source=name))
    null = sorted(((k, e) for k, v in hear.pool(C.FOLDER, "null").items() for e in calls.group(v)), key=lambda p: -decode.confidence(p[1]))[:150]
    items += [item(*null[j], "scrambled") for j in rng.choice(150, controls, replace=False)]
    blind.sheets_many(items, OUT, "sheet", seed + 7)
    print(len(items), Counter(i["tag"] for i in items))


def count():
    key = json.loads((OUT / "sheet_key.json").read_text())
    said = {int(k): v for k, v in json.loads((OUT / "judgements.json").read_text()).items()}
    tab = defaultdict(Counter)
    for k in key:
        tab[k["tag"]][said[k["number"]]] += 1
    vet = [(k["rank"], said[k["number"]]) for k in key if k["tag"] == "vetted"]
    for name, (lo, hi) in (("vetted 0-1233", (0, 1233)), ("vetted 1233-2467", (1233, 2467)), ("vetted 2467-3453", (2467, 3453))):
        print(f"{name:20s}", dict(Counter(v for r, v in vet if lo <= r < hi)))
    for k in ("scrambled", *TRUST):
        print(f"{k:20s}", dict(tab[k]))
    rng = np.random.default_rng(0)
    f, nf = tab["scrambled"]["call"], sum(tab["scrambled"].values())
    out = dict(scrambled_clear=[f, nf], bands={}, lists={})

    def real(a, v, size=4000):
        na, nv = sum(a.values()), len(v)
        tv = sum(x == "call" for x in v)
        cap = 1 - a["other"] / na
        point = float(np.clip((a["call"] / na - f / nf) / (tv / nv - f / nf), 0, cap))
        A, T_, F = rng.beta(a["call"] + .5, na - a["call"] + .5, size), rng.beta(tv + .5, nv - tv + .5, size), rng.beta(f + .5, nf - f + .5, size)
        return point, np.clip((A - F) / np.maximum(T_ - F, 1e-3), 0, 1 - rng.beta(a["other"] + .5, na - a["other"] + .5, size)), a["call"] / na, tv / nv

    for source, bands in (("blind3", ("0-1233", "1233-2467", "2467-3453")), ("blind_june", ("0-251", "251-923"))):
        frame = json.loads((RES / source / "frame.json").read_text())
        if source == "blind_june":                                    # the list without deployment and retrieval
            frame = trimmed_june()
        total, plain, best, draws = 0, 0.0, 0.0, np.zeros(4000)
        for b in bands:
            lo, hi = TRUST[b]
            p, d, a, tv = real(tab[b], [v for r, v in vet if lo <= r < hi])
            free, listed = frame[b]["unannotated"], frame[b]["listed"]
            total += listed
            plain += listed - free + a * free
            best += listed - free + p * free
            draws += listed - free + d * free
            out["bands"][f"{source} {b}"] = dict(reader_clear=round(a, 3), clear_when_confirmed=round(tv, 3), real_share=round(p, 3))
            out["lists"][f"{source} top {total}"] = dict(uncorrected=round(plain / total, 3), corrected=round(best / total, 3),
                                                         interval_90=(np.percentile(draws, [5, 95]) / total).round(3).tolist())
            print(source, b, out["bands"][f"{source} {b}"], "->", out["lists"][f"{source} top {total}"])
    (OUT / "precision.json").write_text(json.dumps(out, indent=1))


def trimmed_june():
    frozen = json.loads(june.FROZEN.read_text())
    u = N.settled(T.load(frozen["june"]))
    s = np.load(T.ART / frozen["june"] / "exam.npz")["score"]
    truth, _ = june.labels()
    out, hi = {}, np.inf
    for b, k in (("0-251", "10/h"), ("251-923", "24/h")):
        lo = frozen["cuts"][k]
        ids = [i for i in np.flatnonzero((s >= lo) & (s < hi)) if not handled(dict(recording=u["rec"][i], start=u["ev"][i]["start"]))]
        free = [i for i in ids if not any(a < u["ev"][i]["end"] + 0.25 and z > u["ev"][i]["start"] - 0.25 for a, z in truth.get(u["rec"][i], ([],))[0])]
        out[b], hi = dict(listed=len(ids), unannotated=len(free)), lo
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("draw", "count"))
    draw() if ap.parse_args().what == "draw" else count()
