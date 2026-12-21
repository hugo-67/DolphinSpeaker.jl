"""Verify scan ancestry and serialize a pickle-free, sample-clock snapshot of every trace."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.metadata
import pickle
import subprocess
import sys

import numpy as np
import torch
from frozen_sources import original_key

from common import (AC, HERE, HOP, INV, OLD, OPEN, OUT, ROLES, ROOT, SM, SPEC, SR, VER,
                    arrays, day, digest, hashes, hours, load, parent_id, read, save, sha)
import calls
import data
import hear
import name as N
import table
import wake

EXPECTED = {"june_a": (11112, 10728), "june_b": (11108, 10700), "june_b2": (11066, 10661),
            "april_b": (8790, 8529), "april_b_on_june": (3617, 3540)}


def header(k):
    p = data.ROOT / k
    with p.open("rb") as stream:
        b = stream.read(42)
    assert b[:4] == b"fLaC" and b[4] & 127 == 0 and int.from_bytes(b[5:8], "big") == 34
    x = int.from_bytes(b[18:26], "big")
    clock = x >> 44
    n = x & ((1 << 36) - 1)
    assert clock == SR and (x >> 41) & 7 == 0
    return dict(sample_rate=clock, frames=n, seconds=n/SR, bytes=p.stat().st_size,
                streaminfo_md5=b[-16:].hex(), header_sha256=sha(b))


def inventory():
    june = sorted("D1_180626/" + p.name for p in (data.ROOT / "D1_180626").glob("*.flac"))
    keys = sorted(INV) + june
    with ThreadPoolExecutor(4) as pool:
        info = dict(zip(keys, pool.map(header, keys), strict=True))
    assert len(INV) == 150 and len(june) == 99
    protocol = read(VER / "protocol.json")
    for h, (fit, cal) in ROLES.items():
        assert protocol["rotations"][h] == {"fit": fit, "calibration": cal}
        assert sorted(fit + cal + h) == list("ABCD")
    for k, m in INV.items():
        assert all(info[k][f] == m[f] for f in ("bytes", "frames")), k
        assert info[k]["streaminfo_md5"] == (m["pcm_md5"] or "d41d8cd98f00b204e9800998ecf8427e"), k
        assert day(k) in protocol["groups"][m["group"]]
        info[k].update(group=m["group"], trim_seconds=SPEC["opening_seconds"] if k in OPEN else 0)
    assert sum(v["frames"] > 0 for v in info.values()) == 149 + 99
    return info


def scan(pool, inv):
    folder = OLD / "heard" / pool
    root = folder / "real"
    expected = {k for k, v in inv.items() if v["frames"] and k.startswith("D1_180626") == pool.endswith("_on_june")}
    keys = sorted(str(p.relative_to(root).with_suffix("")) for p in root.glob("*/*.npz"))
    assert set(keys) == expected and len(keys) == len(expected)
    entries, curves, grouped, rec, raw, owner, ranks = {}, [], [], [], [], [], []
    for k in keys:
        path = root / (k + ".npz")
        with np.load(path) as z:
            assert abs(float(z["seconds"]) - inv[k]["seconds"]) < 1e-6
            core = "core" in z
        lines = hear.load(path)
        groups = calls.group(lines)
        entries[k] = dict(sha256=digest(path), lines=len(lines), parents=len(groups), stored_core=core)
        if pool in ("june_a_on_june", "june_b", "june_a"):
            curves.extend(wake.curve(e) for e in lines if wake.strong(e))
        if pool not in EXPECTED:
            continue
        assert sorted(m["id"] for e in groups for m in [e, *e["others"]]) == list(range(len(lines)))
        for e in groups:
            members = [e, *e["others"]]
            raw.extend(members)
            owner.extend([len(grouped)] * len(members))
            ranks.extend(range(len(members)))
            rec.append(k)
            grouped.append(e)
    result = dict(entries=entries, n_scans=len(entries),
                  no_detections=[k for k, v in entries.items() if not v["lines"]])
    if pool not in EXPECTED:
        return result, curves
    t = table.load("heard/" + pool)
    n, n_settled = EXPECTED[pool]
    assert (len(grouped), len(N.settled(t)["ev"])) == (n, n_settled)
    assert rec == list(t["rec"])
    pids = np.array([parent_id(pool, k, e) for k, e in zip(rec, grouped)])
    assert len(set(pids)) == n
    for pid, k, m, e in zip(pids, rec, t["ev"], grouped, strict=True):
        assert pid == parent_id(pool, k, m)
        assert all(np.array_equal(e[f], m[f]) for f in ("frame", "freq", "odds", "slope", "score", "start", "end"))
        assert tuple(e["core"]) == tuple(m.get("core", (0, len(e["frame"]))))
    tr = {f: np.concatenate([e[f] for e in raw]) for f in hear.FIELDS}
    tr.update({f: np.asarray([e[f] for e in raw]) for f in ("id", "order", "core")})
    tr.update(parent=np.array(owner, np.int32), member=np.array(ranks, np.int16),
              line_score=np.array([e.get("line_score", e["score"]) for e in raw]),
              start_sample=[int(e["frame"][0])*HOP-HOP//2 for e in raw],
              stop_sample=[int(e["frame"][-1])*HOP+HOP//2 for e in raw],
              offset=np.cumsum([0] + [len(e["frame"]) for e in raw]),
              gaps=np.concatenate([np.r_[0, np.diff(e["frame"])-1] for e in raw]))
    assert np.min(tr["gaps"]) >= 0 and (tr["core"][:, 0] < tr["core"][:, 1]).all()
    assert (tr["core"][:, 1] <= np.diff(tr["offset"])).all()
    opening = {min(k for k in rec if k.startswith(d + "/")) for d in {k.split("/")[0] for k in rec}}
    legacy = np.array([k not in opening or e["start"] >= 180 for k, e in zip(rec, grouped)])
    assert np.array_equal(t["x"][legacy], N.settled(t)["x"])
    keep = np.array([k not in OPEN or e["start"] >= SPEC["opening_seconds"] for k, e in zip(rec, grouped)])
    out = OUT / "tracks" / (pool + ".npz")
    arrays(out, **tr, rec=rec, pid=pids, settled=legacy, eligible=keep, group_score=[e["score"] for e in grouped],
           harmonic=[e["harmonic"] for e in grouped], x=t["x"], near=t["near"], word=t["word"])
    result.update(parents=n, settled=n_settled, legacy_first_with_detections=sorted(opening),
                  eligible=int(keep.sum()) if pool != "april_b_on_june" else None,
                  lines=len(owner), missing_core_replaced=sum(v["lines"] for v in entries.values() if not v["stored_core"]),
                  snapshot_sha256=digest(out), scores=hashes(folder.glob("named*.npy"), folder),
                  table_sha256=digest(folder / "table.pkl"))
    return result, curves


def weights(libraries):
    result = {}
    for tag in ("june_a", "june_b", "april_b"):
        p = OLD / "ears" / (tag + ".pt")
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        args = ckpt["args"]
        assert args["steps"] == ckpt["step"]
        item = result[tag] = dict(sha256=digest(p), step=ckpt["step"], args=args)
        if args["library"]:
            lib = OLD / args["library"]
            values = load(lib)["contours"]
            parents = [name for name, rows in libraries.items() if np.array_equal(values, np.asarray(rows, np.float32))]
            assert len(parents) == 1, (tag, parents, len(values), {k: len(v) for k, v in libraries.items()})
            item.update(library_sha256=digest(lib), library_rows=len(values), exact_wake_source=parents[0],
                        avoidance_source=args["avoid"].split("/")[-1])
    return result


def parity():
    frozen = read(SM / "results/june_frozen.json")
    model_path = OLD / "names/june_exam.pkl"
    assert digest(OLD / "ears/april_b.pt") == frozen["ear_sha256"]
    assert digest(model_path) == digest(OLD / "names/april.pkl") == frozen["names_sha256"]
    score_path = OLD / frozen["june"] / "exam.npz"
    with model_path.open("rb") as f:
        model = pickle.load(f)
    t = N.settled(table.load(frozen["june"]))
    old = load(score_path)
    score, trill = N.score(model, t)
    assert sha(score.tobytes()) == sha(old["score"].tobytes()) == frozen["june_scores_sha256"]
    assert np.array_equal(trill, old["trill"])
    n = int((score >= frozen["cuts"]["24/h"]).sum())
    assert n == 923
    return dict(frozen=frozen, replay_scores_sha256=sha(score.tobytes()), exact_subtypes=True,
                exam_npz_sha256=digest(score_path), calls_at_cut=n, labels_loaded=False)


def main():
    inv = inventory()
    scans, libs = {}, {}
    for k in (*EXPECTED, "june_a_on_june"):
        scans[k], curves = scan(k, inv)
        if curves:
            libs[k] = curves
        print(k, scans[k]["n_scans"], scans[k].get("parents"), len(curves), flush=True)
    lineage = weights(libs)
    checked = parity()
    excluded = [r for k in sorted(OPEN) for r in data.annotations().get(k, []) if r["start"] < SPEC["opening_seconds"]]
    with (AC / "results/transferred_alerts.tsv").open() as f:
        old = sum(r["recording"] in OPEN and float(r["start"]) < 180 for r in csv.DictReader(f, delimiter="\t"))
    assert old == 320
    role = {h: dict(fit=fit, calibration=cal, held=h, calibration_hours=hours(cal), held_hours=hours(h))
            for h, (fit, cal) in ROLES.items()}
    files = [HERE / "spec.json", HERE / "PROTOCOL.md", AC / "PROPOSAL.md", AC / "SIGNAL_MACHINE_UPDATE.md",
             VER / "protocol.json", VER / "artifacts/inventory.json", VER / "artifacts/annotations.json",
             *SM.glob("*.py"), *(AC / n for n in ("lines.py", "partition.py", "rescue.py", "envelope.py")),
             *(SM / "results" / n for n in ("june_frozen.json", "june_exam.json", "heard_june_a.json",
                                              "heard_june_b.json", "heard_june_b2.json")),
             *(AC / "results" / n for n in ("padded_alerts.tsv", "transferred_alerts.tsv"))]
    commits = {v: subprocess.check_output(["git", "rev-parse", v], text=True).strip()
               for v in ("8738531", "3dfc5ec", "5643d74", "a3f2d39", "ea90fa9", "7be6d0b", "3d8974f")}
    pins = {str(original_key(p, SM).relative_to(ROOT)): digest(p) for p in files}
    out = dict(revisions=commits, input_sha256=pins, recordings=inv, scans=scans, ears=lineage,
               roles=role, frozen_parity=checked, reference_counts=Counter(r["kind"] for v in data.references().values() for r in v),
               april=dict(hours=hours(full=True), eligible=hours(), openings=sorted(OPEN), excluded_seconds=360,
                          excluded_annotations=excluded, excluded_legacy_hybrid=old),
               june_hours=sum(v["seconds"] for k, v in inv.items() if k.startswith("D1_180626"))/3600,
               pool_ear=dict(june_a="june_a", june_b="june_b", june_b2="june_b", april_b="april_b",
                             april_b_on_june="april_b", june_a_on_june="june_a"),
               python=sys.version.split()[0], packages={n: importlib.metadata.version(n) for n in
                      ("numpy", "scipy", "torch", "numba", "scikit-learn", "soundfile", "matplotlib")})
    save(OUT / "manifest.json", out)
    print("Verified", checked["calls_at_cut"], "June scores above fixed cut. April exposure", out["april"])


if __name__ == "__main__":
    main()
