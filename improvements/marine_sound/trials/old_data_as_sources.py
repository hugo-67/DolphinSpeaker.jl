"""Step 3 of the plan: put what the tool heard at the dugong site, all marks and the ratings where the training command looks for them. Once, before the first training.

    uv run trials/old_data_as_sources.py                 # needs local/old/ (copy_old_data.py) and the drive, for the Raven tables of the trips

  local/training/NAME/heard/   what was heard in April and June, as `marine-sound run` keeps it. The other places are heard by the training command itself, in
                               about an hour. What version 3 had heard there (local/old/other_places) is not used: it took pieces of ten minutes, the tool
                               takes a whole hour, and that changes what is measured beside a line by up to 0.2 dB
  local/marks/NAME/            the Raven tables of each source
  local/ratings/               which heard sounds the owner called real, one row for each sound: april_2026.tsv, june_2026.tsv
  local/checks/                known calls that were added to recordings, and scrambled sound: what the old tool heard then

A file that is there already is never overwritten. If it differs, the script says so. The names are those of trials/version3.toml.
"""
import csv
import gzip
import json
from pathlib import Path
import pickle
import re
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OLD, TRAINING, MARKS, RATINGS, CHECKS = HERE / "local/old", HERE / "local/training", HERE / "local/marks", HERE / "local/ratings", HERE / "local/checks"
DRIVE = next((p for p in (Path(f"/media/spin/{m}/data/marecet/Acoustics-Abel") for m in ("anas2", "anas")) if p.is_dir()), None) or sys.exit("the drive is not connected")
EAR = "7e7db9bca066"                                                 # the hearing model in weights/, which heard all of them
SITE, HUMPBACK, IRRAWADDY, PINGER, SOUNDTRAP = "Hydromoth - PAM/DRC - dugong", "Aquafeeler - towed/Indo-Pacific humpback dolphin", "Aquafeeler - towed/Irrawaddy dolphin", "Hydromoth - PAM/Pinger data", "SoundTrap - PAM & towed"
# name of the source: name in local/old/other_places, folder on the drive
PLACES = {"Langkawi 2021": ("LGK2021", "Hydromoth - PAM/Oct 2021 - LGK"), "Langkawi 2023": ("LGK2023", "Hydromoth - PAM/Feb 2023 - LGK"), "Langkawi 2025": ("LGK2025", "Hydromoth - PAM/Hydromoth 2025-LGK"),
          "Datai 2024": ("Datai2024", f"{SOUNDTRAP}/PAM"), "No animals 2025": ("NoAnimals2025", "No animals files"), "Porpoises 2025": ("Porpoise2025", f"{SOUNDTRAP}/Porpoise clicks"),
          "Humpback 2020-02-09": ("Dolphin20200209", f"{HUMPBACK}/09022020"), "Humpback 2022-03-16": ("Dolphin20220316", f"{HUMPBACK}/16032022"), "Humpback 2022-06-18": ("Dolphin20220618", f"{HUMPBACK}/18062022"),
          "Humpback 2023-02-07": ("Dolphin20230207", f"{HUMPBACK}/07022023"), "Humpback 2023-02-10": ("Dolphin20230210", f"{HUMPBACK}/10022023"), "Humpback 2023-06-03": ("Dolphin20230603", f"{HUMPBACK}/03062023"),
          "Humpback 2024-05-14": ("Sc6", f"{SOUNDTRAP}/Indo-Pacific humpback dolphins/14052024 - Sc6"), "Humpback 2024-05-22": ("Sc1", f"{SOUNDTRAP}/Indo-Pacific humpback dolphins/22052024 - Sc1"),
          "Humpback 2025-03-20 pinger": ("Pinger20250320", f"{PINGER}/20032025"), "Irrawaddy 2023-07-07": ("Irrawaddy20230707", f"{IRRAWADDY}/07072023 - Ob1"), "Irrawaddy 2023-08-19": ("Irrawaddy20230819", f"{IRRAWADDY}/19082023 - Ob3"),
          "Irrawaddy 2024-05-24 pinger": ("Pinger20240524", f"{PINGER}/24052024")}
bad = []


def keep(path, make, same):
    """Write a file unless it is there. same: is the one that is there what it should be?"""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make(path)
    elif not same(path):
        bad.append(path)
        print(f"DIFFERS, left alone  {path}")


def copy(source, target):
    keep(target, lambda p: shutil.copy2(source, p), lambda p: p.read_bytes() == source.read_bytes())


def equal(path, h):
    with np.load(path) as z:
        return set(z.files) == set(h) and all(np.array_equal(z[k], h[k]) for k in h)


def site_and_marks():
    for source, folders in (("April 2026", ("D1_080426", "D1_120426")), ("June 2026", ("D1_180626",))):
        for f in folders:
            for p in sorted((OLD / "tool" / f).glob("*.npz")):
                copy(p, TRAINING / source / "heard" / f / p.name)
            for p in sorted((OLD / "marks").glob(f"{f}_*.txt")):
                copy(p, MARKS / source / p.name)
    for source, (old, folder) in PLACES.items():
        tables = 0
        for p in sorted((DRIVE / folder).rglob("*.txt")):
            if not p.name.startswith("sel.") and "Begin File" in p.open(encoding="utf-8-sig", errors="replace").readline():
                tables += 1
                copy(p, MARKS / source / "_".join(p.relative_to(DRIVE / folder).parts))
        print(f"{source}: {tables} Raven tables")


def table(month):
    """The old list of heard lines, without the first three minutes of each deployment, as the ratings count them."""
    with (OLD / month / "table.pkl").open("rb") as f:                # written by the old tool
        t = pickle.load(f)
    first = {min(r for r in t["rec"] if r.startswith(d + "/")) for d in {r.split("/")[0] for r in t["rec"]}}
    return [(r, e) for r, e in zip(map(str, t["rec"]), t["ev"]) if not (r in first and e["start"] < 180)]


def verdict(note):
    """How the old tool read the owner's notes: 1 a call, 0 not a call, 0.5 any kind of doubt."""
    t = note.strip().lower()
    return 0.0 if re.match(r"(no|not|none|n|x|-)(\b|$)", t) else 0.5 if "?" in t or re.search("unsure|uncertain|maybe|possib", t) else 1.0 if re.search("chirp|trill|call|yes|dugong", t) or t == "y" else 0.0


def ratings():
    """verdict: 1 a real call, 0.5 unsure, 0 not. weight: how many listed sounds the rated one stands for."""
    rows, code, left = table("april"), {}, {}
    with gzip.open(OLD / "ratings/april_frame.tsv.gz", "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["name"].startswith("april_b"):
                left[int(r["j"])] = left.get(int(r["j"]), 1.0) * (1 - float(r["pi"]))
    said = json.loads((OLD / "ratings/april_answers.json").read_text())["ratings"]
    for r in json.loads((OLD / "ratings/april_key.json").read_text()):
        if r["name"].startswith("april_b") and r["source"] == "sample":
            assert rows[r["j"]][0] == r["recording"]
            code[r["j"]] = said[str(r["number"])]["code"]
    april = [(*rows[j], dict(C=1.0, P=0.5, U=0.5, N=0.0, O=0.0)[c], 1 / max(1 - left[j], 1e-9), c) for j, c in sorted(code.items())]

    rows, score, key = table("june"), np.load(OLD / "june/exam.npz")["score"], json.loads((OLD / "ratings/june_key.json").read_text())
    asked, answered = (list(csv.DictReader((OLD / f"ratings/june_{k}.txt").open(encoding="utf-8-sig"), delimiter="\t")) for k in ("asked", "answers"))
    answers = {int(a["Selection"]): next(r["Notes"].strip() for r in answered if abs(float(r["Begin Time (s)"]) - float(a["Begin Time (s)"])) < 0.002) for a in asked}               # Raven numbers rows anew when one is added
    many = {k: sum(q["kind"] == k for q in key["items"]) for k in key["bands"]}
    june = []
    for q in key["items"]:
        if q["kind"] != "blank":
            (e,) = [e for (r, e), k in zip(rows, score, strict=True) if r == q["recording"] and abs(k - q["score"]) < 1e-9]
            june.append((q["recording"], e, verdict(answers[q["number"]]), key["bands"][q["kind"]] / many[q["kind"]], answers[q["number"]]))
    for name, all_ in (("april_2026", april), ("june_2026", june)):
        text = "recording\tstart_s\tend_s\tlow_hz\thigh_hz\tverdict\tweight\tsaid\n" + "".join(f"{r.removesuffix('.flac')}\t{e['start']:.4f}\t{e['end']:.4f}\t{e['low']:.1f}\t{e['high']:.1f}\t{v}\t{w:.6g}\t{c}\n" for r, e, v, w, c in all_)
        keep(RATINGS / f"{name}.tsv", lambda p: p.write_text(text), lambda p: p.read_text() == text)
        print(f"ratings {name}: {len(all_)} sounds, real {sum(v * w for _, _, v, w, _ in all_) / sum(w for *_, w, _ in all_):.3f} by weight")


def checks():
    """One name for each added call instead of the old short tags. Those that were in no check of the old scorecard are left out."""
    source = {old: name for name, (old, _) in PLACES.items()}
    levels = {"chirp|in a run": ("chirps in runs", (10, 12, 14)), "chirp|alone": ("chirps alone", (12, 14, 16)), "trill|alone": ("trills alone", (8, 10, 12))}
    n = 0
    for folder in ("among_dolphins", "high_runs", "june"):
        for p in sorted((OLD / "added" / folder).glob("*.npz")):
            with np.load(p) as z:
                tag, call, rows, place, company = [str(t).split("|") for t in z["tag"]], z["call"], z["rows"], source[str(z["place"])] if "place" in z else "", str(z["company"]) if "company" in z else ""
            if folder == "among_dolphins":
                name = [f"{k}s among {company}, 15 and 18 dB" if db in ("15", "18") else "" for k, _, db in tag]
            elif folder == "high_runs":
                name = [{"1.5": "runs of chirps moved to 5-7 kHz", "2.1": "runs of chirps moved to 7-10 kHz", "2.6": "runs of chirps moved to 8.6-12 kHz"}.get(k, "") for k, _ in tag]
            else:
                name = [f"faint {levels[f'{k}|{how}'][0]}, {db} dB" if f"{k}|{how}" in levels and int(db) in levels[f"{k}|{how}"][1] else "" for k, how, db in tag]
            use = np.array([bool(v) for v in name])
            new, those = np.cumsum(use) - 1, use[call]
            z = dict(check=np.array(name)[use], call=new[call[those]], rows=rows[those], source=np.array(place), ear=np.array(EAR))
            keep(CHECKS / f"{folder}_{p.stem}.npz", lambda t: np.savez_compressed(t, **z), lambda t: equal(t, z))
            n += use.sum()
    rows = []
    for p in sorted((OLD / "added/scrambled").glob("*.npz")):
        with np.load(p) as z:
            rows.append(z["rows"])
    rows = np.concatenate(rows)
    z = dict(check=np.zeros(0, "U1"), call=np.full(len(rows), -1), rows=rows, source=np.array(""), ear=np.array(EAR))
    keep(CHECKS / "scrambled.npz", lambda t: np.savez_compressed(t, **z), lambda t: equal(t, z))
    print(f"checks: {n} added calls, {len(rows)} sounds heard in scrambled recordings")


if __name__ == "__main__":
    site_and_marks()
    ratings()
    checks()
    sys.exit(f"{len(bad)} files are not what they should be" if bad else 0)
