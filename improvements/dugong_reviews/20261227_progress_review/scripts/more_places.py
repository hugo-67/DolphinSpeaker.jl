"""Every full recording of the drive from places and trips without dugong work, heard once and kept in artifacts/more/. No annotation is read.

    python scripts/more_places.py list
    python scripts/more_places.py heard 0/3        # the first of three parts. Needs the GPU, about 40 minutes with three parts side by side
    python scripts/more_places.py heard 0/1 Datai  # only places whose name starts like this
    python scripts/more_places.py report           # what each version lists there: data/more_places.tsv

Long, so start it through the tool's job.py. Short cut-outs of the recordings (their names begin with "sel.") are left out.
"""
import sys

from common import *

ACOUSTICS = recordings().parents[1]
HUMPBACK, IRRAWADDY = ACOUSTICS / "Aquafeeler - towed" / "Indo-Pacific humpback dolphin", ACOUSTICS / "Aquafeeler - towed" / "Irrawaddy dolphin"
PINGER, SOUNDTRAP = ACOUSTICS / "Hydromoth - PAM" / "Pinger data", ACOUSTICS / "SoundTrap - PAM & towed"
# place or meeting: folder. "Dolphin": a boat with a towed recorder, following dolphins. "Pinger": net alarms tried out near dolphins. The pings are far above
# what the tool hears, but people talk on the boat for hours
MORE = {"NoAnimals2025": ACOUSTICS / "No animals files",
        "Dolphin20200209": HUMPBACK / "09022020", "Dolphin20220316": HUMPBACK / "16032022", "Dolphin20220618": HUMPBACK / "18062022", "Dolphin20230207": HUMPBACK / "07022023",
        "Dolphin20230210": HUMPBACK / "10022023", "Dolphin20230603": HUMPBACK / "03062023", "Irrawaddy20230707": IRRAWADDY / "07072023 - Ob1", "Irrawaddy20230819": IRRAWADDY / "19082023 - Ob3",
        "LGK2023": ACOUSTICS / "Hydromoth - PAM" / "Feb 2023 - LGK", "LGK2025": ACOUSTICS / "Hydromoth - PAM" / "Hydromoth 2025-LGK", "LGK2021": ACOUSTICS / "Hydromoth - PAM" / "Oct 2021 - LGK",
        "Datai2024": SOUNDTRAP / "PAM", "Porpoise2025": SOUNDTRAP / "Porpoise clicks",
        "Sc1": SOUNDTRAP / "Indo-Pacific humpback dolphins" / "22052024 - Sc1", "Sc6": SOUNDTRAP / "Indo-Pacific humpback dolphins" / "14052024 - Sc6", "Pinger20240524": PINGER / "24052024", "Pinger20250320": PINGER / "20032025"}
OUT = WORK / "more"


def middle(p):
    """One megabyte from the middle of a file."""
    with p.open("rb") as f:
        f.seek(p.stat().st_size // 2)
        return f.read(2 ** 20)


def every(start=""):
    """(kept file, recording) of every full recording, in a fixed order. One that was also copied into a second folder counts once. A cut-out is not noticed
    here, copies.py finds it. One of 32 minutes is still in version 3."""
    seen = defaultdict(list)
    for tag, folder in MORE.items():
        if tag.startswith(start):
            for p in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".flac", ".wav") and not p.name.startswith("sel.")):
                like = seen[p.name, p.stat().st_size]
                if not any(middle(p) == middle(q) for q in like):
                    yield OUT / f"{tag}__{'_'.join(p.relative_to(folder).with_suffix('').parts)}.npz", p
                like.append(p)


def heard(part, parts, start=""):
    import ear
    import find_calls as F
    from scan import log_error
    net, front, failed = ear.load(F.EAR), ear.Front(), 0
    OUT.mkdir(parents=True, exist_ok=True)
    for out, p in list(every(start))[part::parts]:
        if not out.exists():
            try:
                h = F.listen(net, front, p, 1, 10, 4, lines=True)
            except Exception as e:                                    # one bad file must not stop a long run
                if "no readable sound" not in str(e):
                    failed += 1
                    log_error(f"more_places {p}")
                print(out.name, "FAILED", e, flush=True)
                continue
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **h)
            tmp.replace(out)
        print(out.name, flush=True)
    return failed


def report():
    """Entries by place, each judged by a model that never heard that place."""
    import find_calls2 as F2
    from added import tool
    from teach import never_heard
    total, models = {}, {}
    for f, p in every():
        if f.exists():
            h, tag = dict(np.load(f)), f.name.split("__")[0]
            if tag not in total:
                total[tag] = dict(place=tag, recordings=0, hours=0.0, heard=0, version_1=0, **{f"version_{v}{what}": 0 for v in (2, 3) for what in ("", "_dolphin_or_dugong", "_dolphins")})
                models[tag] = {v: dict(never_heard(f"version{v}", tag), chance=np.zeros((1, 2))) for v in (2, 3)}
            r = total[tag]
            r["recordings"] += 1
            r["hours"] += float(h["seconds"]) / 3600
            if len(h["start"]):
                r["heard"] += len(h["start"])
                r["version_1"] += int((N.score(tool(1)[0], h)[0] >= BALANCED).sum())
                for v, names in models[tag].items():
                    kinds = [c["type"] for c in F2.whole(names, h, tool(v)[1])[0]]
                    r[f"version_{v}"] += sum(k in F2.DUGONG for k in kinds)
                    r[f"version_{v}_dolphin_or_dugong"] += kinds.count(F2.EITHER)
                    r[f"version_{v}_dolphins"] += kinds.count(F2.DOLPHIN)
    save("more_places.tsv", [dict(r, hours=round(r["hours"], 1)) for r in total.values()])
    print((DATA / "more_places.tsv").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for tag in MORE:
            v = list(every(tag))
            print(f"{tag:20s} {len(v):3d} recordings, {sum(p.stat().st_size for _, p in v) / 1e9:5.1f} GB, e.g. {v[0][0].name if v else ''}")
    elif sys.argv[1] == "report":
        report()
    else:
        sys.exit(heard(*map(int, sys.argv[2].split("/")), *sys.argv[3:]))
