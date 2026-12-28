"""What sounds beside every line heard at the dugong site. These lines were heard before the tool measured that, so it is added here.

    python scripts/beside_site.py hear 0/3      # the first of three parts. Needs the GPU (2 GB) and the drive, about 20 minutes with three parts side by side
    python scripts/beside_site.py join          # writes artifacts/beside/april_b.npy and april_b_on_june.npy
"""
import sys

from common import *

OUT, FOLDERS = WORK / "beside", ("april_b", "april_b_on_june")


def hear(part, parts):
    import ear
    import find_calls as F
    import torch
    for folder in FOLDERS:
        t = T.load("heard/" + folder)
        for rec in np.unique(t["rec"])[part::parts]:
            out = OUT / folder / f"{rec.replace('/', '__')}.npy"
            if out.exists():
                continue
            ids = np.flatnonzero(t["rec"] == rec)
            mid, side = np.array([(t["ev"][i]["start"] + t["ev"][i]["end"]) / 2 for i in ids]), np.zeros((len(ids), len(beside.NAMES)), np.float32)
            for offset, x, lo, hi in F.pieces(recordings() / rec, 1, 10):
                q, step = np.flatnonzero((mid >= lo) & (mid < hi)), round(offset * ear.SR / ear.HOP)
                side[q] = beside.measure(ear.whitened(x), [dict(frame=np.asarray(t["ev"][i]["frame"]) - step, freq=t["ev"][i]["freq"]) for i in ids[q]])
                torch.cuda.empty_cache()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, side)
            print(rec, len(ids), flush=True)


def join():
    for folder in FOLDERS:
        rec = T.load("heard/" + folder)["rec"]
        side = np.full((len(rec), len(beside.NAMES)), np.nan, np.float32)
        for r in np.unique(rec):
            side[rec == r] = np.load(OUT / folder / f"{r.replace('/', '__')}.npy")
        assert np.isfinite(side).all()
        np.save(OUT / f"{folder}.npy", side)
        print(folder, side.shape)


if __name__ == "__main__":
    join() if sys.argv[1] == "join" else hear(*map(int, sys.argv[2].split("/")))
