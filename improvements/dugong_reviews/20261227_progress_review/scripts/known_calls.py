"""June's marked calls as bare shapes, for the tool's self-test: pitch and loudness over time, in the sequences in which they were made.

    python scripts/known_calls.py          # makes known_calls.npz and compares it with the tool's own
    python scripts/known_calls.py store    # and puts it into the tool's weights/

It holds no sound, no name of a recording and no time of day. Neither the ear nor the naming model has ever learned from June.
"""
import sys

from added import *

GAP = 20                                                             # seconds without a marked call end a sequence

d = june()
kind, start, end, level = on_marks(d), d["start"], d["end"], d["t"]["x"][:, COL["peak_db"]]
rows = np.flatnonzero(kind != "")
rows = rows[np.lexsort((start[rows], d["rec"][rows]))]
new = np.zeros(len(rows), bool)
for r in np.unique(d["rec"][rows]):
    q = np.flatnonzero(d["rec"][rows] == r)
    new[q] = np.r_[True, start[rows][q][1:] - np.maximum.accumulate(end[rows][q])[:-1] > GAP]
sequence = np.cumsum(new) - 1
first = start[rows][np.flatnonzero(new)][sequence]
pitch = [describe.contour(d["ev"][i])[1].astype(np.float32) for i in rows]
loud = [np.pad(np.asarray(d["t"]["env"][i][:, 0], float), (0, max(0, len(p) - len(d["t"]["env"][i]))), mode="edge")[:len(p)].astype(np.float16) for i, p in zip(rows, pitch)]
made = WORK / "known_calls.npz"
np.savez_compressed(made, sequence=sequence.astype(np.int16), start=(start[rows] - first).astype(np.float32), kind=kind[rows], db=level[rows].astype(np.float32), at=np.cumsum([0, *map(len, pitch)]), pitch=np.concatenate(pitch), loud=np.concatenate(loud))
for_weights(made, "store" in sys.argv)
size = np.bincount(sequence)
print(f"{len(rows)} calls ({(kind[rows] == 'chirp').sum()} chirps, {(kind[rows] == 'trill').sum()} trills) in {len(size)} sequences of {size.min()} to {size.max()}, {made.stat().st_size / 1000:.0f} kB")
print("level in dB, 5/25/50/75/95%:", {k: np.percentile(level[rows][kind[rows] == k], [5, 25, 50, 75, 95]).round(1).tolist() for k in KINDS})
