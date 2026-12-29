"""How many of the marked whistles does the tool hear, and how much of their pitch range does it follow? For the upper limit that is set, trip by trip. Seconds, no recording is needed.

    uv run trials/heard_marks.py                              # up to 14 kHz, from local/training
    MARINE_SOUND_BINS=480 uv run trials/heard_marks.py        # up to 23 kHz, from local/training_480

A whistle is heard if a line runs over at least 30% of its time and within 300 Hz of its box.
"""
import numpy as np

from marine_sound import HOME, find, name as N, sources, train
from marine_sound.sound import BINS, B0, DF

if __name__ == "__main__":
    s, words = sources.read(HOME / "sources.toml")
    rows, quiet = [], lambda t: None
    for q in (q for q in s if N.family(q["species"]) == N.DOLPHIN and q["marks"] and (sources.TRAINING / q["name"] / "heard").is_dir()):
        kept = sources.listen(dict(q, folder=HOME / "no folder"), find.EAR, quiet)                       # only what is heard already
        marks, hit, followed, lines, seconds = sources.marks(q, words, list(kept), quiet), [], [], 0, 0.0
        for rel, p in kept.items():
            h = find.kept(p)
            lines, seconds = lines + len(h["start"]), seconds + float(h["seconds"])
            for a, b, low, high, means in marks.get(rel, []):
                if means == q["species"]:
                    on = (np.minimum(b, h["end"]) - np.maximum(a, h["start"]) > 0.3 * (b - a)) & (np.minimum(high + 300, h["high"]) > np.maximum(low - 300, h["low"]))
                    hit.append(on.any())
                    if on.any():
                        followed.append((min(high, h["high"][on].max()) - max(low, h["low"][on].min())) / (high - low))
        rows.append({"trip": q["name"], "marked": len(hit), "heard, %": round(100 * np.mean(hit), 1), "pitch range followed, median %": round(100 * np.median(followed)), "lines heard per hour": round(lines / seconds * 3600)})
    print(f"up to {(B0 + BINS) * DF / 1000:.1f} kHz\n" + train.table(rows))
