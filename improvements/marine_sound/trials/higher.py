"""Trial of 28 December 2026: the same hearing part, not trained again, given a taller picture. Half a minute, 6 GB on the graphics card.

    /home/spin/miniconda3/bin/python higher.py 288 TRIP FILE     # up to 14 kHz, as now. TRIP as in more_places.py, FILE without its ending
    /home/spin/miniconda3/bin/python higher.py 480 TRIP FILE     # up to 23 kHz
"""
from pathlib import Path
import sys
OLD = Path(__file__).resolve().parents[2] / "dugong_reviews"
LIMIT = int(sys.argv[1]); trip, stem = sys.argv[2:4]
sys.path.insert(0, str(OLD / "20261212_signal_machine"))
import dream; dream.BINS = LIMIT
sys.path.insert(0, str(OLD / "20261227_progress_review" / "scripts"))
from common import *
import ear, calls, hear, decode, find_calls as F, voice, torch
assert ear.BINS == LIMIT
from more_places import MORE
print("range", ear.B0 * 46.875, (ear.B0 + ear.BINS) * 46.875, "decode BINS", getattr(decode, "BINS", None))
path = next(p for p in MORE[trip].rglob("*") if p.stem == stem and p.suffix.lower() in (".wav", ".flac"))
net, front = ear.load(F.EAR), ear.Front(); H, noise, sec = [], 0, 0
for off, x, lo, hi in F.pieces(path, 1, 10):
    w = ear.whitened(x); ev = calls.group(hear.hear(net, front, w, batch=2)); H += [(off + e["start"], off + e["end"], e["low"], e["high"]) for e in ev]
    if off < 1300: noise += len(calls.group(hear.hear(net, front, voice.scramble(w, 48000, period=0.0007, seed=1), batch=2))); sec += len(x) / 48000
    del w; torch.cuda.empty_cache()
H = np.array(H)
rows = {}
for p in MORE[trip].rglob("*.txt"):
    if p.name.startswith("sel."): continue
    t = p.read_text(encoding="utf-8-sig", errors="replace")
    if "Begin Time (s)" in t.split("\n", 1)[0]:
        for r in csv.DictReader(t.splitlines(), delimiter="\t"):
            l = (r.get("Types of sound") or r.get("Notes") or "").strip()
            if (r.get("Begin File") or "").rsplit(".", 1)[0] == stem and re.match(r"(w[ .]|upsweep|downsweep|concave|convex|sine|constant|whistle)", l, re.I) and not re.search("har", l, re.I):
                a = float(r.get("File Offset (s)") or r["Begin Time (s)"]); rows[round(a, 2), r["Low Freq (Hz)"]] = (a, a + float(r["End Time (s)"]) - float(r["Begin Time (s)"]), float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]))
got, top_, cover = [], [], []
for a, b, lo, hi in rows.values():
    on = (np.minimum(b, H[:, 1]) - np.maximum(a, H[:, 0]) > 0.3 * (b - a)) & (np.minimum(hi + 300, H[:, 3]) > np.maximum(lo - 300, H[:, 2]))
    got.append(on.any())
    if on.any(): cover.append((min(hi, H[on, 3].max()) - max(lo, H[on, 2].min())) / (hi - lo))
print(trip, stem, len(rows), "marked fundamentals, heard", f"{100*np.mean(got):.0f}%", "| of the marked pitch range followed, median", f"{100*np.median(cover):.0f}%", "| lines heard", len(H), "| lines from scrambled sound per hour", round(noise / sec * 3600, 1))
