"""Does the sampling rate of a recording matter? The same ten minutes of dugong calls stored at nine rates. Needs the GPU, one minute.

    python scripts/rates.py         # writes data/rates.tsv
"""
from math import gcd
import tempfile

from scipy.signal import resample_poly
import soundfile as sf

from common import *
import ear                                                                         # noqa: E402
import find_calls as F                                                             # noqa: E402
import find_calls2 as F2                                                           # noqa: E402

names, net, front, table = N.load(F2.NAMES), ear.load(F.EAR), ear.Front(), defaultdict(lambda: [0, 0, 0])
for rec, first in (("D1_080426/20260411_020000.flac", 2100), ("D1_180626/20260619_020000.flac", 600)):
    with sf.SoundFile(recordings() / rec) as f:
        f.seek(first * 48000)
        x = f.read(600 * 48000, dtype="float32")
    base = None
    for sr in (48000, 384000, 250000, 192000, 96000, 44100, 32000, 24000, 16000):
        g = gcd(sr, 48000)
        y = x if sr == 48000 else resample_poly(x, sr // g, 48000 // g)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.wav"
            sf.write(p, np.clip(y * (0.9 / np.abs(y).max()), -1, 1), sr, subtype="PCM_16")
            found = [c for c in F2.whole(names, F.listen(net, front, p, 1, 60, 4, lines=True), float(names["cuts"][1]))[0] if c["type"] in F2.DUGONG]
        base = base or found
        table[sr][0] += len(base)
        table[sr][1] += len(found)
        table[sr][2] += sum(any(abs(b["start"] - q["start"]) < 0.05 and abs(b["end"] - q["end"]) < 0.1 for q in found) for b in base)
save("rates.tsv", [dict(stored_at_hz=sr, calls_in_the_original=v[0], listed=v[1], of_the_original=v[2], share=round(v[2] / v[0], 3)) for sr, v in sorted(table.items(), reverse=True)])
print((DATA / "rates.tsv").read_text())
