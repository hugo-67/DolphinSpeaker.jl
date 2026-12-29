"""Real sounds of the trial to look at and listen to, for the notebook. Needs the drive the first time, then the sounds are in artifacts/examples.

Everything here is made from recordings and names them, so it only goes into the notebook that git ignores.
"""
import base64
from functools import lru_cache
import html
import io
import pickle

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from marine_sound import HOME, LOCAL, selftest, sources
from marine_sound.sound import B0, DF, FRAME, SR
from pictures import ARTIFACTS, SIZE, data

SOUNDS, AROUND = ARTIFACTS / "examples", 0.7                         # seconds more on each side of a sound
WHAT = {"call": "marked dugong call", "irrawaddy": "marked Irrawaddy whistle", "humpback": "marked humpback whistle", "place": "sound from a place without dugongs", "unmarked": "unmarked sound of the dugong site", "background": "background, nothing heard"}


@lru_cache
def everything():
    """(rows, crops, recordings, where each recording is)"""
    rows, crops = data()
    with (LOCAL / "card" / "predictions.pkl").open("rb") as f:
        rec = pickle.load(f)["recordings"]
    known, _ = sources.read(HOME / "sources.toml")
    return rows, crops, rec, {(s["name"], p.relative_to(s["folder"]).with_suffix("").as_posix()): (p, s["channel"]) for s in known for p in sources.there(s)}


@lru_cache
def scores():
    """{method|lesson: score of every row}"""
    with np.load(ARTIFACTS / "scores.npz") as f:
        return {k: f[k] for k in f.files}


def called(r):
    """What a row is: its mark or place, and what the owner said of it."""
    if "water" in r:
        return f"{WHAT[next(iter(r['of']))]}, {next(iter(r['roles']))}"
    out = [t for k, t in WHAT.items() if k in r["roles"]]
    if "judged" in r["roles"]:
        out.append({0.0: "judged: no call", 1.0: "judged: a call"}.get(r["verdict"], "judged: unsure"))
    return ", ".join(out)


def when(r):
    """(name of the recording, minutes:seconds of the middle of the crop)"""
    t = (r["first"] + SIZE // 2) * FRAME
    return everything()[2][r["rec"]]["name"].split("/")[-1], f"{int(t // 60)}:{t % 60:05.2f}"


def look(j, line=True):
    """The crop as a small picture, with the line that our hearing part found as dots at its two ends."""
    rows, crops, *_ = everything()
    f, a = plt.subplots(figsize=(2.9, 2.5), dpi=90)
    a.imshow(crops[j][0], origin="lower", cmap="gray_r", vmin=30, vmax=215, aspect="auto", extent=(-SIZE * FRAME / 2, SIZE * FRAME / 2, B0 * DF / 1000, (B0 + SIZE) * DF / 1000))
    r = rows[j]
    if line and "background" not in r["roles"]:
        x, y = (r["col"][[0, -1]] - SIZE / 2) * FRAME, (r["row"][[0, -1]] + B0) * DF / 1000
        a.plot(x, y, "o", ms=4, mfc="none", mec="#ec4647", mew=1.2, clip_on=True)
        a.set_xlim(-SIZE * FRAME / 2, SIZE * FRAME / 2)
    a.tick_params(labelsize=7)
    out = io.BytesIO()
    f.savefig(out, format="png", bbox_inches="tight", facecolor="white")
    plt.close(f)
    return base64.b64encode(out.getvalue()).decode()


def hear(j):
    """The sound itself as a wav file: without what lies below 300 Hz, the loudest point at 90%. None for a sound that was moved: those exist only as pictures."""
    rows, _, rec, where = everything()
    r, file = rows[j], SOUNDS / f"{j}.wav"
    if "water" in r:
        return None
    if not file.exists():
        half = SIZE * FRAME / 2 if "background" in r["roles"] else (r["col"][-1] - r["col"][0] + 1) * FRAME / 2 + AROUND
        middle = (r["first"] + SIZE // 2) * FRAME
        path, channel = where[r["source"], rec[r["rec"]]["name"]]
        x = sosfiltfilt(butter(4, 300, "high", fs=SR, output="sos"), selftest.sound(path, max(0.0, middle - half), 2 * half, channel))
        SOUNDS.mkdir(parents=True, exist_ok=True)
        sf.write(file, (0.9 * x / np.abs(x).max()).astype(np.float32), SR, subtype="PCM_16")
    return base64.b64encode(file.read_bytes()).decode()


def cards(js, notes=None, title=""):
    """Pictures with players, side by side. notes: a line of text for each."""
    from IPython.display import HTML
    rows, out = everything()[0], []
    for n, j in enumerate(js):
        r, wav = rows[j], hear(j)
        origin = "<br>".join(f"{t}{html.escape(rows[k]['source'])}, {html.escape(when(rows[k])[0])}, {when(rows[k])[1]}" for t, k in ((("sound: ", r["sound"]), ("water: ", r["water"])) if "water" in r else (("", j),)))
        text = f"<b>{html.escape(called(r))}</b><br>{origin}"
        player = f'<audio controls preload="none" style="width:240px;height:30px" src="data:audio/wav;base64,{wav}"></audio>' if wav else ""
        out.append(f'<div style="width:252px;margin:0 10px 16px 0;font:12px sans-serif"><img src="data:image/png;base64,{look(j)}" style="width:250px"><br>{text}{"<br>" + html.escape(notes[n]) if notes else ""}<br>{player}</div>')
    return HTML((f'<p style="font:600 13px sans-serif">{html.escape(title)}</p>' if title else "") + f'<div style="display:flex;flex-wrap:wrap">{"".join(out)}</div>')


def some(role, n=5, seed=0, **like):
    """n sounds of a kind, drawn at random. like: what else has to hold for their row, for example verdict=0.0"""
    rows = everything()[0]
    fit = [j for j, r in enumerate(rows) if role in r["roles"] and all(r.get(k) == v for k, v in like.items())]
    return [int(j) for j in np.random.default_rng(seed).permutation(fit)[:n]]


def right(method, lesson, first, second):
    """{row: does this method put it on its side?} for two kinds of rows. The border is where it makes the same share of mistakes on both sides."""
    s = scores()[f"{method}|{lesson}"]
    a, b = s[first], s[second]
    grid = np.unique(np.r_[a, b])
    lost, wrong = np.searchsorted(np.sort(a), grid) / len(a), 1 - np.searchsorted(np.sort(b), grid) / len(b)
    border = grid[np.argmin(np.abs(lost - wrong))]
    return {**{int(j): bool(s[j] >= border) for j in first}, **{int(j): bool(s[j] < border) for j in second}}


def compare(ours, other, lesson, first, second):
    """How often two methods are right on the same sounds: {(ours right, other right): rows}"""
    a, b, out = right(ours, lesson, first, second), right(other, lesson, first, second), {}
    for j in a:
        out.setdefault((a[j], b[j]), []).append(j)
    return out


def fooled(method, kind, n=4, seed=0):
    """Sounds that a method names rightly as they were recorded, and wrongly in the water of the other place: (rows, notes) with the two of each sound side by side. Also how many there are, of all that it had right.

    kind: "call" or "irrawaddy". The border between the two names is where 2% of the dugong calls are lost.
    """
    rows, s = everything()[0], scores()[f"{method}|irrawaddy"]
    border = np.quantile(s[[j for j, r in enumerate(rows) if "call" in r["roles"]]], 0.02)
    dugong = lambda j: bool(s[j] >= border)
    pairs = [(r["sound"], j) for j, r in enumerate(rows) if "moved into other water" in r["roles"] and kind in r["of"] and dugong(r["sound"]) == (kind == "call")]
    wrong = [p for p in pairs if dugong(p[1]) != (kind == "call")]
    some = [wrong[k] for k in np.random.default_rng(seed).permutation(len(wrong))[:n]]
    js = [int(j) for p in some for j in p]
    return js, [f"It says: {'dugong call' if dugong(j) else 'Irrawaddy whistle'}" for j in js], (len(wrong), len(pairs))


def opinions(ours, other, lesson, month, n=4, seed=0):
    """Judged sounds of the dugong site, sorted by who is right: {"both", "only " + ours, ...: (rows, how many)}"""
    rows = everything()[0]
    side = lambda v: [j for j, r in enumerate(rows) if "judged" in r["roles"] and r["source"] == month and r["verdict"] == v]
    out, rng = {}, np.random.default_rng(seed)
    for (a, b), js in sorted(compare(ours, other, lesson, side(1.0), side(0.0)).items(), reverse=True):
        out["both right" if a and b else "only our tool right" if a else "only the ViT right" if b else "both wrong"] = [int(j) for j in rng.permutation(js)[:n]], len(js)
    return out
