"""Typical sounds, each as a picture and a short clip. Every example was looked at before it was chosen.

    python scripts/examples.py            # writes examples/, figures/typical_sounds.png and listen.html
"""
import base64
import csv
import html
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from pictures import DUGONG, HEARD, MARECET, MARK, OLD, clip, draw
from common import HERE, REVIEWS, april, june, raven

SM = REVIEWS / "20261212_signal_machine"
LGK = MARECET / "Hydromoth - PAM" / "Hydromoth 2025-LGK" / "H5" / "20250504_030000.flac"
PERLIS = MARECET / "Hydromoth - PAM" / "June 2022 - Perlis-Kedah" / "08062022" / "H2" / "H2_20220608_000000.flac"
VERIFIER = REVIEWS.parent / "dugong_contour_verifier_20261203/artifacts/evaluation/raven-20261209-corrected/floor-0.075/calibration_selected/f2/raven"

# name, group, title, recording, from, to, lowest and highest pitch, window, what to notice
SET = [
    ("01_chirp", "What dugong calls look like", "Clear chirps", "D1_120426/20260413_200000.flac", 1926.35, 1928.35, 300, 9000, 512,
     "The textbook shape: one thin arch at 3 to 4 kHz, about a tenth of a second long. The vertical streaks everywhere are shrimp snaps."),
    ("02_chirp_run", "What dugong calls look like", "A run of chirps", "D1_080426/20260411_020000.flac", 2385.2, 2389.4, 300, 9000, 512,
     "Chirps come in runs, here about one every 0.4 seconds. This is why a detector does better when it looks at a call's neighbours."),
    ("03_trill", "What dugong calls look like", "A long trill", "D1_080426/20260411_020000.flac", 2505.7, 2509.1, 300, 8000, 1024,
     "One unbroken line that wanders in pitch. The annotator called it 'Longest Trill known to Json kind'."),
    ("04_trill_harmonics", "What dugong calls look like", "A trill with harmonics", "D1_120426/20260412_150000.flac", 2601.2, 2605.4, 300, 12000, 1024,
     "Copies of the line at two and three times the pitch. They belong to the same call and must not be counted again."),
    ("05_unmarked_chirp", "Real calls that nobody had marked", "Old 'false alarms' that are chirps", "D1_120426/20260412_150000.flac", 1784.6, 1786.6, 300, 9000, 512,
     "The best detector before 12 December listed two of these (orange, twice each) and was charged with four mistakes, because they had no marks."),
    ("06_unmarked_pair", "Real calls that nobody had marked", "Another one, in a group of three", "D1_120426/20260413_010000.flac", 2076.4, 2078.4, 300, 9000, 512,
     "Same story. About half of the old detector's 438 'distant false alarms' sit on a call the new detector is sure of."),
    ("07_unmarked_run", "Real calls that nobody had marked", "Part of a whole unmarked run (you vetted it)", "D1_120426/20260414_050000.flac", 683.0, 687.0, 300, 11000, 512,
     "This recording had no marks at all. You confirmed 114 of the 119 calls the tool found in it. Some appear twice, see 'Listed twice'."),
    ("08_faint", "Real calls that nobody had marked", "Audible, hardly visible", "D1_120426/20260415_060000.flac", 661.7, 663.5, 300, 9000, 512,
     "You rated this one a clear call and noted 'chirp very faint'. In the picture there is almost nothing. Pictures alone cannot settle faint calls."),
    ("09_old_snap", "What the earlier detectors got wrong", "Shrimp snap taken for a chirp", "D1_120426/20260413_050000.flac", 820.4, 822.4, 300, 9000, 512,
     "The December neural network scored this 0.53, higher than many real chirps. It judged a box, and any energy in the box counted."),
    ("10_old_pieces", "What the earlier detectors got wrong", "One trill listed 89 times", "D1_120426/20260412_150000.flac", 2016.1, 2023.4, 300, 12000, 1024,
     "Each orange box is one line of the old detector's list. Long trills were cut into pieces and filled the list."),
    ("11_flat_tone", "What still goes wrong", "Machine tone listed as trills", "D1_080426/20260409_060000.flac", 1050.0, 1058.0, 300, 9000, 2048,
     "Almost level lines, probably an engine or a boat. You rejected every one of these you were shown. Version 2 leaves them out, without losing a marked call."),
    ("12_nothing", "What still goes wrong", "You heard no call here", "D1_120426/20260415_020000.flac", 2454.4, 2456.0, 300, 9000, 1024,
     "A weak tone among snaps and splashes. It is probably real, only not a dugong or too faint to tell: when every tone in such recordings is destroyed, the tool lists nothing at all."),
    ("13_dolphins", "What still goes wrong", "Dolphin whistles listed as chirps", "LGK", 1188.7, 1193.2, 1500, 16000, 512,
     "Langkawi, not a dugong site. The U-shapes at 5 to 8 kHz are dolphin whistles. Version 1 gave them its highest scores. Version 2 lists them as dolphins."),
    ("14_grunts", "What still goes wrong", "Repeated grunts listed as trills", "PERLIS", 238.2, 242.2, 300, 10000, 1024,
     "Perlis-Kedah at midnight. Short buzzing bursts, perhaps fish. Because they repeat, the tool believes each one more."),
    ("15_twice", "What still goes wrong", "Listed twice", "D1_120426/20260414_050000.flac", 682.3, 684.1, 300, 11000, 512,
     "One chirp and its harmonic at twice the pitch, listed as two calls. About one line in nine of version 1's list repeated another. Version 2 joins them."),
    ("16_missed", "What is still missed", "Visible trill, not heard", "D1_180626/20260620_220000.flac", 1490.9, 1492.6, 300, 9000, 1024,
     "A rising line from 3.7 to 4.6 kHz, crossed by snaps. Only 7 of the 186 marked calls in June went completely unheard."),
    ("17_too_low", "What is still missed", "Heard, but ranked just too low", "D1_180626/20260619_020000.flac", 1630.6, 1632.2, 300, 9000, 512,
     "The detector heard this chirp and scored it -2.7. The cut is -2.6. Weak calls on their own are lost at this step, not in the hearing."),
    ("18_pieces_a", "One trill or several? (your answers)", "A. Four marks in 2.2 seconds, pauses of 0.04 to 0.15 s", "D1_120426/20260412_140000.flac", 902.9, 906.1, 300, 7000, 1024,
     "Your answer: more than one animal, and the lower one is one long call. The tool follows the lower one as one line. The line above it runs at 1.67 times its pitch, so it is not a harmonic."),
    ("19_pieces_b", "One trill or several? (your answers)", "B. Four marks, pauses of 0.1 to 0.2 s", "D1_120426/20260414_030000.flac", 2272.8, 2276.1, 300, 7000, 1024,
     "Your answer: one long call. Three trills and a chirp in the marks, one line for the tool."),
    ("20_pieces_c", "One trill or several? (your answers)", "C. Three marks, pauses of 0.3 and 0.4 s", "D1_080426/20260411_060000.flac", 992.1, 994.9, 300, 8000, 1024,
     "Your answer: most likely one long call. A faint line runs through the pauses, and the tool lists one call."),
    ("21_pieces_d", "One trill or several? (your answers)", "D. Two marks, pause of 1.1 s", "D1_080426/20260411_060000.flac", 987.0, 990.6, 300, 8000, 1024,
     "Your answer: not sure. One long call with something masking it, or several shorter ones. The detector followed a faint line all the way across, so it lists one."),
]


def layers(key, a, b):
    """What people and detectors wrote between a and b."""
    out = dict(marks=[], lines=[], boxes=[], old=[])
    if key in ("LGK", "PERLIS"):
        tag = "LGK2025__20250504_030000" if key == "LGK" else "PerlisKedah2022__H2_20220608_000000"
        h = np.load(HERE / "artifacts" / "elsewhere" / f"{tag}.ch1.npz")
        s = np.load(HERE / "artifacts" / "elsewhere_scores.npz")[tag]
        q = (s >= june()["cut"]) & (h["start"] < b) & (h["end"] > a)
        out["boxes"] = [(h["start"][i], h["end"][i], h["low"][i] - 150, h["high"][i] + 150) for i in np.flatnonzero(q)]
        return out
    out["marks"] = [r for r in raven(key) if r[0] < b and r[1] > a]
    d = june() if "180626" in key else april("april_b")
    for i in np.flatnonzero((d["rec"] == key) & (d["score"] >= d["cut"])):
        e = d["ev"][i]
        if e["start"] < b and e["end"] > a:
            out["lines"].append((np.asarray(e["frame"]) * 256 / 48000, e["freq"]))
    return out


def path(key):
    return {"LGK": LGK, "PERLIS": PERLIS}.get(key, DUGONG / key)


def picture(ax, item, title=True):
    name, _, head, key, a, b, lo, hi, n, _ = item
    ly = layers(key, a, b)
    if name in ("05_unmarked_chirp", "06_unmarked_pair"):              # the best list before 12 December
        import data
        ly["old"] = [(q["start"], q["end"], q["low"], q["high"]) for q in data.alerts() if q["recording"] == key and q["start"] < b and q["end"] > a]
    if name == "09_old_snap":
        ly["old"] = [(821.336, 821.423, 2042, 3997)]
    if name == "10_old_pieces":
        with (VERIFIER / f"{key}.Table.1.selections.txt").open() as f:
            ly["old"] = [(float(r["Begin Time (s)"]), float(r["End Time (s)"]), float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]))
                         for r in csv.DictReader(f, delimiter="\t")]
        ly["old"] = [r for r in ly["old"] if r[0] < b and r[1] > a]
        ly["lines"] = []
    if name in ("12_nothing",):
        ly["boxes"] = [NOTHING]
        ly["lines"] = []
    draw(ax, path(key), a, b, lo, hi, n, **ly)
    if title:
        ax.set_title(head, loc="left")
    return ly


NOTHING = (0, 0, 0, 0)


def legend(fig, ly):
    """Name only the overlays that are really in the picture."""
    names = [(MARK, "--", "marked by the annotator", ly["marks"]), (HEARD, "-", "listed by the current tool", ly["lines"] or ly["boxes"]), (OLD, "-", "listed by an earlier detector", ly["old"])]
    hs = [plt.Line2D([], [], color=c, ls=s, lw=1.6, label=t) for c, s, t, v in names if len(v)]
    if hs:
        fig.legend(handles=hs, loc="upper right", ncol=len(hs), fontsize=8, facecolor="#2a1a3a", labelcolor="white", framealpha=1, edgecolor="none", borderpad=.5)


def main():
    global NOTHING
    d = april("june_b2")
    i = int(np.flatnonzero((d["rec"] == "D1_120426/20260415_020000.flac") & (np.abs(d["start"] - 2455.1) < .4) & (d["code"] == "N"))[0])
    NOTHING = (d["start"][i], d["end"][i], d["low"][i] - 150, d["high"][i] + 150)
    only = set(sys.argv[1:])
    info = []
    for item in SET:
        name = item[0]
        if not only or name in only:
            wide = 5.2 + 1.1 * min(4, item[5] - item[4])
            fig, ax = plt.subplots(figsize=(wide, 3.1))
            ly = picture(ax, item, title=False)
            fig.subplots_adjust(left=.09, right=.97, top=.88, bottom=.155)
            legend(fig, ly)
            fig.savefig(HERE / "examples" / f"{name}.png", dpi=110)
            plt.close(fig)
            sec = clip(path(item[3]), item[4], item[5], HERE / "examples" / f"{name}.flac")
            print(f"{name:20s} {sec:4.1f} s   marks {len(ly['marks'])}  listed {len(ly['lines']) + len(ly['boxes'])}  old {len(ly['old'])}", flush=True)
        info.append(dict(name=name, group=item[1], title=item[2], recording=item[3] if "/" in item[3] else str(path(item[3]).relative_to(MARECET)), start=item[4], end=item[5], note=item[9]))
    (HERE / "data" / "examples.json").write_text(json.dumps(info, indent=1))
    page()


STYLE = """
:root { --page:#f7f7f5; --card:#ffffff; --ink:#1b1b1b; --soft:#5d5d5d; --line:#e2e2de; --accent:#1b64be; }
@media (prefers-color-scheme: dark) { :root { --page:#121212; --card:#1c1c1c; --ink:#ececec; --soft:#a3a3a3; --line:#333; --accent:#84b9f3; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:16px/1.5 system-ui, sans-serif; }
main { max-width:1040px; margin:0 auto; padding:28px 16px 80px; }
h1 { font-size:1.6rem; line-height:1.25; margin:0 0 8px; }
h2 { font-size:1.2rem; margin:44px 0 4px; }
p { margin:6px 0; max-width:70ch; }
.soft { color:var(--soft); font-size:.92rem; }
label { display:inline-flex; gap:8px; align-items:center; padding:8px 0; cursor:pointer; }
article { background:var(--card); border:1px solid var(--line); border-radius:8px; margin:14px 0; padding:14px; }
article h3 { font-size:1rem; margin:0 0 4px; }
img { display:block; width:100%; height:auto; border-radius:4px; margin:10px 0; background:#fff; }
audio { width:100%; max-width:520px; height:40px; }
a { color:var(--accent); }
"""

SCRIPT = """
const players = [...document.querySelectorAll('audio')], slow = document.getElementById('slow');
const pace = () => players.forEach(a => { a.preservesPitch = !slow.checked; a.playbackRate = slow.checked ? 0.5 : 1; });
slow.addEventListener('change', pace);
players.forEach(a => a.addEventListener('play', () => { pace(); players.forEach(b => { if (b !== a) b.pause(); }); }));
"""

ABOUT = {
    "Real calls that nobody had marked": "By your own ratings, about half of the unmarked sounds on the list are clear calls.",
    "One trill or several? (your answers)": "You answered on 27 December. From now on one heard line is one call, and a pause of up to half a second does not split a trill.",
}


def page():
    """listen.html: every example in one file that works offline."""
    code = lambda p: base64.b64encode(p.read_bytes()).decode()
    out, group = [], None
    for name, g, title, key, a, b, *_, note in SET:
        if g != group:
            out.append(f"<h2>{html.escape(g)}</h2>" + (f"<p class=soft>{html.escape(ABOUT[g])}</p>" if g in ABOUT else ""))
            group = g
        where = key if "/" in key else str(path(key).relative_to(MARECET / "Hydromoth - PAM"))
        out.append(f"<article id={name}><h3>{html.escape(title)}</h3><p>{html.escape(note)}</p>"
                   f"<img alt='Spectrogram: {html.escape(title, quote=True)}' src='data:image/png;base64,{code(HERE / 'examples' / (name + '.png'))}'>"
                   f"<audio controls preload=metadata aria-label='{html.escape(title, quote=True)}' src='data:audio/flac;base64,{code(HERE / 'examples' / (name + '.flac'))}'></audio>"
                   f"<p class=soft>{html.escape(where)}, {a:.1f} to {b:.1f} s</p></article>")
    (HERE / "listen.html").write_text(
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><title>Dugong detector: 21 sounds</title>"
        f"<style>{STYLE}</style></head><body><main><h1>What the detector gets right and wrong, in 21 sounds</h1>"
        "<p>White dashed boxes are the annotator's marks. Light blue is what version 1 of the current tool lists. Orange is what earlier detectors listed.</p>"
        "<p class=soft>For listening, rumble was removed, the sound was made louder and the snaps were softened. Use headphones for the faint ones.</p>"
        "<label><input type=checkbox id=slow> Play at half speed (one octave lower)</label>" + "".join(out) + f"</main><script>{SCRIPT}</script></body></html>")
    print("listen.html", round((HERE / "listen.html").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
