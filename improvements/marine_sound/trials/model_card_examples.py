"""Pictures and sounds for the model card, drawn by fixed rules and not picked by hand.    uv run trials/model_card_examples.py    # writes docs/model_card/examples/

Sheets hold twelve sounds of a kind drawn at random. The single examples are the first of each kind in the same draw, unless `CHOSEN` says which one, and come with
a sound file. Sound below 300 Hz is taken away and the loudest point is set to 90%.
"""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt, spectrogram
import soundfile as sf

from marine_sound import HOME, find, gate, name as N, selftest, sources
from model_card import H, I, OUT

TO, SR = HOME / "docs/model_card/examples", 48000
BLUE, RED, INK, SOFT = "#257de0", "#ec4647", "#191919", "#666666"
AROUND, N_SHEET = 1.0, 12
CHOSEN = {}


def paths():
    s, _ = sources.read(HOME / "sources.toml")
    return {(k["name"], p.relative_to(k["folder"]).with_suffix("").as_posix()): (p, k["channel"]) for k in s for p in sources.there(k)}


def sounds(d):
    """{kind: [(recording, start, end, low, high, what is listed, what is marked, note)]}, all of them, in random order."""
    out, cut = {}, d["predictions"][4][1][1]
    model = N.load(HOME / "weights/names_v4.npz")
    add = lambda kind, *v: out.setdefault(kind, []).append(v)
    say = lambda c: f"{c['type']}, chance {find.chance(model, c['score'])[0]:.0f}%" if c["type"] in N.KINDS else c["type"]
    for k, r in enumerate(d["recordings"]):
        got = d["listed"][4][k][cut]
        for means, said, a, b, low, high in got["taken"]:
            who = "dugong" if means in N.KINDS else means.split()[0]
            kind = {"chirp": "chirp found", "trill": "trill found"}.get(means, f"{who} right") if said == means else f"{who} call not heard" if said == "not heard" and who == "dugong" else f"{who} not heard" if said == "not heard" else f"{who} call heard but not listed" if said == "not listed" and who == "dugong" else \
                f"{who} taken for a dugong" if said in N.KINDS and who != "dugong" else f"{who} undecided" if "?" in said else None
            if kind:
                hit = [c for c in got["calls"] if c["start"] < b and c["end"] > a and c["type"] == said]
                add(kind, k, a, b, low, high, say(max(hit, key=lambda c: c["score"])) if hit else said, means, "")
        if not r["home"] and not r["species"]:
            for c in got["calls"]:
                kind = "false dugong at a place without dugongs" if c["type"] in N.KINDS else f"{c['type'].split()[0]} dolphin named at a place where nobody saw one" if c["type"] in (H, I) else None
                if kind:
                    add(kind, k, c["start"], c["end"], c["low"], c["high"], say(c), "", r["source"])
        if r["source"] == "June 2026":
            h = r["h"]
            for a, b, low, high, verdict, _ in r["ratings"]:
                c = next((c for c in got["calls"] if c["type"] in N.KINDS and c["start"] < b and c["end"] > a and c["low"] < high and c["high"] > low), None)
                if c and verdict in (0, 1):
                    add("June, judged " + ("a call" if verdict else "no call"), k, c["start"], c["end"], c["low"], c["high"], say(c), "", "")
        if r["home"]:
            for c in got["calls"]:
                j = [v for v in r["ratings"] if v[0] < c["end"] and v[1] > c["start"]]
                if c["type"] in N.KINDS and r["source"] == "April 2026" and j and j[0][4] == 0:
                    add("April, judged no call", k, c["start"], c["end"], c["low"], c["high"], say(c), "", "")
    rng = np.random.default_rng(4)
    return {k: [v[i] for i in rng.permutation(len(v))] for k, v in out.items()}


def picture(ax, x, a0, v, small=True):
    f, t, p = spectrogram(x, SR, "hann", 1024, 1024 - 192, mode="psd")
    q = 10 * np.log10(p + 1e-14)
    q -= np.median(q, 1, keepdims=True)
    ax.imshow(q, origin="lower", aspect="auto", cmap="gray_r", vmin=0, vmax=28, extent=(a0 - v[1], a0 - v[1] + len(x) / SR, 0, SR / 2000))
    ax.add_patch(plt.Rectangle((0, v[3] / 1000 - 0.25), v[2] - v[1], (v[4] - v[3]) / 1000 + 0.5, fill=False, ec=RED, lw=1.1))
    ax.set_ylim(0, 24 if v[4] > 15000 else 16)
    ax.grid(False)


def cut_out(where, r, v, around=AROUND):
    p, channel = where[r["source"], r["name"]]
    a0 = max(0.0, v[1] - around)
    x = selftest.sound(p, a0, v[2] + around - a0, channel)
    return a0, sosfiltfilt(butter(4, 300, "high", fs=SR, output="sos"), x), p


def main():
    TO.mkdir(parents=True, exist_ok=True)
    d = pickle.load((OUT / "predictions.pkl").open("rb"))
    where, kinds, rec, index = paths(), sounds(d), d["recordings"], []
    plt.rcParams.update({"font.size": 8, "figure.dpi": 110, "savefig.bbox": "tight"})
    name = lambda r: Path(r["name"]).name
    clock = lambda s: f"{int(s // 60)}:{s % 60:05.2f}"
    for kind, all_of in kinds.items():
        slug = kind.replace(",", "").replace(" ", "_").lower()
        f, ax = plt.subplots(3, 4, figsize=(14, 7.4))
        for a in ax.flat:
            a.axis("off")
        for n, (a, v) in enumerate(zip(ax.flat, all_of[:N_SHEET])):
            r = rec[v[0]]
            a0, x, p = cut_out(where, r, v)
            a.axis("on")
            picture(a, x, a0, v)
            a.set_title(f"{n + 1}. {r['source']}\n{p.name[:34]} {clock(v[1])}\n{v[5]}", fontsize=7.5, loc="left", color=INK)
            index.append(dict(kind=kind, n=n + 1, source=r["source"], file=str(p), start=round(v[1], 2), end=round(v[2], 2), low=round(v[3]), high=round(v[4]), listed=v[5], marked=v[6]))
        f.suptitle(f"{kind}: {min(len(all_of), N_SHEET)} drawn at random from {len(all_of):,}. Seconds and kHz, red box: the sound", x=0.01, ha="left", fontsize=11)
        f.tight_layout()
        f.savefig(TO / f"sheet_{slug}.png", facecolor="white")
        plt.close(f)
        pick = all_of[CHOSEN.get(kind, 1) - 1]
        r = rec[pick[0]]
        a0, x, p = cut_out(where, r, pick, 2.0)
        sf.write(TO / f"{slug}.flac", (0.9 * x / np.abs(x).max()).astype(np.float32), SR, subtype="PCM_16")
        f, a = plt.subplots(figsize=(8, 2.7))
        picture(a, x, a0, pick)
        a.set(xlabel="s", ylabel="kHz")
        a.set_title(f"{kind}. {r['source']}, {p.name}, {clock(pick[1])}. Listed: {pick[5]}", fontsize=8.5, loc="left")
        f.savefig(TO / f"{slug}.png", facecolor="white")
        plt.close(f)
    (TO / "index.json").write_text(json.dumps(index, indent=1))
    print({k: len(v) for k, v in kinds.items()})


if __name__ == "__main__":
    main()
