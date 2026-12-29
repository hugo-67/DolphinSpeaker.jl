"""Examples of the artificial sound that the ear was taught with, made by the original generator with the original settings.    uv run trials/model_card_dreams.py
# seconds. Needs dream.py and the library of the old folder. Writes docs/model_card/dreams.png and dreams_statistics.png, and local/card/dreams.json"""
import importlib.util
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from marine_sound import HOME, ear, selftest
from marine_sound.sound import B0, BINS, DF, FRAME, HOP, SR
from model_card import OUT
from model_card_examples import paths
from model_card_figures import BLUE, GREY, ORANGE, save

OLD = HOME.parent / "dugong_reviews/20261212_signal_machine"
spec = importlib.util.spec_from_file_location("dream", OLD / "dream.py")
dream = sys.modules["dream"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dream)
SAMPLES, N = 768 * HOP, 6                                            # 4.1 s, as in the teaching


def main():
    dev, where = ear.DEVICE, paths()
    lib = torch.as_tensor(np.load(OLD / "artifacts/libraries/april_b.npz")["contours"], dtype=torch.float32, device=dev)
    prior = dream.Prior(look_db=(-2.0, 18.0), library=lib, library_share=0.5)
    g = torch.Generator(dev).manual_seed(3)
    names = [k for k in where if k[0] == "April 2026"][::len([k for k in where if k[0] == "April 2026"]) // N][:N]
    noise = torch.stack([ear.whitened(selftest.sound(where[k][0], 1200, 40, where[k][1]), dev)[15 * SR:15 * SR + SAMPLES] for k in names])
    x, (ridge, vague, *_) = dream.make(noise, prior, g)
    maps = ear.Front(dev)(x)[:, 2].float().cpu().numpy()
    f, ax = plt.subplots(4, 3, figsize=(15, 11), sharex=True, sharey=True)
    box = (0, SAMPLES / SR, B0 * DF / 1000, (B0 + BINS) * DF / 1000)
    for n in range(N):
        a, b = ax[n // 3 * 2, n % 3], ax[n // 3 * 2 + 1, n % 3]
        a.imshow(maps[n], origin="lower", aspect="auto", cmap="gray_r", vmin=-1, vmax=4, extent=box)
        t = np.ones((*ridge[n].shape, 3))
        for m, c in ((vague[n], (0.95, 0.65, 0.0)), (ridge[n], (0.15, 0.49, 0.88))):
            m = m.clamp(0, 1).cpu().numpy()[..., None]
            t = t * (1 - m) + m * np.array(c)
        b.imshow(t, origin="lower", aspect="auto", extent=box, interpolation="nearest")
        a.set_title(f"example {n + 1}: what the network hears", fontsize=10)
        b.set_title("what it has to answer (blue). Orange: does not count", fontsize=10)
        for q in (a, b):
            q.grid(False)
    for q in ax[:, 0]:
        q.set_ylabel("kHz")
    for q in ax[-1]:
        q.set_xlabel("s")
    f.tight_layout()
    save("dreams", f)
    # what the shapes are like
    out, sets = {}, {"generated": dream.Prior(look_db=(-2.0, 18.0)), "from the library": dream.Prior(look_db=(-2.0, 18.0), library=lib, library_share=1.0)}
    f, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for (name, p), c in zip(sets.items(), (GREY, BLUE)):
        curve, dur = dream.contours(20000, p, g)
        pitch, dur = torch.exp(curve).cpu().numpy(), dur.cpu().numpy()
        steep = np.percentile(np.abs(np.diff(pitch, axis=1)) / (dur[:, None] / 63) / 1000, 90, axis=1)
        mid = np.median(pitch, 1) / 1000
        out[name] = {k: dict(zip(("5%", "50%", "95%"), np.round(np.percentile(v, (5, 50, 95)), 3).tolist())) for k, v in (("length, s", dur), ("middle, kHz", mid), ("steepness, kHz/s", steep))} | {"steeper than 40 kHz/s": round(float((steep > 40).mean()), 3), "highest point above 11.5 kHz": round(float((pitch.max(1) > 11500).mean()), 3)}
        for a, v, bins in zip(ax, (dur, mid, steep), (np.geomspace(0.03, 3.5, 40), np.geomspace(0.7, 13.5, 40), np.geomspace(0.1, 300, 40))):
            a.hist(v, bins, histtype="step", color=c, lw=2, label=name, density=False, weights=np.full(len(v), 100 / len(v)))
    for a, t, k in zip(ax, ("length, s", "middle pitch, kHz", "steepness of the steepest tenth, kHz per second"), ([0.03, 0.1, 0.3, 1, 3], [1, 2, 4, 8, 13], [0.1, 1, 10, 100])):
        a.set(xscale="log", xlabel=t, yticks=[])
        a.set_xticks(k, [str(v) for v in k])
        a.minorticks_off()
        a.spines["left"].set_visible(False)
    ax[0].legend(loc="upper right", fontsize=9)
    f.suptitle(f"Shapes of the artificial calls: half are generated, half are drawn from {len(lib):,} lines heard in April", x=0.01, ha="left", fontsize=11)
    f.tight_layout()
    save("dreams_statistics", f)
    out["library"] = len(lib)
    (OUT / "dreams.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
