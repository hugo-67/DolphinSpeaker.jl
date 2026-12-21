"""Display two real April trajectories, their envelope cuts and the reference."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d

from partition import DT, signals, spans, box
from evaluate import reference
from listen import OUT, SR, ROOT, save


def panel(axes, key, line, heading):
    lo = line.t0 - .18
    hi = line.t0 + line.length*DT + .18
    rec = reference()[key]
    with sf.SoundFile(ROOT / key) as f:
        f.seek(round(lo*SR))
        y = f.read(round((hi-lo)*SR), dtype="float32")
    hz, times, z = stft(y, fs=SR, nperseg=1024, noverlap=896)
    rel = 20*np.log10(abs(z)+1e-10)
    rel -= np.median(rel, axis=1)[:, None]
    t = (np.arange(line.length)+.5) * DT
    a,b,c = axes
    a.pcolormesh(times-.18, hz/1000, rel, shading="auto", vmin=-4, vmax=23,
                 cmap="magma", rasterized=True)
    a.plot(t, line.f/1000, color="#57eddf", lw=1.4)
    a.set_ylim(1.15,4.75)
    a.set_title(heading, loc="left", weight="bold", fontsize=13, pad=11, color="#16304a")
    a.set_ylabel("Frequency (kHz)")
    snr, level = line.energy[:, :2].T
    evidence = .6*snr.clip(-6,25) + .4*(level-np.median(level)).clip(-20,20)
    smooth = gaussian_filter1d(evidence + 1.2*line.odds, .018/DT)
    b.fill_between(t, smooth, smooth.min()-1, color="#e1f3f0")
    b.plot(t, smooth, color="#11776b", lw=1.6)
    b.set_ylabel("Support score")
    for i, (u,v) in enumerate(spans(line, "valley")):
        if i:
            for ax in (a, b):
                ax.axvline(u*DT, color="#f6bd4d" if ax==a else "#c16013", ls="--", lw=1.3)
    c.set_ylim(-.65, 3.65)
    c.set_yticks([3,2,1,0], ["Raven", "Whole", "Troughs", "Conservative"])
    for target in rec.targets:
        if target.kind=="trill" and target.start < hi and target.end > lo:
            c.barh(3, target.end-target.start, left=target.start-line.t0, height=.57, color="#173852")
    for j, mode in enumerate(["whole","valley","conservative"]):
        for i,(start, stop) in enumerate(spans(line, mode)):
            x1,x2 = box(line,start,stop,mode,rec.frames/SR)[:2]
            color = "#8799aa" if mode=="whole" else ["#147d71","#49b3a0"][i%2]
            c.barh(2-j, x2-x1, left=x1-line.t0, height=.57, color=color, edgecolor="white")
    c.set_xlabel("Seconds from the start of the track")
    for ax in axes:
        ax.set_xlim(-.18, hi-line.t0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
    for ax in (b,c):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d4dfe5", lw=.65)
    return y, dict(recording=key, parent=line.parent, first_sample=round(lo*SR), samples=len(y))


def main():
    chosen = {4581:"Three gestures along one track", 4318:"A conservative merge loses a boundary"}
    found = {e.parent:(key,e) for key, group in signals() for e in group if e.parent in chosen}
    fig, axes = plt.subplots(3,2,figsize=(12.9,6.45), sharex="col", height_ratios=[2.1,1,1.2],
                             layout="constrained")
    clips, meta = [], []
    for col,(parent,title) in enumerate(chosen.items()):
        y, item = panel(axes[:,col], *found[parent], title)
        clips.append(y/np.max(abs(y))*.85)
        meta.append(item)
    fig.savefig(OUT / "partition.png", dpi=155, facecolor="white")
    sf.write(OUT / "examples.wav", np.r_[clips[0],np.zeros(int(.6*SR)), clips[1]], SR, subtype="PCM_16")
    save(OUT / "examples.json", dict(clips=meta, gap_seconds=.6, peak_per_clip=.85))


if __name__ == "__main__":
    main()
