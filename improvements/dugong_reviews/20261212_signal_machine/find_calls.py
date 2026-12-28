"""Find dugong calls in recordings. See USAGE.md.

    python find_calls.py check                       # is everything installed? about a minute
    python find_calls.py run RECORDINGS OUT          # one Raven table per recording, plus calls.csv and summary.csv
    python find_calls.py run RECORDINGS OUT --setting clean

RECORDINGS is a folder (searched with its subfolders) or one .wav or .flac file.
What was heard is kept in OUT/heard, so running again with another setting
takes seconds, and an interrupted run goes on where it stopped.
"""
import argparse
import csv
from hashlib import sha256
from math import gcd
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

import beside
import calls
import describe
import ear
import hear
import name as N
import table as T
from scan import log_error

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
EAR, NAMES = WEIGHTS / "ear_april.pt", WEIGHTS / "names_april.npz"
EXAMPLE = HERE / "example"
SETTINGS = dict(clean=0.7916780197928548, balanced=-2.6027089115259328, complete=-4.7626252717434365)   # results/june_frozen.json
COLUMNS = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Begin File",
           "Type", "Score", "Notes"]
STEP = ear.CHUNK / ear.SR                                            # pieces of long files start on the network's own grid
MARGIN = 2 * STEP                                                    # shared by neighbouring pieces, about 20 s


def pieces(path, channel, minutes):
    """Mono float32 at 48 kHz in pieces: (offset in s, sound, first and last second this piece answers for)."""
    with sf.SoundFile(path) as f:
        if not 0 < f.frames < 2 ** 62:
            raise ValueError("no readable sound. The file is empty or was cut off while recording")
        if channel > f.channels:
            raise ValueError(f"{path.name} has {f.channels} channel(s), channel {channel} was asked for")
        sr, core = f.samplerate, max(6, round(minutes * 60 / STEP)) * STEP
        want, at = round((core + 2 * MARGIN) * sr), 0
        while True:
            if at:
                f.seek(round(at * core * sr))
            x = f.read(want, dtype="float32", always_2d=True)[:, channel - 1]
            last = len(x) < want
            if sr != ear.SR:
                g = gcd(sr, ear.SR)
                x = resample_poly(x, ear.SR // g, sr // g).astype(np.float32)
            if len(x) >= ear.SR:
                yield at * core, x, (at * core + MARGIN if at else 0), (np.inf if last else (at + 1) * core + MARGIN)
            if last:
                return
            at += 1


def listen(net, front, path, channel, minutes, batch, lines=False):
    """Every voice in one recording with its description, as plain arrays. Also the length in seconds.

    lines: also the pitch of every voice over time, and what sounds beside it. Voice i owns frame[at[i]:at[i + 1]] and freq[at[i]:at[i + 1]].
    """
    events, feats, seconds = [], [], 0.0
    frame, freq, side = [], [], []
    for offset, x, lo, hi in pieces(path, channel, minutes):
        seconds = offset + len(x) / ear.SR
        w = ear.whitened(x)
        ev = calls.group(hear.hear(net, front, w, batch=batch))
        by = beside.measure(w, ev) if lines else [None] * len(ev)
        for e, env, b in zip(ev, describe.ride(w, ev) if ev else [], by):
            mid = offset + (e["start"] + e["end"]) / 2
            if lo <= mid < hi:
                feats.append(describe.features(e, env))
                events.append(dict(start=offset + e["start"], end=offset + e["end"], low=e["low"], high=e["high"]))
                if lines:
                    frame.append(e["frame"] + round(offset * ear.SR / ear.HOP))
                    freq.append(e["freq"])
                    side.append(b)
        del w
        torch.cuda.empty_cache()
    feats = np.array(feats, np.float32).reshape(-1, len(describe.NAMES))
    out = {k: np.array([e[k] for e in events]) for k in ("start", "end", "low", "high")}
    if lines:
        out |= dict(at=np.cumsum([0, *map(len, frame)]), frame=np.concatenate([np.zeros(0, np.int64), *frame]), freq=np.concatenate([np.zeros(0, np.float32), *freq]), beside=np.array(side, np.float32).reshape(-1, len(beside.NAMES)))
    return dict(out, x=feats, near=T.setting(events, feats), seconds=seconds)


def write_table(path, file, channel, h, score, trill, cut):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [i for i in np.argsort(h["start"], kind="stable") if score[i] >= cut]
    with path.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for n, i in enumerate(rows, 1):
            w.writerow([n, "Spectrogram 1", channel, f"{max(0, h['start'][i] - 0.01):.4f}", f"{h['end'][i] + 0.01:.4f}",
                        f"{max(0, h['low'][i] - 150):.0f}", f"{h['high'][i] + 150:.0f}", file, "trill" if trill[i] else "chirp",
                        f"{score[i]:.2f}", ""])
    return rows


def find(source, out, cut, ear_file=EAR, names_file=NAMES, channel=1, minutes=60, batch=4, again=False):
    source, out = Path(source), Path(out)
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    if not files:
        sys.exit(f"no .wav or .flac recordings in {source}")
    base = source.parent if source.is_file() else source
    names, tag = N.load(names_file), sha256(Path(ear_file).read_bytes()).hexdigest()[:12]
    net = front = None
    every, summary, failed, t0 = [], [], [], time.time()
    for n, p in enumerate(files, 1):
        rel = p.relative_to(base)
        kept = out / "heard" / rel.with_suffix(f".ch{channel}.npz")
        try:
            h = None
            if kept.exists() and not again:
                with np.load(kept, allow_pickle=False) as f:
                    h = {k: f[k] for k in f.files}
                if str(h["ear"]) != tag:
                    h = None
            if h is None:
                if net is None:
                    net, front = ear.load(ear_file), ear.Front()
                h = dict(listen(net, front, p, channel, minutes, batch), ear=tag)
                kept.parent.mkdir(parents=True, exist_ok=True)
                tmp = kept.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **h)
                tmp.replace(kept)
        except Exception as e:                                        # one bad file must not stop a long run
            log_error(f"find_calls {p}")
            failed.append((rel, e))
            print(f"[{n}/{len(files)}] {rel}: FAILED, {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
            continue
        score, trill = N.score(names, h) if len(h["start"]) else (np.zeros(0), np.zeros(0, bool))
        rows = write_table(out / rel.with_suffix(".Table.1.selections.txt"), p.name, channel, h, score, trill, cut)
        every += [[str(rel), f"{h['start'][i]:.3f}", f"{h['end'][i]:.3f}", f"{h['low'][i]:.0f}", f"{h['high'][i]:.0f}",
                   "trill" if trill[i] else "chirp", f"{score[i]:.2f}"] for i in rows]
        hours, t = float(h["seconds"]) / 3600, int(trill[rows].sum()) if rows else 0
        summary.append([str(rel), f"{hours:.3f}", len(rows) - t, t, f"{len(rows) / hours:.1f}" if hours else ""])
        print(f"[{n}/{len(files)}] {rel}: {len(rows) - t} chirps, {t} trills ({time.time() - t0:.0f} s)", flush=True)
    for name, head, rows in (("calls.csv", ["file", "start_s", "end_s", "low_hz", "high_hz", "type", "score"], every),
                             ("summary.csv", ["file", "hours", "chirps", "trills", "calls_per_hour"], summary)):
        with (out / name).open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head, *rows])
    hours = sum(float(r[1]) for r in summary)
    print(f"\n{len(every)} calls in {hours:.1f} hours of {len(summary)} recordings ({len(every) / max(hours, 1e-9):.1f} per hour). Results in {out}")
    if failed:
        print(f"{len(failed)} recording(s) could not be read: " + ", ".join(str(f) for f, _ in failed))
    return every, failed


def check(args):
    """Run the example clip and compare with the calls it should give."""
    import tempfile
    for line in (WEIGHTS / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        if sha256((WEIGHTS / name).read_bytes()).hexdigest() != want:
            sys.exit(f"weights/{name} is damaged. Fetch it again, for example with: git checkout -- weights/{name}")
    print(f"device: {ear.DEVICE}" + (f" ({torch.cuda.get_device_name()})" if ear.DEVICE == "cuda" else " (no NVIDIA GPU found, this will be slow but works)"))
    with (EXAMPLE / "expected.csv").open(newline="") as f:
        want = [(float(r["start_s"]), float(r["end_s"]), r["type"]) for r in csv.DictReader(f)]
    with tempfile.TemporaryDirectory() as d:
        got, failed = find(EXAMPLE, d, SETTINGS["balanced"])
    if failed:
        sys.exit("The example could not be read. See the message above.")
    hit = sum(any(abs(a - float(g[1])) < 0.03 and abs(b - float(g[2])) < 0.03 and k == g[5] for g in got) for a, b, k in want)
    print(f"{hit} of the {len(want)} expected calls were found, {len(got)} in all.")
    if hit >= 0.9 * len(want) and len(got) <= 1.1 * len(want) + 1:
        print("OK. Everything works.")
    else:
        sys.exit("NOT OK. The result differs from the expected one. Check the package versions in requirements.txt.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("check", help="test the installation on a short clip")
    a = sub.add_parser("run", help="find calls in a folder or a file")
    a.add_argument("recordings")
    a.add_argument("out")
    a.add_argument("--setting", choices=SETTINGS, default="balanced", help="clean: few mistakes. complete: few misses. Default: balanced")
    a.add_argument("--score", type=float, help="an exact score cut instead of a named setting")
    a.add_argument("--channel", type=int, default=1)
    a.add_argument("--minutes", type=float, default=60, help="sound handled at once. Lower it if memory runs out")
    a.add_argument("--batch", type=int, default=4, help="lower it to 1 if GPU memory runs out")
    a.add_argument("--again", action="store_true", help="listen again even if OUT already holds this recording")
    a.add_argument("--ear", default=EAR, help="another ear from train.py")
    a.add_argument("--names", default=NAMES, help="another naming model")
    args = ap.parse_args()
    if args.what == "check":
        return check(args)
    cut = SETTINGS[args.setting] if args.score is None else args.score
    _, failed = find(args.recordings, args.out, cut, args.ear, args.names, args.channel, args.minutes, args.batch, args.again)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
