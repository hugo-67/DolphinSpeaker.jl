"""The whole computer is used, the numbers do not depend on how, and nothing is lost if it is full.    uv run tests/whole_computer.py"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile

import numpy as np
import psutil
from scipy.signal import resample_poly
import soundfile as sf
import torch

from marine_sound import computer, ear, example, find, hear
from marine_sound.sound import SR, instantaneous_level, whiten

bad = 0


def rule(what, fine):
    global bad
    bad += not fine
    print("ok  " if fine else "BAD ", what)


def heard(files, **more):
    """What `recordings` gives, and what it printed."""
    said = io.StringIO()
    with redirect_stdout(said):
        out = list(hear.recordings(files, find.EAR, **more))
    return out, said.getvalue()


same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in a)
rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(computer.cores()) as pool:
    d = Path(d)
    for sr, channels, kind, form in ((48000, 1, "flac", "PCM_16"), (384000, 1, "wav", "PCM_16"), (384000, 1, "flac", "PCM_16"), (96000, 2, "wav", "PCM_24"), (44100, 2, "flac", "PCM_16"), (32000, 1, "wav", "PCM_16")):
        p, n = d / f"noise.{kind}", int(33.3 * sr)
        sf.write(p, 0.1 * rng.standard_normal((n, channels)), sr, subtype=form)
        x = sf.read(p, dtype="float32", always_2d=True)[0][:, channels - 1]
        g = np.gcd(sr, SR)
        fine = all(np.array_equal(hear.read(p, a, m, channels, pool), x[a:a + m] if sr == SR else resample_poly(x[a:a + m], SR // g, sr // g)) for a, m in ((0, n), (12345, n - 12345), (sr, 21 * sr + 7), (5, sr)))
        rule(f"{sr / 1000:g} kHz, {channels} channel(s), {kind}: read in blocks by all cores it is the same as in one go", fine)
    noise = 0.1 * rng.standard_normal(40 * SR)
    for kind in ("flac", "wav"):                                     # a recorder that stopped, a copy that was not finished
        sf.write(d / f"whole.{kind}", noise, SR)
        p = d / f"cut.{kind}"
        p.write_bytes((d / f"whole.{kind}").read_bytes()[:int(0.6 * (d / f"whole.{kind}").stat().st_size)])
        got = []
        for how in (lambda: sf.read(p, dtype="float32")[0], lambda: np.concatenate([x for _, x, _, _ in hear.pieces(p, pool=pool)])):
            try:
                got.append(how())
            except sf.LibsndfileError as e:
                got.append(str(e))
        fine = got[0] == got[1] if isinstance(got[0], str) else np.array_equal(*got)
        rule(f"a {kind} file that breaks off: " + (got[1] if isinstance(got[1], str) else f"{len(got[1]) / SR:.0f} of 40 s are read") + ", as in one go", fine)

    def broken():
        yield 1
        yield 2
        raise ValueError("three")
    got = []
    try:
        for i in computer.ahead(broken()):
            got.append(i)
    except ValueError as e:
        got.append(str(e))
    rule(f"what is prepared ahead comes in order, and so does an error: {got}", got == [1, 2, "three"])
    rule(f"{computer.workers(0.001)} small jobs side by side on {computer.cores()} threads, one if they need all the memory", computer.workers(0.001) == computer.cores() and computer.workers(1e6) == 1)

    limits, computer.limits = computer.limits, lambda: [psutil.Process().memory_info().rss + 3 * 2 ** 30]
    rule(f"a limit set from outside counts: {computer.free():.1f} GB, {computer.workers(ear.PIECE)} pieces side by side", computer.free() < 3.1 and computer.workers(ear.PIECE) <= 2)
    computer.limits = limits

    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        x = torch.as_tensor(rng.standard_normal(670 * SR), dtype=torch.float32, device=device)
        x *= 1 + torch.arange(len(x), device=device) / len(x)
        fine = all(torch.equal(whiten(x[:n], SR, highpass=300.0), whiten(x[:n], SR, highpass=300.0, some=10 ** 9)) and torch.equal(instantaneous_level(x[:n], SR), instantaneous_level(x[:n], SR, some=10 ** 9)) for n in (len(x), 200 * SR + 5, SR))
        rule(f"{device}: whitened in parts it is the same as all at once", fine)

    x, calls = example.draw()
    x, calls = x[:15 * SR], [c for c in calls if c[1] < 15]          # a run of chirps
    sf.write(d / "drawn.wav", x, SR)
    (d / "empty.wav").write_bytes(b"")
    sf.write(d / "short.wav", np.zeros(100), SR)
    files = [d / "drawn.wav", d / "empty.wav", d / "short.wav", d / "drawn.wav"]
    (first, empty, short, last), said = heard(files)
    rule("a file that cannot be read does not stop the others, and the order stays", isinstance(empty, Exception) and len(short["start"]) == 0 and same(first, last) and len(first["start"]) == len(calls))
    rule("without a word about the graphics card", said == "")
    with redirect_stdout(io.StringIO()):
        a, _ = find.find(files[0], d / "out")
        (d / "out/heard/drawn.ch1.npz").write_bytes(b"half a file")
        b, failed = find.find(files[0], d / "out")
    rule(f"if what was kept of a recording is damaged, it is heard again: {len(b)} calls", a == b and len(a) == len(calls) and not failed)
    ear.use("cpu")
    (cpu,), _ = heard(files[:1])
    close = lambda a, b: len(a["start"]) == len(b["start"]) and np.abs(a["start"] - b["start"]).max() < 0.02 and np.abs(a["x"][:, :4] - b["x"][:, :4]).max() < 0.2
    rule(f"the processor alone hears the same {len(cpu['start'])} lines", close(first, cpu))
    workers = computer.workers
    for n, what in ((2, "with two pieces side by side"), (1, "or one after the other, as when memory is short")):
        computer.workers = lambda each: n
        (got,), _ = heard(files[:1])
        rule(f"{what}, too", close(cpu, got))
    computer.workers = workers
    ear.use("auto")
    if ear.DEVICE == "cuda":
        room, needs = hear.card_room, []
        for free, what in ((hear.card_need(40 * SR, 4) - 0.1, "with room for one piece at a time it hears the same"), (0.2, "on a full card the processor takes over")):
            hear.card_room = lambda: free
            (got,), said = heard(files[:1])
            rule(f"{what}{': ' + said.strip() if said else ''}", close(first, got) and bool(said) == (free < 1))
        hear.card_room = room
        listen, tried = ear.listen, []

        def full(net, front, w, batch=4):
            tried.append((w.device.type, batch))
            if w.device.type == "cuda":
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate much")
            return listen(net, front, w, batch)
        ear.listen = full
        (got,), said = heard(files[:1])
        ear.listen = listen
        rule(f"memory that runs out on the way costs time, but no recording: {tried}, {said.strip()}", close(first, got) and tried == [("cuda", 4), ("cuda", 1), ("cpu", 1)])
raise SystemExit(f"{bad} rules broken" if bad else 0)
