#!/usr/bin/env python3
"""Stream audio through an anti-aliased 2 kHz resampler and screen whale LTSA.

This is a *high-recall review prioritizer*, not a species classifier. Each input
file is decoded/resampled exactly once via FFmpeg (libsoxr when available), then
overlapping Hann-window STFT periodograms are averaged in non-overlapping LTSA
time bins. Data stay bounded to a chunk plus one plot page. The resulting PNG,
NPZ, and candidate CSV enable review in Audacity/Raven against original files.

Use `uv run python ltsa.py --help` for all supported options. Run from any cwd.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter

# Prevent workers *per file* from spawning nested BLAS/FFT thread pools. Set
# before NumPy/SciPy imports, including when used through `uv run`.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from scipy import fft as scipy_fft
from scipy.ndimage import median_filter

FS = 2000  # The *actual* resampled sample rate, never just metadata relabeling.
EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".w64", ".ogg", ".mp3", ".m4a"}
CSV_FIELDS = [
    "source_file", "profile", "start_s", "end_s", "approx_duration_s",
    "peak_score_db", "repeated_roughly_on_schedule", "page", "review_png",
]


@dataclass(frozen=True)
class Profile:
    """Literature-informed *screening* band; duration/interval are review cues."""

    low_hz: float
    high_hz: float
    duration_s: tuple[float, float]
    repeat_s: tuple[float, float] | None
    reference_hz: tuple[float, float]
    note: str


PROFILES: dict[str, Profile] = {
    "omura_madagascar": Profile(15, 50, (6, 14), (120, 210), (85, 130), "Madagascar AM singlet; typically about 9 s"),
    "omura_australia_doublet": Profile(17, 55, (10, 20), (120, 240), (90, 140), "Northern Australia doublet; about 15 s"),
    "omura_australia_singlet": Profile(13, 72, (5, 12), (120, 240), (110, 160), "Northern Australian singlet; about 8 s"),
    "omura_broad": Profile(13, 72, (5, 20), (110, 240), (110, 170), "Higher-recall Omura screening across regions"),
    "brydes_be3": Profile(18, 45, (0.8, 4), (25, 550), (220, 300), "Bryde's Be3; 1.7 s, peak around 25.6–33 Hz; use 1 s LTSA bins"),
    "brydes_south_africa": Profile(30, 80, (0.13, 2.5), None, (160, 260), "BeSA1 burst tonal; use 0.5–1 s bins"),
    "brydes_mariana_hypothesis": Profile(450, 580, (0.3, 1.2), None, (650, 800), "Unconfirmed 500 Hz attribution; use 0.25 s bins and 512-point FFT"),
}


def discover(inputs: list[str], out_root: Path) -> list[Path]:
    """Expand files and directories; keep each physical path once."""
    found: dict[str, Path] = {}
    for raw in inputs:
        path = Path(raw).expanduser().resolve()
        if path.is_file():
            paths = [path]
        elif path.is_dir():
            paths = path.rglob("*")
        else:
            raise ValueError(f"Input does not exist: {path}")
        for item in paths:
            if item.is_file() and item.suffix.lower() in EXTENSIONS and not item.is_relative_to(out_root):
                found[str(item)] = item
    return sorted(found.values())


def probe(path: Path) -> dict:
    """Inspect first audio stream; reject inputs not eligible for decimation."""
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels,codec_name:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(p.stdout)
    if not info.get("streams"):
        raise ValueError(f"No audio stream: {path}")
    stream = info["streams"][0]
    sr = int(stream["sample_rate"])
    if sr < FS:
        raise ValueError(f"Input {sr} Hz is below 2 kHz; cannot DECIMATE (no upsampling allowed): {path}")
    return {"sample_rate": sr, "channels": int(stream["channels"]),
            "codec": stream.get("codec_name"), "duration_s": float(info.get("format", {}).get("duration", 0) or 0)}


def ffmpeg_command(path: Path, channel: str, soxr: bool) -> list[str]:
    """Select first hydrophone channel by default to avoid phase cancellation.

    FFmpeg decodes WAV/FLAC/etc, then quality-resamples to 2 kHz *before* STFT.
    Samples are signed float32 PCM on stdout, not a multi-terabyte temp WAV.
    """
    mono = "pan=mono|c0=c0" if channel == "first" else "aformat=channel_layouts=mono"
    resampler = "aresample=2000:resampler=soxr:precision=28" if soxr else "aresample=2000:resampler=swr:filter_size=64"
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
            "-i", str(path), "-map", "0:a:0", "-vn", "-af", f"{mono},{resampler}",
            "-ar", str(FS), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]


def soxr_available() -> bool:
    cfg = subprocess.run(["ffmpeg", "-hide_banner", "-buildconf"], capture_output=True, text=True, check=True)
    return "--enable-libsoxr" in cfg.stdout + cfg.stderr


def usable_memory_bytes() -> int:
    """Honor a tighter cgroup-v2 container limit when present (Linux only)."""
    available = psutil.virtual_memory().available
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        if limit != "max":
            available = min(available, max(0, int(limit) - used))
    except (OSError, ValueError):
        pass
    return available


def spectral_power(frames: np.ndarray, window: np.ndarray, backend: str, keep: int) -> np.ndarray:
    """One-sided PSD in digital amplitude²/Hz, not calibrated dB re 1 µPa.

    Subtract per-frame DC prior to Hann windowing. Float32 batched rFFT means
    power spectra do not require holding a second enormous audio copy in RAM.
    """
    weighted = frames * window[None, :]
    weighted -= frames.mean(axis=1, dtype=np.float32)[:, None] * window[None, :]
    scale = np.float32(1.0 / (FS * np.sum(window**2)))
    if backend == "gpu":
        import cupy as cp
        x = cp.asarray(weighted)
        y = cp.fft.rfft(x, axis=1)[:, :keep]
        power = cp.asnumpy((y.real * y.real + y.imag * y.imag) * scale)
    else:
        y = scipy_fft.rfft(weighted, axis=1, workers=1)[:, :keep]
        power = (y.real * y.real + y.imag * y.imag) * scale
    if keep > 1:
        # DC is not doubled. Nyquist is doubled only when it was not retained.
        last = keep - 1 if keep == len(window) // 2 + 1 else keep
        power[:, 1:last] *= 2
    return power.astype(np.float32, copy=False)


def choose_backend(choice: str, nfft: int, workers: int, file_count: int) -> str:
    """Benchmark batched FFT including GPU transfers; account for CPU file parallelism.

    The total job is often decode/I/O bound; benchmarks are hints, not a global
    optimality guarantee. CPU is the conservative choice without working CUDA.
    """
    if choice == "cpu":
        return "cpu"
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA devices")
        frames = np.random.default_rng(17).standard_normal((min(128, max(4, 524288 // nfft)), nfft), dtype=np.float32)
        win = np.hanning(nfft).astype(np.float32)
        spectral_power(frames, win, "gpu", nfft // 2 + 1)  # CUDA warm-up
        durations = {}
        for backend in ("cpu", "gpu"):
            t0 = perf_counter()
            for _ in range(3):
                spectral_power(frames, win, backend, nfft // 2 + 1)
            durations[backend] = perf_counter() - t0
        # Multiple CPU processes can work on independent files, GPU uses one.
        parallel_factor = max(1, min(workers, file_count))
        if choice == "gpu" or durations["gpu"] * 1.15 < durations["cpu"] / parallel_factor:
            print(f"GPU FFT selected (bench CPU={durations['cpu']:.3f}s GPU={durations['gpu']:.3f}s, CPU workers={parallel_factor})")
            return "gpu"
        print(f"CPU selected by FFT+transfer benchmark (CPU={durations['cpu']:.3f}s GPU={durations['gpu']:.3f}s, workers={parallel_factor})")
    except Exception as exc:
        if choice == "gpu":
            raise RuntimeError("Requested GPU but CuPy/CUDA is unavailable") from exc
        print(f"GPU unavailable; selecting CPU: {exc}")
    return "cpu"


def runs_above(mask: np.ndarray) -> list[tuple[int, int]]:
    """Consecutive true sample intervals [start, end) in one-dimensional mask."""
    edges = np.diff(np.r_[False, mask.astype(bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def score_page(power: np.ndarray, freqs: np.ndarray, profile: Profile,
               threshold_db: float, bin_s: float) -> list[tuple[int, int, float]]:
    """Find raised target-band power relative to 10 min local noise baseline.

    Discount broad-spectrum transients with a quiet reference band. This simple
    contrast score is purposely permissive: it DOES NOT classify whale species,
    learn a call template, or measure proper absolute SPL.
    """
    band = (freqs >= profile.low_hz) & (freqs <= profile.high_hz)
    ref = (freqs >= profile.reference_hz[0]) & (freqs <= profile.reference_hz[1])
    if not band.any() or not ref.any():
        raise ValueError(f"FFT/plot frequency insufficient for profile {profile.note}")
    p = np.maximum(power.astype(np.float64), 1e-18)
    target = 10 * np.log10(p[:, band].mean(axis=1))
    control = 10 * np.log10(p[:, ref].mean(axis=1))
    # An odd rolling-median window avoids median shifts on time boundaries.
    length = min(len(target) // 2 * 2 + 1, int(round(600 / bin_s)) | 1)
    length = max(1, length)
    baseline = median_filter(target, size=length, mode="nearest")
    other_base = median_filter(control, size=length, mode="nearest")
    score = (target - baseline) - 0.5 * (control - other_base)
    return [(a, b, float(score[a:b].max())) for a, b in runs_above(score >= threshold_db)]


def render_page(power: np.ndarray, freqs: np.ndarray, page_start_s: float,
                bin_s: float, output_png: Path, candidates: list[dict], fmax: float) -> None:
    """Render a page-size LTSA PNG with lightly marked candidate time spans."""
    db = 10 * np.log10(np.maximum(power, 1e-18))
    imax = int(np.searchsorted(freqs, fmax, side="right"))
    part = db[:, :imax]
    lower, upper = np.percentile(part, [8, 99.5])
    fig, ax = plt.subplots(figsize=(15, 5.2), layout="constrained")
    ax.imshow(part.T, origin="lower", aspect="auto", interpolation="nearest",
              extent=(page_start_s / 60, (page_start_s + len(power) * bin_s) / 60,
                      0, freqs[imax - 1]), cmap="magma", vmin=lower, vmax=max(upper, lower + 5))
    for cand in candidates:
        ax.axvspan(cand["start_s"] / 60, cand["end_s"] / 60, color="cyan", alpha=0.18)
    ax.set(xlabel="Minutes from beginning of original file", ylabel="Frequency (Hz)",
           title=f"2 kHz LTSA; {bin_s:g} s bins; cyan = review candidates (not confirmed calls)")
    ax.set_ylim(0, fmax)
    fig.savefig(output_png, dpi=140)
    plt.close(fig)


def write_candidates(path: Path, candidates: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(candidates)


def process_file(path_string: str, args_dict: dict) -> dict:
    """Independent file worker; all memory grows only with chunk and page size."""
    args = argparse.Namespace(**args_dict)
    path = Path(path_string)
    info = probe(path)
    st = path.stat()
    signature_payload = {"settings": args_dict, "source_size": st.st_size,
                         "source_mtime_ns": st.st_mtime_ns, "source": str(path)}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()[:12]
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path.stem)[:90]
    name_hash = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    dest = Path(args.output) / f"{stem}__{name_hash}" / f"run-{signature}"
    summary_path = dest / "summary.json"
    if args.resume and summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8")) | {"skipped": True}
    dest.mkdir(parents=True, exist_ok=True)

    nfft, hop = args.nfft, args.hop
    bin_samples = int(round(args.time_bin * FS))
    bins_per_page = max(1, int(round(args.page_minutes * 60 * FS / bin_samples)))
    bin_s = bin_samples / FS
    required_hz = max(args.fmax, *(PROFILES[name].reference_hz[1] for name in args.profiles))
    keep = min(nfft // 2 + 1, int(math.ceil(required_hz * nfft / FS)) + 1)
    freqs = scipy_fft.rfftfreq(nfft, 1 / FS)[:keep]
    window = np.hanning(nfft).astype(np.float32)
    sums = np.zeros((bins_per_page, keep), dtype=np.float64)
    counts = np.zeros(bins_per_page, dtype=np.int32)
    candidates: list[dict] = []
    recent_onsets: dict[str, float] = {}
    page_no = 0
    total_output_samples = 0
    nframes = 0
    started = perf_counter()

    def flush() -> None:
        nonlocal sums, counts, page_no
        valid = np.flatnonzero(counts > 0)
        if len(valid) == 0:
            # Extremely short pages/oversized hops can yield empty pages. Move
            # forward rather than spinning while filling a later page.
            page_no += 1
            return
        rows = int(valid[-1]) + 1
        avg = (sums[:rows] / np.maximum(counts[:rows, None], 1)).astype(np.float32)
        # Fill truly empty bins with floor, e.g. in a very short last page.
        avg[counts[:rows] == 0] = 1e-18
        page_start_s = page_no * bins_per_page * bin_s
        page_name = f"page_{page_no:05d}"
        png_path = dest / f"{page_name}.png"
        rows_now = []
        for name in args.profiles:
            prof = PROFILES[name]
            for i, j, peak in score_page(avg, freqs, prof, args.threshold_db, bin_s):
                onset = page_start_s + i * bin_s
                preceding = recent_onsets.get(name)
                interval = prof.repeat_s
                repeated = bool(preceding is not None and interval is not None and interval[0] <= onset - preceding <= interval[1])
                recent_onsets[name] = onset
                rows_now.append({"source_file": str(path), "profile": name,
                                 "start_s": round(onset, 3),
                                 "end_s": round(page_start_s + j * bin_s, 3),
                                 "approx_duration_s": round((j - i) * bin_s, 3),
                                 "peak_score_db": round(peak, 2),
                                 "repeated_roughly_on_schedule": repeated,
                                 "page": page_no,
                                 "review_png": str(png_path) if not args.no_plots else ""})
        candidates.extend(rows_now)
        if not args.no_npz:
            np.savez_compressed(dest / f"{page_name}.npz", power_db_per_hz=10 * np.log10(np.maximum(avg, 1e-18)),
                                frequencies_hz=freqs, time_bin_s=bin_s, page_start_s=page_start_s,
                                stft_frame_count=counts[:rows])
        if not args.no_plots:
            render_page(avg, freqs, page_start_s, bin_s, png_path, rows_now, args.fmax)
        page_no += 1
        sums.fill(0)
        counts.fill(0)

    command = ffmpeg_command(path, args.channel, args.soxr)
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=int(args.chunk_seconds * FS * 4) + 4096)
    assert proc.stdout is not None and proc.stderr is not None
    carry = np.empty(0, dtype=np.float32)
    next_frame_start = 0
    try:
        while True:
            raw = proc.stdout.read(int(args.chunk_seconds * FS) * 4)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype="<f4")
            total_output_samples += len(samples)
            combined = np.concatenate((carry, samples))
            if len(combined) < nfft:
                carry = combined
                continue
            frame_count = 1 + (len(combined) - nfft) // hop
            frames = np.lib.stride_tricks.sliding_window_view(combined, nfft)[::hop][:frame_count]
            power = spectral_power(frames, window, args.backend, keep)
            positions = next_frame_start + np.arange(frame_count, dtype=np.int64) * hop + nfft // 2
            binned = positions // bin_samples
            # Reduce contiguous frames per time bin on CPU, then store page slices.
            ids, offsets, occurrences = np.unique(binned, return_index=True, return_counts=True)
            grouped_power = np.add.reduceat(power.astype(np.float64), offsets, axis=0)
            for absolute_bin, summed, count in zip(ids, grouped_power, occurrences):
                incoming_page = int(absolute_bin) // bins_per_page
                while incoming_page > page_no:
                    flush()
                slot = int(absolute_bin) % bins_per_page
                sums[slot] += summed
                counts[slot] += count
            advance = frame_count * hop
            next_frame_start += advance
            nframes += frame_count
            carry = combined[advance:]
        # No zero padding at EOF: partial STFT windows would invent low-frequency power.
        flush()
        proc.stdout.close()
        error = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        code = proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed for {path} (exit {code}): {error[-3000:]}")
    except BaseException:
        proc.kill()
        proc.communicate()
        raise

    write_candidates(dest / "candidates.csv", candidates)
    result = {"file": str(path), "output": str(dest), "original_audio": info,
              "resampled_rate_hz": FS, "analyzed_channel": args.channel,
              "fft_samples": nfft, "fft_hop_samples": hop,
              "frequency_resolution_hz": FS / nfft, "time_bin_s": bin_s,
              "resampled_samples": total_output_samples, "stft_frames": nframes,
              "page_count": page_no, "candidate_count": len(candidates),
              "profiles": args.profiles, "candidate_threshold_db": args.threshold_db,
              "backend": args.backend, "elapsed_seconds": round(perf_counter() - started, 2),
              "screening_only": True, "run_signature": signature}
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("inputs", nargs="*", help="Audio file(s) or recursively traversed directories")
    p.add_argument("-o", "--output", default="results", help="Output root (never processes output audio)")
    p.add_argument("--profile", dest="profiles", action="append", choices=sorted(PROFILES),
                   help="Repeat to select profiles; default is four Omura profiles")
    p.add_argument("--list-profiles", action="store_true", help="Display all built-in literature-informed bands")
    p.add_argument("--nfft", type=int, default=8192, help="FFT samples at 2 kHz (8192 = 4.096 s / 0.244 Hz)")
    p.add_argument("--hop", type=int, default=2048, help="STFT step samples (2048 = 1.024 s)")
    p.add_argument("--time-bin", type=float, default=5, help="Seconds averaged per LTSA column")
    p.add_argument("--fmax", type=float, default=120, help="Maximum frequency in plot (reference bands still retained)")
    p.add_argument("--threshold-db", type=float, default=3.5, help="Heuristic local-band contrast threshold (NOT a calibrated detector)")
    p.add_argument("--page-minutes", type=float, default=60, help="One PNG/NPZ per page, bounds memory use")
    p.add_argument("--chunk-seconds", type=float, default=120, help="Decimated PCM processing chunk length")
    p.add_argument("--channel", choices=["first", "mix"], default="first", help="Avoid unwanted phase cancellation by default")
    p.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto", help="Auto benchmarks CPU vs CuPy CUDA")
    p.add_argument("--workers", type=int, default=0, help="CPU file workers; 0 = all available within RAM budget")
    p.add_argument("--memory-fraction", type=float, default=0.70, help="Maximum fraction of currently available RAM reserved for workers")
    p.add_argument("--worker-mb", type=int, default=512, help="Conservative memory allowance per CPU worker")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-npz", action="store_true")
    p.add_argument("--no-resume", action="store_false", dest="resume", help="Recompute even if identical run completed")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    ns = p.parse_args(argv)
    if ns.list_profiles:
        for name, prof in PROFILES.items():
            print(f"{name}: {prof.low_hz}-{prof.high_hz} Hz; {prof.duration_s} s; {prof.note}")
        return 0
    if not ns.inputs:
        p.error("Provide at least one audio file or folder (or use --list-profiles)")
    ns.profiles = ns.profiles or ["omura_madagascar", "omura_australia_doublet",
                                   "omura_australia_singlet", "omura_broad"]
    if ns.nfft < 256 or ns.nfft & (ns.nfft - 1) or not 1 <= ns.hop <= ns.nfft:
        p.error("--nfft must be a power of two >=256; --hop must be 1..nfft")
    if not (0 < ns.time_bin and 0 < ns.page_minutes and ns.chunk_seconds > 0 and
            0 < ns.memory_fraction <= 0.9 and ns.worker_mb >= 128):
        p.error("Invalid time, page, chunk, memory-fraction or worker-mb argument")
    if ns.fmax <= 0 or ns.fmax > FS / 2:
        p.error(f"--fmax must be in (0, {FS / 2}] Hz")
    if ns.time_bin * FS < ns.hop:
        p.error("--time-bin must not be smaller than one STFT hop")
    if ns.nfft / FS > 3 * min(PROFILES[n].duration_s[1] for n in ns.profiles):
        print("WARNING: STFT window much longer than some selected calls: choose shorter --nfft/--hop/--time-bin")
    output = Path(ns.output).expanduser().resolve()
    files = discover(ns.inputs, output)
    if not files:
        p.error("No compatible files found")
    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            p.error(f"Missing executable: {binary} (install ffmpeg)")
    ns.soxr = soxr_available()
    if not ns.soxr:
        print("WARNING: FFmpeg has no libsoxr; using its high-quality SWR resampler")
    available_ram = usable_memory_bytes()
    ram_workers = max(1, int(available_ram * ns.memory_fraction // (ns.worker_mb * 1024**2)))
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = max(1, min(ns.workers or cpu_count, cpu_count, ram_workers, len(files)))
    ns.backend = choose_backend(ns.backend, ns.nfft, workers, len(files))
    if ns.backend == "gpu":
        workers = 1  # Avoid separate CUDA contexts/allocations fighting over VRAM.
    ns.output = str(output)
    output.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} files | backend={ns.backend} | workers={workers} | memory available={available_ram / 2**30:.1f} GiB | soxr={ns.soxr}", flush=True)
    options = vars(ns)
    successes = []
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Bounded outstanding futures: don't enqueue hundreds of thousands of
        # recordings as separate Future objects and waste RAM on scheduler state.
        iterator = iter(files)
        pending = {}

        def submit_up_to_limit() -> None:
            while len(pending) < 2 * workers:
                try:
                    next_path = next(iterator)
                except StopIteration:
                    break
                pending[pool.submit(process_file, str(next_path), options)] = next_path

        submit_up_to_limit()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                path = pending.pop(future)
                try:
                    result = future.result()
                    successes.append(result)
                    print(f"OK {path.name}: {result['candidate_count']} candidates, "
                          f"{result['elapsed_seconds']}s{', resumed' if result.get('skipped') else ''}", flush=True)
                except Exception as exc:
                    failures.append({"file": str(path), "error": str(exc)})
                    print(f"ERROR {path}: {exc}", file=sys.stderr, flush=True)
            submit_up_to_limit()
    consolidated = []
    for result in successes:
        with (Path(result["output"]) / "candidates.csv").open(newline="", encoding="utf-8") as f:
            consolidated.extend(csv.DictReader(f))
    write_candidates(output / "all_candidates.csv", consolidated)
    (output / "batch_summary.json").write_text(json.dumps({"files": successes, "failures": failures}, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {len(successes)} files, {len(failures)} failures; review {output / 'all_candidates.csv'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
