#!/usr/bin/env python3
"""Recursively export media metadata to a wide CSV using ExifTool.

Usage:
    python media_metadata.py
    python media_metadata.py INPUT_FOLDER OUTPUT_CSV mp4 mkv
    python media_metadata.py INPUT_FOLDER OUTPUT_CSV :audio :video
    python media_metadata.py --ext mp4,mkv --batch-size 250
    python media_metadata.py --workers -1       # adaptive, automatic limit
    python media_metadata.py --workers -8       # adaptive, max 8 workers

Only the Python standard library and the external ExifTool executable are needed.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from itertools import islice
import json
import mimetypes
import os
from pathlib import Path
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
from threading import get_ident
from time import perf_counter
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import re


# Extra formats supplement the platform's MIME database. This is deliberately
# broad, but an extension filter cannot recognize every obscure/custom format.
AUDIO_EXTS = set("""
    3ga aac aacp aax ac3 adts aif aifc aiff alac amr ape au caf dff dsf
    dts flac m4a m4b m4p mid midi mka mpa mp1 mp2 mp3 mpc oga ogg opus
    ra ram raw shn spx tak tta voc vox wav wave weba wma wv xm
""".split())
VIDEO_EXTS = set("""
    3g2 3gp 3gpp amv asf avi av1 divx dv f4v flv h264 h265 hevc m1v
    m2t m2ts m2v m4v mk3d mkv mov mp2v mp4 mpe mpeg mpg mpv mts mxf
    nsv ogm ogv qt rm rmvb ts vob webm wmv y4m
""".split())


def parse_extensions(values):
    """Return a set of extensions, expanding media aliases."""
    names = set()
    for value in values or ["mp4"]:
        for item in value.split(","):
            name = item.strip().lower().lstrip(".")
            if name:
                names.add(name)
    if not names:
        names.add("mp4")
    unknown = [s for s in names if s.startswith(":") and s not in (":audio", ":video", ":all")]
    if unknown:
        raise ValueError("Unknown extension group(s): " + ", ".join(sorted(unknown)))
    return names


def matches(path, extensions):
    if "*" in extensions or ":all" in extensions:
        return True
    ext = path.suffix[1:].lower()
    if ext in extensions:
        return True
    if ":audio" not in extensions and ":video" not in extensions:
        return False
    mime = mimetypes.guess_type(path.name)[0] or ""
    return ((":audio" in extensions and (ext in AUDIO_EXTS or mime.startswith("audio/")))
            or (":video" in extensions and (ext in VIDEO_EXTS or mime.startswith("video/"))))


def iter_files(root, output, extensions):
    def report_walk_error(error):
        print(f"WARNING: Cannot scan directory: {error}", file=sys.stderr)

    for folder, dirs, files in os.walk(root, followlinks=False, onerror=report_walk_error):
        dirs.sort()
        files.sort()
        for filename in files:
            path = Path(folder) / filename
            # Avoid following symlinks and importing our own output CSV.
            if path.is_symlink() or path == output:
                continue
            if matches(path, extensions):
                yield path


def installer_command():
    """Find a suitable existing system package manager; never run a shell."""
    if sys.platform == "win32":
        options = [
            ("winget", ["winget", "install", "--id", "OliverBetz.ExifTool", "--exact",
                        "--accept-source-agreements", "--accept-package-agreements"]),
            ("choco", ["choco", "install", "exiftool", "-y"]),
            ("scoop", ["scoop", "install", "exiftool"]),
        ]
    elif sys.platform == "darwin":
        options = [("brew", ["brew", "install", "exiftool"])]
    else:
        options = [
            ("apt-get", ["apt-get", "install", "-y", "libimage-exiftool-perl"]),
            ("dnf", ["dnf", "install", "-y", "perl-Image-ExifTool"]),
            ("pacman", ["pacman", "-S", "--noconfirm", "perl-image-exiftool"]),
            ("zypper", ["zypper", "install", "-y", "exiftool"]),
            ("apk", ["apk", "add", "exiftool"]),
        ]
    for manager, command in options:
        if shutil.which(manager):
            if sys.platform not in ("win32", "darwin") and hasattr(os, "geteuid") and os.geteuid() != 0:
                if shutil.which("sudo"):
                    command = ["sudo"] + command
                elif shutil.which("doas"):
                    command = ["doas"] + command
                else:
                    return None
            return command
    return None


class _MacPackageLinks(HTMLParser):
    """Find ExifTool's versioned macOS installer link on its official homepage."""

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href", "")
        if re.search(r"ExifTool-[0-9][0-9.]*\.pkg(?:/download)?(?:[?#]|$)", href, re.I):
            url = urljoin("https://exiftool.org/", href)
            parsed = urlparse(url)
            if parsed.scheme == "https" and parsed.hostname in {
                "exiftool.org", "www.exiftool.org", "sourceforge.net",
                "downloads.sourceforge.net", "download.sourceforge.net",
            }:
                self.links.append(url)


def install_mac_package():
    """Download official macOS .pkg, request admin authorization, then install."""
    try:
        with urlopen(Request("https://exiftool.org/", headers={
            "User-Agent": "Mozilla/5.0 (ExifTool metadata exporter)"}), timeout=30) as response:
            html = response.read(2_000_000).decode("utf-8", errors="replace")
        parser = _MacPackageLinks()
        parser.feed(html)
        if not parser.links:
            raise RuntimeError("Could not find the official macOS .pkg download link")

        url = parser.links[0]
        print(f"Downloading official ExifTool macOS package: {url}", flush=True)
        with tempfile.TemporaryDirectory(prefix="exiftool-install-") as folder:
            package = Path(folder) / "ExifTool.pkg"
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as response:
                with package.open("wb") as target:
                    total = 0
                    while block := response.read(1024 * 1024):
                        total += len(block)
                        if total > 100 * 1024 * 1024:
                            raise RuntimeError("Downloaded installer is unexpectedly large")
                        target.write(block)
            # macOS flat packages are XAR archives. Catch HTML download/error pages.
            with package.open("rb") as stream:
                if stream.read(4) != b"xar!":
                    raise RuntimeError("Download is not a valid macOS .pkg archive")
            print("Installing ExifTool (macOS may ask for your administrator password)...", flush=True)
            command = ["/usr/sbin/installer", "-pkg", str(package), "-target", "/"]
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                sudo = shutil.which("sudo")
                if not sudo:
                    raise RuntimeError("Administrator privileges required; sudo is unavailable")
                command.insert(0, sudo)
            return subprocess.run(command, check=False).returncode == 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"macOS ExifTool installation failed: {error}", file=sys.stderr)
        return False


def check_exiftool(requested, prompt_for_install):
    executable = shutil.which(requested)
    if not executable and sys.platform == "darwin" and requested == "exiftool":
        for location in ("/usr/local/bin/exiftool", "/opt/homebrew/bin/exiftool"):
            if Path(location).is_file():
                executable = location
                break
    if executable:
        try:
            test = subprocess.run([executable, "-ver"], capture_output=True,
                                  text=True, timeout=10, check=False)
            if test.returncode == 0 and test.stdout.strip():
                return executable, test.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

    print(f"ExifTool not found or unusable: {requested}", file=sys.stderr)
    command = installer_command()
    mac_direct = sys.platform == "darwin" and command is None
    if not command and not mac_direct:
        print("Install ExifTool from https://exiftool.org/install.html and retry.", file=sys.stderr)
        return None, None

    if mac_direct:
        print("Homebrew not found. The official ExifTool macOS package will be downloaded and installed.")
        print("Administrator authorization may be required by macOS.")
    else:
        print("Suggested installation command:", shlex.join(command))
    if not prompt_for_install or not sys.stdin.isatty():
        print("Run the installer manually (or rerun interactively to accept the prompt).")
        return None, None
    try:
        answer = input("Install ExifTool now? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None, None
    if answer not in ("y", "yes"):
        return None, None
    if mac_direct:
        if not install_mac_package():
            return None, None
        return check_exiftool(requested, prompt_for_install=False)
    try:
        result = subprocess.run(command, check=False)
    except OSError as error:
        print(f"Installation failed: {error}", file=sys.stderr)
        return None, None
    if result.returncode != 0:
        print(f"Installer exited with code {result.returncode}.", file=sys.stderr)
        return None, None
    executable = shutil.which(requested) or shutil.which("exiftool")
    if not executable:
        print("Installation finished, but ExifTool is not on PATH yet. Open a new terminal and retry.")
        return None, None
    return check_exiftool(executable, prompt_for_install=False)


def chunks(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def storage_type(root):
    """Best-effort classification of the *input's* backing storage.

    Remote, virtual, RAID and encrypted filesystems may report 'unknown'.
    This is a starting hint only: observed throughput controls the tuning.
    """
    try:
        if sys.platform.startswith("linux"):
            # Check mount type before querying physical block devices; this
            # also distinguishes SSHFS/NFS/SMB from local disks.
            mount_info = Path("/proc/self/mountinfo")
            if mount_info.is_file():
                best_length, fs_type = -1, ""
                for line in mount_info.read_text(encoding="utf-8").splitlines():
                    left, separator, right = line.partition(" - ")
                    if not separator:
                        continue
                    parts = left.split()
                    if len(parts) < 5:
                        continue
                    mount = parts[4].replace("\\040", " ").replace("\\011", "\t")
                    location = str(root)
                    if (location == mount or location.startswith(mount.rstrip("/") + "/")) and len(mount) > best_length:
                        fs_type, best_length = right.split()[0].lower(), len(mount)
                if (fs_type.startswith(("nfs", "cifs", "smb", "fuse.sshfs", "fuse.rclone", "davfs"))
                        or fs_type in {"9p", "ceph", "glusterfs", "afs"}):
                    return "network"

            device = os.stat(root).st_dev
            link = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}")
            if link.exists():
                node = link.resolve()
                for candidate in (node, *node.parents):
                    rotational = candidate / "queue" / "rotational"
                    if rotational.is_file():
                        value = rotational.read_text(encoding="ascii").strip()
                        if value == "1":
                            return "hdd"
                        if value == "0":
                            return "nvme" if any(p.name.startswith("nvme") for p in (node, *node.parents)) else "ssd"
            return "unknown"

        if sys.platform == "darwin":
            # diskutil understands mount points, not necessarily arbitrary
            # paths beneath them. Walk up to the containing mount point.
            mount = root
            while not os.path.ismount(mount) and mount.parent != mount:
                mount = mount.parent
            result = subprocess.run(["diskutil", "info", "-plist", str(mount)],
                                    capture_output=True, timeout=8, check=False)
            if result.returncode == 0:
                info = plistlib.loads(result.stdout)
                if info.get("SolidState") is True:
                    bus = str(info.get("BusProtocol", "")).lower()
                    return "nvme" if "nvme" in bus or "pci" in bus else "ssd"
                if info.get("SolidState") is False:
                    return "hdd"
            return "unknown"

        if sys.platform == "win32":
            if str(root).startswith("\\\\"):
                return "network"
            drive = root.drive[:1]
            if not drive.isalpha():
                return "unknown"
            # Select the disk for this drive letter, not an unrelated SSD in
            # the machine. FriendlyName matching is a best-effort fallback.
            script = (f"$d = Get-Partition -DriveLetter '{drive}' -ErrorAction Stop | Get-Disk; "
                      "$p = Get-PhysicalDisk | Where-Object { $_.FriendlyName -eq $d.FriendlyName } "
                      "| Select-Object -First 1; "
                      "[pscustomobject]@{bus=[string]$d.BusType; media=[string]$p.MediaType} "
                      "| ConvertTo-Json -Compress")
            shell = shutil.which("powershell") or shutil.which("pwsh")
            if not shell:
                return "unknown"
            result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                                    capture_output=True, text=True, timeout=12, check=False)
            if result.returncode == 0:
                info = json.loads(result.stdout)
                bus = info.get("bus", "").lower()
                media = info.get("media", "").lower()
                if "nvme" in bus:
                    return "nvme"
                if "ssd" in media:
                    return "ssd"
                if "hdd" in media:
                    return "hdd"
                if bus in {"iscsi", "fibre channel"}:
                    return "network"
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def automatic_worker_limit(kind, requested):
    """-1 selects a hardware-informed cap; -N caps adaptive mode at N."""
    limits = {"hdd": 2, "ssd": 4, "nvme": 8, "network": 2, "unknown": 4}
    suggested = limits.get(kind, 4) if requested == -1 else abs(requested)
    return max(1, min(suggested, os.cpu_count() or 2, 16))


class AdaptiveWorkerController:
    """Online hill climbing: benchmark adjacent counts, keep the faster one.

    No workload is perfectly stationary: this uses an 8% improvement margin
    and short cool-downs to avoid reacting too strongly to random variation.
    """

    def __init__(self, limit):
        self.limit = limit
        self.workers = 1
        self.direction = 1
        self.probing = False
        self.baseline_workers = 1
        self.baseline_rate = 0.0
        self.cooldown = 0

    def observe(self, files_per_second, elapsed):
        # Very quick stages don't provide a meaningful throughput comparison.
        if elapsed < 0.5 or self.limit == 1:
            return
        if self.probing:
            relative = files_per_second / max(self.baseline_rate, 1e-9)
            if relative >= 1.08:
                print(f"\nAuto: kept {self.workers} workers ({relative:.2f}x observed throughput)",
                      file=sys.stderr)
            else:
                print(f"\nAuto: restored {self.baseline_workers} workers "
                      f"({relative:.2f}x observed throughput at {self.workers})",
                      file=sys.stderr)
                self.workers = self.baseline_workers
                self.direction *= -1
                self.cooldown = 2
            self.probing = False
            return

        if self.cooldown:
            self.cooldown -= 1
            return
        candidate = self.workers + self.direction
        if not 1 <= candidate <= self.limit:
            self.direction *= -1
            candidate = self.workers + self.direction
        if 1 <= candidate <= self.limit:
            self.baseline_workers = self.workers
            self.baseline_rate = files_per_second
            self.workers = candidate
            self.probing = True
            print(f"\nAuto: testing {candidate} workers (baseline {self.baseline_workers}: "
                  f"{self.baseline_rate:.1f} files/s)", file=sys.stderr)


def extract_batch(executable, batch, root, workdir, numeric=False, fast=False):
    """Let ExifTool discover batch columns, then return its CSV rows."""
    # One argument file per worker, preventing clashes during parallel scans.
    argfile = workdir / f"files_{get_ident()}.args"
    # Absolute paths prevent names beginning with '-' from becoming options.
    # ExifTool argument files take one argument per line, not quoted arguments.
    ordinary = [p for p in batch if "\n" not in str(p) and "\r" not in str(p)]
    unusual = [p for p in batch if p not in ordinary]

    def run(paths, use_argfile):
        command = [executable, "-csv", "-a", "-G1:4", "-charset", "UTF8",
                   "-charset", "filename=UTF8", "-api", "LargeFileSupport=1"]
        if numeric:
            command.append("-n")
        if fast:
            command.append("-fast")
        if use_argfile:
            argfile.write_text("".join(str(p) + "\n" for p in paths), encoding="utf-8")
            command.extend(["-@", str(argfile)])
        else:
            command.extend(str(p) for p in paths)
        completed = subprocess.run(command, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", check=False)
        if completed.stderr.strip():
            print(completed.stderr.strip(), file=sys.stderr)
        if completed.returncode != 0 and not completed.stdout.strip():
            raise RuntimeError(f"ExifTool failed (exit {completed.returncode})")
        return list(csv.DictReader(io.StringIO(completed.stdout)))

    rows = run(ordinary, True) if ordinary else []
    # Handle even rare newline-containing Unix filenames correctly.
    for path in unusual:
        rows.extend(run([path], False))

    expected = {os.path.normcase(os.path.normpath(str(p))): p for p in batch}
    for row in rows:
        source = row.get("SourceFile", "")
        source_path = os.path.normcase(os.path.normpath(source))
        path = expected.pop(source_path, None)
        if path is None:
            print(f"WARNING: Unexpected ExifTool result: {source}", file=sys.stderr)
            continue
        row["SourceFile"] = str(path)
        row["RelativePath"] = path.relative_to(root).as_posix()
        yield row
    for path in expected.values():
        yield {"SourceFile": str(path), "RelativePath": path.relative_to(root).as_posix(),
               "ExtractionError": "ExifTool returned no row for this file"}


def export_metadata(root, output, extensions, executable, batch_size, numeric, fast, workers=1):
    columns = {"SourceFile": None, "RelativePath": None}
    total = 0
    # A JSON-lines spool avoids retaining all file metadata in RAM, while the
    # column list grows whenever any previously unseen tag is encountered.
    with tempfile.TemporaryDirectory(prefix="media_metadata_") as tmp:
        workdir = Path(tmp)
        spool_path = workdir / "rows.jsonl"
        with spool_path.open("w", encoding="utf-8") as spool:
            batches = iter(chunks(iter_files(root, output, extensions), batch_size))

            def store_rows(rows):
                nonlocal total
                for row in rows:
                    columns.update(dict.fromkeys(row))
                    spool.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total += 1

            if workers > 0:
                # Fixed mode: keep at most 2*workers batches in flight so a
                # scan of millions of files cannot build an unbounded queue.
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = deque()

                    def schedule_one():
                        batch = next(batches, None)
                        if batch:
                            pending.append(pool.submit(list, extract_batch(
                                executable, batch, root, workdir, numeric, fast)))

                    for _ in range(workers * 2):
                        schedule_one()
                    while pending:
                        store_rows(pending.popleft().result())
                        schedule_one()
                        print(f"\rProcessed {total:,} files; {len(columns):,} columns",
                              end="", flush=True, file=sys.stderr)
            else:
                kind = storage_type(root)
                ceiling = automatic_worker_limit(kind, workers)
                tuner = AdaptiveWorkerController(ceiling)
                print(f"Auto workers: detected {kind} storage; testing 1..{ceiling} workers",
                      file=sys.stderr)
                sampled_files = 0
                sampled_seconds = 0.0
                while True:
                    count = tuner.workers
                    # A bounded measurement window gives each worker several
                    # batches, then assesses end-to-end throughput. Recreating
                    # the pool ensures exactly 'count' concurrent ExifTools.
                    window_size = max(3, count * 2)
                    window = list(islice(batches, window_size))
                    if not window:
                        break
                    started = perf_counter()
                    with ThreadPoolExecutor(max_workers=count) as pool:
                        futures = [pool.submit(list, extract_batch(
                            executable, batch, root, workdir, numeric, fast)) for batch in window]
                        for future in futures:
                            store_rows(future.result())
                    elapsed = max(perf_counter() - started, 1e-9)
                    window_files = sum(len(batch) for batch in window)
                    print(f"\rProcessed {total:,} files; {len(columns):,} columns "
                          f"({count} workers; {window_files / elapsed:.1f} files/s)",
                          end="", flush=True, file=sys.stderr)
                    # Combine short windows before making a decision: fast
                    # devices might finish 750 files in under half a second.
                    # Avoid interpreting a tiny, partial final window alone.
                    if len(window) == window_size:
                        sampled_files += window_files
                        sampled_seconds += elapsed
                        if sampled_seconds >= 0.75:
                            tuner.observe(sampled_files / sampled_seconds, sampled_seconds)
                            sampled_files, sampled_seconds = 0, 0.0
        if total:
            print(file=sys.stderr)

        # Write beside the destination and publish atomically on completion.
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                             dir=output.parent, prefix=".media_meta_",
                                             suffix=".tmp", delete=False) as temp:
                temporary_output = Path(temp.name)
                writer = csv.DictWriter(temp, fieldnames=list(columns), extrasaction="ignore")
                writer.writeheader()
                with spool_path.open("r", encoding="utf-8") as spool:
                    for line in spool:
                        writer.writerow(json.loads(line))
            os.replace(temporary_output, output)
        finally:
            if temporary_output is not None and temporary_output.exists():
                temporary_output.unlink()
    return total, len(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", default=".", help="Input directory (default: cwd)")
    parser.add_argument("output", nargs="?", default=None,
                        help="Output CSV (default: cwd/media_metadata.csv)")
    parser.add_argument("extensions", nargs="*", help="Extensions, e.g. mp4 mkv or :audio :video")
    parser.add_argument("-e", "--ext", action="append", default=[],
                        help="Extra extension/group; repeat or use comma-separated values")
    parser.add_argument("--batch-size", type=int, default=250,
                        help="Files per ExifTool process (default: 250)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel ExifTool processes (default: 1). -1 = adaptive automatic limit; "
                             "-N = adaptive up to N workers (e.g. -8)")
    parser.add_argument("--numeric", action="store_true", help="Raw numeric metadata values (-n)")
    parser.add_argument("--fast", action="store_true",
                        help="Faster extraction, possibly omitting some metadata (-fast)")
    parser.add_argument("--exiftool", default="exiftool", help="ExifTool executable or absolute path")
    parser.add_argument("--no-install-prompt", action="store_true",
                        help="Never offer interactive installation")
    parser.add_argument("--dry-run", action="store_true", help="Count matching files without extraction")
    args = parser.parse_args()

    root = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else Path.cwd() / "media_metadata.csv"
    if not root.is_dir():
        parser.error(f"Not a directory: {root}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.workers == 0:
        parser.error("--workers must not be zero")
    try:
        extensions = parse_extensions(args.extensions + args.ext)
    except ValueError as error:
        parser.error(str(error))

    print(f"Input: {root}\nOutput: {output}\nExtensions: {', '.join(sorted(extensions))}")
    if args.dry_run:
        print(f"Matching files: {sum(1 for _ in iter_files(root, output, extensions)):,}")
        return 0
    executable, version = check_exiftool(args.exiftool, not args.no_install_prompt)
    if executable is None:
        return 2
    print(f"ExifTool {version}: {executable}")
    count, width = export_metadata(root, output, extensions, executable,
                                   args.batch_size, args.numeric, args.fast, args.workers)
    print(f"Done: {count:,} files, {width:,} CSV columns -> {output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
