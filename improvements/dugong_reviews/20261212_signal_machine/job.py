"""Run a long step detached from the terminal or agent that starts it.

    python job.py start april_b --memory 20 -- python -u train.py ears/april_b.pt ...
    python job.py list

The step runs as its own systemd user service with a memory cap. If it outgrows
the cap, only the step dies, never the session that launched it. Output goes to
artifacts/jobs/NAME.log. Any non-zero exit, including a kill, is appended to
docs/error.log by a small watcher that systemd runs after the step has ended.
A machine crash or a killed user manager leaves no such record.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
JOBS = HERE / "artifacts" / "jobs"
ERROR_LOG = HERE.parents[2] / "docs" / "error.log"
LIMIT = 70                                                           # GB all work on this machine may use together
KEEP = ("PATH", "HOME", "LD_LIBRARY_PATH", "NUMBA_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH", "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PYTORCH_CUDA_ALLOC_CONF")


def start(args):
    command = args.command
    if not command:
        sys.exit("give a command after --")
    mem = {k: int(v.split()[0]) / 2 ** 20 for k, v in (x.split(":") for x in open("/proc/meminfo"))}
    used = mem["MemTotal"] - mem["MemAvailable"]
    print(f"{used:.0f} GB in use, this step may take {args.memory} GB")
    if used + args.memory > LIMIT:
        sys.exit(f"that could exceed {LIMIT} GB. Wait, or lower --memory.")
    JOBS.mkdir(parents=True, exist_ok=True)
    log = JOBS / f"{args.name}.log"
    after = f"{sys.executable} {HERE / 'job.py'} ended {args.name}"
    (JOBS / f"{args.name}.json").write_text(json.dumps(dict(command=command, memory_gb=args.memory,
                                                            started=datetime.datetime.now().astimezone().isoformat())))
    run = ["systemd-run", "--user", f"--unit=sigmach-{args.name}", "--collect", "--quiet",
           f"--property=MemoryMax={args.memory}G", "--property=MemorySwapMax=0", "--property=OOMPolicy=kill",
           f"--property=WorkingDirectory={HERE}", f"--property=StandardOutput=append:{log}",
           f"--property=StandardError=append:{log}", f"--property=ExecStopPost={after}"]
    run += [f"--setenv={k}={os.environ[k]}" for k in KEEP if k in os.environ]
    subprocess.run(run + command, check=True)
    print(f"sigmach-{args.name} started, log {log}")


def ended(name):
    """Called by systemd when the step is over. SERVICE_RESULT and friends describe how."""
    result, status = os.environ.get("SERVICE_RESULT", "?"), os.environ.get("EXIT_STATUS", "?")
    log = JOBS / f"{name}.log"
    tail = log.read_bytes()[-6000:].decode(errors="replace") if log.exists() else ""
    now = datetime.datetime.now().astimezone().isoformat()
    note = JOBS / f"{name}.json"
    info = json.loads(note.read_text()) if note.exists() else {}
    note.write_text(json.dumps(dict(info, ended=now, result=result, status=status)))
    if result == "success":
        return
    record = dict(timestamp=now, worker="dugong-signal-machine", pid=os.environ.get("MAINPID", ""), operation=f"job {name}",
                  exception_type=result, exception=f"exit code {os.environ.get('EXIT_CODE', '?')} status {status}",
                  traceback=tail, context=dict(command=info.get("command"), memory_gb=info.get("memory_gb"), log=str(log)))
    try:
        with ERROR_LOG.open("a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as e:
        print(f"could not write the error log: {e}", file=sys.stderr)


def show():
    for p in sorted(JOBS.glob("*.json"), key=lambda p: p.stat().st_mtime):
        i = json.loads(p.read_text())
        lines = (JOBS / f"{p.stem}.log").read_text(errors="replace").splitlines() if (JOBS / f"{p.stem}.log").exists() else []
        print(f"{p.stem:24s} {i.get('result', 'running'):12s} {lines[-1][:110] if lines else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("start")
    a.add_argument("name")
    a.add_argument("--memory", type=int, default=24, help="GB of RAM the step may use")
    a = sub.add_parser("ended")
    a.add_argument("name")
    sub.add_parser("list")
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    args = ap.parse_args(sys.argv[1:cut])
    args.command = sys.argv[cut + 1:]
    if args.what == "start":
        start(args)
    elif args.what == "ended":
        ended(args.name)
    else:
        show()
