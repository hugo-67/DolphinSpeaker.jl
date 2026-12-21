"""Launch one bounded, restartable stage with systemd. Logs and service outputs stay in this project."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from run import HERE, incident, STAGES

JOBS = HERE / "artifacts/jobs"


def end(job):
    status = os.getenv("SERVICE_RESULT", "unknown")
    path = JOBS / (job + ".json")
    row = json.loads(path.read_text())
    row.update(ended=datetime.datetime.now().astimezone().isoformat(), status=status, exit=os.getenv("EXIT_STATUS"))
    path.write_text(json.dumps(row) + "\n")
    if status != "success":
        tail = (JOBS / (job + ".log")).read_bytes()[-4000:].decode(errors="replace")
        incident(job, RuntimeError(f"{status} {row['exit']}\n{tail}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("stage", choices=[*STAGES, "ended"])
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    assert a.job.replace("-", "").isalnum()
    if a.stage == "ended":
        return end(a.job)
    JOBS.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(HERE / "run.py"), a.stage, *a.args]
    unit = "contour-" + a.job
    log = JOBS / (a.job + ".log")
    path = JOBS / (a.job + ".json")
    if path.exists() and "ended" not in json.loads(path.read_text()):
        raise RuntimeError(f"{unit} has an open log")
    path.write_text(json.dumps(dict(command=command, started=datetime.datetime.now().astimezone().isoformat())) + "\n")
    keep = ("PATH", "HOME", "LD_LIBRARY_PATH", "NUMBA_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH",
            "DUGONG_AUDIO", "CUDA_VISIBLE_DEVICES")
    args = ["systemd-run", "--user", "--collect", "--unit=" + unit, "--property=MemoryMax=13G",
            "--property=MemorySwapMax=0", "--property=OOMPolicy=kill", f"--property=WorkingDirectory={HERE}",
            f"--property=StandardOutput=append:{log}", f"--property=StandardError=append:{log}",
            f"--property=ExecStopPost={sys.executable} -B {HERE / 'stage_job.py'} {a.job} ended"]
    args.extend(f"--setenv={k}={os.environ[k]}" for k in keep if k in os.environ)
    subprocess.run(args + command, check=True)
    subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID"], check=True)


if __name__ == "__main__":
    main()
