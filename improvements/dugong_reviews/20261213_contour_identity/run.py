"""One project-local entry point. Keep the other teams' artifacts read only."""
import datetime as dt
import importlib
import json
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "artifacts" / "numba"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

STAGES = dict(snapshot="inputs", replay="replay", null="surrogates", rank="ranking", project="projection",
              partition="segments", compare="compare", inject="injections", fallback="fallback",
              audit="audit_pairs", report="report", verify="verify", detect="detect", pilot="ordered",
              route_audit="route_audit")


def incident(operation, error):
    try:
        row = dict(timestamp=dt.datetime.now().astimezone().isoformat(), worker="dugong-contour-identity",
                   pid=os.getpid(), operation=operation, exception_type=type(error).__name__, exception=str(error),
                   traceback="".join(traceback.format_exception(error)))
        with (HERE.parents[2] / "docs/error.log").open("a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        traceback.print_exc()


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        raise SystemExit("python run.py {" + ",".join(STAGES) + "} [arguments]")
    what = sys.argv.pop(1)
    try:
        importlib.import_module(STAGES[what]).main()
    except BaseException as e:
        if not isinstance(e, SystemExit) or e.code:
            incident(" ".join([what] + sys.argv[1:]), e)
        raise


if __name__ == "__main__":
    main()
