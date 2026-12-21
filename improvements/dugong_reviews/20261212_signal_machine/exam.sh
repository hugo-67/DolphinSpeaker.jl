#!/bin/bash
# After the final ear is trained: scan April and June with it, describe the calls, freeze the June settings.
# No June label is read here. Start it with: python job.py start exam -- bash exam.sh
set -euo pipefail
cd "$(dirname "$0")"
until grep -q "^step 14000 " artifacts/jobs/april_b.log; do
  systemctl --user is-active -q sigmach-april_b || { grep -q "^step 14000 " artifacts/jobs/april_b.log && break; echo "training stopped early" >&2; exit 1; }
  sleep 10
done
while systemctl --user is-active -q sigmach-april_b; do sleep 2; done
python3 -u hear.py ears/april_b.pt heard/april_b --no-null --batch 8
python3 -u -W ignore table.py heard/april_b
python3 -u hear.py ears/april_b.pt heard/april_b_on_june --folder D1_180626 --no-null --batch 8
python3 -u -W ignore table.py heard/april_b_on_june
python3 -u -W ignore june.py freeze heard/april_b heard/april_b_on_june
