#!/bin/bash
# Wait for the live E7 runner, then retry failed ablations and missing OPERA cells.
# Do not start a second E7 runner while pid $E7PID is alive.
set -e
cd "$(dirname "$0")/.."
E7PID=${1:?e7 pid}
echo "waiting for E7 pid $E7PID"
while kill -0 "$E7PID" 2>/dev/null; do sleep 30; done
echo "E7 finished, starting retries $(date)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# E7 errors were dropped from the jsonl so they will be retried; completed rows are skipped
python experiments/run_exp.py E7 --workers 2
# missing OPERA E1 cells: SF d=500 (false wall-clock timeout) and a few deleted small-d seeds
python - <<'PY'
import os, sys
sys.path.insert(0, 'experiments')
from grids import T, SEEDS, SEEDS3
from runner import run_tasks
tasks = [T('E1', 'OPERA', graph='SF', d=500, seed=s) for s in SEEDS3]
# small holes left after pausing the host and deleting inflated rows
for g,d,s in [('ER',10,2),('SF',10,3),('ER',100,1)]:
    tasks.append(T('E1', 'OPERA', graph=g, d=d, seed=s))
run_tasks(tasks, 'results/E1.jsonl', workers=2)
PY
echo "after_e7 done $(date)"
