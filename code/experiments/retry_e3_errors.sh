#!/bin/bash
# Wait until the live E3 wave of run_exp.py E4 E2 E3 E5 E6 E8 E1b finishes,
# then retry E3 tasks that were recorded as status=error (runner.load_done
# skips errors on purpose). Only OPERA and SortnRegress are retried: their
# LassoLarsIC n<=p crash was fixed. DirectLiNGAM still fails in the official
# causallearn implementation when n <= p+1, so it is left as error.
set -u
LOG=/workspace/causal_hw/code/results/E3_retry.log
LANEA=/workspace/causal_hw/code/results/laneA.log
echo "E3 retry waiter started $(date)" >> "$LOG"
while true; do
  if ps -ww -eo args | grep -F 'run_one.py' | grep -F '"exp": "E3"' | grep -v grep >/dev/null; then
    sleep 30
    continue
  fi
  if ps -ww -eo args | grep -F 'run_exp.py E4 E2 E3 E5 E6 E8 E1b' | grep -v grep >/dev/null; then
    if [[ -f /workspace/causal_hw/code/results/E5.jsonl ]] || grep -qE '^== E5:|^== E6:|^== E8:|^== E1b:' "$LANEA" 2>/dev/null; then
      break
    fi
    sleep 30
    continue
  fi
  break
done
echo "E3 wave appears done, starting OPERA/SortnRegress retry $(date)" >> "$LOG"
cd /workspace/causal_hw/code/experiments
OMP_NUM_THREADS=1 /workspace/causal_hw/.venv/bin/python run_exp.py E3 --workers 2 --methods OPERA,SortnRegress >> "$LOG" 2>&1
echo "E3 retry finished $(date) exit=$?" >> "$LOG"
