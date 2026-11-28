#!/usr/bin/env bash
# Reproduce every experiment, table and figure of the report.
# Results are appended to results/<EXP>.jsonl; the runner is resumable
# (finished tasks are skipped), so the script can be re-launched after interruption.
# E1c (OPERA with n_jobs=4, wall-clock) is defined in grids.py but was not run
# for this submission; add it to the list below if you want that comparison.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=${WORKERS:-6}
for E in E1 E2 E3 E3b E4 E5 E6 E7 E8 E1b E_verify_A E_verify_B; do
  python experiments/run_exp.py $E --workers $W
done
python analysis/summarize.py
python analysis/report_tables.py
