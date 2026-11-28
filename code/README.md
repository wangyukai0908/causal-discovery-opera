# Code guide

Experiment code for the report *Performance Boundaries and Scale Sensitivity in High-Dimensional Causal Discovery*.

## 1. Environment

Run the following in this `code/` directory (Bash).

- Python 3.13, CPU only.
- Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only for GOLEM / DAGMA-MLP
pip install -r requirements.txt
```

- Prefer single-thread BLAS for comparable runtimes:
  `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`

## 2. Layout

```
cdhd/                      core package
  data.py                  ER/SF graphs, linear/nonlinear SEM, noises, standardization, varsortability
  metrics.py               skeleton SHD/F1, CPDAG-SHD/F1, strict directed SHD, legacy metrics
  realdata.py              Sachs; bnlearn Gaussian BNs ecoli70 / arth150
  methods/
    registry.py            unified run_method(name, X)
    opera.py               OPERA (super-structure, spectral partition, overlap, core voting, EV order search)
    notears.py             linear NOTEARS (reimplemented)
    sortnregress.py        Var-SortnRegress probe (Reisach et al., 2021)
experiments/
  grids.py                 grids for E1–E8
  run_exp.py               python experiments/run_exp.py E1 --workers 6
  runner.py                parallel, resumable scheduler
  run_one.py               one dataset × method → one JSON line
  debug_opera.py           OPERA stage diagnostics
analysis/
  summarize.py             results/*.jsonl → figures/ and tables/*.csv
  make_tables.py           legacy tables (unused by the report)
  report_tables.py         report tables tables/rep_*.tex and fig_verify*
  verify_table.py          Markdown E_verify overview
data/                      Sachs + bnlearn networks
results/                   raw per-task JSONL
figures/  tables/          generated artifacts
run_all.sh                 end-to-end reproduction
```

## 3. Quick start

```python
from cdhd.data import make_dataset
from cdhd.metrics import count_accuracy
from cdhd.methods import run_method

B, W, X = make_dataset(d=200, k=2, graph_type='ER', n=1000, seed=0)
B_hat, info = run_method('OPERA', X)            # also 'DAGMA', 'BOSS', 'PC', ...
print(count_accuracy(B, B_hat), info['timing'])
```

OPERA parameters (`cdhd/methods/opera.py::opera`):

| Parameter | Default | Meaning |
|---|---|---|
| `cluster_size` | 40 | max core-block size $s$ |
| `alpha` | 0.05 | Fisher-$z$ level for the super-structure |
| `max_expand_factor` | 2.5 | expanded-block size cap $= 2.5\,s$ |
| `local` | `'dagma'` | local learner (`'boss'` also supported) |
| `score` | `'ev'` | `'ev'` equal-variance or `'nv'` per-node variance (standardized data) |
| `n_rounds` | 2 | global refinement rounds |
| `n_jobs` | 1 | subproblem processes |
| `use_skeleton / overlap / refine / swap_refine / init / final_cand` | — | ablation switches |
| `skip_local` | False | RefineOnly: skip partition/local/merge; order search only (`init` in `{'var','random'}`) |

## 4. Reproducing experiments

Results append to `results/<exp>.jsonl`; finished tasks are skipped on resume.

Tables distinguish **timeout** (hit CPU budget), **failed** (exception), and **skipped** (larger $d$ omitted after a smaller-$d$ timeout). E\_verify uses `no_chain=True` and does not skip.

See the repository root `README.md` for the full experiment grid (E1–E8, E\_verify) and metric definitions.

```bash
python analysis/summarize.py
python analysis/report_tables.py
# or: bash run_all.sh
```

## 5. Implementation notes

- PC, GES, BOSS, DirectLiNGAM from causal-learn 0.1.4.8; DAGMA from `dagma`; GOLEM from gCastle 1.0.4; NOTEARS reimplemented; Part-DAGMA is a PEF-inspired simplification (no overlap/fusion).
- OPERA hyperparameters tuned on seeds 100–101 only; formal seeds 0–4 ($d=500$: 0–2).
- Sachs: first 853 rows of `cyto_full_data.csv` (CD3/CD28); 18-edge reference graph.
- ecoli70 / arth150: sample $n=1000$ from bnlearn Gaussian BNs; unequal noise variances (equal-variance assumption fails).
