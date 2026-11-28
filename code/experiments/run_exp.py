"""python run_exp.py E1 [E2 ...] --workers 6"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grids import GRIDS
from runner import run_tasks

ap = argparse.ArgumentParser()
ap.add_argument('exps', nargs='+')
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--methods', default=None, help='comma separated subset of labels')
a = ap.parse_args()
for e in a.exps:
    tasks = GRIDS[e]()
    if a.methods:
        keep = set(a.methods.split(','))
        tasks = [t for t in tasks if t['label'] in keep]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', f"{e.split('_A')[0].split('_B')[0] if e.startswith('E_verify') else e}.jsonl")
    print(f'== {e}: {len(tasks)} tasks -> {out}', flush=True)
    run_tasks(tasks, out, workers=a.workers)
