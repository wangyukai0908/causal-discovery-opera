"""Run one (dataset, method) task in an isolated process and print a JSON result line.

Usage: python run_one.py '<json task>'
"""
import json
import os
import resource
import sys
import threading
import time
import warnings

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np  # noqa: E402
from cdhd.data import make_dataset, varsortability  # noqa: E402
from cdhd.metrics import count_accuracy  # noqa: E402
from cdhd.realdata import load_real  # noqa: E402



def _cpu_seconds():
    self = resource.getrusage(resource.RUSAGE_SELF)
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    return self.ru_utime + self.ru_stime + ch.ru_utime + ch.ru_stime


def _cpu_watch(limit):
    """Exit the process once this task has used `limit` seconds of CPU.

    RLIMIT_CPU is set by the parent as well, but some environments do not
    deliver SIGXCPU / SIGKILL at the hard limit, so we also poll here.
    A host pause does not consume CPU, so this does not false-trigger.
    """
    while True:
        time.sleep(1.0)
        if _cpu_seconds() >= limit:
            os._exit(124)


def rss_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS'):
                return int(line.split()[1]) / 1024
    return float('nan')


def main():
    task = json.loads(sys.argv[1])
    if task.get('real'):
        B, X = load_real(task['real'])
        W = None
        if task.get('std'):
            X = (X - X.mean(0)) / X.std(0)
    else:
        B, W, X = make_dataset(task['d'], task['k'], task['graph'], task['n'], task.get('noise', 'gauss'),
                               seed=task['seed'], sem=task.get('sem', 'linear'), standardize=task.get('std', False))
    from cdhd.methods import run_method
    limit = float(task.get('timeout') or 0)
    if limit > 0:
        threading.Thread(target=_cpu_watch, args=(limit,), daemon=True).start()
    base = rss_mb()
    t0 = time.time()
    c0 = time.process_time()
    B_est, info = run_method(task['method'], X, **task.get('kw', {}))
    rt = time.time() - t0
    ct = time.process_time() - c0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res = dict(task)
    res.update(count_accuracy(B, B_est))
    res.update(status='ok', runtime=rt, cpu_time=ct, peak_mb=peak, mem_mb=max(peak - base, 0.0))
    if W is not None and task.get('d', 0) <= 200 and task.get('method') == 'SortnRegress':
        res['varsortability'] = float(varsortability(X, W))
    # keep the estimated graph (sparse) so metrics can be recomputed later
    if task.get('save_graph', True):
        res['est_edges'] = [[int(i), int(j)] for i, j in zip(*np.nonzero(np.asarray(B_est)))]
    if info:
        res['info'] = {k: v for k, v in info.items() if k in ('timing', 'n_clusters', 'moral_edges', 'sub_sizes')}
    print('RESULT ' + json.dumps(res, default=float))


if __name__ == '__main__':
    main()
