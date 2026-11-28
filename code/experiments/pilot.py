import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from runner import run_tasks
d = int(sys.argv[1]); methods = sys.argv[2].split(',')
tasks = [dict(exp='pilot', method=m, graph='ER', k=2, d=d, n=1000, noise='gauss', std=False, seed=100, sem='linear', timeout=int(sys.argv[3]))
         for m in methods]
run_tasks(tasks, f'../results/pilot.jsonl', workers=int(sys.argv[4]))
