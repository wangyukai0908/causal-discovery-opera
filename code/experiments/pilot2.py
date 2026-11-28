import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from runner import run_tasks
tasks=[]
for g in ['ER','SF']:
    for d in [200,500]:
        for m in ['OPERA','BOSS','DAGMA','SortnRegress']:
            tasks.append(dict(exp='pilot2', method=m, graph=g, k=2, d=d, n=1000, noise='gauss', std=False, seed=101, sem='linear', timeout=1800))
for m,kw in [('OPERA',{}),('OPERA',{'score':'nv'}),('BOSS',{}),('DAGMA',{}),('PC',{})]:
    tasks.append(dict(exp='pilot2', method=m, kw=kw, graph='ER', k=2, d=100, n=1000, noise='gauss', std=True, seed=101, sem='linear', timeout=1800))
run_tasks(tasks, '../results/pilot2.jsonl', workers=5)
