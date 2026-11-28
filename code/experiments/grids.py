"""Experiment grids. Every task is a dict consumed by run_one.py."""
ALL = ['PC', 'GES', 'BOSS', 'NOTEARS', 'GOLEM', 'DAGMA', 'DirectLiNGAM', 'SortnRegress', 'Part-DAGMA', 'OPERA']
SEEDS = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
TIMEOUT = 1800


def T(exp, method, graph='ER', k=2, d=100, n=1000, noise='gauss', std=False, seed=0, sem='linear', kw=None,
      timeout=TIMEOUT, label=None):
    t = dict(exp=exp, method=method, label=label or method, graph=graph, k=k, d=d, n=n, noise=noise, std=std,
             seed=seed, sem=sem, kw=kw or {}, timeout=timeout)
    return t


def E1():   # scalability boundary in d
    # d=500: 3 seeds only (compute budget); all smaller d: 5 seeds
    return [T('E1', m, graph=g, d=d, seed=s) for g in ['ER', 'SF'] for d in [10, 20, 50, 100, 200, 500]
            for m in ALL for s in (SEEDS3 if d >= 500 else SEEDS)]


def E1b():  # very large d, scalable methods only, single seed budget
    return [T('E1b', m, graph=g, d=1000, seed=s, timeout=3600) for g in ['ER', 'SF']
            for m in ['OPERA', 'BOSS', 'SortnRegress', 'PC', 'DAGMA'] for s in [0, 1, 2]]


def E1c():  # OPERA with parallel sub-problems (4 processes), wall-clock time
    return [T('E1c', 'OPERA', graph=g, d=d, seed=s, kw={'n_jobs': 4}, label='OPERA-par4', timeout=3600)
            for g in ['ER', 'SF'] for d in [200, 500, 1000] for s in [0, 1, 2]]


def E2():   # graph density
    return [T('E2', m, graph='ER', k=k, d=100, seed=s, timeout=900) for k in [1, 4] for m in ALL for s in SEEDS3]


def E3():   # sample size
    return [T('E3', m, graph='ER', d=100, n=n, seed=s, timeout=900) for n in [50, 100, 200, 500, 2000] for m in ALL for s in SEEDS3]


def E4():   # noise distribution
    return [T('E4', m, graph='ER', d=50, noise=z, seed=s, timeout=900) for z in ['exp', 'gumbel', 'uniform'] for m in ALL
            for s in SEEDS3]


def E5():   # standardised data (varsortability removed)
    out = [T('E5', m, graph=g, d=d, std=True, seed=s, timeout=900) for g in ['ER', 'SF'] for d in [20, 50, 100, 200]
           for m in ALL for s in SEEDS3]
    out += [T('E5', 'OPERA', graph=g, d=d, std=True, seed=s, kw={'score': 'nv'}, label='OPERA-NV', timeout=900)
            for g in ['ER', 'SF'] for d in [20, 50, 100, 200] for s in SEEDS3]
    return out


def E6():   # nonlinear (MLP) SEM, small scale
    ms = ['PC', 'BOSS', 'DAGMA', 'NOTEARS', 'GOLEM', 'SortnRegress', 'OPERA', 'DAGMA-MLP']
    return [T('E6', m, graph='ER', d=d, sem='mlp', seed=s) for d in [10, 20, 50] for m in ms for s in [0, 1, 2]]


ABL = [
    ('OPERA', {}),
    ('OPERA w/o skeleton', {'use_skeleton': False}),
    ('OPERA w/o overlap', {'overlap': False}),
    ('OPERA w/o refine', {'refine': False}),
    ('OPERA w/o order search', {'swap_refine': False}),
    ('OPERA NV-score', {'score': 'nv'}),
    ('OPERA init=var', {'init': 'var'}),
    ('OPERA init=random', {'init': 'random'}),
    ('OPERA no tie-break', {'tie_break': 'none'}),
    ('OPERA cs=20', {'cluster_size': 20}),
    ('OPERA cs=80', {'cluster_size': 80}),
    ('OPERA cs=160', {'cluster_size': 160}),
    ('OPERA single round', {'n_rounds': 1}),
    ('OPERA final on A', {'final_cand': 'A'}),
    ('OPERA local=BOSS', {'local': 'boss'}),
    ('OPERA w/o top-k corr', {'topk': 0}),
]


def E7():   # ablation
    return [T('E7', 'OPERA', graph=g, d=200, seed=s, kw=kw, label=lab) for g in ['ER', 'SF'] for lab, kw in ABL
            for s in SEEDS3]


def E8():   # real / semi-synthetic
    out = [dict(exp='E8', method=m, label=m, real='sachs', d=11, seed=0, kw={}, timeout=TIMEOUT) for m in ALL]
    for net, d in [('ecoli70', 46), ('arth150', 107)]:
        out += [dict(exp='E8', method=m, label=m, real=f'{net}:n=1000:seed={s}', d=d, seed=s, kw={}, timeout=TIMEOUT)
                for m in ALL for s in SEEDS]
    out += [dict(exp='E8', method='OPERA', label='OPERA-NV', real=r, d=dd, seed=s, kw={'score': 'nv'}, timeout=TIMEOUT)
            for r, dd, s in [('sachs', 11, 0)] + [(f'{net}:n=1000:seed={s}', d, s) for net, d in
                                                  [('ecoli70', 46), ('arth150', 107)] for s in SEEDS]]
    return out


GRIDS = dict(E1=E1, E1b=E1b, E1c=E1c, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E7=E7, E8=E8)


def E3b():  # sample size growing with d: n = 5 d (fixed n/d ratio)
    return [T('E3b', m, graph='ER', k=2, d=d, n=5 * d, seed=s, timeout=900) for d in [20, 50, 100, 200] for m in ALL
            for s in SEEDS3]


# Peer-review verification: is the local stage (partition + local learning + merge)
# needed, or does the order search on the same super-structure suffice?  Paired on
# the same datasets, raw vs standardised, evaluated on CPDAG / skeleton / DAG metrics.
VERIFY = [
    ('OPERA', 'OPERA', {}),
    ('OPERA-NV', 'OPERA', {'score': 'nv'}),
    ('OPERA-no-overlap', 'OPERA', {'overlap': False}),
    ('RefineOnly-EV-var', 'OPERA', {'skip_local': True, 'score': 'ev', 'init': 'var'}),
    ('RefineOnly-EV-rand', 'OPERA', {'skip_local': True, 'score': 'ev', 'init': 'random'}),
    ('RefineOnly-NV-rand', 'OPERA', {'skip_local': True, 'score': 'nv', 'init': 'random'}),
    ('BOSS', 'BOSS', {}),
    ('DAGMA', 'DAGMA', {}),
    ('SortnRegress', 'SortnRegress', {}),
]


def E_verify_A():
    out = [T('E_verify', m, graph=g, k=2, d=200, std=std, seed=s, kw=kw, label=lab, timeout=600)
           for g in ['ER', 'SF'] for std in [False, True] for lab, m, kw in VERIFY for s in SEEDS3]
    for t in out:
        t.update(no_chain=True, phase='A')
    return out


def E_verify_B():
    skip = {'RefineOnly-EV-rand'}
    out = [T('E_verify', m, graph=g, k=2, d=500, std=std, seed=s, kw=kw, label=lab, timeout=1800)
            for g in ['ER', 'SF'] for std in [False, True] for lab, m, kw in VERIFY if lab not in skip
            for s in SEEDS3]
    for t in out:
        t.update(no_chain=True, phase='B')
    return out


GRIDS.update(E3b=E3b, E_verify_A=E_verify_A, E_verify_B=E_verify_B)
