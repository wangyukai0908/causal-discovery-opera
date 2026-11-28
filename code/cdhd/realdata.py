"""Real / semi-synthetic benchmarks.

* sachs   : Sachs et al. (2005) protein signalling data, 11 variables, the 853
            observational samples (CD3/CD28 condition), consensus graph with 17 edges.
            Source file: cyto_full_data.csv shipped with the Causal Discovery Toolbox.
* ecoli70 : bnlearn Gaussian BN (46 nodes, Schaefer & Strimmer 2005), sampled.
* arth150 : bnlearn Gaussian BN (107 nodes, Opgen-Rhein & Strimmer 2007), sampled.
Name format for the sampled ones: 'arth150:n=1000:seed=0'.
"""
import os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_sachs(n_obs=853, log=False):
    df = pd.read_csv(os.path.join(DATA, 'cyto_full_data.csv'))
    X = df.values[:n_obs].astype(float)
    if log:
        X = np.log(X + 1e-3)
    names = list(df.columns)
    tg = pd.read_csv(os.path.join(DATA, 'cyto_full_target.csv'))
    B = np.zeros((len(names), len(names)), int)
    for a, b in zip(tg['Cause'], tg['Effect']):
        B[names.index(a), names.index(b)] = 1
    return B, X


def _load_gbn(name):
    import warnings
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        o = rdata.read_rds(os.path.join(DATA, f'{name}.rds'))
    names = [str(k) for k in o.keys()]
    idx = {k: i for i, k in enumerate(names)}
    d = len(names)
    W = np.zeros((d, d))
    b0 = np.zeros(d)
    sd = np.zeros(d)
    for k, node in o.items():
        j = idx[str(k)]
        coef = np.asarray(node['coefficients'].values if hasattr(node['coefficients'], 'values') else node['coefficients'])
        pa = [str(p) for p in np.atleast_1d(node['parents'])] if len(np.atleast_1d(node['parents'])) else []
        b0[j] = coef[0]
        for p, c in zip(pa, coef[1:]):
            W[idx[p], j] = c
        sd[j] = float(np.asarray(node['sd']).ravel()[0])
    return names, W, b0, sd


def sample_gbn(name, n, seed):
    from .data import topological_order
    names, W, b0, sd = _load_gbn(name)
    rng = np.random.default_rng(seed)
    d = W.shape[0]
    X = np.zeros((n, d))
    for j in topological_order((W != 0).astype(int)):
        pa = np.flatnonzero(W[:, j])
        X[:, j] = b0[j] + X[:, pa] @ W[pa, j] + rng.normal(scale=sd[j], size=n)
    return (W != 0).astype(int), X


def load_real(spec):
    parts = spec.split(':')
    name = parts[0]
    opts = dict(p.split('=') for p in parts[1:])
    if name == 'sachs':
        return load_sachs(int(opts.get('n', 853)), log=opts.get('log', '0') == '1')
    return sample_gbn(name, int(opts.get('n', 1000)), int(opts.get('seed', 0)))
