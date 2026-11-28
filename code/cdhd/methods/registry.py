"""Uniform interface: run_method(name, X, **kw) -> (B_est, extra_info).

B_est uses the CPDAG encoding of cdhd.metrics (directed i->j: B[i,j]=1, B[j,i]=0;
undirected: B[i,j]=B[j,i]=1)."""
import contextlib
import io
import os
import numpy as np


def _cl_graph_to_B(G):
    """causal-learn: G[j,i]=1 & G[i,j]=-1 means i->j; G[i,j]=G[j,i]=-1 undirected;
    G[i,j]=G[j,i]=1 bidirected (treated as undirected)."""
    G = np.asarray(G)
    d = G.shape[0]
    B = np.zeros((d, d), int)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if G[j, i] == 1 and G[i, j] == -1:
                B[i, j] = 1
            elif G[i, j] == -1 and G[j, i] == -1:
                B[i, j] = B[j, i] = 1
            elif G[i, j] == 1 and G[j, i] == 1:
                B[i, j] = B[j, i] = 1
    return B


def _w_to_B(W):
    return (np.abs(W) > 0).astype(int)


def m_pc(X, alpha=0.01, **kw):
    from causallearn.search.ConstraintBased.PC import pc
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        cg = pc(X, alpha=alpha, indep_test='fisherz', stable=True, show_progress=False)
    return _cl_graph_to_B(cg.G.graph), {}


def m_ges(X, **kw):
    from causallearn.search.ScoreBased.GES import ges
    with contextlib.redirect_stdout(io.StringIO()):
        rec = ges(X, score_func='local_score_BIC')
    return _cl_graph_to_B(rec['G'].graph), {}


def m_boss(X, **kw):
    from causallearn.search.PermutationBased.BOSS import boss
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        G = boss(X, score_func='local_score_BIC_from_cov', verbose=False)
    return _cl_graph_to_B(G.graph), {}


def m_notears(X, lambda1=0.1, w_threshold=0.3, **kw):
    from .notears import notears_linear
    W = notears_linear(X, lambda1=lambda1, w_threshold=w_threshold)
    return _w_to_B(W), {}


def m_dagma(X, lambda1=0.02, w_threshold=0.3, **kw):
    from dagma.linear import DagmaLinear
    with contextlib.redirect_stderr(io.StringIO()):
        W = DagmaLinear(loss_type='l2').fit(X, lambda1=lambda1, w_threshold=w_threshold)
    return _w_to_B(W), {}


def m_golem(X, num_iter=100000, **kw):
    os.environ.setdefault('CASTLE_BACKEND', 'pytorch')
    import logging
    logging.disable(logging.INFO)
    import torch
    torch.set_num_threads(1)
    from castle.algorithms import GOLEM
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        g = GOLEM(num_iter=int(num_iter), lambda_1=2e-2, lambda_2=5.0, equal_variances=True,
                  graph_thres=0.3, device_type='cpu', seed=1)
        g.learn(X)
    return (np.asarray(g.causal_matrix) != 0).astype(int), {}


def m_directlingam(X, **kw):
    from causallearn.search.FCMBased.lingam import DirectLiNGAM
    model = DirectLiNGAM()
    model.fit(X)
    W = model.adjacency_matrix_.T          # lingam: A[i,j] = effect j->i
    W[np.abs(W) < 0.3] = 0
    return _w_to_B(W), {}


def m_sortnregress(X, **kw):
    from .sortnregress import sortnregress
    return _w_to_B(sortnregress(X, w_threshold=0.3)), {}


def m_opera(X, **kw):
    from .opera import opera
    info = {}
    W = opera(X, info=info, **kw)
    return _w_to_B(W), info


def m_partdagma(X, cluster_size=40, **kw):
    """Naive partition baseline (PEF-style partition, no overlap, no refinement):
    clusters are found on the |corr| graph, DAGMA is run per cluster and the
    local DAGs are united. Cross-cluster edges are never recovered."""
    from .opera import opera
    info = {}
    W = opera(X, cluster_size=cluster_size, use_skeleton=False, overlap=False, refine=False, info=info)
    return _w_to_B(W), info


def m_dagma_mlp(X, **kw):
    import torch
    torch.set_num_threads(1)
    from dagma.nonlinear import DagmaMLP, DagmaNonlinear
    d = X.shape[1]
    eq_model = DagmaMLP(dims=[d, 10, 1], bias=True, dtype=torch.double)
    model = DagmaNonlinear(eq_model, dtype=torch.double)
    with contextlib.redirect_stderr(io.StringIO()):
        W = model.fit(X.astype(np.float64), lambda1=0.02, lambda2=0.005)
    return _w_to_B(W), {}


METHODS = {
    'PC': m_pc, 'GES': m_ges, 'BOSS': m_boss, 'NOTEARS': m_notears, 'GOLEM': m_golem,
    'DAGMA': m_dagma, 'DirectLiNGAM': m_directlingam, 'SortnRegress': m_sortnregress,
    'Part-DAGMA': m_partdagma, 'OPERA': m_opera, 'DAGMA-MLP': m_dagma_mlp,
}


def run_method(name, X, **kw):
    return METHODS[name](X, **kw)
