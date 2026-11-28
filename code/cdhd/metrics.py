"""Structure-learning metrics.

Encoding of an estimated graph B (d x d, 0/1):
  directed i->j     : B[i,j]=1, B[j,i]=0
  undirected i--j   : B[i,j]=B[j,i]=1  (CPDAG outputs of PC / GES / BOSS)

count_accuracy returns two families of metrics.

1. Legacy DAG metrics (unchanged keys: shd, nshd, tpr, fdr, f1, f1_skel, nnz,
   n_true, reversed, n_undirected).  Following Zheng et al. (2018) an undirected
   edge is counted as correct when the true DAG has the edge in either direction
   ("favourable" credit for CPDAG outputs).

2. Equivalence-class aware metrics (added):
   shd_skel        missing + extra adjacencies, direction ignored
   shd_cpdag       number of unordered pairs {i,j} whose state in
                   {absent, i->j, j->i, i--j} differs between CPDAG(B_true) and
                   C_est, where C_est = CPDAG(B_est) if B_est is a DAG, else B_est
   f1_cpdag        F1 over CPDAG edge marks (an edge is a true positive only if it
                   is present with the same state in both CPDAGs)
   shd_dir_strict  DAG SHD against B_true in which an undirected estimated edge
                   on a true edge counts as one error (no free credit)

CPDAG of a DAG: keep the edges that participate in v-structures directed, then
close under Meek's rules R1-R3 (Meek, 1995).  For a DAG pattern this closure is
exactly the CPDAG (R4 is never needed); it is checked against causal-learn's
implementation of Chickering's (1995) algorithm in tests/test_metrics.py.
"""
import numpy as np


# ------------------------------------------------------------------ CPDAG
def dag2cpdag(B):
    """Exact CPDAG (essential graph) of a DAG given as 0/1 adjacency (B[i,j]: i->j).

    Returns the CPDAG in the encoding above.
    """
    B = (np.asarray(B) != 0).astype(np.int8)
    d = B.shape[0]
    skel = ((B + B.T) > 0)
    # compelled marks: D[i,j]=1 means i->j is directed in the CPDAG
    D = np.zeros((d, d), dtype=bool)
    # v-structures a -> c <- b with a, b non-adjacent
    for c in range(d):
        pa = np.flatnonzero(B[:, c])
        if len(pa) < 2:
            continue
        sub = skel[np.ix_(pa, pa)]
        for ia in range(len(pa)):
            for ib in range(ia + 1, len(pa)):
                if not sub[ia, ib]:
                    D[pa[ia], c] = True
                    D[pa[ib], c] = True
    # undirected = skeleton edges whose orientation is not yet compelled
    def undirected():
        return skel & ~D & ~D.T

    changed = True
    while changed:
        changed = False
        U = undirected()
        # R1: a -> b -- c, a and c non-adjacent  =>  b -> c
        for b in range(d):
            ins = np.flatnonzero(D[:, b])
            if len(ins) == 0:
                continue
            for c in np.flatnonzero(U[b]):
                if np.any(~skel[ins, c] & (ins != c)):
                    D[b, c] = True
                    changed = True
            U = undirected()
        # R2: a -> b -> c and a -- c  =>  a -> c
        U = undirected()
        ai, ci = np.nonzero(np.triu(U, 1))
        for a, c in zip(ai, ci):
            if np.any(D[a] & D[:, c]):
                D[a, c] = True
                changed = True
            elif np.any(D[c] & D[:, a]):
                D[c, a] = True
                changed = True
        # R3: a -- b, a -- c, a -- d, b -> d <- c, b and c non-adjacent => a -> d
        U = undirected()
        for a in range(d):
            for dd in np.flatnonzero(U[a]):
                cand = np.flatnonzero(U[a] & D[:, dd])
                if len(cand) < 2:
                    continue
                sub = skel[np.ix_(cand, cand)]
                if np.any(~sub[np.triu_indices(len(cand), 1)]):
                    D[a, dd] = True
                    changed = True
                    U = undirected()
    C = D.astype(int)
    U = undirected()
    C[U] = 1
    return C


def is_cpdag_encoding(B):
    B = (np.asarray(B) != 0)
    return bool(np.any(B & B.T))


def _pair_state(C):
    """Upper-triangular state codes: 0 absent, 1 i->j, 2 j->i, 3 i--j (i<j)."""
    C = (np.asarray(C) != 0)
    f, b = C, C.T
    st = np.zeros(C.shape, dtype=np.int8)
    st[f & ~b] = 1
    st[~f & b] = 2
    st[f & b] = 3
    return np.triu(st, 1)


# ------------------------------------------------------------------ legacy split
def _split(B):
    B = (B != 0).astype(int)
    und = np.triu(B * B.T, 1)            # undirected edges (stored once, i<j)
    dirg = B * (1 - B.T)                 # strictly directed edges
    return dirg, und


def count_accuracy(B_true, B_est):
    B_true = (B_true != 0).astype(int)
    B_est = (np.asarray(B_est) != 0).astype(int)
    np.fill_diagonal(B_est, 0)
    d = B_true.shape[0]
    dirg, und = _split(B_est)
    true_sk = ((B_true + B_true.T) > 0).astype(int)
    # ---------------- legacy (favourable) DAG metrics -- unchanged
    tp_dir = int((dirg * B_true).sum())
    rev_dir = int((dirg * B_true.T).sum())
    fp_dir = int((dirg * (1 - true_sk)).sum())
    tp_und = int((und * true_sk).sum())
    fp_und = int((und * (1 - true_sk)).sum())
    pred_size = int(dirg.sum() + und.sum())
    tp = tp_dir + tp_und
    fp = fp_dir + fp_und
    cond_size = int(B_true.sum())
    fdr = (rev_dir + fp) / max(pred_size, 1)
    tpr = tp / max(cond_size, 1)
    f1 = 2 * tp / max(pred_size + cond_size, 1)
    est_sk = ((dirg + dirg.T + und + und.T) > 0).astype(int)
    extra = int(np.triu(est_sk * (1 - true_sk), 1).sum())
    missing = int(np.triu(true_sk * (1 - est_sk), 1).sum())
    shd = extra + missing + rev_dir
    tp_sk = int(np.triu(est_sk * true_sk, 1).sum())
    n_est_sk = int(np.triu(est_sk, 1).sum())
    f1_sk = 2 * tp_sk / max(n_est_sk + cond_size, 1)
    out = dict(shd=shd, nshd=shd / max(cond_size, 1), tpr=tpr, fdr=fdr, f1=f1, f1_skel=f1_sk,
               nnz=pred_size, n_true=cond_size, reversed=rev_dir, n_undirected=int(und.sum()))
    # ---------------- added metrics
    out['shd_skel'] = extra + missing
    # strict DAG SHD: an undirected edge on a true edge is one error
    out['shd_dir_strict'] = extra + missing + rev_dir + int((und * true_sk).sum())
    # CPDAG SHD
    C_true = dag2cpdag(B_true)
    if is_cpdag_encoding(B_est):
        C_est = B_est
        out['est_kind'] = 'cpdag'
    else:
        try:
            C_est = dag2cpdag(B_est)
            out['est_kind'] = 'dag'
        except Exception:
            C_est = B_est
            out['est_kind'] = 'other'
    st_t, st_e = _pair_state(C_true), _pair_state(C_est)
    iu = np.triu_indices(d, 1)
    st_t, st_e = st_t[iu], st_e[iu]
    out['shd_cpdag'] = int((st_t != st_e).sum())
    n_t, n_e = int((st_t > 0).sum()), int((st_e > 0).sum())
    tp_c = int(((st_t == st_e) & (st_t > 0)).sum())
    out['f1_cpdag'] = 2 * tp_c / max(n_t + n_e, 1)
    return out
