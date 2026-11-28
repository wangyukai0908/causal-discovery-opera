"""OPERA: Overlapping Partition, local Estimation, Reconciliation and Adjustment.

A divide-and-conquer structure learner for high-dimensional linear SEMs.

  1. Super-structure: estimate the moral graph (union of Markov blankets) with
     full-order partial-correlation tests (n > d + 10, alpha = 0.05) or nodewise
     LassoLarsIC neighbourhood selection (n <= d + 10).
  2. Partition: balanced recursive spectral bisection (normalised-cut sweep
     restricted to 30%-70% splits) into core clusters of <= `cluster_size` nodes.
  3. Overlap: each core cluster is enlarged with the super-structure neighbours
     of its members (capped at max_expand_factor * cluster_size), so that every
     core variable sees its estimated Markov blanket.
  4. Local estimation: DAGMA (default) or BOSS on every enlarged cluster.
  5. Reconciliation: an edge is only trusted by a sub-problem if at least one
     endpoint is one of its core variables ("core ownership"); votes are
     aggregated, conflicting directions resolved by vote mass, cycles broken by
     greedy insertion in decreasing confidence.
  6. Adjustment: candidate graph = super-structure U merged skeleton; start from
     the better (by global score) of {topological order of the merged DAG,
     variance order}; insertion-move hill climbing under an equal-variance
     (or per-node variance) Gaussian BIC restricted to the candidate graph;
     parents re-estimated by adaptive LassoLarsIC over all predecessors; a second
     round enlarges the candidate graph with the edges found and repeats.
"""
import time
import numpy as np
import scipy.linalg as sla
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LassoLarsIC

def _fit_lasso_lars_ic(X, y, criterion='bic'):
    """LassoLarsIC(BIC), supplying noise_variance when the design is underdetermined.

    sklearn 1.x raises if noise_variance is omitted and n_samples <= n_features +
    fit_intercept (default True). In that regime we use the sample variance of y
    (the intercept-only residual), a conservative upper bound that yields more
    shrinkage. When n is large enough, behaviour is unchanged: sklearn estimates
    sigma^2 from the OLS residual as before.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n, p = X.shape
    kw = dict(criterion=criterion)
    if n <= p + 1:
        v = float(np.var(y, ddof=1 if n > 1 else 0))
        kw['noise_variance'] = v if v > 0 else 1e-12
    return LassoLarsIC(**kw).fit(X, y)





# ----------------------------------------------------------------- step 1
def estimate_moral_graph(X, alpha=None, topk=8):
    n, d = X.shape
    Xc = X - X.mean(0)
    if alpha is None:
        alpha = 0.05
    if n > d + 10:
        S = Xc.T @ Xc / (n - 1)
        P = sla.inv(S + 1e-8 * np.eye(d))
        dg = np.sqrt(np.diag(P))
        R = -P / np.outer(dg, dg)
        np.fill_diagonal(R, 0)
        R = np.clip(R, -0.999999, 0.999999)
        z = 0.5 * np.log((1 + R) / (1 - R)) * np.sqrt(max(n - (d - 2) - 3, 1))
        A = (np.abs(z) > norm.ppf(1 - alpha / 2)).astype(int)
        Wt = np.abs(R) * A
    else:
        A = np.zeros((d, d), dtype=int)
        Wt = np.zeros((d, d))
        Xs = Xc / Xc.std(0)
        for j in range(d):
            idx = np.r_[0:j, j + 1:d]
            m = _fit_lasso_lars_ic(Xs[:, idx], Xs[:, j])
            nz = idx[np.abs(m.coef_) > 1e-10]
            A[j, nz] = 1
            Wt[j, idx] = np.abs(m.coef_)
        A = ((A + A.T) > 0).astype(int)          # OR rule
        Wt = np.maximum(Wt, Wt.T) * A
    if topk:
        # add each variable's `topk` strongest marginal correlations: full-order partial
        # correlations lose power when d/n is large, marginal ones catch most of those misses
        C = np.abs(np.corrcoef(X, rowvar=False))
        np.fill_diagonal(C, 0)
        idx = np.argsort(-C, axis=1)[:, :topk]
        Ak = np.zeros_like(A)
        Ak[np.repeat(np.arange(d), idx.shape[1]), idx.ravel()] = 1
        Ak = ((Ak + Ak.T) > 0).astype(int)
        Wt = np.where((A == 0) & (Ak == 1), C, Wt)
        A = ((A + Ak) > 0).astype(int)
    np.fill_diagonal(A, 0)
    return A, Wt


# ----------------------------------------------------------------- step 2
def _components(A):
    d = A.shape[0]
    seen = np.zeros(d, bool)
    comps = []
    for s in range(d):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(A[u]):
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(np.array(sorted(comp)))
    return comps


def _bisect(nodes, Wt):
    """Balanced spectral sweep cut on the sub-graph induced by `nodes`."""
    W = Wt[np.ix_(nodes, nodes)] + 1e-6           # tiny smoothing keeps it connected
    np.fill_diagonal(W, 0)
    deg = W.sum(1)
    Dm = 1.0 / np.sqrt(deg)
    L = np.eye(len(nodes)) - Dm[:, None] * W * Dm[None, :]
    vals, vecs = np.linalg.eigh(L)
    f = vecs[:, 1] * Dm
    order = np.argsort(f)
    m = len(nodes)
    lo, hi = max(1, int(0.3 * m)), min(m - 1, int(np.ceil(0.7 * m)))
    best, best_k = np.inf, m // 2
    vol_tot = deg.sum()
    inS = np.zeros(m, bool)
    cut, vol = 0.0, 0.0
    for k in range(1, hi + 1):
        u = order[k - 1]
        cut += W[u, ~inS].sum() - W[u, inS].sum()
        inS[u] = True
        vol += deg[u]
        if k >= lo:
            ncut = cut / max(vol, 1e-12) + cut / max(vol_tot - vol, 1e-12)
            if ncut < best:
                best, best_k = ncut, k
    return nodes[order[:best_k]], nodes[order[best_k:]]


def partition(A, Wt, cluster_size):
    d = A.shape[0]
    pending = _components(A)
    clusters = []
    while pending:
        c = pending.pop()
        if len(c) <= cluster_size:
            clusters.append(c)
        else:
            a, b = _bisect(c, Wt)
            pending += [a, b]
    # pack small clusters (e.g. isolated variables) together, first-fit decreasing
    clusters.sort(key=len, reverse=True)
    bins = []
    for c in clusters:
        for i, b in enumerate(bins):
            if len(b) + len(c) <= cluster_size and len(c) < cluster_size // 2:
                bins[i] = np.concatenate([b, c])
                break
        else:
            bins.append(c)
    return [np.sort(b) for b in bins]


def expand(core, A, Wt, max_size):
    nb = np.flatnonzero(A[core].sum(0) > 0)
    nb = np.setdiff1d(nb, core)
    if len(core) + len(nb) > max_size:
        strength = Wt[np.ix_(core, nb)].sum(0)
        nb = nb[np.argsort(-strength)[:max(0, max_size - len(core))]]
    return np.concatenate([core, np.sort(nb)])


# ----------------------------------------------------------------- step 4
def local_dagma(Xs, mask, lambda1, w_threshold, fast=True):
    from dagma.linear import DagmaLinear
    m = Xs.shape[1]
    if m == 1:
        return np.zeros((1, 1))
    excl = [(int(i), int(j)) for i, j in zip(*np.nonzero(mask == 0)) if i != j]
    kw = dict(lambda1=lambda1, w_threshold=w_threshold)
    if fast:
        kw.update(T=3, warm_iter=10000, max_iter=20000)
    model = DagmaLinear(loss_type='l2')
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):
        W = model.fit(Xs, exclude_edges=excl if excl else None, **kw)
    return W


def local_boss(Xs):
    """BOSS (Andrews et al., 2023) on a sub-problem; returns the DAG found by the
    order search (before the CPDAG conversion) as a 0/1 matrix."""
    import contextlib, io
    import causallearn.search.PermutationBased.BOSS as bm
    m = Xs.shape[1]
    if m == 1:
        return np.zeros((1, 1))
    orig = bm.dag2cpdag
    bm.dag2cpdag = lambda G: G
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            G = bm.boss(Xs, score_func='local_score_BIC_from_cov', verbose=False)
    finally:
        bm.dag2cpdag = orig
    g = np.asarray(G.graph)
    Wl = ((g.T == 1) & (g == -1)).astype(float)   # g[j,i]=1 & g[i,j]=-1 -> i->j
    return Wl


# ----------------------------------------------------------------- step 5
def _reaches(adj_list, src, dst):
    stack, seen = [src], {src}
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        for v in adj_list[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def reconcile(d, votes):
    """votes: dict (i,j) -> accumulated |w| for i->j. Returns DAG weight matrix of confidences."""
    cand = {}
    for (i, j), s in votes.items():
        r = votes.get((j, i), 0.0)
        if s > r or (s == r and i < j):
            cand[(i, j)] = s - r if r > 0 else s
    adj = [set() for _ in range(d)]
    C = np.zeros((d, d))
    for (i, j), c in sorted(cand.items(), key=lambda t: -t[1]):
        if not _reaches(adj, j, i):
            adj[i].add(j)
            C[i, j] = c
    return C


# ----------------------------------------------------------------- step 6
def _topo_order(C, d, prio=None):
    """Topological order of the merged DAG; ties among available variables are
    broken by `prio` (smallest first), e.g. marginal variance."""
    import heapq
    if prio is None:
        prio = np.arange(d, dtype=float)
    indeg = (C != 0).sum(0).astype(int)
    avail = [(prio[v], v) for v in np.flatnonzero(indeg == 0)]
    heapq.heapify(avail)
    order = []
    while avail:
        _, u = heapq.heappop(avail)
        order.append(int(u))
        for v in np.flatnonzero(C[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(avail, (prio[v], v))
    return order


class _BIC:
    """Gaussian BIC local score from the covariance matrix (lower is better).

    mode='nv': usual BIC with a free noise variance per node (scale invariant,
               only identifies the Markov equivalence class).
    mode='ev': equal-variance likelihood with a shared noise variance sigma2
               (Peters & Buehlmann, 2014; Loh & Buehlmann, 2014). Under the EV
               assumption it separates Markov-equivalent orders.
    """
    def __init__(self, X, penalty=1.0, mode='nv'):
        self.n = X.shape[0]
        Xc = X - X.mean(0)
        self.S = Xc.T @ Xc / self.n
        self.pen = penalty * np.log(self.n) / 2.0
        self.mode = mode
        self.sigma2 = 1.0
        self.cache = {}

    def resid_var(self, j, pa):
        key = (j, pa)
        if key in self.cache:
            return self.cache[key]
        if len(pa) == 0:
            v = self.S[j, j]
        else:
            p = list(pa)
            Spp = self.S[np.ix_(p, p)]
            spj = self.S[p, j]
            try:
                b = np.linalg.solve(Spp, spj)
            except np.linalg.LinAlgError:
                b = np.linalg.lstsq(Spp, spj, rcond=None)[0]
            v = self.S[j, j] - spj @ b
        v = max(float(v), 1e-12)
        self.cache[key] = v
        return v

    def local(self, j, pa):
        v = self.resid_var(j, pa)
        if self.mode == 'ev':
            return 0.5 * self.n * v / self.sigma2 + self.pen * (len(pa) + 1)
        return 0.5 * self.n * np.log(v) + self.pen * (len(pa) + 1)


def _best_parents(j, preds, sc, max_pa=None):
    """Greedy forward-backward parent selection for node j among `preds`.

    All candidate additions / deletions are scored at once with the usual
    rank-one update formulas for the residual variance, so a step costs one
    |P|x|P| inverse instead of one regression per candidate. Results are cached
    on (j, frozenset(preds))."""
    key = (j, frozenset(preds))
    memo = sc.__dict__.setdefault('bp_cache', {})
    if key in memo:
        return memo[key]
    S = sc.S
    C_all = np.array(sorted(preds), dtype=int)
    P = []
    cur = sc.local(j, ())
    for _ in range(4 * len(C_all) + 4):
        moved = False
        # ---- forward: best single addition
        cand = np.array([c for c in C_all if c not in P], dtype=int)
        if len(cand) and (max_pa is None or len(P) < max_pa):
            if P:
                Pa = np.array(P)
                Sinv = np.linalg.inv(S[np.ix_(Pa, Pa)])
                beta = Sinv @ S[Pa, j]
                r = S[j, j] - S[j, Pa] @ beta
                SCP = S[np.ix_(cand, Pa)]
                num = S[cand, j] - SCP @ beta
                den = S[cand, cand] - np.einsum('ij,jk,ik->i', SCP, Sinv, SCP)
            else:
                r = S[j, j]
                num = S[cand, j]
                den = S[cand, cand]
            newr = np.maximum(r - num ** 2 / np.maximum(den, 1e-12), 1e-12)
            k = len(P) + 1
            if sc.mode == 'ev':
                vals = 0.5 * sc.n * newr / sc.sigma2 + sc.pen * (k + 1)
            else:
                vals = 0.5 * sc.n * np.log(newr) + sc.pen * (k + 1)
            i = int(np.argmin(vals))
            if vals[i] < cur - 1e-9:
                P.append(int(cand[i]))
                cur = sc.local(j, tuple(sorted(P)))
                moved = True
        # ---- backward: best single deletion
        if len(P) > 0:
            Pa = np.array(P)
            Sinv = np.linalg.inv(S[np.ix_(Pa, Pa)])
            beta = Sinv @ S[Pa, j]
            r = S[j, j] - S[j, Pa] @ beta
            newr = r + beta ** 2 / np.diag(Sinv)
            k = len(P) - 1
            if sc.mode == 'ev':
                vals = 0.5 * sc.n * newr / sc.sigma2 + sc.pen * (k + 1)
            else:
                vals = 0.5 * sc.n * np.log(np.maximum(newr, 1e-12)) + sc.pen * (k + 1)
            i = int(np.argmin(vals))
            if vals[i] < cur - 1e-9:
                P.pop(i)
                cur = sc.local(j, tuple(sorted(P)))
                moved = True
        if not moved:
            break
    out = (tuple(sorted(P)), cur)
    memo[key] = out
    return out


def refine_order(order, A, sc, max_sweeps=4, time_budget=600):
    """Insertion-move hill climbing on the variable order under the BIC score
    restricted to the super-structure A.

    Moving variable v to a new position only changes the predecessor sets of v
    and of the moral neighbours of v that it jumps over, so a move is scored by
    re-fitting just those local terms. Candidate positions are directly before or
    after one of v's moral neighbours (other positions are score-equivalent)."""
    t0 = time.time()
    order = list(order)
    d = len(order)
    nbrs = [np.flatnonzero(A[j]).tolist() for j in range(d)]

    def positions():
        return {v: i for i, v in enumerate(order)}

    pos = positions()

    def score_with(j, posmap):
        preds = [c for c in nbrs[j] if posmap[c] < posmap[j]]
        return _best_parents(j, preds, sc)[1]

    def set_sigma2():
        if sc.mode == 'ev':
            tot = 0.0
            for j in range(d):
                preds = [c for c in nbrs[j] if pos[c] < pos[j]]
                pa = _best_parents(j, preds, sc)[0]
                tot += sc.resid_var(j, pa)
            sc.sigma2 = tot / d
            sc.__dict__['bp_cache'] = {}

    sc.__dict__['bp_cache'] = {}
    set_sigma2()
    cur = {j: score_with(j, pos) for j in range(d)}
    for _ in range(max_sweeps):
        changed = False
        for v in list(order):
            if not nbrs[v]:
                continue
            p = pos[v]
            best_delta, best_move = -1e-6, None
            targets = set()
            for w in nbrs[v]:
                targets.add(pos[w])          # insert v at w's slot (before w)
                targets.add(pos[w] + 1)      # right after w
            for tpos in targets:
                newp = tpos if tpos < p else tpos - 1
                if newp == p:
                    continue
                # nodes jumped over: positions between old and new
                lo, hi = (newp, p - 1) if newp < p else (p + 1, newp)
                affected = [w for w in nbrs[v] if lo <= pos[w] <= hi]
                pm = dict(pos)  # shallow copy is fine for d <= few thousands
                # simulate: v moves to newp; affected neighbours flip relative order with v
                if newp < p:
                    pm[v] = min(pos[w] for w in affected) - 0.5 if affected else newp - 0.5
                else:
                    pm[v] = max(pos[w] for w in affected) + 0.5 if affected else newp + 0.5
                if not affected:
                    continue
                delta = score_with(v, pm) - cur[v]
                for w in affected:
                    delta += score_with(w, pm) - cur[w]
                if delta < best_delta:
                    best_delta, best_move = delta, (newp, affected)
            if best_move is not None:
                newp, affected = best_move
                order.pop(p)
                order.insert(newp, v)
                pos = positions()
                cur[v] = score_with(v, pos)
                for w in affected:
                    cur[w] = score_with(w, pos)
                changed = True
            if time_budget and time.time() - t0 > time_budget:
                return order
        if not changed:
            break
        set_sigma2()
        cur = {j: score_with(j, pos) for j in range(d)}
    return order


def total_score(X, order, A, sc):
    """Global penalised likelihood of an order (EV: shared variance; NV: per node)."""
    n, d = X.shape
    pos = {v: i for i, v in enumerate(order)}
    vs, k = [], 0
    for j in range(d):
        preds = [c for c in np.flatnonzero(A[j]) if pos[c] < pos[j]]
        pa = _best_parents(j, preds, sc)[0]
        vs.append(sc.resid_var(j, pa))
        k += len(pa)
    vs = np.array(vs)
    if sc.mode == 'ev':
        return 0.5 * n * d * np.log(vs.mean()) + sc.pen * k
    return 0.5 * n * np.log(vs).sum() + sc.pen * k


def parents_from_score(X, order, A, sc):
    """Final DAG: for every node, the parent set chosen by the (restricted) score
    among its preceding moral neighbours; weights by OLS."""
    d = X.shape[1]
    pos = {v: i for i, v in enumerate(order)}
    W = np.zeros((d, d))
    for j in range(d):
        preds = [c for c in np.flatnonzero(A[j]) if pos[c] < pos[j]]
        pa = list(_best_parents(j, preds, sc)[0])
        if pa:
            W[pa, j] = LinearRegression().fit(X[:, pa], X[:, j]).coef_
    return W


def regress_on_order(X, order, A, w_threshold=0.0):
    n, d = X.shape
    pos = np.empty(d, int)
    pos[order] = np.arange(d)
    W = np.zeros((d, d))
    for j in range(d):
        cand = np.flatnonzero((A[:, j] > 0) & (pos < pos[j])) if A is not None else np.flatnonzero(pos < pos[j])
        if len(cand) == 0:
            continue
        lr = LinearRegression().fit(X[:, cand], X[:, j])
        w_ols = np.abs(lr.coef_) + 1e-12
        if len(cand) >= n - 2:
            W[cand, j] = lr.coef_
            continue
        ll = LassoLarsIC(criterion='bic').fit(X[:, cand] * w_ols, X[:, j])
        W[cand, j] = ll.coef_ * w_ols
    W[np.abs(W) <= w_threshold] = 0
    return W


# ----------------------------------------------------------------- main
def opera(X, cluster_size=40, lambda1=0.02, w_threshold=0.3, use_skeleton=True, overlap=True,
          refine=True, swap_refine=True, score='ev', init='merged', tie_break='var', alpha=None, max_expand_factor=2.5, refine_budget=900, final='auto', multi_start=True, local='dagma', mask_local=False, final_cand='all', n_rounds=2, topk=8, skip_local=False,
          n_jobs=1, info=None):
    n, d = X.shape
    t = {}
    t0 = time.time()
    if use_skeleton:
        A, Wt = estimate_moral_graph(X, alpha=alpha, topk=topk)
    else:
        C = np.corrcoef(X, rowvar=False)
        Wt = np.abs(C)
        np.fill_diagonal(Wt, 0)
        A = np.ones((d, d), int) - np.eye(d, dtype=int)
    t['skeleton'] = time.time() - t0

    if skip_local:
        # "Refine-only" control: same super-structure A, no partition / local
        # learning / merge; go straight to the order search from `init`.
        if init == 'merged':
            raise ValueError("skip_local=True needs init='var' or init='random'")
        if not (refine and swap_refine and use_skeleton):
            raise ValueError('skip_local=True requires refine, swap_refine and use_skeleton')
        subs = []
        Cm = np.zeros((d, d))
        t['partition'] = t['local'] = t['merge'] = 0.0
    else:
        subs = None

    if not skip_local:
        t0 = time.time()
        if d <= cluster_size:
            cores = [np.arange(d)]
        else:
            if use_skeleton:
                cores = partition(A, Wt, cluster_size)
            else:  # no super-structure: spectral bisection on the dense |corr| graph
                cores = partition(np.ones((d, d), int) - np.eye(d, dtype=int), Wt, cluster_size)
        subs = []
        for c in cores:
            if overlap and use_skeleton:
                s = expand(c, A, Wt, int(max_expand_factor * cluster_size))
            elif overlap:   # without skeleton: expand by strongest correlations
                k = int((max_expand_factor - 1) * len(c))
                others = np.setdiff1d(np.arange(d), c)
                sc_ = Wt[np.ix_(c, others)].max(0)
                s = np.concatenate([c, np.sort(others[np.argsort(-sc_)[:k]])])
            else:
                s = c
            subs.append((c, s))
        t['partition'] = time.time() - t0

        t0 = time.time()

        def _solve(cs):
            c, s = cs
            if local == 'boss':
                return local_boss(X[:, s])
            mask = A[np.ix_(s, s)] if (use_skeleton and mask_local) else np.ones((len(s), len(s)), int)
            return local_dagma(X[:, s], mask, lambda1, w_threshold)

        if n_jobs > 1 and len(subs) > 1:
            from joblib import Parallel, delayed
            Ws = Parallel(n_jobs=n_jobs)(delayed(_solve)(cs) for cs in subs)
        else:
            Ws = [_solve(cs) for cs in subs]
        t['local'] = time.time() - t0

        t0 = time.time()
        votes = {}
        for (c, s), Wl in zip(subs, Ws):
            core = set(c.tolist())
            for a, b in zip(*np.nonzero(Wl)):
                i, j = int(s[a]), int(s[b])
                if (i in core) or (j in core):
                    votes[(i, j)] = votes.get((i, j), 0.0) + abs(Wl[a, b])
        Cm = reconcile(d, votes)
        t['merge'] = time.time() - t0

    t0 = time.time()
    if refine:
        if init == 'merged':
            order = _topo_order(Cm, d, prio=np.var(X, axis=0) if tie_break == 'var' else None)
        elif init == 'var':
            order = list(np.argsort(np.var(X, axis=0)))
        else:
            order = list(np.random.default_rng(0).permutation(d))
        Aref = A if use_skeleton else None
        if final == 'auto':
            final = 'lasso' if score == 'ev' else 'bic'
        if use_skeleton:
            Msk = ((Cm != 0) | (Cm.T != 0)).astype(int)
            A = ((A + Msk) > 0).astype(int)
            np.fill_diagonal(A, 0)
            Aref = A
        if swap_refine and use_skeleton:
            sc = _BIC(X, mode=score)
            starts = [order]
            if multi_start and init == 'merged':
                starts.append(list(np.argsort(np.var(X, axis=0))))
            if len(starts) > 1:   # pick the better starting order by its global score, refine only that one
                sc.sigma2 = 1.0
                vals = []
                for st in starts:
                    if sc.mode == 'ev':
                        sc.__dict__['bp_cache'] = {}
                        pos0 = {v: i for i, v in enumerate(st)}
                        tot = sum(sc.resid_var(j, tuple(sorted(c for c in np.flatnonzero(A[j]) if pos0[c] < pos0[j])))
                                  for j in range(d))
                        sc.sigma2 = tot / d
                        sc.__dict__['bp_cache'] = {}
                    vals.append(total_score(X, st, A, sc))
                starts = [starts[int(np.argmin(vals))]]
                if info is not None:
                    info['start'] = ['merged', 'var'][int(np.argmin(vals))]
            o = refine_order(list(starts[0]), A, sc, time_budget=refine_budget)
            best = (None, o)
            order = best[1]
        if final == 'bic' and swap_refine and use_skeleton:
            W = parents_from_score(X, order, A, sc)
        else:
            # final_cand='all': parents may be any predecessor in the refined order, which
            # recovers true edges missed by the super-structure (weak partial correlations)
            W = regress_on_order(X, order, None if final_cand == 'all' else Aref, w_threshold=w_threshold)
        # extra rounds need the BIC score object created by the order search
        if swap_refine and use_skeleton and n_rounds > 1:
            for _ in range(n_rounds - 1):
                # second round: enlarge the super-structure with edges found on the
                # whole predecessor set, re-run the order search from the current order
                A = ((A + (W != 0) + (W != 0).T) > 0).astype(int)
                np.fill_diagonal(A, 0)
                sc.__dict__['bp_cache'] = {}
                order = refine_order(list(order), A, sc, time_budget=refine_budget)
                if final == 'bic':
                    W = parents_from_score(X, order, A, sc)
                else:
                    W = regress_on_order(X, order, None if final_cand == 'all' else A, w_threshold=w_threshold)
    else:
        # no refinement: re-fit merged support by OLS to get weights
        W = np.zeros((d, d))
        for j in range(d):
            pa = np.flatnonzero(Cm[:, j])
            if len(pa):
                W[pa, j] = LinearRegression().fit(X[:, pa], X[:, j]).coef_
    t['refine'] = time.time() - t0
    if info is not None:
        info.update(dict(timing=t, n_clusters=len(subs), sub_sizes=[len(s) for _, s in subs],
                         core_sizes=[len(c) for c, _ in subs], moral_edges=int(np.triu(A, 1).sum())))
    return W
