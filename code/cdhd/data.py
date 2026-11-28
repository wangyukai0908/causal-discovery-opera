"""Synthetic data generation (linear / nonlinear SEMs on ER / SF graphs).

Conventions follow the NOTEARS code base: B[i, j] = 1 means i -> j,
an ER-k / SF-k graph has about k*d edges, edge weights are drawn
uniformly from [-2,-0.5] U [0.5,2].
"""
import numpy as np
import igraph as ig


def _random_permutation(M, rng):
    P = rng.permutation(np.eye(M.shape[0]))
    return P.T @ M @ P


def simulate_dag(d, s0, graph_type, rng):
    """Random DAG with expected s0 edges. graph_type in {'ER', 'SF'}."""
    def _acyclic_orientation(B_und):
        return np.tril(B_und, k=-1)

    def _graph_to_adjmat(G):
        return np.array(G.get_adjacency().data)

    if graph_type == 'ER':
        p = min(1.0, 2.0 * s0 / (d * (d - 1)))
        U = (rng.random((d, d)) < p).astype(float)
        U = np.triu(U, 1)
        U = U + U.T
        B = _acyclic_orientation(U)
    elif graph_type == 'SF':
        m = max(1, int(round(s0 / d)))
        import random; ig.set_random_number_generator(random.Random(int(rng.integers(1 << 31))))
        G = ig.Graph.Barabasi(n=d, m=m, directed=True)
        B = _graph_to_adjmat(G)
    else:
        raise ValueError(graph_type)
    B_perm = _random_permutation(B, rng)
    assert ig.Graph.Adjacency(B_perm.tolist()).is_dag()
    return (B_perm != 0).astype(int)


def simulate_parameter(B, rng, w_ranges=((-2.0, -0.5), (0.5, 2.0))):
    W = np.zeros(B.shape)
    S = rng.integers(len(w_ranges), size=B.shape)
    for i, (low, high) in enumerate(w_ranges):
        U = rng.uniform(low=low, high=high, size=B.shape)
        W += B * (S == i) * U
    return W


def topological_order(B):
    G = ig.Graph.Adjacency((B != 0).astype(int).tolist())
    return G.topological_sorting()


def _noise(n, noise_type, scale, rng):
    if noise_type == 'gauss':
        return rng.normal(scale=scale, size=n)
    if noise_type == 'exp':
        return rng.exponential(scale=scale, size=n) - scale
    if noise_type == 'gumbel':
        return rng.gumbel(scale=scale, size=n) - scale * 0.5772156649
    if noise_type == 'uniform':
        return rng.uniform(low=-scale * np.sqrt(3), high=scale * np.sqrt(3), size=n)
    if noise_type == 'laplace':
        return rng.laplace(scale=scale / np.sqrt(2), size=n)
    raise ValueError(noise_type)


def simulate_linear_sem(W, n, noise_type, rng, noise_scale=1.0):
    d = W.shape[0]
    X = np.zeros((n, d))
    for j in topological_order(W):
        parents = np.flatnonzero(W[:, j])
        X[:, j] = X[:, parents] @ W[parents, j] + _noise(n, noise_type, noise_scale, rng)
    return X


def simulate_nonlinear_sem(B, n, rng, sem_type='mlp', noise_scale=1.0):
    """Nonlinear additive-noise SEM (NOTEARS-style MLP or additive GP-like sin/tanh)."""
    d = B.shape[0]
    X = np.zeros((n, d))
    for j in topological_order(B):
        pa = np.flatnonzero(B[:, j])
        z = rng.normal(scale=noise_scale, size=n)
        if len(pa) == 0:
            X[:, j] = z
            continue
        Xp = X[:, pa]
        if sem_type == 'mlp':
            hidden = 100
            W1 = rng.uniform(0.5, 2.0, size=(len(pa), hidden)) * rng.choice([-1, 1], size=(len(pa), hidden))
            W2 = rng.uniform(0.5, 2.0, size=hidden) * rng.choice([-1, 1], size=hidden)
            X[:, j] = (1.0 / (1.0 + np.exp(-Xp @ W1))) @ W2 + z
        elif sem_type == 'add':  # additive smooth functions
            f = np.zeros(n)
            for k in range(len(pa)):
                a = rng.uniform(0.5, 2.0) * rng.choice([-1, 1])
                kind = rng.integers(3)
                x = Xp[:, k]
                f += a * (np.tanh(x) if kind == 0 else np.sin(x) if kind == 1 else x ** 2 / (1 + np.abs(x)))
            X[:, j] = f + z
        else:
            raise ValueError(sem_type)
    return X


def make_dataset(d, k, graph_type, n, noise_type='gauss', seed=0, sem='linear', standardize=False):
    rng = np.random.default_rng(seed)
    B = simulate_dag(d, k * d, graph_type, rng)
    if sem == 'linear':
        W = simulate_parameter(B, rng)
        X = simulate_linear_sem(W, n, noise_type, rng)
    else:
        W = B.astype(float)
        X = simulate_nonlinear_sem(B, n, rng, sem_type=sem)
    if standardize:
        X = (X - X.mean(0)) / X.std(0)
    return B, W, X


def varsortability(X, W, tol=1e-9):
    """Varsortability (Reisach et al., 2021): fraction of directed paths
    along which the marginal variance strictly increases."""
    E = W != 0
    Ek = E.copy()
    var = np.var(X, axis=0, keepdims=True)
    n_paths, n_correct = 0.0, 0.0
    for _ in range(E.shape[0] - 1):
        n_paths += Ek.sum()
        n_correct += (Ek * (var > var.T + tol)).sum()  # [i,j]: Var(X_j) > Var(X_i)
        n_correct += 0.5 * (Ek * (np.abs(var - var.T) <= tol)).sum()
        Ek = Ek.astype(int) @ E.astype(int) > 0
        if not Ek.any():
            break
    return n_correct / max(n_paths, 1)
