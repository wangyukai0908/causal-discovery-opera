"""Unit tests for cdhd.metrics (run: python tests/test_metrics.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location('M', sys.argv[1] if len(sys.argv) > 1 else
                                              os.path.join(os.path.dirname(__file__), '..', 'cdhd', 'metrics.py'))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
from cdhd.data import simulate_dag


def cl_cpdag(B):
    from causallearn.graph.Dag import Dag
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.DAG2CPDAG import dag2cpdag
    d = B.shape[0]
    nodes = [GraphNode(f'X{i}') for i in range(d)]
    G = Dag(nodes)
    for i, j in zip(*np.nonzero(B)):
        G.add_directed_edge(nodes[i], nodes[j])
    C = dag2cpdag(G).graph
    out = np.zeros((d, d), int)
    for i in range(d):
        for j in range(d):
            if C[j, i] == 1 and C[i, j] == -1:
                out[i, j] = 1
            elif C[i, j] == -1 and C[j, i] == -1:
                out[i, j] = out[j, i] = 1
    return out


def test_known():
    # chain 0->1->2 : all undirected
    B = np.zeros((3, 3), int); B[0, 1] = B[1, 2] = 1
    C = M.dag2cpdag(B)
    assert C[0, 1] == C[1, 0] == C[1, 2] == C[2, 1] == 1
    # fork 0<-1->2 is Markov equivalent to chain -> CPDAG SHD 0, favourable SHD 2 (two reversed?)
    F = np.zeros((3, 3), int); F[1, 0] = F[1, 2] = 1
    r = M.count_accuracy(B, F)
    assert r['shd_cpdag'] == 0, r
    assert r['shd_skel'] == 0
    assert r['shd'] == 1 and r['reversed'] == 1          # legacy DAG SHD sees one reversal
    # v-structure 0->2<-1 : both directed, not equivalent to chain
    V = np.zeros((3, 3), int); V[0, 2] = V[1, 2] = 1
    CV = M.dag2cpdag(V)
    assert CV[0, 2] == 1 and CV[2, 0] == 0 and CV[1, 2] == 1 and CV[2, 1] == 0
    Vc = np.zeros((3, 3), int); Vc[0, 2] = 1; Vc[2, 1] = 1  # chain 0->2->1 on same skeleton
    r = M.count_accuracy(V, Vc)
    assert r['shd_skel'] == 0 and r['shd_cpdag'] == 2, r
    # CPDAG output vs DAG truth: undirected chain output
    U = np.zeros((3, 3), int); U[0, 1] = U[1, 0] = U[1, 2] = U[2, 1] = 1
    r = M.count_accuracy(B, U)
    assert r['shd'] == 0 and r['shd_cpdag'] == 0 and r['shd_dir_strict'] == 2, r
    r = M.count_accuracy(V, U[[0, 2, 1]][:, [0, 2, 1]])  # undirected 0-2-1 on v-structure truth
    assert r['shd_cpdag'] == 2 and r['shd'] == 0 and r['shd_dir_strict'] == 2, r
    # legacy keys preserved
    for k in ['shd', 'nshd', 'tpr', 'fdr', 'f1', 'f1_skel', 'nnz', 'n_true', 'reversed', 'n_undirected']:
        assert k in r
    print('known cases ok')


def test_random(n=60):
    rng = np.random.default_rng(0)
    for t in range(n):
        d = int(rng.integers(5, 40)); k = int(rng.integers(1, 4)); g = ['ER', 'SF'][t % 2]
        B = simulate_dag(d, k * d, g, rng)
        a, b = M.dag2cpdag(B), cl_cpdag(B)
        assert np.array_equal(a, b), (t, d, g)
        r = M.count_accuracy(B, B)
        assert r['shd_cpdag'] == 0 and r['f1_cpdag'] == 1.0
    print(f'{n} random ER/SF DAGs: identical to causal-learn dag2cpdag')


if __name__ == '__main__':
    test_known()
    test_random()
