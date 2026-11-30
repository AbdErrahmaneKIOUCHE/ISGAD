import numpy as np
from scipy.optimize import linear_sum_assignment

from conftest import random_graph
from isgad.branches import bp_matrix, class_histogram, d_branch
from isgad.engine import StreamGED, make_bank


def test_engine_exact_after_every_edge(rng):
    """The incremental engine equals the from-scratch optimum (POT, and scipy on the vertex-level Riesen-Bunke
    matrix) after every edge, with a valid optimality certificate."""
    checked = 0
    for trial in range(40):
        L, m = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        nt = int(rng.integers(1, L + 1))  # vertex and edge types share one vocabulary of size L
        protos = [class_histogram(*random_graph(rng, int(rng.integers(1, 12)), int(rng.integers(1, 25)), nt, L,
                                                hub=rng.random() < 0.3), L) for _ in range(m)]
        eng = StreamGED(make_bank(protos, L), class_capacity=int(rng.integers(1, 6)))
        G = random_graph(rng, int(rng.integers(1, 15)), int(rng.integers(1, 50)), nt, L, hub=rng.random() < 0.5)
        for k in range(len(G[0])):
            eng.add_edge(*(a[k] for a in G))
            assert (eng.check() == 0).all()
            H = class_histogram(*(a[: k + 1] for a in G), L)
            got = eng.values_half()
            for j in range(m):
                ref = d_branch(H, protos[j])
                assert got[j] == ref
                if k % 5 == 0:
                    C, _, _ = bp_matrix(H, protos[j])
                    r, c = linear_sum_assignment(C)
                    assert C[r, c].sum() == ref
                checked += 1
    assert checked > 500


def test_engine_record_points(rng):
    L = 3
    P = class_histogram(*random_graph(rng, 10, 40, 2, L), L)
    G = random_graph(rng, 12, 60, 2, L)
    eng = StreamGED(make_bank([P], L))
    vals, sizes = eng.add_edges(*G, record_at=np.array([0, 1, 10, 60]))
    for r, k in enumerate([0, 1, 10, 60]):
        H = class_histogram(*(a[:k] for a in G), L)
        assert vals[r, 0] == d_branch(H, P)
        assert sizes[r, 1] == k and sizes[r, 0] == H.num_vertices


def test_engine_rejects_bad_input(rng):
    import pytest

    L = 2
    P = class_histogram(*random_graph(rng, 5, 10, 2, L), L)
    eng = StreamGED(make_bank([P], L))
    with pytest.raises(ValueError):
        eng.add_edge(0, 0, 1, 1, 7)  # edge type outside the vocabulary
    G = random_graph(rng, 5, 10, 2, L)
    with pytest.raises(ValueError):
        eng.add_edges(*G, record_at=np.array([3, 1]))  # not sorted
    with pytest.raises(ValueError):
        eng.add_edges(*G, record_at=np.array([2, 50]))  # beyond the edges
