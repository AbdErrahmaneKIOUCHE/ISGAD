import inspect

import numpy as np
import pytest

from isgad.branches import d_branch
from isgad.exact import (SmallGraph, branch_bounds, ged_brute_force, ged_milp, induced_cost, num_partial_injections,
                         partial_injections, perturb, random_graph, random_subgraph, sed_brute_force, sed_milp)


def _random_pair(rng, max_n, max_m):
    L, nt = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    G = random_graph(rng, int(rng.integers(0, max_n + 1)), int(rng.integers(0, max_m + 1)), nt, L)
    H = random_graph(rng, int(rng.integers(0, max_n + 1)), int(rng.integers(0, max_m + 1)), nt, L)
    return G, H, nt


def _has_onesided():
    return "onesided" in inspect.signature(d_branch).parameters


def test_partial_injections():
    for n1 in range(4):
        for n2 in range(4):
            maps = partial_injections(n1, n2)
            assert maps.shape == (num_partial_injections(n1, n2), n1)
            assert np.unique(maps, axis=0).shape[0] == maps.shape[0]
            for m in maps:
                kept = m[m < n2]
                assert kept.size == np.unique(kept).size


def test_brute_force_matches_reference():
    """Against the independent brute force of test_branches (edge-list graphs, no isolated vertex)."""
    try:
        from test_branches import exact_ged
    except ImportError:
        pytest.skip("reference brute force of tests/test_branches.py not available")
    from conftest import random_graph as random_edges

    rng = np.random.default_rng(1)
    for _ in range(60):
        L, nt = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        G = random_edges(rng, int(rng.integers(1, 4)), int(rng.integers(1, 6)), nt, L)
        H = random_edges(rng, int(rng.integers(1, 4)), int(rng.integers(1, 6)), nt, L)
        ref = exact_ged(G, H, L)
        assert ged_brute_force(SmallGraph.from_edges(*G, L), SmallGraph.from_edges(*H, L))[0] == ref


def test_milp_equals_brute_force(rng):
    """GED and SED: the MILP optimum equals the enumeration of every vertex map (up to 5 vertices; isolated vertices,
    self-loops and parallel edges; a few pairs of 6 vertices), and the returned maps have that cost."""
    for it in range(320):
        G, H, _ = _random_pair(rng, 5, 9) if it < 300 else _random_pair(rng, 6, 12)
        for exact, brute, onesided in ((ged_milp, ged_brute_force, False), (sed_milp, sed_brute_force, True)):
            ref, ref_map = brute(G, H)
            assert induced_cost(G, H, ref_map, onesided) == ref
            res = exact(G, H)
            assert res.optimal and res.lower == res.value == ref
            assert induced_cost(G, H, res.mapping, onesided) == ref


def _graph(vtype, edges, L):
    """SmallGraph with the given vertex types and edges (u, w, label); isolated vertices and self-loops allowed."""
    adj = np.zeros((len(vtype), len(vtype), L), dtype=np.int64)
    for u, w, lab in edges:
        adj[u, w, lab] += 1
    return SmallGraph(np.array(vtype, dtype=np.int64), adj)


def test_hand_computed_edge_cases():
    """(G, H, GED, SED(G, H), SED(H, G)) in edit operations, computed by hand; the MILP, the brute force and the
    cost of the returned map agree with them."""
    cases = [
        (SmallGraph.empty(2), SmallGraph.empty(2), 0, 0, 0),
        # 2 vertices and 2 edges (one a self-loop) inserted / deleted
        (SmallGraph.empty(2), _graph([0, 1], [(0, 1, 0), (1, 1, 1)], 2), 4, 0, 4),
        # two parallel self-loops of label 0 against one of label 0 and one of label 1: one relabelling
        (_graph([0], [(0, 0, 0), (0, 0, 0)], 2), _graph([0], [(0, 0, 0), (0, 0, 1)], 2), 1, 1, 1),
        # a self-loop against an edge between two vertices: keep the vertex, delete the loop, insert the rest
        (_graph([0], [(0, 0, 0)], 2), _graph([0, 0], [(0, 1, 0)], 2), 3, 1, 2),
        # three parallel edges against two of different labels: Gamma = max(3, 2) - 1, Gamma+ = 3 - 1 and 2 - 1
        (_graph([0, 0], [(0, 1, 0)] * 3, 2), _graph([0, 0], [(0, 1, 0), (0, 1, 1)], 2), 2, 2, 1),
        # isolated typed vertices: one relabelling and one deletion (or insertion)
        (_graph([0, 0, 1], [], 2), _graph([0, 2], [], 2), 2, 2, 1),
        # an edge between vertices of different types, and its reverse: isomorphic after renumbering ...
        (_graph([0, 1], [(0, 1, 0)], 1), _graph([1, 0], [(1, 0, 0)], 1), 0, 0, 0),
        # ... or not: two relabellings (or deletion and insertion of the edge); SED deletes the edge
        (_graph([0, 1], [(0, 1, 0)], 1), _graph([0, 1], [(1, 0, 0)], 1), 2, 1, 1),
    ]
    for G, H, ged, sed_gh, sed_hg in cases:
        for A, B, val, onesided in ((G, H, ged, False), (H, G, ged, False), (G, H, sed_gh, True),
                                    (H, G, sed_hg, True)):
            res = (sed_milp if onesided else ged_milp)(A, B)
            brute = (sed_brute_force if onesided else ged_brute_force)(A, B)[0]
            assert res.optimal and res.value == res.lower == brute == 2 * val
            assert induced_cost(A, B, res.mapping, onesided) == res.value


def test_ged_properties(rng):
    """GED(G, G) = 0, invariance under vertex renumbering, symmetry, triangle inequality, GED <= cost of k edits."""
    for _ in range(25):
        nt, L = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        G = random_graph(rng, int(rng.integers(1, 8)), int(rng.integers(0, 16)), nt, L)
        H = perturb(rng, G, int(rng.integers(1, 5)), nt)
        K = random_graph(rng, int(rng.integers(1, 8)), int(rng.integers(0, 16)), nt, L)
        assert ged_milp(G, G).value == 0
        assert ged_milp(G, G.permuted(rng.permutation(G.n))).value == 0
        gh, hg = ged_milp(G, H).value, ged_milp(H, G).value
        gk, hk = ged_milp(G, K).value, ged_milp(H, K).value
        assert gh == hg
        assert gh <= 2 * 4
        assert gk <= gh + hk and hk <= gh + gk and gh <= gk + hk
        assert ged_milp(K, G).value == gk


def test_branch_bound_brackets_ged(rng):
    """d_B <= GED <= cost of the edit path induced by the optimal d_B assignment; vertex-level d_B = class-level."""
    for _ in range(60):
        G, H, nt = _random_pair(rng, 8, 16)
        if rng.random() < 0.5:
            H = perturb(rng, G, int(rng.integers(1, 6)), nt)
        lower, upper, mapping = branch_bounds(G, H)
        assert induced_cost(G, H, mapping) == upper
        assert lower == d_branch(G.classes(), H.classes())
        ged = ged_milp(G, H)
        assert ged.optimal and lower <= ged.value <= upper
        lower_r, upper_r, mapping_r = branch_bounds(G, H, restarts=8, seed=int(rng.integers(100)))
        assert lower_r == lower and ged.value <= upper_r <= upper
        assert induced_cost(G, H, mapping_r) == upper_r


def test_onesided_vertex_level_brackets_sed(rng):
    """Vertex-level d_B+ of isgad.exact: d_B+ <= SED <= induced upper bound, d_B+ <= d_B, SED <= GED."""
    for _ in range(60):
        G, H, _ = _random_pair(rng, 7, 14)
        lower, upper, _ = branch_bounds(G, H, onesided=True)
        sed = sed_milp(G, H)
        assert sed.optimal and lower <= sed.value <= upper
        assert lower <= branch_bounds(G, H)[0]
        assert sed.value <= ged_milp(G, H).value


def test_sed_containment(rng):
    """SED(G, P) = 0 for a subgraph G of P, SED <= k after k edits of G, and SED is monotone in G."""
    for _ in range(40):
        nt, L = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        P = random_graph(rng, int(rng.integers(1, 8)), int(rng.integers(0, 18)), nt, L)
        G0 = random_subgraph(rng, P, int(rng.integers(0, P.n + 1)), 0.7)
        assert sed_milp(G0, P).value == 0
        k = int(rng.integers(1, 4))
        G = perturb(rng, G0, k, nt)
        sed = sed_milp(G, P).value
        assert sed <= 2 * k
        sub = random_subgraph(rng, G, int(rng.integers(0, G.n + 1)), 0.6)  # subgraph of G
        assert sed_milp(sub, P).value <= sed


@pytest.mark.skipif(not _has_onesided(), reason="isgad.branches has no one-sided d_B+ (onesided=True) yet")
def test_onesided_branch_bound_brackets_sed(rng):
    """d_B+ of isgad.branches (class level) equals the vertex-level reference and is <= SED <= induced bound;
    d_B+ <= d_B, d_B+ = 0 on subgraphs and monotone in G."""
    for _ in range(60):
        G, H, nt = _random_pair(rng, 7, 14)
        if rng.random() < 0.5:
            G = perturb(rng, random_subgraph(rng, H, int(rng.integers(0, H.n + 1)), 0.7), int(rng.integers(0, 3)),
                        nt)
        gc, hc = G.classes(), H.classes()
        dplus = d_branch(gc, hc, onesided=True)
        lower, upper, _ = branch_bounds(G, H, onesided=True)
        assert dplus == lower
        sed = sed_milp(G, H)
        assert sed.optimal and dplus <= sed.value <= upper
        assert dplus <= d_branch(gc, hc)
        sub = random_subgraph(rng, G, int(rng.integers(0, G.n + 1)), 0.6)
        assert d_branch(sub.classes(), hc, onesided=True) <= dplus
        assert d_branch(random_subgraph(rng, H, int(rng.integers(0, H.n + 1)), 0.5).classes(), hc, onesided=True) == 0


def test_milp_ten_vertices(rng):
    """Graphs of 10 vertices: the MILP is optimal, within the branch interval and within k edits."""
    for nt, L in ((1, 1), (3, 3)):
        G = random_graph(rng, 10, 25, nt, L)
        H = perturb(rng, G, 6, nt)
        lower, upper, _ = branch_bounds(G, H)
        res = ged_milp(G, H, time_limit=120)
        assert res.optimal and lower <= res.value <= min(upper, 2 * 6)
        assert induced_cost(G, H, res.mapping) == res.value


def test_time_limit_interval(rng):
    """With a (too) short time limit, the result is still a valid interval around the cost of the returned map."""
    G = random_graph(rng, 10, 40, 1, 1)
    H = random_graph(rng, 10, 40, 1, 1)
    res = ged_milp(G, H, time_limit=1e-3)
    assert res.lower <= res.value
    assert induced_cost(G, H, res.mapping) == res.value
    assert ged_milp(SmallGraph.empty(1), H).value == 2 * H.size
