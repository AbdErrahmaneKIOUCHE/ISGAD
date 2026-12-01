import itertools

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


def test_engine_ablation_switches_exact(rng):
    """Every combination of the ablation switches (delta rows, saturated rows, in-place row change, early stop)
    gives the from-scratch optimum (POT) after every edge, for d_B and d_B+, with a valid optimality certificate and
    the same values as the default engine; a switched-off saturated or in-place rule is never used (counters)."""
    names = ("delta_rows", "saturated", "inplace", "early_stop")
    combos = list(itertools.product([False, True], repeat=4))
    used = {"saturated": 0, "saturated_moves": 0, "in_place_relabels": 0}
    for trial in range(6 * len(combos)):
        sw = dict(zip(names, combos[trial % len(combos)]))
        onesided = (trial // len(combos)) % 2 == 1
        L, m = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        nt = int(rng.integers(1, L + 1))
        protos = [class_histogram(*random_graph(rng, int(rng.integers(1, 12)), int(rng.integers(1, 25)), nt, L,
                                                hub=rng.random() < 0.3), L) for _ in range(m)]
        bank = make_bank(protos, L)
        eng = StreamGED(bank, class_capacity=int(rng.integers(1, 6)), onesided=onesided, **sw)
        ref = StreamGED(bank, onesided=onesided)
        G = random_graph(rng, int(rng.integers(1, 20)), int(rng.integers(1, 80)), nt, L, hub=rng.random() < 0.7)
        for k in range(len(G[0])):
            e = tuple(a[k] for a in G)
            eng.add_edge(*e)
            ref.add_edge(*e)
            assert (eng.check() == 0).all()
            got = eng.values_half()
            assert (got == ref.values_half()).all()
            H = class_histogram(*(a[: k + 1] for a in G), L)
            assert got.tolist() == [d_branch(H, p, onesided=onesided) for p in protos]
        st = eng.stats()
        if not sw["saturated"]:
            assert st["saturated"] == st["saturated_moves"] == 0
        if not sw["inplace"]:
            assert st["in_place_relabels"] == st["saturated"] == 0
        for key in used:
            used[key] += ref.stats()[key]
    assert min(used.values()) > 0


def staircase_stream(rng, k, nt, L):
    """Vertex 0 sends i edges to vertex i (i = 1..k; label i mod L), mixed in random order with k random edges among
    the same vertices: the vertices keep changing class and up to about k classes are live at once, so a capacity
    of one class slot doubles about log2(k) times."""
    dst = np.array([i for i in range(1, k + 1) for _ in range(i)] + list(rng.integers(0, k + 1, k)))
    src = np.array([0] * (k * (k + 1) // 2) + list(rng.integers(0, k + 1, k)))
    lab = np.array([i % L for i in range(1, k + 1) for _ in range(i)] + list(rng.integers(0, L, k)))
    vt = rng.integers(0, nt, k + 1)
    order = rng.permutation(src.size)
    src, dst, lab = src[order], dst[order], lab[order]
    return src, vt[src], dst, vt[dst], lab


def same_state(a, b):
    """Same live classes in the same slots and order, same costs, flows, duals, row offsets and values."""
    x, y = a._e, b._e
    n = x.nactive
    if n != y.nactive or not np.array_equal(x.active[:n], y.active[:n]):
        return False
    live = x.active[:n]
    k = min(x.ccap, y.ccap)
    for j in range(x.m):  # free slots carry no flow, so F and F^T agree on every slot both engines have
        (Cx, Fx, FTx), (Cy, Fy, FTy) = a.blocks(j), b.blocks(j)
        if not (np.array_equal(Cx[live], Cy[live]) and np.array_equal(Fx[:k], Fy[:k])
                and np.array_equal(FTx[:, :k], FTy[:, :k])):
            return False
    return bool(np.array_equal(x.u[:, live], y.u[:, live]) and np.array_equal(x.roff[:, live], y.roff[:, live])
                and np.array_equal(x.v, y.v) and np.array_equal(x.FE, y.FE) and np.array_equal(x.uE, y.uE)
                and np.array_equal(x.value, y.value) and np.array_equal(x.c_mult[live], y.c_mult[live]))


def test_engine_growth_every_switch_combination(rng):
    """Class slots grown on demand from 1 slot (at least 5 doublings) give, for d_B and d_B+ and every combination
    of the ablation switches, the same values after every edge and the same flows, duals and slots as an engine
    whose slots never grow, a valid optimality certificate after every doubling, and the from-scratch optimum."""
    names = ("delta_rows", "saturated", "inplace", "early_stop")
    L, nt = 3, 2
    caps = []
    for onesided in (False, True):
        for combo in itertools.product([False, True], repeat=4):
            sw = dict(zip(names, combo))
            protos = [class_histogram(*random_graph(rng, 12, 40, nt, L, hub=True), L),
                      class_histogram(*staircase_stream(rng, 8, nt, L), L),
                      class_histogram(*random_graph(rng, 5, 8, nt, L), L)]
            bank = make_bank(protos, L)
            G = staircase_stream(rng, 40, nt, L)
            eng = StreamGED(bank, class_capacity=1, onesided=onesided, **sw)
            ref = StreamGED(bank, class_capacity=1 << 12, onesided=onesided, **sw)
            cap = eng._e.ccap
            for k in range(len(G[0])):
                e = tuple(a[k] for a in G)
                eng.add_edge(*e)
                ref.add_edge(*e)
                assert (eng.values_half() == ref.values_half()).all()
                if eng._e.ccap != cap:  # a doubling happened at this edge
                    assert eng._e.ccap in (2 * cap, 4 * cap)  # two new classes at one edge can double twice
                    cap = eng._e.ccap
                    assert (eng.check() == 0).all()
                    assert same_state(eng, ref)
                if k % 97 == 0:
                    H = class_histogram(*(a[: k + 1] for a in G), L)
                    assert eng.values_half().tolist() == [d_branch(H, p, onesided=onesided) for p in protos]
            assert ref._e.ccap == 1 << 12
            assert (eng.check() == 0).all() and same_state(eng, ref)
            H = class_histogram(*G, L)
            assert eng.values_half().tolist() == [d_branch(H, p, onesided=onesided) for p in protos]
            caps.append(cap)
    assert min(caps) >= 32


def test_engine_default_capacity_and_memory(rng):
    """The default engine starts with 16 class slots and grows them on demand; its cost and flow arrays hold
    sum_j (B_j + 1) columns (no padding) and 3 x 4 bytes per slot and column; a capacity below 1 is rejected."""
    import pytest

    L = 3
    protos = [class_histogram(*random_graph(rng, n, 3 * n, 2, L), L) for n in (3, 30)]
    bank = make_bank(protos, L)
    eng = StreamGED(bank)
    cols = sum(p.size + 1 for p in protos)
    mem = eng.memory()
    assert mem["class_capacity"] == 16 and mem["columns"] == cols < bank.m * mem["W"]
    assert mem["cost_flow_bytes"] == 12 * 16 * cols
    G = staircase_stream(rng, 30, 2, L)
    vals, _ = eng.add_edges(*G, record_at=np.arange(len(G[0]) + 1))
    ref = StreamGED(bank, class_capacity=1024)
    rvals, _ = ref.add_edges(*G, record_at=np.arange(len(G[0]) + 1))
    assert (vals == rvals).all() and same_state(eng, ref)
    mem = eng.memory()
    assert mem["class_capacity"] in (32, 64, 128) and mem["cost_flow_bytes"] == 12 * mem["class_capacity"] * cols
    with pytest.raises(ValueError):
        StreamGED(bank, class_capacity=0)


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
