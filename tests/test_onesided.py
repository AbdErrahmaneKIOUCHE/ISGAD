"""One-sided (containment) branch distance d_B+: incremental engine against the from-scratch reference, and its
claimed properties against a brute-force subgraph edit distance on tiny graphs."""

import itertools
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from conftest import random_graph
from isgad.branches import bp_matrix, class_histogram, cost_matrix, d_branch
from isgad.engine import StreamGED, make_bank

SWITCHES = ("delta_rows", "saturated", "inplace", "early_stop")


def rich_graph(rng, nv, ne, nt, L, hub=False):
    """random_graph with extra self-loops and parallel edges."""
    s, st, d, dt, et = (np.array(a) for a in random_graph(rng, nv, ne, nt, L, hub=hub))
    if ne:
        loops = rng.random(ne) < 0.15
        d[loops] = s[loops]
        dt[loops] = st[loops]
        par = rng.random(ne) < 0.25  # copy an earlier edge (parallel edge, same or other label)
        for k in np.flatnonzero(par):
            if k:
                i = int(rng.integers(0, k))
                s[k], st[k], d[k], dt[k] = s[i], st[i], d[i], dt[i]
                if rng.random() < 0.5:
                    et[k] = et[i]
    return s, st, d, dt, et


def prefix(G, k):
    return tuple(a[:k] for a in G)


def ged_one_edge(seen, x, y):
    """GED(G, G + e) in half units for e = (x, y): the edge plus its end vertices not yet in G (Prop. 5 (v))."""
    return 2 * (1 + int(x not in seen) + int(y != x and y not in seen))


def test_cost_matrix_onesided(rng):
    """c+ = 2 [t != t'] + sum (X - Y)^+ (in and out), deletion 2 + deg, insertion 0 (half units)."""
    for _ in range(30):
        L = int(rng.integers(1, 5))
        nt = int(rng.integers(1, L + 1))
        G = class_histogram(*rich_graph(rng, 6, 15, nt, L), L)
        H = class_histogram(*rich_graph(rng, 6, 15, nt, L), L)
        M = cost_matrix(G, H, onesided=True)
        Ms = cost_matrix(G, H)
        for a in range(G.size):
            for b in range(H.size):
                ref = (2 * int(G.vtype[a] != H.vtype[b]) + np.maximum(G.cin[a] - H.cin[b], 0).sum()
                       + np.maximum(G.cout[a] - H.cout[b], 0).sum())
                assert M[a, b] == ref <= Ms[a, b]
        assert (M[:G.size, H.size] == Ms[:G.size, H.size]).all()
        assert (M[G.size] == 0).all()


def test_engine_onesided_exact_after_every_edge(rng):
    """The engine with onesided=True equals the from-scratch d_B+ (POT; scipy on the vertex-level matrix) after every
    edge, for random combinations of the ablation switches, with a valid optimality certificate; every increment is
    in [0, GED(G, G + e)] (Prop. 5 (v))."""
    checked = 0
    for trial in range(40):
        L, m = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        nt = int(rng.integers(1, L + 1))
        protos = [class_histogram(*rich_graph(rng, int(rng.integers(1, 12)), int(rng.integers(1, 25)), nt, L,
                                              hub=rng.random() < 0.3), L) for _ in range(m)]
        sw = {k: bool(rng.random() < 0.5) for k in SWITCHES} if trial % 4 else {}
        eng = StreamGED(make_bank(protos, L), class_capacity=int(rng.integers(1, 6)), onesided=True, **sw)
        G = rich_graph(rng, int(rng.integers(1, 15)), int(rng.integers(1, 50)), nt, L, hub=rng.random() < 0.5)
        prev = np.zeros(m, dtype=np.int64)
        seen = set()
        for k in range(len(G[0])):
            e = tuple(a[k] for a in G)
            eng.add_edge(*e)
            assert (eng.check() == 0).all()
            H = class_histogram(*prefix(G, k + 1), L)
            got = eng.values_half()
            for j in range(m):
                ref = d_branch(H, protos[j], onesided=True)
                assert got[j] == ref
                assert ref <= d_branch(H, protos[j])
                if k % 7 == 0:
                    C, _, _ = bp_matrix(H, protos[j], onesided=True)
                    r, c = linear_sum_assignment(C)
                    assert C[r, c].sum() == ref
                checked += 1
            assert (got >= prev).all() and (got - prev <= ged_one_edge(seen, e[0], e[2])).all()
            seen.update((int(e[0]), int(e[2])))
            prev = got
    assert checked > 500


def test_engine_both_costs_same_stream(rng):
    """d_B+ <= d_B and 0 <= increment <= GED(G, G + e) after every edge on larger graphs with hubs (two engines fed
    with the same stream)."""
    for _ in range(10):
        L, m, nt = 4, 3, 3
        protos = [class_histogram(*rich_graph(rng, 30, 120, nt, L, hub=True), L) for _ in range(m)]
        bank = make_bank(protos, L)
        e_sym, e_one = StreamGED(bank), StreamGED(bank, onesided=True)
        G = rich_graph(rng, 40, 200, nt, L, hub=True)
        prev = np.zeros(m, dtype=np.int64)
        seen = set()
        for k in range(len(G[0])):
            e = tuple(a[k] for a in G)
            e_sym.add_edge(*e)
            e_one.add_edge(*e)
            v = e_one.values_half()
            assert (v <= e_sym.values_half()).all() and (v >= prev).all()
            assert (v - prev <= ged_one_edge(seen, e[0], e[2])).all()
            seen.update((int(e[0]), int(e[2])))
            prev = v
        H = class_histogram(*G, L)
        assert [d_branch(H, p, onesided=True) for p in protos] == prev.tolist()
        assert (e_one.check() == 0).all()


# ------------------------------------------------------------------------------- brute-force SED --
def _parse(E):
    s, st, d, dt, et = E
    verts = sorted(set(np.asarray(s).tolist()) | set(np.asarray(d).tolist()))
    idx = {v: i for i, v in enumerate(verts)}
    t = [0] * len(verts)
    M = {}
    for a, ta, b, tb, lab in zip(s, st, d, dt, et):
        t[idx[a]], t[idx[b]] = int(ta), int(tb)
        M.setdefault((idx[a], idx[b]), Counter())[int(lab)] += 1
    return len(verts), t, M


def exact_sed(G, P):
    """Subgraph edit distance (edit operations): minimal number of unit-cost edits on G only (vertex and edge
    deletions and relabelings) after which G is isomorphic to a (not necessarily induced) subgraph of P.

    Enumerates the injective partial maps phi: V_G -> V_P (unmapped vertices are deleted with their edges). For a
    pair (u, w) of mapped vertices, the X edges of G on (u, w) must become a sub-multiset of the Y edges of P on
    (phi(u), phi(w)): an edge kept with its label is free, every other edge needs one edit (relabeling if P has room
    on the pair, deletion otherwise), so the pair costs |X| - sum_l min(X(l), Y(l))."""
    n, tG, MG = _parse(G)
    m, tP, MP = _parse(P)
    best = None
    for k in range(min(n, m) + 1):
        for S in itertools.combinations(range(n), k):
            for img in itertools.permutations(range(m), k):
                phi = dict(zip(S, img))
                cost = (n - k) + sum(int(tG[u] != tP[phi[u]]) for u in S)
                for (u, w), X in MG.items():
                    if u in phi and w in phi:
                        Y = MP.get((phi[u], phi[w]), Counter())
                        cost += sum(max(x - Y[lab], 0) for lab, x in X.items())
                    else:
                        cost += sum(X.values())
                if best is None or cost < best:
                    best = cost
    return best


def random_subgraph(rng, P, keep=0.6):
    """Random edge subset of P in random order, vertex ids renamed (a subgraph of P)."""
    s, st, d, dt, et = (np.asarray(a) for a in P)
    sel = np.flatnonzero(rng.random(s.size) < keep)
    sel = rng.permutation(sel)
    ids = np.unique(np.concatenate([s, d]))
    ren = dict(zip(ids.tolist(), (rng.permutation(ids.size) + 100).tolist()))
    rs = np.array([ren[x] for x in s[sel].tolist()], dtype=np.int64)
    rd = np.array([ren[x] for x in d[sel].tolist()], dtype=np.int64)
    return rs, st[sel], rd, dt[sel], et[sel]


def perturbed_subgraph(rng, P, L, nt):
    """A subgraph of P with a few random edits (relabeled edges, retyped vertex, extra edges)."""
    s, st, d, dt, et = (np.array(a) for a in random_subgraph(rng, P, keep=0.7))
    if s.size == 0:
        return random_graph(rng, 2, 2, nt, L)
    if rng.random() < 0.5:
        k = int(rng.integers(0, s.size))
        et[k] = (et[k] + 1) % L
    if rng.random() < 0.3:  # retype one vertex consistently
        x = int(s[0])
        tx = (int(st[0]) + 1) % nt
        st[s == x] = tx
        dt[d == x] = tx
    if rng.random() < 0.4:
        k = int(rng.integers(0, s.size))
        s = np.append(s, s[k])
        st = np.append(st, st[k])
        d = np.append(d, s[-1] if rng.random() < 0.3 else d[k])
        dt = np.append(dt, st[k] if d[-1] == s[-1] else dt[k])
        et = np.append(et, rng.integers(0, L))
    return s, st, d, dt, et


def test_brute_force_sed_sanity(rng):
    """SED = 0 on subgraphs (renamed vertices), SED(G, G) = 0 and SED <= |V_G| + |E_G|."""
    for _ in range(60):
        L, nt = 2, 2
        P = rich_graph(rng, int(rng.integers(1, 5)), int(rng.integers(1, 7)), nt, L)
        assert exact_sed(P, P) == 0
        S = random_subgraph(rng, P)
        if len(S[0]):
            assert exact_sed(S, P) == 0
        G = rich_graph(rng, int(rng.integers(1, 5)), int(rng.integers(1, 7)), nt, L)
        n, _, _ = _parse(G)
        assert exact_sed(G, P) <= n + len(G[0])


def test_onesided_lower_bound_of_sed(rng):
    """d_B+ <= SED (Prop. 5 (i)), d_B+ <= d_B (ii) and SED = 0 => d_B+ = 0 (iv) on tiny graphs (<= 4 vertices,
    <= 6 edges, 2 vertex types, 2 edge labels); every pair is checked."""
    L, nt = 2, 2
    stats = Counter()
    for trial in range(400):
        P = rich_graph(rng, int(rng.integers(1, 5)), int(rng.integers(1, 7)), nt, L, hub=rng.random() < 0.3)
        if trial % 2:
            G = rich_graph(rng, int(rng.integers(1, 5)), int(rng.integers(1, 7)), nt, L, hub=rng.random() < 0.3)
        else:
            G = perturbed_subgraph(rng, P, L, nt)
        if _parse(G)[0] > 4 or len(G[0]) > 6:
            continue
        HG, HP = class_histogram(*G, L), class_histogram(*P, L)
        dp = d_branch(HG, HP, onesided=True)
        sed = exact_sed(G, P)
        assert dp <= 2 * sed
        assert dp <= d_branch(HG, HP)
        assert sed > 0 or dp == 0
        stats["pairs"] += 1
        stats["tight"] += int(dp == 2 * sed)
        stats["zero"] += int(sed == 0)
    assert stats["pairs"] > 300 and stats["zero"] > 20 and stats["tight"] > 100


def test_onesided_zero_on_subgraphs_and_prefixes(rng):
    """d_B+(G, P) = 0 after every edge when G is streamed as a prefix of P or as a random subgraph of P."""
    for _ in range(20):
        L = int(rng.integers(1, 5))
        nt = int(rng.integers(1, L + 1))
        P = rich_graph(rng, int(rng.integers(1, 30)), int(rng.integers(1, 120)), nt, L, hub=rng.random() < 0.5)
        other = rich_graph(rng, 10, 40, nt, L)
        bank = make_bank([class_histogram(*other, L), class_histogram(*P, L)], L)
        for G in (P, random_subgraph(rng, P)):
            eng = StreamGED(bank, onesided=True, class_capacity=2)
            for k in range(len(G[0])):
                eng.add_edge(*(a[k] for a in G))
                assert eng.values_half()[1] == 0
            assert (eng.check() == 0).all()


def test_onesided_monotone_under_subgraphs(rng):
    """G subgraph of G' => d_B+(G, P) <= d_B+(G', P) (random edge subsets, from scratch)."""
    for _ in range(150):
        L = int(rng.integers(1, 4))
        nt = int(rng.integers(1, L + 1))
        P = class_histogram(*rich_graph(rng, int(rng.integers(1, 10)), int(rng.integers(1, 30)), nt, L), L)
        G2 = rich_graph(rng, int(rng.integers(1, 10)), int(rng.integers(1, 30)), nt, L, hub=rng.random() < 0.5)
        G1 = random_subgraph(rng, G2)
        if len(G1[0]) == 0:
            continue
        assert (d_branch(class_histogram(*G1, L), P, onesided=True)
                <= d_branch(class_histogram(*G2, L), P, onesided=True))


def test_onesided_growth_zero_on_subgraphs_and_exact(rng):
    """d_B+ with class slots grown from 1 slot (at least 4 doublings), every combination of the ablation switches:
    0 after every edge when G is a subgraph of a prototype with many branch classes (a staircase: vertex 0 sends i
    edges to vertex i), the same values, flows and duals as an engine whose slots never grow, and the from-scratch
    d_B+ against a second prototype after every doubling."""
    from test_engine import same_state, staircase_stream

    L, nt = 3, 2
    caps = []
    for combo in itertools.product([False, True], repeat=4):
        sw = dict(zip(SWITCHES, combo))
        P = staircase_stream(rng, 30, nt, L)
        Q = class_histogram(*rich_graph(rng, 10, 30, nt, L, hub=True), L)
        bank = make_bank([class_histogram(*P, L), Q], L)
        G = random_subgraph(rng, P, keep=0.8)
        eng = StreamGED(bank, onesided=True, class_capacity=1, **sw)
        ref = StreamGED(bank, onesided=True, class_capacity=1 << 10, **sw)
        cap = eng._e.ccap
        for k in range(len(G[0])):
            e = tuple(a[k] for a in G)
            eng.add_edge(*e)
            ref.add_edge(*e)
            got = eng.values_half()
            assert got[0] == 0 and (got == ref.values_half()).all()
            if eng._e.ccap != cap:
                cap = eng._e.ccap
                assert (eng.check() == 0).all() and same_state(eng, ref)
                assert got[1] == d_branch(class_histogram(*prefix(G, k + 1), L), Q, onesided=True)
        assert (eng.check() == 0).all() and same_state(eng, ref)
        caps.append(cap)
    assert min(caps) >= 16
