"""Randomised and exhaustive checks of every statement of the theory of the ISGAD algorithm paper.

Each check family draws its own random instances (small directed, vertex- and edge-labelled multigraphs with
self-loops, parallel edges and isolated vertices) and counts how many instances satisfied each statement; any
violation is recorded with the instance. Exact GED / SED are computed by exhaustive enumeration of the vertex maps
(``isgad.exact``), by the MILP of ``isgad.exact`` on larger graphs, and, on tiny graphs, by an independent
breadth-first search over edit operations that does not use the vertex-map characterisation.

    PYTHONPATH=src python scripts/check_theory.py --workers 4 --scale 4 --out results/theory_checks/checks.json

(about 5 minutes on 4 cores; the counts reported in the paper come from this command).

Values are in half units (2 x edit operations) unless stated otherwise.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.bounds import BOUNDS, relaxations  # noqa: E402
from isgad.branches import BranchClasses, class_histogram, cost_matrix, d_branch  # noqa: E402
from isgad.exact import (SmallGraph, branch_assignment, ged_brute_force, ged_milp, induced_cost,  # noqa: E402
                         num_partial_injections, perturb, random_graph, random_subgraph, sed_brute_force, sed_milp)

PROVEN = {("SIZE", "LMF"), ("LMF", "MLB"), ("SIZE", "MLB"), ("SIZE", "DLB")}


# ----------------------------------------------------------------------------------------------- helpers --
class Tally:
    def __init__(self):
        self.ok = Counter()
        self.bad = Counter()
        self.examples = defaultdict(list)
        self.info = Counter()

    def check(self, name, cond, example=None):
        if cond:
            self.ok[name] += 1
        else:
            self.bad[name] += 1
            if len(self.examples[name]) < 3:
                self.examples[name].append(example)

    def merge(self, other):
        self.ok.update(other.ok)
        self.bad.update(other.bad)
        self.info.update(other.info)
        for k, v in other.examples.items():
            self.examples[k].extend(v[: 3 - len(self.examples[k])])

    def as_dict(self):
        names = sorted(set(self.ok) | set(self.bad))
        return {"checks": {n: {"ok": int(self.ok[n]), "violations": int(self.bad[n])} for n in names},
                "info": {k: int(v) for k, v in sorted(self.info.items())},
                "violation_examples": {k: v for k, v in self.examples.items() if v}}


def g2s(G: SmallGraph):
    """Compact JSON description of a small graph."""
    u, w, lab = np.nonzero(G.adj)
    return {"vtype": G.vtype.tolist(), "edges": [[int(a), int(b), int(c), int(G.adj[a, b, c])]
                                                  for a, b, c in zip(u, w, lab)]}


def dB(G: SmallGraph, H: SmallGraph, onesided=False) -> int:
    return d_branch(G.classes(), H.classes(), onesided=onesided)


def rand_small(rng, max_n, dens=3.0, hub=False, min_n=0):
    L, nt = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    n = int(rng.integers(min_n, max_n + 1))
    m = int(rng.integers(0, int(dens * max(n, 1)) + 1))
    G = random_graph(rng, n, m, nt, L)
    if hub and n:
        extra = int(rng.integers(1, 6))
        for _ in range(extra):
            G.adj[0, int(rng.integers(n)), int(rng.integers(L))] += 1
    return G, nt, L


def rand_graph_like(rng, n, nt, L, dens=3.0):
    m = int(rng.integers(0, int(dens * max(n, 1)) + 1))
    return random_graph(rng, n, m, nt, L)


def ged_exact(G, H, time_limit=120.0):
    if num_partial_injections(G.n, H.n) <= 400_000:
        return ged_brute_force(G, H)[0], "bf"
    r = ged_milp(G, H, time_limit=time_limit)
    return (r.value if r.optimal else None), "milp"


def sed_exact(G, P, time_limit=120.0):
    if num_partial_injections(G.n, P.n) <= 400_000:
        return sed_brute_force(G, P)[0], "bf"
    r = sed_milp(G, P, time_limit=time_limit)
    return (r.value if r.optimal else None), "milp"


# -------------------------------------------------------------- A: lower bounds, class problem, d_B+ <= d_B --
def check_lower_bounds(seed, n_pairs, max_n, min_n=0, dens=3.0):
    """Lemma 1 (d_B <= GED), Prop. 5 (i), (ii) (d_B+ <= SED, d_B+ <= d_B), Lemma 2 (class problem = vertex-level
    Riesen-Bunke assignment, for d_B and d_B+), and the upper bound of the induced edit path."""
    rng = np.random.default_rng([seed, 1])
    t = Tally()
    for i in range(n_pairs):
        fam = i % 4
        if fam == 0:  # independent random graphs
            G, nt, L = rand_small(rng, max_n, dens=dens, hub=rng.random() < 0.3, min_n=min_n)
            H = rand_graph_like(rng, int(rng.integers(min_n, max_n + 1)), nt, L, dens=dens)
        elif fam == 1:  # perturbed copy
            G, nt, L = rand_small(rng, max_n, dens=dens, min_n=min_n)
            H = perturb(rng, G, int(rng.integers(1, 7)), nt)
            if H.n > max_n + 1:
                H = H.induced(np.arange(max_n + 1))
        elif fam == 2:  # contained: a perturbed random subgraph of H
            H, nt, L = rand_small(rng, max_n, dens=dens, hub=rng.random() < 0.3, min_n=min_n)
            if H.n == 0:
                continue
            S = random_subgraph(rng, H, int(rng.integers(1, H.n + 1)), float(rng.choice([0.5, 1.0])))
            G = perturb(rng, S, int(rng.integers(0, 4)), nt) if rng.random() < 0.7 else S
            if G.n > max_n + 1:
                G = G.induced(np.arange(max_n + 1))
        else:  # isomorphic copy, possibly with an isolated vertex added
            G, nt, L = rand_small(rng, max_n, dens=dens, min_n=min_n)
            H = G.permuted(rng.permutation(G.n))
        t.info[f"family_{fam}"] += 1
        d = dB(G, H)
        dp = dB(G, H, onesided=True)
        lsap, mp = branch_assignment(G, H)
        lsap_p, _ = branch_assignment(G, H, onesided=True)
        t.check("lemma2_class_equals_vertex_assignment_dB", d == lsap, (g2s(G), g2s(H), d, lsap))
        t.check("lemma2_class_equals_vertex_assignment_dBplus", dp == lsap_p, (g2s(G), g2s(H), dp, lsap_p))
        ged, how = ged_exact(G, H)
        t.info[f"ged_{how}"] += 1
        if ged is None:
            t.info["ged_unsolved"] += 1
        else:
            t.check("lemma1_dB_le_GED", d <= ged, (g2s(G), g2s(H), d, ged))
            t.check("induced_path_ge_GED", induced_cost(G, H, mp) >= ged)
            t.info["dB_eq_GED"] += int(d == ged)
            t.check("symmetry_GED", ged == ged_exact(H, G)[0] if num_partial_injections(H.n, G.n) <= 400_000
                    else True)
        sed, how = sed_exact(G, H)
        t.info[f"sed_{how}"] += 1
        if sed is None:
            t.info["sed_unsolved"] += 1
        else:
            t.check("prop5i_dBplus_le_SED", dp <= sed, (g2s(G), g2s(H), dp, sed))
            t.info["dBplus_eq_SED"] += int(dp == sed)
            if ged is not None:
                t.check("SED_le_GED", sed <= ged)
        t.check("prop5ii_dBplus_le_dB", dp <= d, (g2s(G), g2s(H), dp, d))
        if fam == 3:
            t.check("dB_zero_on_isomorphic", d == 0 and dp == 0)
    return t


# ----------------------------------------------------- B: independent BFS over edit operations (tiny graphs) --
def _canon(vt, adj):
    n = len(vt)
    best = None
    for p in itertools.permutations(range(n)):
        key = (tuple(vt[i] for i in p), adj[np.ix_(p, p)].tobytes() if n else b"")
        if best is None or key < best:
            best = key
    return best


def _neighbours(vt, adj, T, L, nmax, emax, insertions=True):
    n = len(vt)
    ne = int(adj.sum())
    if insertions and n < nmax:  # insert an isolated vertex
        for t in range(T):
            a = np.zeros((n + 1, n + 1, L), dtype=np.int64)
            a[:n, :n] = adj
            yield vt + (t,), a
    for i in range(n):
        if adj[i, :].sum() + adj[:, i].sum() == 0:  # delete an isolated vertex
            keep = [k for k in range(n) if k != i]
            yield tuple(vt[k] for k in keep), adj[np.ix_(keep, keep)].copy()
        for t in range(T):  # change the type of a vertex
            if t != vt[i]:
                yield vt[:i] + (t,) + vt[i + 1:], adj
    for i in range(n):
        for j in range(n):
            for lab in range(L):
                if insertions and ne < emax:
                    a = adj.copy()
                    a[i, j, lab] += 1
                    yield vt, a
                if adj[i, j, lab]:
                    a = adj.copy()
                    a[i, j, lab] -= 1
                    yield vt, a
                    for l2 in range(L):
                        if l2 != lab:
                            b = a.copy()
                            b[i, j, l2] += 1
                            yield vt, b


def bfs_ged(G: SmallGraph, H: SmallGraph, T: int):
    """GED by breadth-first search over graphs up to isomorphism, with at most max(|V_G|, |V_H|) vertices and
    max(|E_G|, |E_H|) edges (an optimal edit path can be reordered as edge deletions, vertex deletions,
    relabellings, vertex insertions, edge insertions, which stays within these bounds). Edit operations, not
    vertex maps: independent of the characterisation used by the brute force."""
    L = G.L
    nmax, emax = max(G.n, H.n), max(G.num_edges, H.num_edges)
    target = _canon(tuple(H.vtype.tolist()), H.adj)
    start = (tuple(G.vtype.tolist()), G.adj.copy())
    seen = {_canon(*start)}
    frontier = [start]
    d = 0
    if _canon(*start) == target:
        return 0
    while frontier:
        d += 1
        nxt = []
        for vt, adj in frontier:
            for vt2, a2 in _neighbours(vt, adj, T, L, nmax, emax):
                k = _canon(vt2, a2)
                if k == target:
                    return 2 * d
                if k not in seen:
                    seen.add(k)
                    nxt.append((vt2, a2))
        frontier = nxt
    raise RuntimeError("target not reachable")


def _embeds(vt, adj, P: SmallGraph):
    n = len(vt)
    for img in itertools.permutations(range(P.n), n):
        if all(vt[i] == P.vtype[img[i]] for i in range(n)) and \
                (adj <= P.adj[np.ix_(img, img)]).all():
            return True
    return False


def bfs_sed(G: SmallGraph, P: SmallGraph, T: int):
    """SED by breadth-first search over the graphs reachable from G by deletions and relabellings, until one embeds
    in P (by definition, not through vertex maps of the costs)."""
    L = G.L
    start = (tuple(G.vtype.tolist()), G.adj.copy())
    if _embeds(*start, P):
        return 0
    seen = {_canon(*start)}
    frontier = [start]
    d = 0
    while frontier:
        d += 1
        nxt = []
        for vt, adj in frontier:
            for vt2, a2 in _neighbours(vt, adj, T, L, 0, 0, insertions=False):
                k = _canon(vt2, a2)
                if k in seen:
                    continue
                seen.add(k)
                if _embeds(vt2, a2, P):
                    return 2 * d
                nxt.append((vt2, a2))
        frontier = nxt
    raise RuntimeError("no embedding reachable")


def check_bfs(seed, n_pairs):
    rng = np.random.default_rng([seed, 2])
    t = Tally()
    for _ in range(n_pairs):
        L, T = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        G = random_graph(rng, int(rng.integers(0, 4)), int(rng.integers(0, 4)), T, L)
        H = random_graph(rng, int(rng.integers(0, 4)), int(rng.integers(0, 4)), T, L)
        g_bfs = bfs_ged(G, H, T)
        g_bf = ged_brute_force(G, H)[0]
        t.check("bfs_GED_equals_vertex_map_GED", g_bfs == g_bf, (g2s(G), g2s(H), g_bfs, g_bf))
        t.check("lemma1_dB_le_bfsGED", dB(G, H) <= g_bfs)
        s_bfs = bfs_sed(G, H, T)
        s_bf = sed_brute_force(G, H)[0]
        t.check("bfs_SED_equals_vertex_map_SED", s_bfs == s_bf, (g2s(G), g2s(H), s_bfs, s_bf))
        t.check("prop5i_dBplus_le_bfsSED", dB(G, H, onesided=True) <= s_bfs)
        # SED(G, P) = min over subgraphs S of P of GED(G, S) is not enumerated; SED <= GED is
        t.check("SED_le_GED_bfs", s_bfs <= g_bfs)
    return t


# ----------------------------------------------------------- C: Prop. 1 (Gamma, l1 embedding, W1, metric) --
def gamma(X, Y):
    return max(sum(X), sum(Y)) - sum(min(a, b) for a, b in zip(X, Y))


def gamma_plus(X, Y):
    return sum(max(a - b, 0) for a, b in zip(X, Y))


def cost(x, y, onesided=False):
    """Branch cost in edit operations (Fraction); x, y = (type, I, O) or None for epsilon."""
    if x is None and y is None:
        return Fraction(0)
    if y is None:
        return 1 + Fraction(sum(x[1]) + sum(x[2]), 2)
    if x is None:
        return Fraction(0) if onesided else 1 + Fraction(sum(y[1]) + sum(y[2]), 2)
    g = gamma_plus if onesided else gamma
    return int(x[0] != y[0]) + Fraction(g(x[1], y[1]) + g(x[2], y[2]), 2)


def phi(x, T, L):
    """l1 embedding of Prop. 1 (ii), multiplied by 4 (integers)."""
    v = np.zeros(T + 1 + 2 * L + 2, dtype=np.int64)
    if x is None:
        v[T] = 2
        return v
    v[x[0]] = 2
    v[T + 1:T + 1 + L] = x[1]
    v[T + 1 + L] = sum(x[1])
    v[T + 2 + L:T + 2 + 2 * L] = x[2]
    v[T + 2 + 2 * L] = sum(x[2])
    return v


def rand_branch(rng, T, L, k=4):
    return (int(rng.integers(T)), tuple(int(a) for a in rng.integers(0, k, L)),
            tuple(int(a) for a in rng.integers(0, k, L)))


def check_prop1(seed, n_pairs, max_n):
    import ot

    rng = np.random.default_rng([seed, 3])
    t = Tally()
    # (i), (ii) on random multisets / branches, epsilon included
    for _ in range(20 * n_pairs):
        L = int(rng.integers(1, 5))
        T = int(rng.integers(1, 4))
        X = tuple(int(a) for a in rng.integers(0, 5, L))
        Y = tuple(int(a) for a in rng.integers(0, 5, L))
        t.check("prop1i_gamma_formula",
                2 * gamma(X, Y) == sum(abs(a - b) for a, b in zip(X, Y)) + abs(sum(X) - sum(Y)))
        t.check("gamma_plus_le_gamma", gamma_plus(X, Y) <= gamma(X, Y))
        x = rand_branch(rng, T, L) if rng.random() < 0.9 else None
        y = rand_branch(rng, T, L) if rng.random() < 0.9 else None
        z = rand_branch(rng, T, L) if rng.random() < 0.9 else None
        t.check("prop1ii_l1_embedding", 4 * cost(x, y) == int(np.abs(phi(x, T, L) - phi(y, T, L)).sum()))
        t.check("cost_triangle", cost(x, z) <= cost(x, y) + cost(y, z))
        # mixed triangle inequality used for the Lipschitz property of d_B+: c+(x, z) <= c(x, y) + c+(y, z)
        t.check("mixed_triangle_cplus", cost(x, z, True) <= cost(x, y) + cost(y, z, True), (x, y, z))
    # (iii) d_B = W_c between the completed histograms, computed with POT on the embedded points
    for _ in range(n_pairs):
        G, nt, L = rand_small(rng, max_n)
        H = rand_graph_like(rng, int(rng.integers(0, max_n + 1)), nt, L)
        K = rand_graph_like(rng, int(rng.integers(0, max_n + 1)), nt, L)
        pts, a, b = [], [], []
        for gr, side in ((G, 0), (H, 1)):
            vt, cin, cout = gr.branches()
            for i in range(gr.n):
                pts.append(phi((int(vt[i]), tuple(cin[i]), tuple(cout[i])), nt, L))
                a.append(1.0 if side == 0 else 0.0)
                b.append(1.0 if side == 1 else 0.0)
        pts.append(phi(None, nt, L))
        a.append(float(H.n))
        b.append(float(G.n))
        d = dB(G, H)
        if sum(a) > 0:
            P = np.array(pts, dtype=np.float64) / 4.0
            M = ot.dist(P, P, metric="cityblock")
            w = ot.emd2(np.array(a), np.array(b), M)
            t.check("prop1iii_dB_equals_W1", abs(2 * w - d) < 1e-7, (g2s(G), g2s(H), w, d))
        # (iv) pseudometric
        dHG, dGK, dHK = dB(H, G), dB(G, K), dB(H, K)
        t.check("prop1iv_symmetry", d == dHG)
        t.check("prop1iv_triangle", dGK <= d + dHK)
        t.check("prop1iv_zero_on_self", dB(G, G) == 0)
        same = _same_hist(G, H)
        t.check("prop1iv_zero_iff_same_histogram", (d == 0) == same, (g2s(G), g2s(H), d))
        t.info["prop1iv_pairs_with_same_histogram"] += int(same)
    # zero distance between non-isomorphic graphs with the same branch histogram (rewiring)
    return t


def _same_hist(G, H):
    def hist(gr):
        vt, cin, cout = gr.branches()
        return Counter((int(vt[i]), tuple(cin[i]), tuple(cout[i])) for i in range(gr.n))
    return hist(G) == hist(H)


# ------------------------------------------------------------------- D: Lipschitz certificates (d_B, d_B+) --
def check_lipschitz(seed, n_triples, max_n):
    rng = np.random.default_rng([seed, 4])
    t = Tally()
    for i in range(n_triples):
        G, nt, L = rand_small(rng, max_n, hub=rng.random() < 0.3)
        if i % 2 == 0:
            G2 = perturb(rng, G, int(rng.integers(1, 6)), nt)
            if G2.n > max_n + 1:
                G2 = G2.induced(np.arange(max_n + 1))
        else:
            G2 = rand_graph_like(rng, int(rng.integers(0, max_n + 1)), nt, L)
        P = rand_graph_like(rng, int(rng.integers(0, 9)), nt, L, dens=4.0)
        dgg = dB(G, G2)
        ged, _ = ged_exact(G, G2)
        for onesided in (False, True):
            a, b = dB(G, P, onesided), dB(G2, P, onesided)
            name = "prop5vi_dBplus_lipschitz_in_dB" if onesided else "prop1v_dB_lipschitz_in_dB"
            t.check(name, abs(a - b) <= dgg, (g2s(G), g2s(G2), g2s(P), a, b, dgg))
            if ged is not None:
                name = "prop5vi_dBplus_lipschitz_in_GED" if onesided else "prop1v_dB_lipschitz_in_GED"
                t.check(name, abs(a - b) <= ged)
        if ged is not None:
            t.check("lemma1_dB_le_GED_lipschitz_pairs", dgg <= ged)
    return t


# -------------------------------------------------------------------------- E: relaxations, Prop. 2, Prop. 3 --
def classes_from_edges(edges, L):
    a = np.array(edges, dtype=np.int64).reshape(-1, 5).T
    return class_histogram(a[0], a[1], a[2], a[3], a[4], L)


EXAMPLES = {
    # edges (src, src type, dst, dst type, edge type); one vertex type 0, edge types a = 0, b = 1
    "E1": ([(0, 0, 1, 0, 0)], [(0, 0, 1, 0, 1)], dict(SIZE=0, LMF=2, CPT=2, DLB=0, MLB=2, dB2=2)),
    "E2": ([(0, 0, 0, 0, 0)], [(0, 0, 1, 0, 0)], dict(SIZE=2, LMF=2, CPT=3, DLB=2, MLB=2, dB2=4)),
    "E3": ([(0, 0, 1, 0, 0), (1, 0, 0, 0, 1)], [(0, 0, 1, 0, 1), (1, 0, 1, 0, 0)],
           dict(SIZE=0, LMF=0, CPT=2, DLB=2, MLB=1, dB2=2)),
    "E4": ([(0, 0, 1, 0, 0), (1, 0, 2, 0, 0)], [(0, 0, 1, 0, 0)], dict(SIZE=4, LMF=4, CPT=2, DLB=4, MLB=4, dB2=4)),
}


def check_relaxations(seed, n_pairs, max_n):
    rng = np.random.default_rng([seed, 5])
    t = Tally()
    refuted = Counter()
    for _ in range(n_pairs):
        G, nt, L = rand_small(rng, max_n, hub=rng.random() < 0.3)
        if rng.random() < 0.5:
            H = perturb(rng, G, int(rng.integers(1, 5)), nt)
        else:
            H = rand_graph_like(rng, int(rng.integers(0, max_n + 1)), nt, L)
        GC, HC = G.classes(), H.classes()
        d = d_branch(GC, HC)
        r = relaxations(GC, HC)
        t.check("prop3_symmetric", r == relaxations(HC, GC))
        for k in BOUNDS:
            t.check(f"prop3i_{k}_le_2dB", isinstance(r[k], int) and 0 <= r[k] <= d, (g2s(G), g2s(H), r, d))
        for x, y in itertools.permutations(BOUNDS, 2):
            if (x, y) in PROVEN:
                t.check(f"prop3ii_{x}_le_{y}", r[x] <= r[y], (g2s(G), g2s(H), r))
            elif r[x] > r[y]:
                refuted[f"{x}_le_{y}"] += 1
    for x, y in itertools.permutations(BOUNDS, 2):
        if (x, y) not in PROVEN:
            t.info[f"prop3iii_random_counterexamples_{x}_le_{y}"] += refuted[f"{x}_le_{y}"]
    return t


def check_examples():
    t = Tally()
    out = {}
    for name, (eg, eh, want) in EXAMPLES.items():
        G, H = classes_from_edges(eg, 2), classes_from_edges(eh, 2)
        r = relaxations(G, H)
        r["dB2"] = d_branch(G, H)
        out[name] = r
        t.check(f"prop3iii_{name}_table", r == want, (r, want))
        Gs = SmallGraph.from_edges(*np.array(eg).T, 2)
        Hs = SmallGraph.from_edges(*np.array(eh).T, 2)
        out[name]["GED2"] = ged_brute_force(Gs, Hs)[0]
    # every non-proven ordered pair is refuted by one of E1-E4
    for x, y in itertools.permutations(BOUNDS, 2):
        if (x, y) in PROVEN:
            continue
        hit = [n for n, r in out.items() if r[x] > r[y]]
        t.check(f"prop3iii_refuted_{x}_le_{y}", bool(hit))
        t.info[f"prop3iii_{x}_le_{y}_refuted_by_{'_'.join(hit)}"] += 1
    # Prop. 2: four-point condition violated
    br = [(0, (0, 0), (0, 0)), (0, (0, 0), (0, 2)), (0, (0, 0), (0, 1)), (0, (0, 0), (2, 0))]
    c = [[cost(x, y) for y in br] for x in br]
    sums = sorted([c[0][1] + c[2][3], c[0][2] + c[1][3], c[0][3] + c[1][2]])
    t.check("prop2_four_point_violated", sums[2] > sums[1], [str(s) for s in sums])
    t.check("prop2_values", [c[0][1], c[0][2], c[0][3], c[1][2], c[1][3], c[2][3]]
            == [1, Fraction(1, 2), 1, Fraction(1, 2), 1, 1])
    t.info["prop2_pair_sums_x4"] = int(4 * sums[2]) * 100 + int(4 * sums[1]) * 10 + int(4 * sums[0])
    return t, out


# ------------------------------------------------------------- F: d_B+ monotonicity, embeddings, one edge --
def check_onesided(seed, n_cases, max_n):
    rng = np.random.default_rng([seed, 6])
    t = Tally()
    for _ in range(n_cases):
        P, nt, L = rand_small(rng, max_n + 2, dens=4.0, hub=rng.random() < 0.3)
        G = rand_graph_like(rng, int(rng.integers(0, max_n + 1)), nt, L)
        # supergraph G' of G: extra vertices and edges
        k = int(rng.integers(0, 3))
        n2 = G.n + k
        adj = np.zeros((n2, n2, L), dtype=np.int64)
        adj[:G.n, :G.n] = G.adj
        for _ in range(int(rng.integers(0, 8))):
            if n2:
                adj[int(rng.integers(n2)), int(rng.integers(n2)), int(rng.integers(L))] += 1
        G2 = SmallGraph(np.concatenate([G.vtype, rng.integers(0, nt, k)]), adj)
        t.check("prop5iii_monotone_supergraph", dB(G, P, True) <= dB(G2, P, True), (g2s(G), g2s(G2), g2s(P)))
        # embedded graph: random subgraph of P, vertices shuffled
        if P.n:
            S = random_subgraph(rng, P, int(rng.integers(1, P.n + 1)), float(rng.choice([0.3, 0.7, 1.0])))
            t.check("prop5iv_zero_on_subgraph", dB(S, P, True) == 0, (g2s(S), g2s(P)))
    return t


def stream_edges(rng, nv, ne, nt, L, hub=False, loops=0.15, parallel=0.25):
    src = rng.integers(0, nv, ne)
    dst = rng.integers(0, nv, ne)
    if hub:
        src[: ne // 2] = 0
    lp = rng.random(ne) < loops
    dst[lp] = src[lp]
    et = rng.integers(0, L, ne)
    for k in np.flatnonzero(rng.random(ne) < parallel):
        if k:
            i = int(rng.integers(0, k))
            src[k], dst[k] = src[i], dst[i]
            if rng.random() < 0.5:
                et[k] = et[i]
    vt = rng.integers(0, nt, nv)
    return src, vt[src], dst, vt[dst], et


# ---------------------------------------------------------------------- G: Lemma 3b (delta rows, saturation) --
def check_lemma3b(seed, n_cases):
    rng = np.random.default_rng([seed, 7])
    t = Tally()
    # exhaustive over small multisets of 2 labels
    rng_ms = [(a, b) for a in range(4) for b in range(4)]
    for X in rng_ms:
        for Y in rng_ms:
            for lab in range(2):
                X1 = list(X)
                X1[lab] += 1
                dl = gamma(X1, Y) - gamma(X, Y)
                t.check("lemma3b_delta_formula_exhaustive", dl == int(sum(X) >= sum(Y)) - int(X[lab] < Y[lab]))
                dp = gamma_plus(X1, Y) - gamma_plus(X, Y)
                t.check("lemma3b_delta_plus_formula_exhaustive", dp == int(X[lab] >= Y[lab]))
                # reverse direction (edge deletion), when X[lab] > 0
                if X[lab] > 0:
                    X0 = list(X)
                    X0[lab] -= 1
                    dr = gamma(X0, Y) - gamma(X, Y)
                    t.check("remark_deletion_delta_formula",
                            dr == -int(sum(X) > sum(Y)) + int(X[lab] <= Y[lab]) and dr in (-1, 0, 1))
                    drp = gamma_plus(X0, Y) - gamma_plus(X, Y)
                    t.check("remark_deletion_delta_plus_formula", drp == -int(X[lab] > Y[lab]))
    # saturated iff, on random prototype class sets (half units, full rows with epsilon)
    for _ in range(n_cases):
        L = int(rng.integers(1, 4))
        T = int(rng.integers(1, 3))
        B = int(rng.integers(0, 5))
        Pcl = [rand_branch(rng, T, L, k=3) for _ in range(B)]
        x = rand_branch(rng, T, L, k=4)
        lab = int(rng.integers(L))
        out = bool(rng.random() < 0.5)
        x1 = (x[0], x[1], tuple(v + (j == lab) for j, v in enumerate(x[2]))) if out else \
            (x[0], tuple(v + (j == lab) for j, v in enumerate(x[1])), x[2])
        for onesided in (False, True):
            row = [2 * cost(x, p, onesided) for p in Pcl] + [2 * cost(x, None)]
            row1 = [2 * cost(x1, p, onesided) for p in Pcl] + [2 * cost(x1, None)]
            delta = [int(b - a) for a, b in zip(row, row1)]
            side = 2 if out else 1
            if onesided:
                pred = [int(x[side][lab] >= p[side][lab]) for p in Pcl] + [1]
                sat = all(x[side][lab] >= p[side][lab] for p in Pcl)
            else:
                pred = [int(sum(x[side]) >= sum(p[side])) - int(x[side][lab] < p[side][lab]) for p in Pcl] + [1]
                sat = all(sum(x[side]) >= sum(p[side]) for p in Pcl) and all(x[side][lab] >= p[side][lab]
                                                                              for p in Pcl)
            nm = "plus" if onesided else "dB"
            t.check(f"lemma3b_row_delta_{nm}", delta == pred, (x, x1, Pcl, delta, pred))
            t.check(f"lemma3b_saturated_iff_{nm}", (all(d == 1 for d in delta)) == sat)
            t.info[f"lemma3b_saturated_rows_{nm}"] += int(sat)
    return t


# ---------------------------------------------- H: incremental engine = from scratch (every switch, d_B, d_B+) --
def check_engine(seed, n_streams, combos, big=False):
    from isgad.branches import bp_matrix
    from isgad.engine import StreamGED, make_bank
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng([seed, 8])
    t = Tally()
    names = ("delta_rows", "saturated", "inplace", "early_stop")
    for ci in combos:
        sw = dict(zip(names, [(ci >> b) & 1 == 1 for b in range(4)]))
        for onesided in (False, True):
            key = "+".join(k for k in names if sw[k]) or "none"
            key = f"{'dBplus' if onesided else 'dB'}[{key}]"
            stats = Counter()
            for s in range(n_streams):
                L, m = int(rng.integers(1, 5)), int(rng.integers(1, 4))
                nt = int(rng.integers(1, L + 1))
                pv, pe, gv, ge = (40, 200, 60, 400) if big else (12, 30, 20, 90)
                protos = [class_histogram(*stream_edges(rng, int(rng.integers(1, pv)), int(rng.integers(1, pe)), nt,
                                                        L, hub=rng.random() < 0.4), L) for _ in range(m)]
                bank = make_bank(protos, L)
                eng = StreamGED(bank, class_capacity=int(rng.integers(1, 6)), onesided=onesided, **sw)
                G = stream_edges(rng, int(rng.integers(1, gv)), int(rng.integers(1, ge)), nt, L,
                                 hub=rng.random() < 0.6)
                prev = np.zeros(m, dtype=np.int64)
                prev[:] = [d_branch(class_histogram(*(a[:0] for a in G), L), p, onesided=onesided) for p in protos]
                seen = set()
                for k in range(len(G[0])):
                    e = tuple(int(a[k]) for a in G)
                    eng.add_edge(*e)
                    viol = eng.check()
                    t.check(f"lemma3_invariants_I1_I4_{key}", (viol == 0).all(), viol.tolist())
                    H = class_histogram(*(a[: k + 1] for a in G), L)
                    got = eng.values_half()
                    ref = [d_branch(H, p, onesided=onesided) for p in protos]
                    for j in range(m):
                        t.check(f"lemma3_incremental_equals_scratch_{key}", got[j] == ref[j],
                                (s, k, j, int(got[j]), ref[j]))
                        if k % 7 == 0 and not onesided:
                            C, _, _ = bp_matrix(H, protos[j])
                            r, c = linear_sum_assignment(C)
                            t.check("lemma2_engine_equals_vertex_lsap", C[r, c].sum() == got[j])
                    # one-edge bounds (Prop. 1 (v) consequence, Prop. 5 (v))
                    x, y = e[0], e[2]
                    g1 = 2 * (1 + int(x not in seen) + int(y != x and y not in seen))
                    seen.update((x, y))
                    for j in range(m):
                        dlt = int(got[j] - prev[j])
                        if onesided:
                            t.check("prop5v_one_edge_increment_in_0_GED", 0 <= dlt <= g1, (dlt, g1))
                        else:
                            t.check("prop1v_one_edge_change_le_GED", abs(dlt) <= g1, (dlt, g1))
                    prev = got.copy()
                st = eng.stats()
                for kk in ("insertions", "moves", "in_place_relabels", "saturated", "saturated_moves", "admissible",
                           "stages", "pops", "reached_rows", "new_classes"):
                    stats[kk] += st[kk]
            for kk, v in stats.items():
                t.info[f"engine_{key}_{kk}"] += v
    return t


def check_streamspot(gids, protos_gids, n_points, onesided):
    """Engine against from-scratch POT at checkpoints of real StreamSpot graphs."""
    from isgad.data import load_edges
    from isgad.engine import StreamGED, make_bank

    root = Path(__file__).resolve().parents[1]
    es = load_edges(root / "data" / "streamspot-dataset-001.tsv", cache_dir=root / "data" / "cache")
    L = es.L
    protos = [class_histogram(*es.edges(g), L) for g in protos_gids]
    bank = make_bank(protos, L)
    t = Tally()
    for cfg in ({}, dict(delta_rows=False, saturated=False, inplace=False, early_stop=False)):
        key = ("dBplus" if onesided else "dB") + ("[all rules]" if not cfg else "[no rules]")
        for g in gids:
            E = es.num_edges(g)
            rec = np.unique(np.geomspace(1, E, n_points).astype(np.int64))
            eng = StreamGED(bank, onesided=onesided, **cfg)
            vals, _ = eng.add_edges(*es.edges(g), record_at=rec)
            t.check(f"streamspot_invariants_{key}", (eng.check() == 0).all())
            for r, k in enumerate(rec):
                H = class_histogram(*es.edges(g, int(k)), L)
                for j, p in enumerate(protos):
                    t.check(f"streamspot_incremental_equals_scratch_{key}",
                            int(vals[r, j]) == d_branch(H, p, onesided=onesided), (g, int(k), j))
            t.info[f"streamspot_edges_{key}"] += int(E)
            t.info[f"streamspot_live_classes_{key}_g{g}"] += int(eng.stats()["live_classes"])
    return t


# ---------------------------------------- I: reference maintenance with deletions (remark, not in the engine) --
class RefTransport:
    """Pure-Python reference: the class transportation problem of (G, P) maintained under insertions, moves and
    removals of vertices (edge deletions), with the textbook stage of Lemma 3a. Rows are keyed by branch."""

    INF = 1 << 60

    def __init__(self, P: BranchClasses, onesided: bool):
        self.P = P
        self.B = P.size
        self.onesided = onesided
        self.L = P.cin.shape[1]
        self.demand = np.concatenate([P.mult, [0]]).astype(np.int64)
        ins = np.zeros(self.B + 1, dtype=np.int64)
        if not onesided:
            ins[:self.B] = 2 + P.cin.sum(axis=1) + P.cout.sum(axis=1)
        self.rows = {"eps": {"n": int(P.mult.sum()), "u": 0, "f": np.concatenate([P.mult, [0]]).astype(np.int64),
                             "M": ins}}
        self.v = ins.copy()

    def row_cost(self, key):
        t, I, O = key
        bc = BranchClasses(np.array([t]), np.array([I], np.int32), np.array([O], np.int32), np.array([1]))
        return cost_matrix(bc, self.P, self.onesided)[0].astype(np.int64)

    def _row(self, key):
        if key not in self.rows:
            M = self.row_cost(key)
            self.rows[key] = {"n": 0, "u": int((M - self.v).min()), "f": np.zeros(self.B + 1, np.int64), "M": M}
        return self.rows[key]

    def rho(self, key, k):
        r = self.rows[key]
        return int(r["M"][k] - r["u"] - self.v[k])

    def place(self, key, k):
        if self.rho(key, k) == 0:
            self.rows[key]["f"][k] += 1
        else:
            self.stage(key, k)

    def stage(self, r0, k0):
        K = self.B + 1
        dist = np.full(K, self.INF, dtype=np.int64)
        pred = [None] * K
        done = np.zeros(K, dtype=bool)
        rd, via = {}, {}

        def reach(r, d, c):
            rd[r] = d
            via[r] = c
            row = self.rows[r]
            x = d + row["M"] - row["u"] - self.v
            for k in range(K):
                if not done[k] and x[k] < dist[k]:
                    dist[k] = x[k]
                    pred[k] = r

        reach(r0, 0, None)
        while True:
            cand = np.where(done, self.INF, dist)
            k = int(np.argmin(cand))
            D = int(cand[k])
            assert D < self.INF
            done[k] = True
            if k == k0:
                break
            for r, row in self.rows.items():
                if r not in rd and row["f"][k] > 0:
                    reach(r, D, k)
        for r, d in rd.items():
            self.rows[r]["u"] += D - d
        self.v[done] -= D - dist[done]
        k = k0
        while True:
            r = pred[k]
            self.rows[r]["f"][k] += 1
            if r == r0:
                break
            k2 = via[r]
            self.rows[r]["f"][k2] -= 1
            k = k2

    def insert(self, key):
        self.demand[self.B] += 1
        self._row(key)["n"] += 1
        self.place(key, self.B)

    def move(self, a, s):
        ra = self.rows[a]
        rs = self._row(s)
        cols = np.flatnonzero(ra["f"] > 0)
        tight = [k for k in cols if self.rho(s, k) == 0]
        k = int(tight[0] if tight else cols[0])
        ra["f"][k] -= 1
        ra["n"] -= 1
        rs["n"] += 1
        self.place(s, k)
        if ra["n"] == 0:
            assert ra["f"].sum() == 0
            del self.rows[a]

    def remove(self, a):
        """A vertex of branch a leaves G (the remark on deletions)."""
        ra = self.rows[a]
        ra["n"] -= 1
        self.demand[self.B] -= 1
        k1 = int(np.flatnonzero(ra["f"] > 0)[0])
        ra["f"][k1] -= 1
        if k1 != self.B:
            r2 = next(r for r, row in self.rows.items() if row["f"][self.B] > 0)
            self.rows[r2]["f"][self.B] -= 1
            self.place(r2, k1)
        if ra["n"] == 0:
            assert ra["f"].sum() == 0
            del self.rows[a]

    def invariants(self):
        K = self.B + 1
        col = np.zeros(K, dtype=np.int64)
        ok = True
        val = 0
        for r, row in self.rows.items():
            red = row["M"] - row["u"] - self.v
            ok &= bool((red >= 0).all()) and bool((row["f"] >= 0).all())
            ok &= bool((red[row["f"] > 0] == 0).all())
            ok &= int(row["f"].sum()) == row["n"]
            col += row["f"]
            val += int((row["M"] * row["f"]).sum())
        ok &= bool((col == self.demand).all())
        return ok, val


def check_deletions(seed, n_streams):
    rng = np.random.default_rng([seed, 9])
    t = Tally()
    for s in range(n_streams):
        L = int(rng.integers(1, 4))
        nt = int(rng.integers(1, L + 1))
        onesided = bool(s % 2)
        P = class_histogram(*stream_edges(rng, int(rng.integers(1, 10)), int(rng.integers(1, 25)), nt, L,
                                          hub=rng.random() < 0.4), L)
        ref = RefTransport(P, onesided)
        nv = int(rng.integers(2, 10))
        vt = rng.integers(0, nt, nv)
        edges = []
        br = {}  # vertex -> [type, I list, O list]

        def key(x):
            b = br[x]
            return (b[0], tuple(b[1]), tuple(b[2]))

        def gain(x, lab, out):
            if x not in br:
                br[x] = [int(vt[x]), [0] * L, [0] * L]
                br[x][2 if out else 1][lab] += 1
                return
            a = key(x)
            br[x][2 if out else 1][lab] += 1
            ref.move(a, key(x))

        for step in range(int(rng.integers(10, 80))):
            if edges and rng.random() < 0.35:  # delete a random edge
                x, y, lab = edges.pop(int(rng.integers(len(edges))))
                for z, out in ((x, True), (y, False)):
                    a = key(z)
                    br[z][2 if out else 1][lab] -= 1
                    ref.move(a, key(z))
                for z in {x, y}:
                    if sum(br[z][1]) + sum(br[z][2]) == 0:
                        ref.remove(key(z))
                        del br[z]
                        t.info["deletion_vertex_removals"] += 1
                t.info["deletion_edge_deletions"] += 1
            else:
                x, y = int(rng.integers(nv)), int(rng.integers(nv))
                if rng.random() < 0.15:
                    y = x
                lab = int(rng.integers(L))
                newx, newy = x not in br, y not in br
                if x == y:
                    if newx:
                        br[x] = [int(vt[x]), [0] * L, [0] * L]
                        br[x][1][lab] += 1
                        br[x][2][lab] += 1
                        ref.insert(key(x))
                    else:
                        gain(x, lab, True)
                        gain(x, lab, False)
                else:
                    gain(x, lab, True)
                    if newx:
                        ref.insert(key(x))
                    gain(y, lab, False)
                    if newy:
                        ref.insert(key(y))
                edges.append((x, y, lab))
            ok, val = ref.invariants()
            t.check("remark_deletions_invariants", ok)
            if edges:
                a = np.array([(x, vt[x], y, vt[y], lab) for x, y, lab in edges]).T
                H = class_histogram(a[0], a[1], a[2], a[3], a[4], L)
            else:
                H = class_histogram(*(np.zeros(0, np.int64),) * 5, L)
            t.check("remark_deletions_value_equals_scratch", val == d_branch(H, P, onesided=onesided),
                    (s, step, val))
    return t


# ----------------------------------------------------------- J: duplicated rows (split classes) and Lemma 2 --
def check_split(seed, n_cases):
    import ot

    rng = np.random.default_rng([seed, 10])
    t = Tally()
    for _ in range(n_cases):
        L, nt = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        G = class_histogram(*stream_edges(rng, int(rng.integers(2, 12)), int(rng.integers(1, 40)), nt, L), L)
        H = class_histogram(*stream_edges(rng, int(rng.integers(1, 12)), int(rng.integers(1, 40)), nt, L), L)
        for onesided in (False, True):
            M = cost_matrix(G, H, onesided).astype(np.float64)
            a = np.concatenate([G.mult, [H.num_vertices]]).astype(np.float64)
            b = np.concatenate([H.mult, [G.num_vertices]]).astype(np.float64)
            # split every class of multiplicity >= 2 into two rows with the same costs
            rows, sup = [], []
            for i in range(G.size):
                if G.mult[i] >= 2:
                    k = int(rng.integers(1, G.mult[i]))
                    rows += [i, i]
                    sup += [k, G.mult[i] - k]
                else:
                    rows.append(i)
                    sup.append(G.mult[i])
            rows.append(G.size)
            sup.append(H.num_vertices)
            v1 = ot.emd2(a, b, M)
            v2 = ot.emd2(np.array(sup, dtype=np.float64), b, M[rows])
            t.check("lemma2_split_classes_same_optimum", abs(v1 - v2) < 1e-7)
    return t


# --------------------------------------------------------------------------------------------- driver --
def run_job(job):
    name, args = job
    t0 = time.perf_counter()
    fn = globals()[name]
    res = fn(*args)
    if isinstance(res, tuple):
        res, extra = res
    else:
        extra = None
    return name, res, extra, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/theory_checks/checks.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    s = args.scale

    def n(x):
        return max(1, int(round(x * s)))

    jobs = []
    for seed in range(8):
        jobs.append(("check_lower_bounds", (seed, n(500), 6)))
    for seed in range(2):
        jobs.append(("check_lower_bounds", (100 + seed, n(60), 9)))  # mostly brute force, some MILP
    for seed in range(4):
        jobs.append(("check_lower_bounds", (200 + seed, n(40), 12, 8, 2.5)))  # MILP sizes (8-13 vertices)
    for seed in range(4):
        jobs.append(("check_bfs", (seed, n(100))))
    for seed in range(4):
        jobs.append(("check_prop1", (seed, n(500), 6)))
    for seed in range(6):
        jobs.append(("check_lipschitz", (seed, n(500), 6)))
    for seed in range(4):
        jobs.append(("check_relaxations", (seed, n(5000), 8)))
    jobs.append(("check_examples", ()))
    for seed in range(4):
        jobs.append(("check_onesided", (seed, n(1500), 7)))
    jobs.append(("check_lemma3b", (0, n(20000))))
    for c in range(16):
        jobs.append(("check_engine", (c, n(40), [c])))
        jobs.append(("check_engine", (100 + c, n(4), [c], True)))  # larger streams and prototypes
    for seed in range(4):
        jobs.append(("check_deletions", (seed, n(60))))
    jobs.append(("check_split", (0, n(2000))))
    jobs.append(("check_streamspot", ([150, 420, 520], [563, 100, 246], 40, False)))
    jobs.append(("check_streamspot", ([150, 420, 520], [563, 100, 246], 40, True)))
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]

    import multiprocessing as mp

    total = Tally()
    per_family = defaultdict(Tally)
    seconds = Counter()
    extras = {}
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for name, res, extra, sec in pool.imap_unordered(run_job, jobs):
            total.merge(res)
            per_family[name].merge(res)
            seconds[name] += sec
            if extra is not None:
                extras[name] = extra
            bad = sum(res.bad.values())
            print(f"[{time.perf_counter() - t0:7.1f} s] {name}: {sum(res.ok.values())} ok, {bad} violations "
                  f"({sec:.1f} s)", flush=True)
    out = {"command": " ".join(sys.argv), "load_average_1min_end": os.getloadavg()[0],
           "wall_seconds": time.perf_counter() - t0, "cpu_seconds_per_family": dict(seconds),
           "total": total.as_dict(), "examples_E1_E4": extras.get("check_examples"),
           "families": {k: v.as_dict() for k, v in per_family.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    nb = sum(total.bad.values())
    print(f"total: {sum(total.ok.values())} checks passed, {nb} violations -> {args.out}")


if __name__ == "__main__":
    main()
