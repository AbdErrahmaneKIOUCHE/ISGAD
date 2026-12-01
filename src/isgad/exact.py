"""Exact graph edit distance (GED) and subgraph edit distance (SED) between small typed directed multigraphs.

Graphs have typed vertices and typed edges, parallel edges and self-loops. Edit operations have unit costs: inserting
or deleting a vertex or an edge costs 1, substituting the type of a vertex or of an edge costs 1.

* ``GED(G, H)``: cost of a cheapest edit path transforming G into a graph isomorphic to H.
* ``SED(G, P)``: cost of a cheapest sequence of edits applied to G only (vertex and edge deletions and substitutions)
  after which G is isomorphic to a (not necessarily induced) subgraph of P.

An edit path induces a partial injective vertex map ``pi`` (substituted vertices; the others are deleted or
inserted). For a given map, the cheapest path edits, for every ordered pair of vertices (u, w) of G (u = w for
self-loops), the multiset X of the types of the edges u -> w into the multiset Y of the edges pi(u) -> pi(w):
``Gamma(X, Y) = max(|X|, |Y|) - |X & Y|`` for the GED, ``Gamma+(X, Y) = |X| - |X & Y|`` for the SED (an edge of G that
does not fit is deleted or relabelled, at cost 1 either way). Edges at a deleted vertex are deleted, edges of H not
covered by the map are inserted (GED only). ``induced_cost`` evaluates this cost; GED and SED are its minimum over all
maps, computed

* by enumeration of the partial injections (``ged_brute_force``, ``sed_brute_force``; up to 6-7 vertices), or
* by a mixed binary linear program (``ged_milp``, ``sed_milp``) solved by HiGHS (scipy.optimize.milp, relative gap
  0): the formulation F2 of Lerouge et al. (Pattern Recognition 72, 2017) in which an "edge" is an ordered pair of
  vertices carrying at least one edge, with all its parallel edges. x_ik = 1 if vertex i of G is substituted by
  vertex k of H; w_pq = 1 if the pair p = (i, j) of G is mapped onto the pair q = (k, l) of H, which saves
  |X_p| + |Y_q| - Gamma(X_p, Y_q) (GED) or |X_p| - Gamma+(X_p, Y_q) (SED) on the edge costs. F2 constraints, on both
  sides: sum_q w_pq <= 1, sum_p w_pq <= 1, and for every pair p = (i, j) and vertex k of H,
  sum_{q leaving k} w_pq <= x_ik and sum_{q entering k} w_pq <= x_jk (the same for every pair q of H and vertex i of
  G). For a binary x, these constraints allow w_pq > 0 only for q = (pi(i), pi(j)), so the optimum over w in [0, 1]
  is integral and w can be continuous; the objective is then exactly the cost of the map x. The solver returns the
  map of the optimum and its cost is recomputed with ``induced_cost`` as a check.

``branch_assignment`` solves the vertex-level assignment problem of the branch distance d_B (and of the one-sided
d_B+, contract of :mod:`isgad.branches`) with scipy's LSAP; the edit path induced by its optimal vertex map gives an
upper bound of the GED (SED), ``branch_bounds``.

All values are in half units (2 x edit cost, integers), like :mod:`isgad.branches`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import comb, perm
from typing import Optional, Tuple

import numpy as np

from .branches import BranchClasses

__all__ = ["SmallGraph", "ExactResult", "random_graph", "random_subgraph", "perturb", "induced_cost",
           "num_partial_injections", "partial_injections",
           "ged_brute_force", "sed_brute_force", "ged_milp", "sed_milp", "branch_cost_matrix", "branch_assignment",
           "branch_bounds"]

_BRUTE_FORCE_MAX_MAPS = 3_000_000


@dataclass
class SmallGraph:
    """Typed directed multigraph on the vertices 0..n-1: ``vtype[u]`` is the type of u and ``adj[u, w, l]`` the number
    of edges u -> w of type l (self-loops on the diagonal). Isolated vertices are allowed."""

    vtype: np.ndarray  # (n,) int64
    adj: np.ndarray  # (n, n, L) int64

    def __post_init__(self):
        self.vtype = np.asarray(self.vtype, dtype=np.int64).reshape(-1)
        self.adj = np.asarray(self.adj, dtype=np.int64)
        n = self.vtype.size
        if self.adj.ndim != 3 or self.adj.shape[:2] != (n, n):
            raise ValueError("adj must have shape (n, n, L)")
        if (self.adj < 0).any():
            raise ValueError("negative edge multiplicity")

    @property
    def n(self) -> int:
        return int(self.vtype.size)

    @property
    def L(self) -> int:
        return int(self.adj.shape[2])

    @property
    def num_edges(self) -> int:
        return int(self.adj.sum())

    @property
    def size(self) -> int:
        """|V| + |E| = cost of deleting (or inserting) the whole graph."""
        return self.n + self.num_edges

    @classmethod
    def empty(cls, L: int) -> "SmallGraph":
        return cls(np.zeros(0, np.int64), np.zeros((0, 0, L), np.int64))

    @classmethod
    def from_edges(cls, src, src_type, dst, dst_type, e_type, L: int) -> "SmallGraph":
        """Graph of an edge list (src, src_type, dst, dst_type, e_type); vertices are renumbered in id order."""
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        E = src.size
        ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
        n = ids.size
        si, di = inv[:E], inv[E:]
        vt = np.zeros(n, dtype=np.int64)
        vt[si] = src_type
        vt[di] = dst_type
        adj = np.zeros((n, n, L), dtype=np.int64)
        np.add.at(adj, (si, di, np.asarray(e_type, dtype=np.int64)), 1)
        return cls(vt, adj)

    def edges(self):
        """Edge list (src, src_type, dst, dst_type, e_type) with one row per edge (isolated vertices are lost)."""
        u, w, lab = np.nonzero(self.adj)
        rep = self.adj[u, w, lab]
        u, w, lab = np.repeat(u, rep), np.repeat(w, rep), np.repeat(lab, rep)
        return u, self.vtype[u], w, self.vtype[w], lab

    def branches(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-vertex branches: (types, in label counts (n, L), out label counts (n, L))."""
        return self.vtype, self.adj.sum(axis=0), self.adj.sum(axis=1)

    def classes(self) -> BranchClasses:
        """Branch classes (isolated vertices included), as :func:`isgad.branches.class_histogram`."""
        L = self.L
        if self.n == 0:
            return BranchClasses(np.zeros(0, np.int64), np.zeros((0, L), np.int32), np.zeros((0, L), np.int32),
                                 np.zeros(0, np.int64))
        vt, cin, cout = self.branches()
        key = np.concatenate([vt[:, None], cin, cout], axis=1)
        uniq, mult = np.unique(key, axis=0, return_counts=True)
        return BranchClasses(uniq[:, 0].astype(np.int64), uniq[:, 1:L + 1].astype(np.int32),
                             uniq[:, L + 1:].astype(np.int32), mult.astype(np.int64))

    def permuted(self, order) -> "SmallGraph":
        """Isomorphic copy whose vertex i is the vertex order[i] of this graph."""
        order = np.asarray(order, dtype=np.int64)
        return SmallGraph(self.vtype[order], self.adj[np.ix_(order, order)])

    def induced(self, vertices) -> "SmallGraph":
        """Subgraph induced by the given vertices (in that order)."""
        return self.permuted(vertices)


@dataclass
class ExactResult:
    """Result of an exact solver. ``value``: cost (half units) of the best edit path found, i.e. of the vertex map
    ``mapping`` (``mapping[u]`` = vertex of the second graph, -1 if u is deleted); ``lower``: proven lower bound
    (= value when ``optimal``)."""

    value: int
    mapping: np.ndarray
    optimal: bool
    lower: int
    seconds: float
    nodes: int = 0


def random_graph(rng: np.random.Generator, n: int, m: int, n_types: int, L: int,
                 self_loops: bool = True) -> SmallGraph:
    """n vertices with uniform random types in 0..n_types-1 and m edges with uniform random end vertices and types
    (parallel edges allowed; self-loops if ``self_loops``)."""
    vt = rng.integers(0, n_types, n)
    adj = np.zeros((n, n, L), dtype=np.int64)
    if n:
        for _ in range(m):
            u = int(rng.integers(n))
            w = int(rng.integers(n))
            while not self_loops and w == u and n > 1:
                w = int(rng.integers(n))
            if not self_loops and w == u:
                continue
            adj[u, w, int(rng.integers(L))] += 1
    return SmallGraph(vt, adj)


def random_subgraph(rng: np.random.Generator, G: SmallGraph, n_keep: int, p_edge: float = 1.0) -> SmallGraph:
    """A random (not necessarily induced) subgraph of G, vertices in random order: n_keep random vertices, each edge
    between them kept with probability p_edge. SED(result, G) = 0."""
    keep = rng.choice(G.n, size=n_keep, replace=False)
    S = G.induced(keep)
    return SmallGraph(S.vtype, rng.binomial(S.adj, p_edge).astype(np.int64))


def perturb(rng: np.random.Generator, G: SmallGraph, k: int, n_types: int, shuffle: bool = True) -> SmallGraph:
    """Applies k random unit-cost edits to G (vertex retyping, edge retyping, edge insertion, edge deletion, insertion
    of an isolated vertex) and shuffles the vertices. GED(G, result) <= k, and SED(result, P) <= k + SED(G, P)."""
    vt, adj = G.vtype.copy(), G.adj.copy()
    L = adj.shape[2]
    done = 0
    while done < k:
        op = int(rng.integers(5))
        n = vt.size
        if op == 0 and n and n_types > 1:  # vertex retyping
            u = int(rng.integers(n))
            vt[u] = (vt[u] + 1 + int(rng.integers(n_types - 1))) % n_types
        elif op in (1, 3) and adj.sum():  # edge retyping / deletion
            u, w, lab = np.nonzero(adj)
            e = int(rng.choice(np.repeat(np.arange(u.size), adj[u, w, lab])))
            if op == 1:
                if L < 2:
                    continue
                adj[u[e], w[e], lab[e]] -= 1
                adj[u[e], w[e], (lab[e] + 1 + int(rng.integers(L - 1))) % L] += 1
            else:
                adj[u[e], w[e], lab[e]] -= 1
        elif op == 2 and n:  # edge insertion
            adj[int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(L))] += 1
        elif op == 4:  # isolated vertex insertion
            vt = np.append(vt, int(rng.integers(n_types)))
            a = np.zeros((n + 1, n + 1, L), dtype=np.int64)
            a[:n, :n] = adj
            adj = a
        else:
            continue
        done += 1
    out = SmallGraph(vt, adj)
    return out.permuted(rng.permutation(out.n)) if shuffle else out


def _check_pair(G: SmallGraph, H: SmallGraph):
    if G.L != H.L:
        raise ValueError(f"graphs with different numbers of edge types ({G.L} and {H.L})")


def induced_cost(G: SmallGraph, H: SmallGraph, mapping, onesided: bool = False) -> int:
    """Cost (half units) of the cheapest edit path from G to H (``onesided``: of the cheapest edits of G making it a
    subgraph of H) whose vertex map is ``mapping`` (``mapping[u]`` = vertex of H, -1: u is deleted). Any map gives an
    upper bound of GED (SED)."""
    _check_pair(G, H)
    m = np.asarray(mapping, dtype=np.int64).reshape(-1)
    if m.size != G.n:
        raise ValueError("mapping must have one entry per vertex of G")
    kept = m[m >= 0]
    if kept.size != np.unique(kept).size or (kept >= H.n).any():
        raise ValueError("mapping is not a partial injection into the vertices of H")
    mapped = m >= 0
    vert = int((G.vtype[mapped] != H.vtype[kept]).sum()) + int((~mapped).sum())
    if not onesided:
        vert += H.n - kept.size
    Hx = np.zeros((H.n + 1, H.n + 1, H.L), dtype=np.int64)
    Hx[:H.n, :H.n] = H.adj
    idx = np.where(mapped, m, H.n)
    Y = Hx[np.ix_(idx, idx)]
    X = G.adj
    common = np.minimum(X, Y).sum(axis=2)
    sx = X.sum(axis=2)
    if onesided:
        edge = int((sx - common).sum())
    else:
        sy = Y.sum(axis=2)
        edge = int((np.maximum(sx, sy) - common).sum()) + H.num_edges - int(sy.sum())
    return 2 * (vert + edge)


def num_partial_injections(n1: int, n2: int) -> int:
    """Number of partial injective maps from n1 to n2 elements (vertex maps enumerated by the brute force)."""
    return sum(comb(n1, k) * perm(n2, k) for k in range(min(n1, n2) + 1))


def partial_injections(n1: int, n2: int) -> np.ndarray:
    """Every partial injective map from {0..n1-1} to {0..n2-1}, one per row; the value n2 means 'not mapped'."""
    maps = np.zeros((1, 0), dtype=np.int64)
    for _ in range(n1):
        parts = [np.hstack([maps, np.full((maps.shape[0], 1), n2, dtype=np.int64)])]
        for v in range(n2):
            ok = ~(maps == v).any(axis=1)
            parts.append(np.hstack([maps[ok], np.full((int(ok.sum()), 1), v, dtype=np.int64)]))
        maps = np.vstack(parts)
    return maps


def _brute_force(G: SmallGraph, H: SmallGraph, onesided: bool) -> Tuple[int, np.ndarray]:
    _check_pair(G, H)
    n1, n2 = G.n, H.n
    if num_partial_injections(n1, n2) > _BRUTE_FORCE_MAX_MAPS:
        raise ValueError(f"too many vertex maps for brute force ({n1} and {n2} vertices)")
    used = (G.adj.sum(axis=(0, 1)) + H.adj.sum(axis=(0, 1))) > 0
    X = G.adj[:, :, used]
    Hx = np.zeros((n2 + 1, n2 + 1, int(used.sum())), dtype=np.int64)
    Hx[:n2, :n2] = H.adj[:, :, used]
    sentinel = min(int(G.vtype.min(initial=0)), int(H.vtype.min(initial=0))) - 1
    tH = np.concatenate([H.vtype, [sentinel]])  # a deleted vertex costs 1, like a substitution
    sx = X.sum(axis=2)
    maps = partial_injections(n1, n2)
    chunk = max(1, int(4e6 // max(1, n1 * n1 * Hx.shape[2])))
    best, best_map = None, None
    for s in range(0, maps.shape[0], chunk):
        M = maps[s:s + chunk]
        cost = (G.vtype[None, :] != tH[M]).sum(axis=1)
        if not onesided:
            cost = cost + n2 - (M < n2).sum(axis=1)
        Y = Hx[M[:, :, None], M[:, None, :]]  # (K, n1, n1, L)
        common = np.minimum(X[None], Y).sum(axis=3)
        if onesided:
            cost = cost + (sx[None] - common).sum(axis=(1, 2))
        else:
            sy = Y.sum(axis=3)
            cost = cost + (np.maximum(sx[None], sy) - common).sum(axis=(1, 2)) + H.num_edges - sy.sum(axis=(1, 2))
        i = int(np.argmin(cost))
        if best is None or cost[i] < best:
            best, best_map = int(cost[i]), M[i]
    mapping = np.where(best_map < n2, best_map, -1)
    return 2 * best, mapping


def ged_brute_force(G: SmallGraph, H: SmallGraph) -> Tuple[int, np.ndarray]:
    """GED (half units) and an optimal vertex map, by enumeration of the partial injections V_G -> V_H."""
    return _brute_force(G, H, onesided=False)


def sed_brute_force(G: SmallGraph, P: SmallGraph) -> Tuple[int, np.ndarray]:
    """SED of G into P (half units) and an optimal vertex map, by enumeration of the partial injections."""
    return _brute_force(G, P, onesided=True)


def _milp(G: SmallGraph, H: SmallGraph, onesided: bool, time_limit: Optional[float]) -> ExactResult:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    _check_pair(G, H)
    t0 = time.perf_counter()
    n1, n2 = G.n, H.n
    if n1 == 0 or n2 == 0:
        mapping = -np.ones(n1, dtype=np.int64)
        v = induced_cost(G, H, mapping, onesided)
        return ExactResult(v, mapping, True, v, time.perf_counter() - t0)
    gp = np.argwhere(G.adj.sum(axis=2) > 0)  # ordered vertex pairs (i, j) of G carrying edges
    hp = np.argwhere(H.adj.sum(axis=2) > 0)
    X = G.adj[gp[:, 0], gp[:, 1]]
    Y = H.adj[hp[:, 0], hp[:, 1]]
    common = np.minimum(X[:, None, :], Y[None, :, :]).sum(axis=2)
    if onesided:  # Gamma+ = |X| - common instead of |X| (deletion of the edges)
        save = common
    else:  # Gamma = max(|X|, |Y|) - common instead of |X| + |Y| (deletion and insertion)
        save = np.minimum(X.sum(axis=1)[:, None], Y.sum(axis=1)[None, :]) + common
    pa, pb = np.nonzero(save > 0)
    nx, nw = n1 * n2, pa.size
    tdiff = (G.vtype[:, None] != H.vtype[None, :]).astype(np.float64)
    c = np.concatenate([(tdiff - (1.0 if onesided else 2.0)).ravel(), -save[pa, pb].astype(np.float64)])
    const = n1 + G.num_edges + (0 if onesided else n2 + H.num_edges)
    rows, cols, vals, ub = [], [], [], []
    nrow = 0

    def block(r, cidx, v, count, bound=1.0):
        nonlocal nrow
        rows.append(nrow + r)
        cols.append(cidx)
        vals.append(v)
        ub.append(np.full(count, bound))
        nrow += count

    xi = np.arange(nx).reshape(n1, n2)
    block(np.repeat(np.arange(n1), n2), xi.ravel(), np.ones(nx), n1)  # sum_k x_ik <= 1
    block(np.tile(np.arange(n2), n1), xi.ravel(), np.ones(nx), n2)  # sum_i x_ik <= 1
    if nw:
        wi = nx + np.arange(nw)
        block(pa, wi, np.ones(nw), gp.shape[0])  # sum_q w_pq <= 1
        block(pb, wi, np.ones(nw), hp.shape[0])  # sum_p w_pq <= 1
        def link(key, x_cols):  # sum of the w of every key <= the x of that key
            uk, inv = np.unique(key, return_inverse=True)
            block(np.concatenate([inv, np.arange(uk.size)]), np.concatenate([wi, x_cols(uk)]),
                  np.concatenate([np.ones(nw), -np.ones(uk.size)]), uk.size, 0.0)

        for end in (0, 1):  # source, then target end of the pairs
            # pair p = (i, j) of G and vertex k of H: sum_{q: end(q) = k} w_pq <= x_{end(p), k}
            link(pa * n2 + hp[pb, end], lambda uk: xi[gp[uk // n2, end], uk % n2])
            # pair q = (k, l) of H and vertex i of G: sum_{p: end(p) = i} w_pq <= x_{i, end(q)}
            link(pb * n1 + gp[pa, end], lambda uk: xi[uk % n1, hp[uk // n1, end]])
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrow, nx + nw))
    options = {"mip_rel_gap": 0.0, "presolve": True, "disp": False}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    res = milp(c, constraints=LinearConstraint(A.tocsr(), -np.inf, np.concatenate(ub)),
               integrality=np.concatenate([np.ones(nx), np.zeros(nw)]), bounds=Bounds(0.0, 1.0), options=options)
    seconds = time.perf_counter() - t0
    if res.x is not None:
        Xm = res.x[:nx].reshape(n1, n2) > 0.5
        mapping = np.where(Xm.any(axis=1), Xm.argmax(axis=1), -1).astype(np.int64)
    else:
        mapping = -np.ones(n1, dtype=np.int64)
    value = induced_cost(G, H, mapping, onesided)
    optimal = res.status == 0
    nodes = int(getattr(res, "mip_node_count", 0) or 0)
    if optimal:
        if value != int(round(2 * (res.fun + const))):
            raise RuntimeError("MILP optimum differs from the cost of its vertex map")
        return ExactResult(value, mapping, True, value, seconds, nodes)
    dual = getattr(res, "mip_dual_bound", None)
    lower = 0 if dual is None or not np.isfinite(dual) else 2 * int(np.ceil(dual + const - 1e-6))
    return ExactResult(value, mapping, False, min(max(lower, 0), value), seconds, nodes)


def ged_milp(G: SmallGraph, H: SmallGraph, time_limit: Optional[float] = None) -> ExactResult:
    """GED (half units) by the binary linear program (HiGHS, relative gap 0). If the time limit is reached,
    ``optimal`` is False and the result is an interval [lower, value]."""
    return _milp(G, H, onesided=False, time_limit=time_limit)


def sed_milp(G: SmallGraph, P: SmallGraph, time_limit: Optional[float] = None) -> ExactResult:
    """SED of G into P (half units) by the binary linear program (insertions in P are free)."""
    return _milp(G, P, onesided=True, time_limit=time_limit)


def _gamma(X: np.ndarray, Y: np.ndarray, onesided: bool) -> np.ndarray:
    common = np.minimum(X[:, None, :], Y[None, :, :]).sum(axis=2)
    sx = X.sum(axis=1)
    if onesided:
        return sx[:, None] - common
    return np.maximum(sx[:, None], Y.sum(axis=1)[None, :]) - common


def branch_cost_matrix(G: SmallGraph, H: SmallGraph, onesided: bool = False) -> np.ndarray:
    """Vertex-level (n1 + n2) x (n1 + n2) Riesen-Bunke matrix of the branch costs (half units; inf = forbidden).

    Rows: the vertices of G, then one insertion row per vertex of H; columns: the vertices of H, then one deletion
    column per vertex of G. Substitution: 2 [t != t'] + Gamma(I, I') + Gamma(O, O'); deletion and insertion:
    2 + |I| + |O|. ``onesided`` (d_B+): Gamma+ in the substitution costs and free insertions."""
    _check_pair(G, H)
    n1, n2 = G.n, H.n
    t1, i1, o1 = G.branches()
    t2, i2, o2 = H.branches()
    C = np.full((n1 + n2, n1 + n2), np.inf)
    if n1 and n2:
        C[:n1, :n2] = 2 * (t1[:, None] != t2[None, :]) + _gamma(i1, i2, onesided) + _gamma(o1, o2, onesided)
    C[np.arange(n1), n2 + np.arange(n1)] = 2 + i1.sum(axis=1) + o1.sum(axis=1)
    C[n1 + np.arange(n2), np.arange(n2)] = 0 if onesided else 2 + i2.sum(axis=1) + o2.sum(axis=1)
    C[n1:, n2:] = 0
    return C


def branch_assignment(G: SmallGraph, H: SmallGraph, onesided: bool = False) -> Tuple[int, np.ndarray]:
    """d_B(G, H) (``onesided``: d_B+(G, H)) in half units and an optimal vertex map (scipy LSAP on the vertex-level
    matrix; independent of the class-level solvers of isgad.branches / isgad.engine)."""
    from scipy.optimize import linear_sum_assignment

    n1, n2 = G.n, H.n
    if n1 + n2 == 0:
        return 0, np.zeros(0, dtype=np.int64)
    C = branch_cost_matrix(G, H, onesided)
    r, cidx = linear_sum_assignment(C)
    value = int(round(C[r, cidx].sum()))
    img = cidx[:n1]
    mapping = np.where(img < n2, img, -1).astype(np.int64)
    return value, mapping


def branch_bounds(G: SmallGraph, H: SmallGraph, onesided: bool = False, restarts: int = 0,
                  seed: int = 0) -> Tuple[int, int, np.ndarray]:
    """(lower, upper, mapping): d_B (d_B+) and the cost of the edit path induced by its optimal vertex map, an upper
    bound of GED (SED); half units. The upper bound depends on which optimal assignment the solver returns: with
    ``restarts`` > 0, the assignment is also solved after ``restarts`` random renumberings of the vertices (every
    solution is an optimal assignment of d_B) and the smallest induced cost is returned."""
    lower, mapping = branch_assignment(G, H, onesided)
    upper = induced_cost(G, H, mapping, onesided)
    rng = np.random.default_rng(seed)
    for _ in range(restarts if G.n and H.n else 0):
        pg, ph = rng.permutation(G.n), rng.permutation(H.n)
        value, m = branch_assignment(G.permuted(pg), H.permuted(ph), onesided)
        if value != lower:
            raise RuntimeError("assignment value changed under vertex renumbering")
        cand = -np.ones(G.n, dtype=np.int64)
        cand[pg] = np.where(m >= 0, ph[np.maximum(m, 0)], -1)
        cost = induced_cost(G, H, cand, onesided)
        if cost < upper:
            upper, mapping = cost, cand
    return lower, upper, mapping
