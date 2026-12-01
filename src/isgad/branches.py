"""Branches of a directed multigraph and the branch-based bipartite graph edit distance.

The *branch* of a vertex u is ``(type(u), I_u, O_u)``: its type and the multisets of the types of its incoming and
outgoing edges. With uniform edit costs (vertex and edge insertion, deletion and substitution cost 1), the cost of
substituting branch b' for branch b is

    c(b, b') = [type != type'] + 1/2 Gamma(I, I') + 1/2 Gamma(O, O'),
    Gamma(X, Y) = max(|X|, |Y|) - sum_l min(X(l), Y(l))

(Gamma is the edit distance between two multisets of labels), and deleting or inserting a branch of degree d costs
1 + d / 2. The optimal value d_B(G, H) of the bipartite assignment problem of Riesen & Bunke built with these costs
is a lower bound of the graph edit distance (BRANCH bound of Blumenthal & Gamper; the 1/2 factor charges every edge
edit to its two end vertices).

Vertices with the same branch have identical rows in the assignment problem, so the problem is a transportation
problem between the *branch classes* of the two graphs (``class_histogram``). ``d_branch`` solves it from scratch with
the network simplex of POT; :mod:`isgad.engine` maintains it incrementally along a stream.

One-sided (containment) variant d_B+ (``onesided=True``): the same assignment problem, but only the part of G that
does not fit into H is charged,

    c+(b, b') = [type != type'] + 1/2 Gamma+(I, I') + 1/2 Gamma+(O, O'),
    Gamma+(X, Y) = sum_l max(X(l) - Y(l), 0) = |X| - sum_l min(X(l), Y(l)),

deleting a branch of G costs 1 + d / 2 as before and inserting a branch of H costs 0. Gamma+ is Gamma with |Y|
replaced by 0 in the maximum.

All costs are handled in half units (integers): ``2 c``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

__all__ = ["BranchClasses", "class_histogram", "cost_matrix", "d_branch", "bp_matrix", "graph_size"]


@dataclass
class BranchClasses:
    """Branch classes of a graph: ``mult[a]`` vertices of type ``vtype[a]`` with in / out label counts
    ``cin[a]`` / ``cout[a]`` (dense over the L labels)."""

    vtype: np.ndarray  # (A,) int64
    cin: np.ndarray  # (A, L) int32
    cout: np.ndarray  # (A, L) int32
    mult: np.ndarray  # (A,) int64

    @property
    def num_vertices(self) -> int:
        return int(self.mult.sum())

    @property
    def num_edges(self) -> int:
        return int((self.mult * self.cout.sum(axis=1)).sum())

    @property
    def size(self) -> int:
        return self.cin.shape[0]


def vertex_branches(src, src_type, dst, dst_type, e_type, L: int):
    """Per-vertex branches of the multigraph given by its edge list. Returns (vertex ids, types, in, out)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    E = src.size
    ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
    n = ids.size
    si, di = inv[:E], inv[E:]
    vt = np.empty(n, dtype=np.int64)
    vt[si] = src_type
    vt[di] = dst_type  # a vertex keeps one type (StreamSpot: types are consistent)
    cin = np.zeros((n, L), dtype=np.int32)
    cout = np.zeros((n, L), dtype=np.int32)
    np.add.at(cout, (si, np.asarray(e_type, dtype=np.int64)), 1)
    np.add.at(cin, (di, np.asarray(e_type, dtype=np.int64)), 1)
    return ids, vt, cin, cout


def class_histogram(src, src_type, dst, dst_type, e_type, L: int) -> BranchClasses:
    """Branch classes (with multiplicities) of the multigraph given by its edge list."""
    _, vt, cin, cout = vertex_branches(src, src_type, dst, dst_type, e_type, L)
    if vt.size == 0:
        return BranchClasses(np.zeros(0, np.int64), np.zeros((0, L), np.int32), np.zeros((0, L), np.int32),
                             np.zeros(0, np.int64))
    key = np.concatenate([vt[:, None], cin, cout], axis=1)
    uniq, mult = np.unique(key, axis=0, return_counts=True)
    return BranchClasses(uniq[:, 0].astype(np.int64), uniq[:, 1:L + 1].astype(np.int32),
                         uniq[:, L + 1:].astype(np.int32), mult.astype(np.int64))


def graph_size(bc: BranchClasses) -> int:
    """|V| + |E| = cost of deleting (or inserting) the whole graph."""
    return bc.num_vertices + bc.num_edges


def _gamma(X: np.ndarray, Y: np.ndarray, onesided: bool = False) -> np.ndarray:
    """Multiset edit distances Gamma (Gamma+ if onesided) between the rows of X (A, L) and Y (B, L) -> (A, B)."""
    sx = X.sum(axis=1).astype(np.int64)
    common = np.minimum(X[:, None, :], Y[None, :, :]).sum(axis=2).astype(np.int64)
    if onesided:
        return sx[:, None] - common
    sy = Y.sum(axis=1).astype(np.int64)
    return np.maximum(sx[:, None], sy[None, :]) - common


def cost_matrix(G: BranchClasses, H: BranchClasses, onesided: bool = False) -> np.ndarray:
    """(A + 1) x (B + 1) transportation costs in half units; last row / column = epsilon (insertion / deletion).
    With onesided, the costs of d_B+ (one-sided substitutions, free insertions)."""
    A, B = G.size, H.size
    M = np.zeros((A + 1, B + 1), dtype=np.int64)
    if A and B:
        M[:A, :B] = (2 * (G.vtype[:, None] != H.vtype[None, :]) + _gamma(G.cin, H.cin, onesided)
                     + _gamma(G.cout, H.cout, onesided))
    M[:A, B] = 2 + G.cin.sum(axis=1) + G.cout.sum(axis=1)
    if not onesided:
        M[A, :B] = 2 + H.cin.sum(axis=1) + H.cout.sum(axis=1)
    M[A, B] = 0
    return M


def d_branch(G: BranchClasses, H: BranchClasses, return_flow: bool = False, onesided: bool = False):
    """d_B(G, H) (d_B+(G, H) if onesided) in half units, solved from scratch (network simplex of POT on the class
    transportation problem)."""
    import ot

    M = cost_matrix(G, H, onesided)
    a = np.concatenate([G.mult, [H.num_vertices]]).astype(np.float64)
    b = np.concatenate([H.mult, [G.num_vertices]]).astype(np.float64)
    if a.sum() == 0:
        return (0, None) if return_flow else 0
    F = ot.emd(a, b, M.astype(np.float64), numItermax=10_000_000)
    val = float((F * M).sum())
    out = int(round(val))
    if abs(val - out) > 1e-6:
        raise RuntimeError("non-integral transportation optimum")
    return (out, F) if return_flow else out


def bp_matrix(G: BranchClasses, H: BranchClasses, inf: float = np.inf,
              onesided: bool = False) -> Tuple[np.ndarray, int, int]:
    """Vertex-level (n + m) x (n + m) Riesen-Bunke matrix (half units) obtained by expanding the classes.

    Rows: the n vertices of G then m epsilon rows; columns: the m vertices of H then n epsilon columns. Deleting
    vertex i is only allowed in epsilon column m + i, inserting vertex j only from epsilon row n + j."""
    M = cost_matrix(G, H, onesided).astype(np.float64)
    ra = np.repeat(np.arange(G.size), G.mult)
    cb = np.repeat(np.arange(H.size), H.mult)
    n, m = ra.size, cb.size
    C = np.full((n + m, n + m), inf)
    C[:n, :m] = M[np.ix_(ra, cb)]
    C[np.arange(n), m + np.arange(n)] = M[ra, H.size]
    C[n + np.arange(m), np.arange(m)] = M[G.size, cb]
    C[n:, m:] = 0.0
    return C, n, m
