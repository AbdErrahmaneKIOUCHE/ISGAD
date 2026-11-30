"""Assignment problem with explicit dual variables: Hungarian, incremental and dynamic variants.

Minimisation form, as in Mills-Tettey, Stentz & Dias (2007): an n x n cost matrix C, row duals u and column duals v
are *feasible* when ``u[i] + v[j] <= C[i, j]`` for all i, j; an edge is *admissible* (tight) when equality holds.
A perfect matching made of admissible edges is optimal (their Theorem 1).

* :func:`hungarian` solves a problem from scratch: n stages of the Hungarian (Kuhn-Munkres) algorithm, O(n^3).
* :class:`IncrementalAssignment` implements the incremental assignment algorithm of Toroslu & Ucoluk (2007): a new
  row and a new column are added to an optimally solved problem; the two new duals are initialised and a single
  stage restores optimality, O(n^2).
* :class:`DynamicHungarian` implements the dynamic Hungarian algorithm of Mills-Tettey et al. (2007, Fig. 6):
  rows, columns or single entries of the cost matrix change; the affected edges are removed from the matching,
  the affected duals are recomputed and one stage per removed edge restores optimality, O(k n^2).

A *stage* grows Hungarian trees from all the free rows at once: it is a multi-source Dijkstra search on the reduced
costs ``C[i, j] - u[i] - v[j] >= 0`` that stops at the first free column, then updates the duals of the tree so
that every edge of the shortest augmenting path becomes admissible, and augments the matching along it.

Entries equal to ``+inf`` are forbidden assignments. All kernels are compiled with numba.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
from numba import njit

__all__ = ["hungarian", "IncrementalAssignment", "DynamicHungarian", "check_optimality"]


@njit(cache=True)
def _stage(C, n, u, v, row4col, col4row):
    """One stage of the Hungarian algorithm on the leading n x n block of C.

    Grows the Hungarian trees of all free rows (multi-source Dijkstra on reduced costs), stops at the first free
    column, updates the duals of the tree and augments the matching. Returns the length (sum of reduced costs) of
    the augmenting path, or -1 if no free column is reachable (infeasible problem)."""
    inf = np.inf
    dist = np.full(n, inf)  # tentative distance of every column
    pred = np.full(n, -1, dtype=np.int64)  # row from which a column was reached
    done = np.zeros(n, dtype=np.bool_)  # columns whose distance is final
    rowdist = np.full(n, inf)  # distance of the rows in the trees
    for i in range(n):
        if col4row[i] == -1:
            rowdist[i] = 0.0
            ui = u[i]
            for j in range(n):
                r = C[i, j] - ui - v[j]
                if r < dist[j]:
                    dist[j] = r
                    pred[j] = i
    end = -1
    D = 0.0
    while True:
        jmin = -1
        best = inf
        for j in range(n):
            if not done[j] and dist[j] < best:
                best = dist[j]
                jmin = j
        if jmin == -1:
            return -1.0
        done[jmin] = True
        D = best
        i = row4col[jmin]
        if i == -1:
            end = jmin
            break
        rowdist[i] = D
        ui = u[i]
        for j in range(n):
            if not done[j]:
                r = D + C[i, j] - ui - v[j]
                if r < dist[j]:
                    dist[j] = r
                    pred[j] = i
    # dual update: every tree edge on a shortest path becomes admissible, feasibility is kept
    for i in range(n):
        if rowdist[i] < inf:
            u[i] += D - rowdist[i]
    for j in range(n):
        if done[j]:
            v[j] -= D - dist[j]
    # augmentation
    j = end
    while True:
        i = pred[j]
        prev = col4row[i]
        col4row[i] = j
        row4col[j] = i
        if prev == -1:
            break
        j = prev
    return D


@njit(cache=True)
def _solve(C, n, u, v, row4col, col4row):
    """Runs stages until the matching is perfect. Returns the number of stages (-1 if infeasible)."""
    stages = 0
    free = 0
    for i in range(n):
        if col4row[i] == -1:
            free += 1
    for _ in range(free):
        if _stage(C, n, u, v, row4col, col4row) < 0:
            return -1
        stages += 1
    return stages


def _value(C: np.ndarray, col4row: np.ndarray) -> float:
    n = col4row.size
    return float(C[np.arange(n), col4row].sum()) if n else 0.0


def hungarian(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solves the assignment problem from scratch.

    Returns ``(col4row, u, v, value)``: the column assigned to each row, feasible optimal duals and the optimal
    cost. Initial duals: u = 0, v[j] = min_i C[i, j] (Mills-Tettey et al., Fig. 3)."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    n = C.shape[0]
    if C.shape != (n, n):
        raise ValueError("the cost matrix must be square")
    u = np.zeros(n)
    v = C.min(axis=0) if n else np.zeros(0)
    if n and not np.isfinite(v).all():
        raise ValueError("a column has no finite cost")
    row4col = np.full(n, -1, dtype=np.int64)
    col4row = np.full(n, -1, dtype=np.int64)
    if _solve(C, n, u, v, row4col, col4row) < 0:
        raise ValueError("the assignment problem is infeasible")
    return col4row, u, v, _value(C, col4row)


def check_optimality(C: np.ndarray, col4row: np.ndarray, u: np.ndarray, v: np.ndarray, tol: float = 1e-9) -> None:
    """Raises AssertionError unless (col4row, u, v) is a perfect matching with feasible, complementary duals."""
    n = C.shape[0]
    assert col4row.shape == (n,) and np.array_equal(np.sort(col4row), np.arange(n)), "not a perfect matching"
    R = C - u[:, None] - v[None, :]
    finite = np.isfinite(C)
    assert (R[finite] >= -tol).all(), f"dual infeasible: min reduced cost {R[finite].min()}"
    tight = R[np.arange(n), col4row]
    assert np.all(np.abs(tight) <= tol), "a matched edge is not admissible"


class _State:
    """Optimal assignment of a growing n x n problem (capacity-doubling storage)."""

    def __init__(self, C: Optional[np.ndarray] = None, capacity: int = 16):
        if C is None:
            C = np.zeros((0, 0))
        C = np.asarray(C, dtype=np.float64)
        n = C.shape[0]
        cap = max(capacity, n)
        self._C = np.full((cap, cap), np.inf)
        self._C[:n, :n] = C
        self._u = np.zeros(cap)
        self._v = np.zeros(cap)
        self._row4col = np.full(cap, -1, dtype=np.int64)
        self._col4row = np.full(cap, -1, dtype=np.int64)
        self.n = 0
        if n:
            col4row, u, v, _ = hungarian(C)
            self._col4row[:n] = col4row
            self._row4col[col4row] = np.arange(n)
            self._u[:n] = u
            self._v[:n] = v
        self.n = n
        self.stages = 0  # stages run since construction (excluding the initial solve)

    @classmethod
    def from_solution(cls, C: np.ndarray, col4row: np.ndarray, u: np.ndarray, v: np.ndarray, capacity: int = 16):
        """State built from a known optimal solution (checked with :func:`check_optimality`) instead of a solve."""
        C = np.asarray(C, dtype=np.float64)
        check_optimality(C, np.asarray(col4row), np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        self = cls(None, capacity=max(capacity, C.shape[0]))
        n = C.shape[0]
        self._C[:n, :n] = C
        self._col4row[:n] = col4row
        self._row4col[np.asarray(col4row)] = np.arange(n)
        self._u[:n] = u
        self._v[:n] = v
        self.n = n
        return self

    # read-only views ---------------------------------------------------------------------------------------
    @property
    def C(self) -> np.ndarray:
        return self._C[: self.n, : self.n]

    @property
    def u(self) -> np.ndarray:
        return self._u[: self.n]

    @property
    def v(self) -> np.ndarray:
        return self._v[: self.n]

    @property
    def col4row(self) -> np.ndarray:
        return self._col4row[: self.n]

    @property
    def value(self) -> float:
        return _value(self.C, self.col4row)

    def _grow(self, n: int) -> None:
        cap = self._C.shape[0]
        if n <= cap:
            return
        new = max(n, 2 * cap)
        C = np.full((new, new), np.inf)
        C[:cap, :cap] = self._C
        self._C = C
        for name, fill in (("_u", 0.0), ("_v", 0.0)):
            a = np.full(new, fill)
            a[:cap] = getattr(self, name)
            setattr(self, name, a)
        for name in ("_row4col", "_col4row"):
            a = np.full(new, -1, dtype=np.int64)
            a[:cap] = getattr(self, name)
            setattr(self, name, a)

    def _run_stages(self) -> int:
        k = _solve(self._C, self.n, self._u, self._v, self._row4col, self._col4row)
        if k < 0:
            raise ValueError("the assignment problem became infeasible")
        self.stages += k
        return k

    def _unmatch_row(self, i: int) -> None:
        j = self._col4row[i]
        if j != -1:
            self._col4row[i] = -1
            self._row4col[j] = -1

    def _unmatch_col(self, j: int) -> None:
        i = self._row4col[j]
        if i != -1:
            self._row4col[j] = -1
            self._col4row[i] = -1


class IncrementalAssignment(_State):
    """Incremental assignment problem (Toroslu & Ucoluk, 2007).

    ``add(row, col)`` appends row n and column n to an optimally solved n x n problem; ``row`` holds the n + 1
    costs of the new row (its last entry is the new diagonal entry) and ``col`` the n costs of the new column for
    the old rows. The duals of the new vertices are initialised as in Mills-Tettey et al. (Fig. 4):

        v[n] = min(min_i C[i, n] - u[i], C[n, n]),        u[n] = min_j C[n, j] - v[j]

    which keeps every dual constraint satisfied, so a single Hungarian stage (from the new row, the only free row,
    to the new column, the only free column) yields the optimal (n + 1) x (n + 1) assignment in O(n^2)."""

    def add(self, row: Iterable[float], col: Iterable[float]) -> float:
        row = np.asarray(row, dtype=np.float64)
        col = np.asarray(col, dtype=np.float64)
        n = self.n
        if row.shape != (n + 1,) or col.shape != (n,):
            raise ValueError(f"expected a row of {n + 1} costs and a column of {n} costs")
        self._grow(n + 1)
        self._C[n, : n + 1] = row
        self._C[:n, n] = col
        u, v = self._u, self._v
        vn = row[n]
        if n:
            vn = min(vn, float(np.min(col - u[:n])))
        v[n] = vn
        u[n] = float(np.min(row - v[: n + 1]))
        if not np.isfinite(u[n]) or not np.isfinite(v[n]):
            raise ValueError("the new row or column has no finite cost")
        self._row4col[n] = -1
        self._col4row[n] = -1
        self.n = n + 1
        self._run_stages()
        return self.value


class DynamicHungarian(_State):
    """Dynamic Hungarian algorithm (Mills-Tettey, Stentz & Dias, 2007, optimised version of Fig. 6).

    Changes are queued with :meth:`change_row`, :meth:`change_col` and :meth:`change_cell` (each one fixes the duals
    and removes at most one edge from the matching) and :meth:`repair` runs one stage per removed edge. The
    convenience methods ``set_*`` apply a single change and repair at once."""

    # one change ---------------------------------------------------------------------------------------------
    def change_row(self, i: int, row: Iterable[float]) -> None:
        row = np.asarray(row, dtype=np.float64)
        if row.shape != (self.n,):
            raise ValueError("wrong row length")
        self._C[i, : self.n] = row
        self._unmatch_row(i)
        self._u[i] = float(np.min(row - self._v[: self.n]))

    def change_col(self, j: int, col: Iterable[float]) -> None:
        col = np.asarray(col, dtype=np.float64)
        if col.shape != (self.n,):
            raise ValueError("wrong column length")
        self._C[: self.n, j] = col
        self._unmatch_col(j)
        self._v[j] = float(np.min(col - self._u[: self.n]))

    def change_cell(self, i: int, j: int, c: float) -> None:
        old = self._C[i, j]
        self._C[i, j] = c
        if c > old:
            if self._col4row[i] == j:
                self._unmatch_row(i)
        elif c < old and self._u[i] + self._v[j] > c:
            # restore feasibility with u[i]; if (i, j) is matched it stays admissible (the minimum is reached at j)
            self._u[i] = float(np.min(self._C[i, : self.n] - self._v[: self.n]))
            if self._col4row[i] != j:
                self._unmatch_row(i)

    def repair(self) -> int:
        """Runs one stage per free row. Returns the number of stages."""
        return self._run_stages()

    # change + repair -----------------------------------------------------------------------------------------
    def set_row(self, i: int, row: Iterable[float]) -> float:
        self.change_row(i, row)
        self.repair()
        return self.value

    def set_col(self, j: int, col: Iterable[float]) -> float:
        self.change_col(j, col)
        self.repair()
        return self.value

    def set_cell(self, i: int, j: int, c: float) -> float:
        self.change_cell(i, j, c)
        self.repair()
        return self.value

    def add(self, row: Iterable[float], col: Iterable[float]) -> float:
        """Incremental assignment step (row and column n appended), see :class:`IncrementalAssignment`."""
        return IncrementalAssignment.add(self, row, col)  # type: ignore[arg-type]
