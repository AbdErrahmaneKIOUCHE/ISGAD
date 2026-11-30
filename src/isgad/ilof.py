"""Incremental Local Outlier Factor (Pokrajac, Lazarevic & Latecki, CIDM 2007).

The LOF of Breunig et al. (2000) with exactly k neighbours per point:

    k-distance(p)          = distance from p to its k-th nearest neighbour
    reach-dist_k(p, o)     = max(d(p, o), k-distance(o))
    lrd(p)                 = 1 / (mean_{o in kNN(p)} reach-dist_k(p, o) + eps)
    LOF(p)                 = mean_{o in kNN(p)} lrd(o) / lrd(p)

Ties between equidistant neighbours are broken by insertion order (the older point is closer), which makes kNN(p)
well defined and identical to what :func:`static_lof` computes from scratch. ``eps`` (1e-10, as in scikit-learn)
keeps lrd finite when a point has k duplicates.

:class:`IncrementalLOF` keeps k-distances, neighbour lists, reverse neighbour sets, lrd and LOF values of every point
of a database exact after each insertion or deletion, recomputing them only on the affected points (insertion:
Fig. 4 of the paper, deletion: Fig. 6). Moving a point is a deletion followed by an insertion. :meth:`query`
scores points against the database without inserting them (the "supervised" use of LOF in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional, Set

import numpy as np

__all__ = ["IncrementalLOF", "static_lof", "UpdateStats"]


def _distances(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Euclidean distances, computed the same way everywhere so that d(a, b) == d(b, a) bit for bit."""
    diff = X - x
    return np.sqrt(np.einsum("ij,ij->i", diff, diff))


def static_lof(X: np.ndarray, k: int, eps: float = 1e-10) -> np.ndarray:
    """LOF of every row of X recomputed from scratch (ties broken by row order). Reference for the tests."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if n <= k:
        raise ValueError(f"LOF needs more than k = {k} points")
    D = np.stack([_distances(X, X[i]) for i in range(n)])
    order = np.arange(n)
    knn = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        cand = np.delete(order, i)
        idx = np.lexsort((cand, D[i, cand]))[:k]
        knn[i] = cand[idx]
    kdist = D[np.arange(n), knn[:, -1]]
    reach = np.maximum(D[np.arange(n)[:, None], knn], kdist[knn])
    lrd = 1.0 / (reach.mean(axis=1) + eps)
    return lrd[knn].mean(axis=1) / lrd


@dataclass
class UpdateStats:
    """Number of points whose k-distance, lrd and LOF were recomputed by the last operation."""

    kdist: int = 0
    lrd: int = 0
    lof: int = 0


@dataclass
class _Slots:
    X: np.ndarray
    stamp: np.ndarray  # insertion order, used to break ties
    alive: np.ndarray
    knn: np.ndarray  # (cap, k) neighbour slots, closest first
    knn_d: np.ndarray  # (cap, k) their distances
    lrd: np.ndarray
    lof: np.ndarray
    rnn: List[Set[int]] = field(default_factory=list)


class IncrementalLOF:
    """Exact LOF of a database of points under insertions and deletions.

    Points are identified by user keys (any hashable). ``build`` initialises the database (it needs more than k
    points); ``insert``, ``delete`` and ``move`` then keep every LOF value equal to :func:`static_lof` of the
    current points.
    """

    def __init__(self, k: int = 10, eps: float = 1e-10, capacity: int = 1024):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = int(k)
        self.eps = float(eps)
        self._dim: Optional[int] = None
        self._cap = int(capacity)
        self._s: Optional[_Slots] = None
        self._free: List[int] = []
        self._next_stamp = 0
        self._key2slot: Dict[Hashable, int] = {}
        self._slot2key: Dict[int, Hashable] = {}
        self.last = UpdateStats()
        self._version = 0  # incremented by every change of the database (invalidates the query index)
        self._tree = None
        self._tree_version = -1

    # ---------------------------------------------------------------------------------------------- storage --
    def _alloc(self, dim: int, cap: int) -> None:
        k = self.k
        self._s = _Slots(
            X=np.zeros((cap, dim)), stamp=np.full(cap, -1, dtype=np.int64), alive=np.zeros(cap, dtype=bool),
            knn=np.full((cap, k), -1, dtype=np.int64), knn_d=np.zeros((cap, k)), lrd=np.zeros(cap),
            lof=np.zeros(cap), rnn=[set() for _ in range(cap)])
        self._free = list(range(cap - 1, -1, -1))

    def _grow(self) -> None:
        s = self._s
        cap = s.X.shape[0]
        new = 2 * cap
        pad = new - cap
        s.X = np.vstack([s.X, np.zeros((pad, s.X.shape[1]))])
        s.stamp = np.concatenate([s.stamp, np.full(pad, -1, dtype=np.int64)])
        s.alive = np.concatenate([s.alive, np.zeros(pad, dtype=bool)])
        s.knn = np.vstack([s.knn, np.full((pad, self.k), -1, dtype=np.int64)])
        s.knn_d = np.vstack([s.knn_d, np.zeros((pad, self.k))])
        s.lrd = np.concatenate([s.lrd, np.zeros(pad)])
        s.lof = np.concatenate([s.lof, np.zeros(pad)])
        s.rnn.extend(set() for _ in range(pad))
        self._free.extend(range(new - 1, cap - 1, -1))

    def _new_slot(self, x: np.ndarray) -> int:
        if not self._free:
            self._grow()
        slot = self._free.pop()
        s = self._s
        s.X[slot] = x
        s.stamp[slot] = self._next_stamp
        self._next_stamp += 1
        s.alive[slot] = True
        self._version += 1
        return slot

    # ------------------------------------------------------------------------------------------- properties --
    def __len__(self) -> int:
        return len(self._key2slot)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._key2slot

    def keys(self) -> List[Hashable]:
        return list(self._key2slot)

    def lof(self, key: Hashable) -> float:
        return float(self._s.lof[self._key2slot[key]])

    def lofs(self) -> Dict[Hashable, float]:
        s = self._s
        return {key: float(s.lof[slot]) for key, slot in self._key2slot.items()}

    def point(self, key: Hashable) -> np.ndarray:
        return self._s.X[self._key2slot[key]].copy()

    # ------------------------------------------------------------------------------------------- neighbours --
    def _knn_of(self, x: np.ndarray, exclude: int) -> tuple:
        """k nearest alive slots of x (excluding slot `exclude`), ties broken by stamp; closest first."""
        s = self._s
        alive = np.flatnonzero(s.alive)
        if exclude >= 0:
            alive = alive[alive != exclude]
        d = _distances(s.X[alive], x)
        k = self.k
        if alive.size < k:
            raise ValueError("fewer than k other points")
        if alive.size > k:
            part = np.argpartition(d, k - 1)[:k]
            dk = d[part].max()
            cand = np.flatnonzero(d <= dk)
        else:
            cand = np.arange(alive.size)
        order = np.lexsort((s.stamp[alive[cand]], d[cand]))[:k]
        sel = cand[order]
        return alive[sel], d[sel]

    def _set_knn(self, p: int, nb: np.ndarray, nd: np.ndarray) -> None:
        s = self._s
        for o in s.knn[p]:
            if o >= 0:
                s.rnn[o].discard(p)
        s.knn[p] = nb
        s.knn_d[p] = nd
        for o in nb:
            s.rnn[o].add(p)

    def _lrd(self, p: int) -> float:
        s = self._s
        nb = s.knn[p]
        reach = np.maximum(s.knn_d[p], s.knn_d[nb, -1])
        return 1.0 / (reach.mean() + self.eps)

    def _refresh(self, s_kdist: Set[int], extra_lrd: Iterable[int] = ()) -> None:
        """Recomputes lrd on the points whose neighbourhood or reachability distances changed, then LOF."""
        s = self._s
        s_lrd = set(s_kdist)
        s_lrd.update(extra_lrd)
        for p in s_kdist:
            s_lrd.update(s.rnn[p])
        for p in s_lrd:
            s.lrd[p] = self._lrd(p)
        s_lof = set(s_lrd)
        for p in s_lrd:
            s_lof.update(s.rnn[p])
        for p in s_lof:
            s.lof[p] = s.lrd[s.knn[p]].mean() / s.lrd[p]
        self.last = UpdateStats(kdist=len(s_kdist), lrd=len(s_lrd), lof=len(s_lof))

    # ------------------------------------------------------------------------------------------- operations --
    def build(self, X: np.ndarray, keys: Optional[Iterable[Hashable]] = None) -> np.ndarray:
        """Initialises the database with the rows of X (static computation). Returns their LOF."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] <= self.k:
            raise ValueError(f"build needs a 2-D array with more than k = {self.k} rows")
        keys = list(range(X.shape[0])) if keys is None else list(keys)
        if len(keys) != X.shape[0] or len(set(keys)) != len(keys):
            raise ValueError("keys must be unique, one per row")
        self._dim = X.shape[1]
        cap = max(self._cap, 1)
        while cap < X.shape[0]:
            cap *= 2
        self._alloc(self._dim, cap)
        self._key2slot.clear()
        self._slot2key.clear()
        self._next_stamp = 0
        slots = [self._new_slot(x) for x in X]
        for key, slot in zip(keys, slots):
            self._key2slot[key] = slot
            self._slot2key[slot] = key
        for p in slots:
            nb, nd = self._knn_of(self._s.X[p], p)
            self._set_knn(p, nb, nd)
        s = self._s
        for p in slots:
            s.lrd[p] = self._lrd(p)
        for p in slots:
            s.lof[p] = s.lrd[s.knn[p]].mean() / s.lrd[p]
        self.last = UpdateStats(kdist=len(slots), lrd=len(slots), lof=len(slots))
        return s.lof[slots].copy()

    def insert(self, key: Hashable, x: np.ndarray) -> float:
        """Inserts a point (Fig. 4 of the paper) and returns its LOF."""
        if self._s is None:
            raise RuntimeError("call build() first")
        if key in self._key2slot:
            raise KeyError(f"key {key!r} already present")
        x = np.asarray(x, dtype=np.float64)
        s = self._s
        alive = np.flatnonzero(s.alive)
        d_all = _distances(s.X[alive], x)
        c = self._new_slot(x)
        s = self._s  # _new_slot may have grown the arrays
        self._key2slot[key] = c
        self._slot2key[c] = key
        nb, nd = self._knn_of(x, c)
        self._set_knn(c, nb, nd)
        # points that get c among their k nearest neighbours: d < k-distance (c is the newest, it loses ties)
        kd = s.knn_d[alive, -1]
        hit = d_all < kd
        s_kdist = set()
        for p, dp in zip(alive[hit], d_all[hit]):
            row, rd = s.knn[p], s.knn_d[p]
            pos = int(np.searchsorted(rd, dp, side="right"))  # after older points at the same distance
            new_nb = np.concatenate([row[:pos], [c], row[pos:-1]])
            new_nd = np.concatenate([rd[:pos], [dp], rd[pos:-1]])
            self._set_knn(int(p), new_nb, new_nd)
            s_kdist.add(int(p))
        self._refresh(s_kdist, extra_lrd=[c])
        return float(s.lof[c])

    def delete(self, key: Hashable) -> None:
        """Deletes a point (Fig. 6 of the paper)."""
        c = self._key2slot.pop(key)
        del self._slot2key[c]
        s = self._s
        if int(s.alive.sum()) - 1 <= self.k:
            self._key2slot[key] = c
            self._slot2key[c] = key
            raise ValueError(f"the database must keep more than k = {self.k} points")
        affected = set(s.rnn[c])
        for o in s.knn[c]:
            s.rnn[o].discard(c)
        s.knn[c] = -1
        s.rnn[c] = set()
        s.alive[c] = False
        s.stamp[c] = -1
        self._version += 1
        self._free.append(c)
        for p in affected:
            nb, nd = self._knn_of(s.X[p], p)
            self._set_knn(p, nb, nd)
        self._refresh(affected)

    def move(self, key: Hashable, x: np.ndarray) -> float:
        """Moves a point (deletion + insertion). Returns its new LOF."""
        self.delete(key)
        return self.insert(key, x)

    def query(self, Xq: np.ndarray) -> np.ndarray:
        """LOF of query points with respect to the database, without inserting them.

        The k nearest database points of every query are found with a k-d tree / ball tree (scikit-learn), rebuilt
        only when the database has changed; ties at exactly equal distances may then be broken differently from
        the insertion order used inside the database."""
        from sklearn.neighbors import NearestNeighbors

        s = self._s
        Xq = np.atleast_2d(np.asarray(Xq, dtype=np.float64))
        if self._tree is None or self._tree_version != self._version:
            alive = np.flatnonzero(s.alive)
            self._tree = (NearestNeighbors(n_neighbors=self.k).fit(s.X[alive]), alive)
            self._tree_version = self._version
        nn, alive = self._tree
        out = np.empty(Xq.shape[0])
        block = 65536
        for b0 in range(0, Xq.shape[0], block):
            d, i = nn.kneighbors(Xq[b0:b0 + block])
            nb = alive[i]
            reach = np.maximum(d, s.knn_d[nb, -1])
            lrd_q = 1.0 / (reach.mean(axis=1) + self.eps)
            out[b0:b0 + block] = s.lrd[nb].mean(axis=1) / lrd_q
        return out
