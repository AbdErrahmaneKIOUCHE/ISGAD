"""Stage-wise incremental LOF databases that change along the stream.

`OnlineStageLOF` keeps one :class:`isgad.ilof.IncrementalLOF` database per stage (see :mod:`isgad.detectors`).
States (graph after q edges, q a stage) are inserted and deleted as the stream goes, and the LOF of every stored
state stays equal to the LOF recomputed from scratch on the current database (Pokrajac et al., 2007). Identical
states are merged (k-distinct-distance); a database computes LOF values once it holds more than k distinct points.

It supports the two settings where incrementality matters:

* *verified updates*: benign graphs confirmed by an analyst are added to the reference databases of a semi-
  supervised detector (benign drift), and old ones can be removed (sliding window);
* *unsupervised streams*: every graph state is inserted when it is reached and scored by its own, continuously
  updated, LOF.
"""

from __future__ import annotations

import time
from typing import Dict, Hashable, Optional

import numpy as np

from .ilof import IncrementalLOF

__all__ = ["OnlineStageLOF"]


class _DB:
    """Database of one stage. With fewer than k + 1 distinct points, LOF uses k_eff = distinct - 1 neighbours
    (rebuilt from scratch, the database is tiny); with a single distinct point, scores are distances to it (as in
    :class:`isgad.detectors.StageModel`)."""

    def __init__(self, k: int):
        self.k = k
        self.members: Dict[Hashable, bytes] = {}
        self.count: Dict[bytes, int] = {}
        self.vec: Dict[bytes, np.ndarray] = {}
        self.lof: Optional[IncrementalLOF] = None

    def _rebuild(self):
        n = len(self.count)
        if n < 2:
            self.lof = None
            return
        pids = list(self.count)
        self.lof = IncrementalLOF(k=min(self.k, n - 1), capacity=64)
        self.lof.build(np.vstack([self.vec[p] for p in pids]), keys=pids)

    def insert(self, key, x):
        if key in self.members:  # move semantics: the previous state of this key is removed
            self.delete(key)
        x = np.asarray(x, dtype=np.float64)
        pid = x.tobytes()
        self.members[key] = pid
        c = self.count.get(pid, 0)
        self.count[pid] = c + 1
        if c:
            return
        self.vec[pid] = x
        if self.lof is not None and self.lof.k == self.k:
            self.lof.insert(pid, x)
        else:
            self._rebuild()

    def delete(self, key):
        pid = self.members.pop(key)
        c = self.count[pid] - 1
        if c:
            self.count[pid] = c
            return
        del self.count[pid]
        del self.vec[pid]
        if self.lof is not None and len(self.count) > self.k:
            self.lof.delete(pid)
        else:
            self._rebuild()

    def value(self, key) -> float:
        """LOF of a stored state (NaN until the database holds more than k distinct points)."""
        if self.lof is None or self.lof.k < self.k or key not in self.members:
            return float("nan")
        return self.lof.lof(self.members[key])

    def query(self, X) -> np.ndarray:
        """LOF of states that are not stored (NaN until the database holds more than k distinct points)."""
        X = np.atleast_2d(X)
        if self.lof is None or self.lof.k < self.k:
            return np.full(X.shape[0], np.nan)
        return self.lof.query(X)

    def score(self, X) -> np.ndarray:
        """Detector score of states that are not stored: log LOF with k_eff neighbours, or the distance to the
        single distinct point."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.lof is not None:
            return np.log(np.maximum(self.lof.query(X), 1e-300))
        if self.count:
            p = next(iter(self.vec.values()))
            return np.sqrt(((X - p) ** 2).sum(axis=1))
        return np.full(X.shape[0], np.nan)


class OnlineStageLOF:
    def __init__(self, k: int = 10):
        self.k = int(k)
        self.db: Dict[int, _DB] = {}
        self.seconds = 0.0  # time spent in insertions and deletions
        self.operations = 0

    def _get(self, stage: int) -> _DB:
        d = self.db.get(int(stage))
        if d is None:
            d = self.db[int(stage)] = _DB(self.k)
        return d

    def insert(self, stage: int, key: Hashable, x: np.ndarray) -> None:
        t = time.perf_counter()
        self._get(stage).insert(key, x)
        self.seconds += time.perf_counter() - t
        self.operations += 1

    def delete(self, stage: int, key: Hashable) -> None:
        t = time.perf_counter()
        self._get(stage).delete(key)
        self.seconds += time.perf_counter() - t
        self.operations += 1

    def value(self, stage: int, key: Hashable) -> float:
        """Current LOF of a stored state."""
        return self._get(stage).value(key)

    def query(self, stage: int, X: np.ndarray) -> np.ndarray:
        """LOF of states that are not stored."""
        return self._get(stage).query(X)

    def score(self, stage: int, X: np.ndarray) -> np.ndarray:
        """Detector score (log LOF, as :class:`isgad.detectors.StageModel`) of states that are not stored."""
        return self._get(stage).score(X)

    def size(self, stage: int) -> int:
        return len(self._get(stage).members)

    def bulk(self, items: Dict[int, list]) -> None:
        """(Re)builds the databases of the given stages from scratch in batch: items[stage] = [(key, x), ...]."""
        for stage, pairs in items.items():
            d = _DB(self.k)
            for key, x in pairs:
                x = np.asarray(x, dtype=np.float64)
                pid = x.tobytes()
                d.members[key] = pid
                d.count[pid] = d.count.get(pid, 0) + 1
                d.vec.setdefault(pid, x)
            d._rebuild()
            self.db[int(stage)] = d
