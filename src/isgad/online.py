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
    def __init__(self, k: int):
        self.k = k
        self.members: Dict[Hashable, bytes] = {}
        self.count: Dict[bytes, int] = {}
        self.vec: Dict[bytes, np.ndarray] = {}
        self.lof: Optional[IncrementalLOF] = None

    def insert(self, key, x):
        x = np.asarray(x, dtype=np.float64)
        pid = x.tobytes()
        self.members[key] = pid
        c = self.count.get(pid, 0)
        self.count[pid] = c + 1
        if c:
            return
        self.vec[pid] = x
        if self.lof is not None:
            self.lof.insert(pid, x)
        elif len(self.count) > self.k:
            self.lof = IncrementalLOF(k=self.k, capacity=64)
            pids = list(self.count)
            self.lof.build(np.vstack([self.vec[p] for p in pids]), keys=pids)

    def delete(self, key):
        pid = self.members.pop(key)
        c = self.count[pid] - 1
        if c:
            self.count[pid] = c
            return
        del self.count[pid]
        del self.vec[pid]
        if self.lof is not None:
            if len(self.count) > self.k:
                self.lof.delete(pid)
            else:
                self.lof = None

    def value(self, key) -> float:
        if self.lof is None or key not in self.members:
            return float("nan")
        return self.lof.lof(self.members[key])

    def query(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        if self.lof is None:
            return np.full(X.shape[0], np.nan)
        return self.lof.query(X)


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

    def size(self, stage: int) -> int:
        return len(self._get(stage).members)
