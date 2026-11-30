"""Stage-conditional detection of anomalous graph states.

A graph state is a graph after n of its edges. States are only comparable with states of the same size: a partial
graph is far from every complete graph whatever its structure (and the first ~900 edges of all StreamSpot graphs are
identical). Detection is therefore *stage-conditional*:

* the stages are the log-spaced numbers of edges ``stages()`` (4 per doubling: 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13,
  16, 19, 23, 27, 32, ...);
* the reference set of stage q contains one state per benign training graph g: g after min(q, |E_g|) edges (a
  graph that ended before q contributes its complete state);
* a test graph that has received n edges is scored by its state at stage q(n), the largest stage <= n, against the
  reference set of that stage: its score changes every time it crosses a stage (every ~19 % of growth);
* every stage has its own threshold: the (1 - alpha) quantile of out-of-fold scores of its reference states (folds
  made of whole training graphs). A state is flagged when its score is strictly above the threshold.

Base detectors (:class:`StageModel`): ``lof`` (log of the LOF of :class:`isgad.ilof.IncrementalLOF`, computed on
distinct reference points, k reduced to the number of distinct points - 1 when needed; with a single distinct point
the score is the distance to it), ``knn`` (distance to the k-th nearest reference state) and ``iforest`` (Isolation
Forest). The out-of-fold models follow the same rule on their own training part, so in degenerate early stages (a
handful of distinct states) a fold can use a smaller k than the full model.
"""

from __future__ import annotations

from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .ilof import IncrementalLOF

__all__ = ["stages", "quantize", "StageModel", "StagewiseDetector"]


def stages(max_n: int, per_doubling: int = 4) -> np.ndarray:
    """Log-spaced stages round(2^(i / per_doubling)) <= max_n (distinct, from 1)."""
    i = np.arange(0, int(np.floor(per_doubling * np.log2(max(1, max_n)))) + 2)
    q = np.unique(np.round(2.0 ** (i / per_doubling)).astype(np.int64))
    return q[q <= max_n]


def quantize(n, grid: np.ndarray) -> np.ndarray:
    """Largest stage <= n (n >= 1)."""
    idx = np.searchsorted(grid, np.asarray(n), side="right") - 1
    return grid[np.maximum(idx, 0)]


class StageModel:
    """Detector of one reference set of states (one state per training graph)."""

    def __init__(self, kind: str = "lof", k: int = 10, alpha: float = 0.01, folds: int = 5, seed: int = 0,
                 n_estimators: int = 200):
        if kind not in ("lof", "knn", "iforest"):
            raise ValueError(kind)
        self.kind, self.k, self.alpha, self.folds, self.seed = kind, int(k), float(alpha), int(folds), int(seed)
        self.n_estimators = int(n_estimators)
        self.threshold = np.inf
        self.oof: Optional[np.ndarray] = None

    # ------------------------------------------------------------------------------------- base detector --
    def _fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        if self.kind == "lof":
            uniq = np.unique(X, axis=0)
            self._uniq = uniq
            k = min(self.k, uniq.shape[0] - 1)
            self._keff = k
            if k >= 1:
                self._lof = IncrementalLOF(k=k, capacity=max(16, 2 * uniq.shape[0]))
                self._lof.build(uniq)
        elif self.kind == "knn":
            from sklearn.neighbors import NearestNeighbors

            self._keff = min(self.k, X.shape[0])
            self._nn = NearestNeighbors(n_neighbors=self._keff).fit(X)
        else:
            from sklearn.ensemble import IsolationForest

            self._if = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed).fit(X)
        return self

    def _score(self, Q: np.ndarray) -> np.ndarray:
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        if self.kind == "lof":
            if self._keff >= 1:
                return np.log(np.maximum(self._lof.query(Q), 1e-300))
            # a single distinct reference point: distance to it
            return np.sqrt(((Q - self._uniq[0]) ** 2).sum(axis=1))
        if self.kind == "knn":
            return self._nn.kneighbors(Q)[0][:, -1]
        return -self._if.score_samples(Q)

    # --------------------------------------------------------------------------------------------- public --
    def fit(self, X: np.ndarray, groups: np.ndarray) -> "StageModel":
        X = np.asarray(X, dtype=np.float64)
        groups = np.asarray(groups)
        self._fit(X)
        rng = np.random.default_rng(self.seed)
        ug = rng.permutation(np.unique(groups))
        fold = {g: i % self.folds for i, g in enumerate(ug)}
        f = np.array([fold[g] for g in groups])
        oof = np.full(len(X), np.nan)
        for i in range(min(self.folds, len(ug))):
            te = f == i
            if te.all() or not te.any():
                continue
            m = StageModel(self.kind, self.k, self.alpha, self.folds, self.seed, self.n_estimators)._fit(X[~te])
            oof[te] = m._score(X[te])
        self.oof = oof
        ok = oof[~np.isnan(oof)]
        self.threshold = float(np.quantile(ok, 1 - self.alpha)) if ok.size else np.inf
        return self

    def score(self, Q: np.ndarray) -> np.ndarray:
        return self._score(Q)

    def alarm(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores) > self.threshold


class StagewiseDetector:
    """One :class:`StageModel` per stage, fitted on the reference states of that stage."""

    def __init__(self, kind: str = "lof", k: int = 10, alpha: float = 0.01, folds: int = 5, seed: int = 0):
        self.kind, self.k, self.alpha, self.folds, self.seed = kind, k, alpha, folds, seed
        self.models: Dict[int, StageModel] = {}

    def fit(self, reference: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> "StagewiseDetector":
        """reference[stage] = (X, groups): one state per training graph."""
        self.models = {int(q): StageModel(self.kind, self.k, self.alpha, self.folds, self.seed).fit(X, gr)
                       for q, (X, gr) in reference.items()}
        return self

    def score(self, stage: int, Q: np.ndarray) -> np.ndarray:
        return self.models[int(stage)].score(Q)

    def threshold(self, stage: int) -> float:
        return self.models[int(stage)].threshold
