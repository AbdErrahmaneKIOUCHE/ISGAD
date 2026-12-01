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
the score is the distance to it), ``knn`` (distance to the k-th nearest reference state), ``iforest`` (Isolation
Forest) and ``value`` (the first feature itself, e.g. a monotone count of unseen events: no model, only the stage
threshold). The out-of-fold models follow the same rule on their own training part, so in degenerate early stages (a
handful of distinct states) a fold can use a smaller k than the full model.

With ``standardize=True``, ``lof`` and ``knn`` z-score every feature with the mean and standard deviation of the
reference states of the stage (of the training part, for an out-of-fold model) before computing distances.

With ``tie_rule=True``, every score (out-of-fold scores, hence thresholds, and scores of queries) is taken at the
fixed precision of :func:`isgad.evaluation.round_scores` (6 significant digits, then 6 decimal places), so that
states whose scores are mathematically equal are tied: LOF values computed through different neighbourhoods differ
by floating-point noise (about 1e-12, or 1e-16 around log LOF = 0), which would otherwise order states that the
detector cannot tell apart and decide AUCs at early stages. Alarms, thresholds and metrics then use the same
values. The default (False) keeps the full-precision scores of the published runs.

The folds are made of whole training graphs (``fold_assignment``); a representation whose training states depend on
the training graphs themselves (a vocabulary) computes them out of fold with the same folds. ``fit`` accepts the
fold of every training graph (``folds``), so that a model fitted on a subset of the training graphs (e.g. without
the prototype graphs, see :mod:`isgad.experiment`) keeps the folds of the whole training set.
"""

from __future__ import annotations

from typing import Dict, Hashable, Mapping, Optional, Tuple

import numpy as np

from .evaluation import round_scores
from .ilof import IncrementalLOF

__all__ = ["stages", "quantize", "fold_assignment", "StageModel", "StagewiseDetector", "KINDS"]

KINDS = ("lof", "knn", "iforest", "value")


def stages(max_n: int, per_doubling: int = 4) -> np.ndarray:
    """Log-spaced stages round(2^(i / per_doubling)) <= max_n (distinct, from 1)."""
    i = np.arange(0, int(np.floor(per_doubling * np.log2(max(1, max_n)))) + 2)
    q = np.unique(np.round(2.0 ** (i / per_doubling)).astype(np.int64))
    return q[q <= max_n]


def quantize(n, grid: np.ndarray) -> np.ndarray:
    """Largest stage <= n (n >= 1)."""
    idx = np.searchsorted(grid, np.asarray(n), side="right") - 1
    return grid[np.maximum(idx, 0)]


def fold_assignment(groups, folds: int, seed: int) -> Dict[Hashable, int]:
    """Fold of every group (training graph) used for the out-of-fold scores: a random permutation of the distinct
    groups (``default_rng(seed)``), dealt round-robin into `folds` folds."""
    rng = np.random.default_rng(seed)
    ug = rng.permutation(np.unique(np.asarray(groups)))
    return {g: i % int(folds) for i, g in enumerate(ug)}


class StageModel:
    """Detector of one reference set of states (one state per training graph)."""

    def __init__(self, kind: str = "lof", k: int = 10, alpha: float = 0.01, folds: int = 5, seed: int = 0,
                 n_estimators: int = 200, standardize: bool = False, tie_rule: bool = False):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind, self.k, self.alpha, self.folds, self.seed = kind, int(k), float(alpha), int(folds), int(seed)
        self.n_estimators = int(n_estimators)
        self.standardize = bool(standardize)
        self.tie_rule = bool(tie_rule)
        self.threshold = np.inf
        self.oof: Optional[np.ndarray] = None
        self.fold: Optional[np.ndarray] = None  # fold of every reference state (out-of-fold scores)
        self._keff: Optional[int] = None
        self._mu: Optional[np.ndarray] = None
        self._sd: Optional[np.ndarray] = None

    def _z(self, X: np.ndarray) -> np.ndarray:
        return X if self._mu is None else (X - self._mu) / self._sd

    # ------------------------------------------------------------------------------------- base detector --
    def _fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        if self.kind == "value":
            return self
        if self.standardize and self.kind in ("lof", "knn"):
            self._mu = X.mean(axis=0)
            sd = X.std(axis=0)
            self._sd = np.where(sd > 0, sd, 1.0)
            X = self._z(X)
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

    def _raw_score(self, Q: np.ndarray) -> np.ndarray:
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        if self.kind == "value":
            return Q[:, 0].copy()
        Q = self._z(Q)
        if self.kind == "lof":
            if self._keff >= 1:
                return np.log(np.maximum(self._lof.query(Q), 1e-300))
            # a single distinct reference point: distance to it
            return np.sqrt(((Q - self._uniq[0]) ** 2).sum(axis=1))
        if self.kind == "knn":
            return self._nn.kneighbors(Q)[0][:, -1]
        return -self._if.score_samples(Q)

    def _score(self, Q: np.ndarray) -> np.ndarray:
        s = self._raw_score(Q)
        return round_scores(s) if self.tie_rule else s

    # --------------------------------------------------------------------------------------------- public --
    def fit(self, X: np.ndarray, groups: np.ndarray, folds: Optional[Mapping[Hashable, int]] = None) -> "StageModel":
        """Fits the model on the reference states X (one per training graph, `groups` = graph ids) and sets the
        threshold from out-of-fold scores. `folds` (fold of every group, e.g. ``fold_assignment`` of the whole
        training set) overrides ``fold_assignment(groups, folds, seed)``."""
        X = np.asarray(X, dtype=np.float64)
        groups = np.asarray(groups)
        self._fit(X)
        if folds is None:
            fold = fold_assignment(groups, self.folds, self.seed)
        else:
            missing = [g for g in np.unique(groups).tolist() if g not in folds]
            if missing:
                raise ValueError(f"groups without a fold: {missing[:5]}")
            fold = folds
        f = np.array([int(fold[g]) for g in groups.tolist()], dtype=np.int64)
        self.fold = f
        oof = np.full(len(X), np.nan)
        for i in np.unique(f).tolist():
            te = f == i
            if te.all() or not te.any():
                continue
            m = StageModel(self.kind, self.k, self.alpha, self.folds, self.seed, self.n_estimators,
                           self.standardize, self.tie_rule)._fit(X[~te])
            oof[te] = m._score(X[te])
        self.oof = oof
        ok = oof[~np.isnan(oof)]
        self.threshold = float(np.quantile(ok, 1 - self.alpha)) if ok.size else np.inf
        return self

    def score(self, Q: np.ndarray) -> np.ndarray:
        return self._score(Q)

    def alarm(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores) > self.threshold

    @property
    def k_effective(self) -> Optional[int]:
        """Number of neighbours actually used by the full model (lof, knn), None for the other kinds."""
        return None if self._keff is None else int(self._keff)


class StagewiseDetector:
    """One :class:`StageModel` per stage, fitted on the reference states of that stage."""

    def __init__(self, kind: str = "lof", k: int = 10, alpha: float = 0.01, folds: int = 5, seed: int = 0,
                 standardize: bool = False, tie_rule: bool = False):
        self.kind, self.k, self.alpha, self.folds, self.seed = kind, k, alpha, folds, seed
        self.standardize = bool(standardize)
        self.tie_rule = bool(tie_rule)
        self.models: Dict[int, StageModel] = {}

    def fit(self, reference: Dict[int, Tuple[np.ndarray, np.ndarray]],
            folds: Optional[Mapping[Hashable, int]] = None) -> "StagewiseDetector":
        """reference[stage] = (X, groups): one state per training graph; `folds` as in :meth:`StageModel.fit`."""
        self.models = {int(q): StageModel(self.kind, self.k, self.alpha, self.folds, self.seed,
                                          standardize=self.standardize, tie_rule=self.tie_rule).fit(X, gr, folds)
                       for q, (X, gr) in reference.items()}
        return self

    def score(self, stage: int, Q: np.ndarray) -> np.ndarray:
        return self.models[int(stage)].score(Q)

    def threshold(self, stage: int) -> float:
        return self.models[int(stage)].threshold

    def k_effective(self, stage: int) -> Optional[int]:
        return self.models[int(stage)].k_effective
