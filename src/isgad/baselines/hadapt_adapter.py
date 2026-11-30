"""HADAPT (Megherbi, Kiouche, Haddad & Seba, Applied Intelligence 2024) on ISGAD's graph states.

Uses the installed ``hadapt`` package (github.com/AbdErrahmaneKIOUCHE/HADAPT) unchanged: histograms of hashed
substrings (M = 512, substrings of 5 edges, sliding window, polynomial hash) and an Isolation Forest with a Cantelli
threshold, with the defaults of HADAPT's StreamSpot configuration and the same seeds as HADAPT's pipeline
(hasher: default_rng([seed, 1]), forest: default_rng([seed, 2])).

* :class:`HadaptFeatures`: the histograms (log(1 + z), L2-normalised as HADAPT does before the forest), usable with
  ISGAD's detectors.
* :class:`HadaptMethod`: the original HADAPT detector (forest trained on complete benign graphs, optionally also on
  their prefixes every 2,000 edges - HADAPT's ``train_on_prefixes``).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from ..data import EdgeStream
from ..features import StateFeatures

__all__ = ["HadaptFeatures", "HadaptMethod"]

RNG_HASH, RNG_MODEL = 1, 2  # as in hadapt.pipeline


class HadaptFeatures(StateFeatures):
    name = "hadapt"

    def __init__(self, M: int = 512, k: int = 20, window: str = "sliding", hash_kind: str = "polynomial"):
        self.M, self.k, self.window, self.hash_kind = int(M), int(k), window, hash_kind
        self.hasher = None
        self.type_codes = None
        self.seed = 0
        self._buckets: Dict[int, np.ndarray] = {}

    def describe(self):
        return {"name": self.name, "M": self.M, "k": self.k, "window": self.window, "hash": self.hash_kind,
                "seed": self.seed}

    def fit(self, es, train, groups, seed=0):
        from hadapt.embedding import Hasher, label_code

        self.seed = int(seed)
        self.hasher = Hasher(self.k, self.M, self.hash_kind,
                             seed=int(np.random.default_rng([seed, RNG_HASH]).integers(2**31)), window=self.window)
        self.type_codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
        self._buckets = {}
        return self

    def buckets(self, es: EdgeStream, gid: int) -> np.ndarray:
        from hadapt.embedding import graph_buckets

        b = self._buckets.get(int(gid))
        if b is None:
            s, st, d, dt, et = es.edges(gid)
            b = graph_buckets({"src": s, "src_type": st, "dst": d, "dst_type": dt, "e_type": et}, self.type_codes,
                              self.hasher)
            self._buckets[int(gid)] = b
        return b

    def raw(self, es: EdgeStream, record: Mapping[int, np.ndarray]) -> Dict[int, np.ndarray]:
        from hadapt.embedding import prefix_histograms

        return {g: prefix_histograms(self.buckets(es, g), self.hasher, np.asarray(r)) for g, r in record.items()}

    def transform(self, es, record):
        from hadapt.model import normalize

        return {g: normalize(x, "log") for g, x in self.raw(es, record).items()}


class HadaptMethod:
    """The original HADAPT detector, scoring graph states (graph after n edges)."""

    def __init__(self, train_on_prefixes: bool = False, prefix_every: int = 2000, block: int = 512, **kw):
        self.features = HadaptFeatures(**kw)
        self.train_on_prefixes = bool(train_on_prefixes)
        self.prefix_every = int(prefix_every)
        self.block = int(block)
        self.det = None
        self.name = "hadapt" + ("-prefixes" if train_on_prefixes else "")

    def describe(self):
        return {"name": self.name, **self.features.describe(), "train_on_prefixes": self.train_on_prefixes,
                "prefix_every": self.prefix_every}

    def fit(self, es, train, groups, seed=0):
        from hadapt.embedding import histogram, prefix_histograms
        from hadapt.model import fit_detector

        f = self.features.fit(es, train, groups, seed)
        X = np.vstack([histogram(f.buckets(es, g), f.hasher) for g in train])
        prefixes = None
        if self.train_on_prefixes:
            prefixes = [prefix_histograms(f.buckets(es, g), f.hasher,
                                          np.arange(self.prefix_every, es.num_edges(g), self.prefix_every))
                        for g in train]
        # defaults of hadapt/configs/streamspot.yaml (model section)
        self.det = fit_detector(X, prefixes, n_estimators=200, max_samples="auto", contamination="auto",
                                threshold="cantelli", num_devs=3.0, cv_folds=5, validation_fraction=0.0,
                                target_fpr=0.05, normalize_kind="log",
                                seed=int(np.random.default_rng([seed, RNG_MODEL]).integers(2**31)))
        return self

    def score_records(self, es: EdgeStream, record: Mapping[int, np.ndarray]) -> Dict[int, np.ndarray]:
        from hadapt.embedding import prefix_histograms

        f = self.features
        out = {}
        for g, r in record.items():
            r = np.asarray(r)
            parts = []
            for i in range(0, r.size, self.block):  # bounded memory for long records
                parts.append(self.det.score(prefix_histograms(f.buckets(es, g), f.hasher, r[i:i + self.block])))
            out[g] = np.concatenate(parts) if parts else np.zeros(0)
        return out

    def threshold(self, n) -> np.ndarray:
        return np.full(np.shape(n), self.det.threshold, dtype=np.float64)
