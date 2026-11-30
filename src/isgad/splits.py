"""Training / test graphs and the interleaving of the test stream.

Both follow the HADAPT protocol (Megherbi et al., Applied Intelligence 2024), so that every method is evaluated on
exactly the same graphs and the same stream: `make_split` reproduces ``hadapt.splits.make_split`` (a fraction tau of
the benign graphs of every benign activity for training; the remaining benign graphs and the attack graphs for
testing) and `simulate` reproduces ``hadapt.stream.simulate`` (all test graphs evolve simultaneously; the next edge
comes from a graph drawn uniformly among the graphs that still have edges, every graph keeping its own edge order).
LEADS's ``make_split`` with ``split_file = None`` draws the same training graphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .data import Dataset

__all__ = ["Split", "make_split", "StreamLayout", "simulate", "RNG_STREAM"]

RNG_STREAM = 3  # independent random stream of the layout, as in HADAPT: default_rng([seed, 3])


@dataclass
class Split:
    train: List[int]
    tuning: List[int]
    test: List[int]


def make_split(dataset: Dataset, subset: Optional[str], tau: float, seed: int, tuning_fraction: float = 0.0,
               attack_rate: Optional[float] = None) -> Split:
    rng = np.random.default_rng(int(seed))
    train, tuning, test_benign, test_attack = [], [], [], []
    if dataset.fixed_train is not None:  # fixed split (e.g. the mimicry benchmark)
        fixed = set(int(g) for g in dataset.fixed_train)
        train = sorted(g for c in dataset.benign_classes(subset) for g in c.gids if g in fixed)
        test_benign = sorted(g for c in dataset.benign_classes(subset) for g in c.gids if g not in fixed)
        test_attack = sorted(g for c in dataset.attack_classes() for g in c.gids)
        return Split(train=train, tuning=[], test=sorted(test_benign + test_attack))
    for c in dataset.benign_classes(subset):
        perm = [int(g) for g in rng.permutation(list(c.gids))]
        n_train = int(round(tau * len(perm)))
        n_tune = int(round(tuning_fraction * len(perm)))
        train += perm[:n_train]
        tuning += perm[n_train:n_train + n_tune]
        test_benign += perm[n_train + n_tune:]
    for c in dataset.attack_classes():
        perm = [int(g) for g in rng.permutation(list(c.gids))]
        n_tune = int(round(tuning_fraction * len(perm)))
        tuning += perm[:n_tune]
        test_attack += perm[n_tune:]
    if attack_rate is not None:
        n_attack = max(1, int(round(float(attack_rate) / (1 - float(attack_rate)) * len(test_benign))))
        test_attack = sorted(int(g) for g in rng.choice(test_attack, size=min(n_attack, len(test_attack)),
                                                         replace=False))
    if not train:
        raise ValueError("the training set is empty")
    return Split(train=sorted(train), tuning=sorted(tuning), test=sorted(test_benign + test_attack))


@dataclass
class StreamLayout:
    edges: np.ndarray  # (S,) edges of the stream processed at each snapshot
    seen: np.ndarray  # (S, n) edges seen of each graph at each snapshot
    group_starts: List[int]
    order: np.ndarray


def simulate(lengths: Sequence[int], group_size: Optional[int], snapshot_every: int,
             rng: np.random.Generator) -> StreamLayout:
    """Number of edges seen of every graph at every snapshot (identical to hadapt.stream.simulate)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    n = lengths.size
    order = rng.permutation(n)
    order = order[lengths[order] > 0]
    gs = n if not group_size else int(group_size)
    seen = np.zeros(n, dtype=np.int64)
    snaps: List[np.ndarray] = []
    snap_edges: List[int] = []
    group_starts: List[int] = []
    t = 0
    for start in range(0, order.size, gs):
        group_starts.append(t)
        active = list(order[start:start + gs])
        while active:
            act = np.asarray(active)
            remaining = lengths[act] - seen[act]
            block = snapshot_every - t % snapshot_every
            draws = rng.integers(len(active), size=block)
            idx = np.argsort(draws, kind="stable")
            counts = np.bincount(draws, minlength=len(active))
            first = np.concatenate([[0], np.cumsum(counts)[:-1]])
            full = np.flatnonzero(counts >= remaining)
            stop = block
            if full.size:
                stop = int(idx[first[full] + remaining[full] - 1].min()) + 1
            seen[act] += np.bincount(draws[:stop], minlength=len(active))
            t += stop
            exhausted = seen[act] >= lengths[act]
            if exhausted.any():
                active = [g for g, e in zip(active, exhausted) if not e]
            if t % snapshot_every == 0:
                snaps.append(seen.copy())
                snap_edges.append(t)
    if not snap_edges or snap_edges[-1] != t:
        snaps.append(seen.copy())
        snap_edges.append(t)
    return StreamLayout(np.asarray(snap_edges, dtype=np.int64), np.vstack(snaps), group_starts, order)
