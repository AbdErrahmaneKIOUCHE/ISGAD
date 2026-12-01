"""Synthetic growing directed typed multigraphs, for correctness checks and scaling measurements of the engine.

A stream is drawn from a typed, directed Chung-Lu model with heavy-tailed activities, so that the number of branch
classes of the growing graph can be steered from a handful to several thousands:

* a pool of ``n_vertices`` vertices; vertex ``v`` has a type ``tau(v)`` in ``0..n_types-1`` (Zipf law of exponent
  ``type_skew`` over the types, 0 = uniform), an out-activity ``a_out(v)`` and an in-activity ``a_in(v)``;
* activities are Pareto weights ``a = (1 - U)^(-1 / (alpha - 1))`` (density proportional to ``a^-alpha`` on
  ``[1, inf)``) with exponent ``alpha_out`` / ``alpha_in`` (``None`` = all activities 1, i.e. uniform), capped at
  ``max_activity`` times the median so that a single vertex cannot take every edge; the in- and out-activity of a
  vertex are drawn independently; a share ``sink_fraction`` of the vertices (chosen at random) are *sinks* whose
  out-activity is 0 (they only receive edges, as the files and sockets of a provenance graph, which keeps the number
  of classes low: most sinks have a small in-degree and no out-edge);
* each of the ``n_edges`` edges, independently and in stream order, picks its source with probability proportional to
  ``a_out`` and its target with probability proportional to ``a_in`` (self-loops and parallel edges are allowed);
  its type is drawn from a Zipf law of exponent ``label_skew`` over the ``n_labels`` edge types, permuted by a random
  permutation that depends on the pair (source type, target type), so that edge types are correlated with the
  vertex types, as in provenance graphs (a process writes files, a socket is read by a process, ...);
* a vertex enters the graph with its first edge (the stream order of first appearances follows the activities: the
  most active vertices appear first and keep growing).

Vertex types and edge types share one vocabulary of size ``vocab`` (``max(n_types, n_labels)`` by default), as in
:mod:`isgad.engine` (all types must be in ``0..L-1``). A larger ``vocab`` only pads the label dimension (the graph is
unchanged), which isolates the cost of the vocabulary size from that of the number of classes.

What steers the number of live branch classes A of the graph after t edges: A grows with t; more labels and types,
heavier tails (smaller alpha, which gives many vertices of distinct large degrees) and a larger vertex pool give more
classes. :func:`prefix_with_classes` finds the shortest prefix of a stream with a given number of classes.

The model is a generic random multigraph model, not a model of provenance graphs: it is used to vary one size
parameter at a time, not to predict the behaviour on real data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple

import numpy as np

from .branches import BranchClasses, class_histogram

__all__ = ["PRESETS", "SyntheticConfig", "generate_stream", "num_classes", "prefix_classes", "prefix_with_classes",
           "stream_classes"]

Edges = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters of :func:`generate_stream` (see the module docstring)."""

    n_vertices: int = 10_000
    n_edges: int = 100_000
    n_types: int = 4
    n_labels: int = 8
    alpha_out: Optional[float] = 2.1
    alpha_in: Optional[float] = 2.1
    label_skew: float = 1.0
    type_skew: float = 1.0
    max_activity: float = 1e4
    sink_fraction: float = 0.0
    vocab: Optional[int] = None

    @property
    def L(self) -> int:
        """Vocabulary size shared by vertex types and edge types."""
        v = max(self.n_types, self.n_labels)
        if self.vocab is not None:
            if self.vocab < v:
                raise ValueError(f"vocab = {self.vocab} is smaller than max(n_types, n_labels) = {v}")
            v = int(self.vocab)
        return v

    def with_(self, **kw) -> "SyntheticConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["L"] = self.L
        return d


def _zipf(k: int, s: float) -> np.ndarray:
    p = 1.0 / np.arange(1, k + 1, dtype=np.float64) ** float(s)
    return p / p.sum()


def _activities(rng: np.random.Generator, n: int, alpha: Optional[float], cap: float) -> np.ndarray:
    if alpha is None:
        return np.ones(n)
    if alpha <= 1.0:
        raise ValueError("the Pareto exponent alpha must be > 1")
    a = (1.0 - rng.random(n)) ** (-1.0 / (alpha - 1.0))
    return np.minimum(a, cap * np.median(a))


def _draw(rng: np.random.Generator, p: np.ndarray, size: int) -> np.ndarray:
    """Indices drawn i.i.d. from the probability vector p (inverse CDF, faster than Generator.choice for large n)."""
    c = np.cumsum(p)
    c /= c[-1]
    return np.minimum(np.searchsorted(c, rng.random(size), side="right"), p.size - 1).astype(np.int64)


def generate_stream(cfg: SyntheticConfig, seed=0) -> Edges:
    """Edge stream (src, src_type, dst, dst_type, e_type) of ``cfg.n_edges`` edges, all int64. Vertex ids are
    ``0..n_vertices-1`` (only the vertices that receive an edge appear in the graph)."""
    rng = np.random.default_rng(seed)
    n, E, T, Lb = int(cfg.n_vertices), int(cfg.n_edges), int(cfg.n_types), int(cfg.n_labels)
    if n < 1 or E < 0 or T < 1 or Lb < 1:
        raise ValueError("n_vertices, n_types and n_labels must be >= 1 and n_edges >= 0")
    vtype = _draw(rng, _zipf(T, cfg.type_skew), n)
    a_out = _activities(rng, n, cfg.alpha_out, cfg.max_activity)
    a_in = _activities(rng, n, cfg.alpha_in, cfg.max_activity)
    if cfg.sink_fraction > 0:
        if not 0 <= cfg.sink_fraction < 1:
            raise ValueError("sink_fraction must be in [0, 1)")
        sink = rng.random(n) < cfg.sink_fraction
        if sink.all():
            sink[0] = False
        a_out[sink] = 0.0
    src = _draw(rng, a_out / a_out.sum(), E)
    dst = _draw(rng, a_in / a_in.sum(), E)
    perms = np.stack([rng.permutation(Lb) for _ in range(T * T)])  # label order per (source type, target type)
    rank = _draw(rng, _zipf(Lb, cfg.label_skew), E)
    st, dt = vtype[src], vtype[dst]
    lab = perms[st * T + dt, rank]
    return src, st.astype(np.int64), dst, dt.astype(np.int64), lab.astype(np.int64)


def stream_classes(edges: Edges, L: int, n: Optional[int] = None) -> BranchClasses:
    """Branch classes of the graph of the first n edges (all edges by default)."""
    k = len(edges[0]) if n is None else int(n)
    return class_histogram(*(np.asarray(x)[:k] for x in edges), L)


def num_classes(edges: Edges, L: int, n: Optional[int] = None) -> int:
    """Number of distinct branches (live classes) of the graph of the first n edges."""
    return stream_classes(edges, L, n).size


def prefix_classes(edges: Edges, L: int, points) -> np.ndarray:
    """Number of classes of the prefixes with points[i] edges (sorted), computed in one incremental pass."""
    src, st, dst, dt, lab = (np.asarray(x, dtype=np.int64) for x in edges)
    points = np.asarray(points, dtype=np.int64)
    ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
    inv = inv.ravel()
    si, di = inv[: src.size], inv[src.size:]
    nv = ids.size
    vt = np.full(nv, -1, dtype=np.int64)
    cin = np.zeros((nv, L), dtype=np.int32)
    cout = np.zeros((nv, L), dtype=np.int32)
    seen = np.zeros(nv, dtype=bool)
    out = np.zeros(points.size, dtype=np.int64)
    prev = 0
    for i, q in enumerate(points):
        sl = slice(prev, int(q))
        np.add.at(cout, (si[sl], lab[sl]), 1)
        np.add.at(cin, (di[sl], lab[sl]), 1)
        vt[si[sl]] = st[sl]
        vt[di[sl]] = dt[sl]
        seen[si[sl]] = True
        seen[di[sl]] = True
        prev = int(q)
        rows = np.flatnonzero(seen)
        if rows.size:
            key = np.concatenate([vt[rows, None], cin[rows], cout[rows]], axis=1)
            out[i] = np.unique(key, axis=0).shape[0]
    return out


def prefix_with_classes(edges: Edges, L: int, target: int, grid: int = 64) -> int:
    """Shortest prefix length (on a geometric grid of the stream, then refined by bisection) whose graph has at least
    ``target`` branch classes; the whole stream if it never gets there."""
    E = len(edges[0])
    if E == 0:
        return 0
    pts = np.unique(np.geomspace(1, E, grid).astype(np.int64))
    counts = prefix_classes(edges, L, pts)
    hit = np.flatnonzero(counts >= target)
    if hit.size == 0:
        return E
    hi = int(pts[hit[0]])
    lo = int(pts[hit[0] - 1]) if hit[0] > 0 else 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if num_classes(edges, L, mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


#: Two presets used by scripts/bench_scaling.py.
#:
#: * ``hub``: hub-dominated graphs (95 % sink vertices, very heavy-tailed activities, skewed labels), in which the
#:   number of classes grows slowly with the number of edges, as in StreamSpot (about 500 classes after 30,000 edges
#:   and 800 after 100,000; StreamSpot graphs have 300 to 570 classes after 25,000 to 720,000 edges);
#: * ``diverse``: plain Chung-Lu graphs (no sinks, Pareto exponent 2.1, Zipf labels), in which almost every vertex of
#:   degree two or more has a branch of its own (about 500 classes after 2,300 edges and 2,600 after 15,000).
PRESETS = {
    "hub": SyntheticConfig(n_vertices=20_000, n_edges=100_000, n_types=3, n_labels=8, alpha_out=1.2, alpha_in=1.6,
                           label_skew=2.0, type_skew=1.0, max_activity=1e6, sink_fraction=0.95),
    "diverse": SyntheticConfig(n_vertices=10_000, n_edges=100_000, n_types=4, n_labels=8, alpha_out=2.1,
                               alpha_in=2.1, label_skew=1.0, type_skew=1.0),
}
