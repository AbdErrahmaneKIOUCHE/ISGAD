"""Evaluation of any per-stage graph representation on the LEADS protocol, with LEADS's own code.

The comparison that matters for ISGAD is the one with LEADS (Kiouche et al., Pattern Recognition 2021) on LEADS's
own protocol: StreamSpot, the sub-datasets ALL / GFC / YDC / YDG, the training graphs of the paper
(``data/splits/streamspot/train_<tau>.txt``), seed 23, test graphs streamed in groups of P = 50 with their edges
interleaved at random, a snapshot every 10,000 edges, stage-wise detection on the grid q_i = round(2^(i/4)) and the
metrics of ``leads.evaluation``. This module turns a *vector file* (one representation of every graph state of a
setting, see below) into a LEADS run directory and evaluates it with ``leads.pipeline.evaluate_run``, so that
``summary.json``, ``metrics.csv``, ``final_scores.csv`` and ``leads summarize --stream`` are exactly those of a
``leads run`` whose engine would have produced these states.

Vector file (``.npz``)
    ``gids`` (G,) ascending; ``lengths`` (G,) edges of every graph as LEADS counts them; ``ptr`` (G + 1,), rows of
    graph ``gids[i]`` are ``ptr[i]:ptr[i + 1]``; ``q`` (R,) the state of a row is the graph after its first q edges
    (every stage of ``leads.stages.stages`` below the length of the graph, then the complete graph);
    ``X`` (R, d); ``train_gids``; ``prototype_gids`` (graphs used as prototypes by the representation: their
    states are in-sample, they are left out of every reference set); ``feature_names`` (d,); ``meta`` (JSON).

What is LEADS code and what is not
    * split (``leads.splits.make_split``), original model (``leads.clustering.fit`` on the complete training
      graphs), stage models and their thresholds (``leads.pipeline.fit_stage_models``, unchanged: its call to
      ``leads-core prefixes`` is served from the vector file), prefix vectors (``leads.pipeline.prefix_vectors``,
      same), classification (``CentreModel.classify``, bit-for-bit the rule of ``leads-core``) and the whole
      evaluation (``leads.pipeline.evaluate_run``) are LEADS's own functions, imported;
    * re-implemented here: the streaming part of ``leads-core detect --stage-models`` (``stream_layout`` and
      ``write_detection``). The layout reproduces the engine exactly: ``std::mt19937_64`` seeded with the seed,
      the test graphs with edges shuffled by Fisher-Yates (``Rng::shuffle``), groups of P graphs, inside a group the
      next edge taken from a graph drawn uniformly among the active ones (``Rng::below``, rejection sampling), a
      complete graph leaving the group. A graph that has received n edges carries the decision of the stage model of
      the largest stage q <= n (it is classified when its edge count reaches q and keeps its state until the next
      stage, also after its last edge: a complete graph whose length is not a stage keeps its last stage state);
      the stage list runs up to 2^32 edges and stages >= q_last use the original model. ``snapshots.bin``,
      ``snapshot_stages.bin`` and ``detect_stats.json`` (per-graph ``complete_at`` and ``first_alarm_edges``) have
      the engine's format. ``scripts/leads_protocol_gate.py`` checks all of it against ``leads run`` byte for
      byte on LEADS's own vectors. Timing fields of ``detect_stats.json`` (``stream_seconds``, ``edges_per_second``,
      ``load_seconds``, ``max_rss_mb``) are null: no engine was timed.

Backends
    ``leads-cluster`` / ``leads-oof``
        LEADS's detector on the given representation: original model = k-medoids clusters of the complete
        training graphs, one k-medoids model per stage q < q_last with the per-cluster thresholds of LEADS
        (``cluster``) or one out-of-fold threshold per stage (``oof``, ``stagewise.threshold: oof``); ranking score
        ``auto`` = distance / threshold of the cluster in the model of the stage, as in LEADS.
    ``external``
        ISGAD's stage-wise detectors (:mod:`isgad.detectors`, reference states and out-of-fold thresholds exactly as
        :func:`isgad.experiment.evaluate_stagewise`: one :class:`StageModel` per stage on the states of the
        reference graphs after min(q, |E_G|) edges, folds of whole training graphs, alarm iff score > threshold,
        scores at the tie rule of :func:`isgad.evaluation.round_scores`). The detector enters LEADS's evaluation as a
        one-dimensional representation: the state of test graph G at stage q is the number r(G, q) below, and the
        model of every stage is one cluster centred at 0 whose effective threshold (threshold + 1e-9, the
        tolerance of the stage models) is theta_q, so that LEADS's distance is r and LEADS's decision is
        r > theta_q. r is built so that r > theta_q exactly when ISGAD alarms (checked on every state: values
        within float rounding of the boundary are moved to the boundary's side given by the alarm), so the
        decisions, FPR / FNR / BACC / F1, the alarms along the stream, the detection delays and
        ``first_alarm_edges`` are ISGAD's own; only the ranking score of AP / AUC is a choice:

        * ``rank="ratio"`` (default; LEADS's convention for stage-wise runs: score / threshold of its stage model,
          > 1 iff alarmed, comparable across stages): theta_q = 1 and r = exp(s - T_q) for ``lof`` (s = log LOF,
          so r = LOF / LOF threshold), r = s / (T_q + 1e-9) for the non-negative scores (``knn`` distance,
          ``iforest``), T_q the out-of-fold threshold of stage q. Evaluated with ``evaluation.score: ratio``.
        * ``rank="raw"``: r = s - c with c = min(0, smallest score) (ISGAD's own stream ranking, the raw score of
          the stage model of each graph, as :func:`isgad.experiment.evaluate_stagewise`), theta_q = T_q - c.
          Evaluated with ``evaluation.score: distance``; ``leads summarize`` then hides AP / AUC along the stream
          (stage models on different scales), they remain in summary.json.

        Within one stage both encodings are increasing functions of s, so the prefix-matched AUC / AP (all graphs
        at the same stage) are the same as ISGAD's. The static metrics (``summary["static"]``) are those of ISGAD's
        static detector (complete test graphs against the complete reference graphs), encoded the same way.

    The original LEADS detector (every test graph classified after each of its edges by the model of the complete
    graphs) needs the state after every edge, not only at the stages: it cannot be computed from a vector file and
    is not offered.

Reference sets (all backends): the training graphs of the split minus ``prototype_gids`` of the vector file (their
states are 0-distance to themselves, they would set the thresholds); LEADS's own vectors have no prototype graph.

Ties: ``tie_report`` recomputes the AUC of every snapshot with the ranking scores of the run rounded by
:func:`isgad.evaluation.round_scores` (6 significant digits, then 6 decimals) and reports the largest change, the
change of the mean over the stream, before the first complete attack and at the end, and the number of snapshots
whose rounded ranking ties an attack with a benign graph, so that an AUC decided by floating-point noise between
identical states is visible (``harness.json`` and ``summary["harness"]["ties"]``; the LEADS metrics themselves are
left as LEADS computes them, on the float32 scores of snapshots.bin).

Command line: ``scripts/leads_protocol.py`` (evaluate vector files, summarize runs); exactness gate:
``scripts/leads_protocol_gate.py``; fast test: ``tests/test_leadsproto.py``.
"""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from unittest import mock

import numpy as np
import yaml

__all__ = ["VectorFile", "load_vectors", "save_vectors", "Layout", "stream_layout", "write_detection",
           "isgad_stage_scores", "evaluate", "tie_report", "leads_config", "leads_run_vectors", "compare_runs",
           "compare_summaries", "embedding_difference", "BACKENDS", "RANKS"]

BACKENDS = ("leads-cluster", "leads-oof", "external")
RANKS = ("ratio", "raw")


def _leads():
    import leads.clustering
    import leads.config
    import leads.evaluation
    import leads.pipeline
    import leads.splits
    import leads.stages

    return leads


def _default_config() -> Path:
    from leads.config import project_root

    return project_root() / "configs" / "streamspot_stagewise.yaml"


# ----------------------------------------------------------------------------------------------- vector files --
@dataclass
class VectorFile:
    gids: np.ndarray
    lengths: np.ndarray
    ptr: np.ndarray
    q: np.ndarray
    X: np.ndarray
    train_gids: np.ndarray
    prototype_gids: np.ndarray
    feature_names: List[str]
    meta: Dict[str, Any]
    path: Optional[Path] = None
    index: Dict[int, int] = field(init=False, repr=False)

    def __post_init__(self):
        self.index = {int(g): i for i, g in enumerate(self.gids.tolist())}

    @property
    def dim(self) -> int:
        return int(self.X.shape[1])

    def length(self, g: int) -> int:
        return int(self.lengths[self.index[int(g)]])

    def rows(self, g: int) -> Tuple[np.ndarray, np.ndarray]:
        i = self.index[int(g)]
        a, b = int(self.ptr[i]), int(self.ptr[i + 1])
        return self.q[a:b], self.X[a:b]

    def state(self, g: int, n: int) -> np.ndarray:
        """State after exactly n edges (n must be a stored row)."""
        qs, V = self.rows(g)
        pos = int(np.searchsorted(qs, n))
        if pos >= qs.size or qs[pos] != n:
            raise KeyError(f"graph {g}: no state after {n} edges in {self.path}")
        return V[pos]

    def complete(self, g: int) -> np.ndarray:
        i = self.index[int(g)]
        return self.X[int(self.ptr[i + 1]) - 1]

    def prefix_dict(self, gids: Sequence[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """{gid: (q, vectors)}, the format of ``leads.stages.read_prefix_vectors``."""
        return {int(g): self.rows(g) for g in gids}

    def select(self, columns: Optional[Sequence[Union[int, str]]]) -> "VectorFile":
        """The same states restricted to some columns (indices or feature names)."""
        if columns is None:
            return self
        idx = []
        for c in columns:
            if isinstance(c, str) and not c.lstrip("-").isdigit():
                if c not in self.feature_names:
                    raise KeyError(f"unknown feature {c!r}; available: {self.feature_names}")
                idx.append(self.feature_names.index(c))
            else:
                idx.append(int(c))
        meta = dict(self.meta, columns=[self.feature_names[i] for i in idx])
        return VectorFile(self.gids, self.lengths, self.ptr, self.q, np.ascontiguousarray(self.X[:, idx]),
                          self.train_gids, self.prototype_gids, [self.feature_names[i] for i in idx], meta, self.path)


def load_vectors(path: Union[str, Path], check: bool = True) -> VectorFile:
    """Reads a vector file of the shared contract and checks its structure."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in ("gids", "lengths", "ptr", "q", "X") if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        meta_raw = str(z["meta"]) if "meta" in z.files else "{}"
        vf = VectorFile(
            gids=z["gids"].astype(np.int64), lengths=z["lengths"].astype(np.int64), ptr=z["ptr"].astype(np.int64),
            q=z["q"].astype(np.int64), X=np.ascontiguousarray(z["X"], dtype=np.float64),
            train_gids=z["train_gids"].astype(np.int64) if "train_gids" in z.files else np.zeros(0, np.int64),
            prototype_gids=(z["prototype_gids"].astype(np.int64) if "prototype_gids" in z.files
                            else np.zeros(0, np.int64)),
            feature_names=[str(s) for s in z["feature_names"]] if "feature_names" in z.files else [],
            meta=json.loads(meta_raw) if meta_raw.strip() else {}, path=path)
    if not vf.feature_names:
        vf.feature_names = [f"x{j}" for j in range(vf.dim)]
    if check:
        check_vectors(vf)
    return vf


def check_vectors(vf: VectorFile) -> None:
    from leads.stages import stages

    G = vf.gids.size
    if vf.lengths.shape != (G,) or vf.ptr.shape != (G + 1,) or vf.ptr[0] != 0 or vf.ptr[-1] != vf.q.size:
        raise ValueError(f"{vf.path}: inconsistent gids / lengths / ptr / q")
    if vf.X.ndim != 2 or vf.X.shape[0] != vf.q.size or len(vf.feature_names) != vf.X.shape[1]:
        raise ValueError(f"{vf.path}: X must be (R, d) with d feature names")
    if np.any(np.diff(vf.gids) <= 0):
        raise ValueError(f"{vf.path}: gids must be strictly increasing")
    if not np.all(np.isfinite(vf.X)):
        raise ValueError(f"{vf.path}: non-finite values in X")
    for i, g in enumerate(vf.gids.tolist()):
        qs = vf.q[vf.ptr[i]:vf.ptr[i + 1]]
        L = int(vf.lengths[i])
        if qs.size == 0 or qs[-1] != L or np.any(np.diff(qs) <= 0) or qs[0] < 1:
            raise ValueError(f"{vf.path}: graph {g}: rows must be strictly increasing and end with q = |E_G| = {L}")
        grid = stages(L, 4)
        need = grid[grid < L]
        if not np.all(np.isin(need, qs)):
            raise ValueError(f"{vf.path}: graph {g}: missing stages {need[~np.isin(need, qs)][:5].tolist()}")


def save_vectors(path: Union[str, Path], gids, lengths, rows: Dict[int, Tuple[np.ndarray, np.ndarray]],
                 train_gids, prototype_gids, feature_names: Sequence[str], meta: Dict[str, Any]) -> Path:
    """Writes a vector file of the contract from {gid: (q, vectors)}."""
    gids = np.asarray(sorted(int(g) for g in gids), dtype=np.int64)
    L = {int(g): int(n) for g, n in zip(np.asarray(list(rows)), [rows[g][0][-1] for g in rows])}
    lens = np.array([int(lengths[g]) if isinstance(lengths, dict) else L[int(g)] for g in gids], dtype=np.int64)
    qs = [np.asarray(rows[int(g)][0], dtype=np.int64) for g in gids]
    Xs = [np.asarray(rows[int(g)][1], dtype=np.float64) for g in gids]
    ptr = np.concatenate([[0], np.cumsum([q.size for q in qs])]).astype(np.int64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, gids=gids, lengths=lens, ptr=ptr, q=np.concatenate(qs), X=np.vstack(Xs),
             train_gids=np.asarray(sorted(int(g) for g in train_gids), dtype=np.int64),
             prototype_gids=np.asarray(sorted(int(g) for g in prototype_gids), dtype=np.int64),
             feature_names=np.asarray(list(feature_names), dtype=str), meta=np.asarray(json.dumps(meta)))
    return path


# -------------------------------------------------------------------------------- stream layout (leads-core) --
_NUMBA_LAYOUT = None


def _layout_kernel():
    """numba kernel: std::mt19937_64 + Rng::below / Rng::shuffle of leads-core (core/rng.hpp) and the group
    interleaving of `leads-core detect` (core/main.cpp)."""
    global _NUMBA_LAYOUT
    if _NUMBA_LAYOUT is not None:
        return _NUMBA_LAYOUT
    import numba

    UM = np.uint64(0xFFFFFFFF80000000)
    LM = np.uint64(0x7FFFFFFF)
    MATRIX_A = np.uint64(0xB5026F5AA96619E9)
    D = np.uint64(0x5555555555555555)
    B = np.uint64(0x71D67FFFEDA60000)
    C = np.uint64(0xFFF7EEE000000000)
    F = np.uint64(6364136223846793005)
    ONE = np.uint64(1)
    ZERO = np.uint64(0)
    S29, S17, S37, S43, S62 = np.uint64(29), np.uint64(17), np.uint64(37), np.uint64(43), np.uint64(62)

    @numba.njit(cache=False)
    def mt_seed(seed):
        mt = np.empty(312, dtype=np.uint64)
        mt[0] = seed
        for i in range(1, 312):
            prev = mt[i - 1]
            mt[i] = F * (prev ^ (prev >> S62)) + np.uint64(i)
        return mt

    @numba.njit(cache=False)
    def mt_next(mt, st):
        if st[0] >= 312:
            for i in range(312):
                y = (mt[i] & UM) | (mt[(i + 1) % 312] & LM)
                v = mt[(i + 156) % 312] ^ (y >> ONE)
                if (y & ONE) != ZERO:
                    v ^= MATRIX_A
                mt[i] = v
            st[0] = 0
        x = mt[st[0]]
        st[0] += 1
        x ^= (x >> S29) & D
        x ^= (x << S17) & B
        x ^= (x << S37) & C
        x ^= x >> S43
        return x

    @numba.njit(cache=False)
    def below(mt, st, n):
        nn = np.uint64(n)
        threshold = (ZERO - nn) % nn
        while True:
            r = mt_next(mt, st)
            if r >= threshold:
                return np.int64(r % nn)

    @numba.njit(cache=False)
    def layout(lengths, order, group_size, snapshot_every, seed, n_snap_max):
        mt = mt_seed(np.uint64(seed))
        st = np.full(1, 312, dtype=np.int64)
        m = order.size
        for i in range(m, 1, -1):  # Rng::shuffle (Fisher-Yates)
            j = below(mt, st, i)
            t = order[i - 1]
            order[i - 1] = order[j]
            order[j] = t
        n = lengths.size
        offset = np.zeros(n, dtype=np.int64)
        complete_at = np.full(n, -1, dtype=np.int64)
        seen = np.zeros((n_snap_max, n), dtype=np.int64)
        snap_edges = np.zeros(n_snap_max, dtype=np.int64)
        n_groups = (m + group_size - 1) // group_size
        group_start = np.zeros(n_groups, dtype=np.int64)
        active = np.empty(group_size, dtype=np.int64)
        edges_seen = 0
        ns = 0
        gi = 0
        for start in range(0, m, group_size):
            group_start[gi] = edges_seen
            gi += 1
            na = 0
            for i in range(start, min(m, start + group_size)):
                active[na] = order[i]
                na += 1
            while na > 0:
                a = below(mt, st, na)
                g = active[a]
                offset[g] += 1
                edges_seen += 1
                if edges_seen % snapshot_every == 0:
                    snap_edges[ns] = edges_seen
                    seen[ns, :] = offset
                    ns += 1
                if offset[g] == lengths[g]:
                    complete_at[g] = edges_seen
                    for t in range(a, na - 1):
                        active[t] = active[t + 1]
                    na -= 1
        if edges_seen % snapshot_every != 0 or ns == 0:
            snap_edges[ns] = edges_seen
            seen[ns, :] = offset
            ns += 1
        return order, snap_edges[:ns], seen[:ns], complete_at, group_start, edges_seen

    _NUMBA_LAYOUT = (layout, mt_seed, mt_next, below)
    return _NUMBA_LAYOUT


def mt19937_64(seed: int, n: int) -> np.ndarray:
    """First n outputs of std::mt19937_64(seed) (used by the tests)."""
    _, mt_seed, mt_next, _ = _layout_kernel()
    mt = mt_seed(np.uint64(seed))
    st = np.full(1, 312, dtype=np.int64)
    return np.array([mt_next(mt, st) for _ in range(n)], dtype=np.uint64)


@dataclass
class Layout:
    """Stream of `leads-core detect`: test graphs in the order of the test-gid file."""

    gids: np.ndarray  # (n,)
    lengths: np.ndarray  # (n,) edges of every test graph
    order: np.ndarray  # shuffled indices of the graphs with edges (stream order of the graphs)
    edges: np.ndarray  # (S,) stream position of every snapshot
    seen: np.ndarray  # (S, n) edges of every graph seen at every snapshot
    complete_at: np.ndarray  # (n,) stream position right after the last edge of every graph (-1: no edge)
    group_start: np.ndarray  # stream position of the first edge of every group
    total: int


def stream_layout(gids: Sequence[int], lengths: Sequence[int], group_size: int, snapshot_every: int,
                  seed: int) -> Layout:
    """Exact replay of the interleaving of `leads-core detect --group-size P --snapshot-every E --seed s`."""
    layout, *_ = _layout_kernel()
    lengths = np.asarray(lengths, dtype=np.int64)
    order = np.flatnonzero(lengths > 0).astype(np.int64)
    total = int(lengths.sum())
    n_snap_max = total // int(snapshot_every) + 1
    order, edges, seen, complete_at, group_start, n_edges = layout(
        lengths, order.copy(), int(group_size), int(snapshot_every), int(seed), n_snap_max)
    assert n_edges == total
    return Layout(np.asarray(gids, dtype=np.int64), lengths, order, edges, seen, complete_at, group_start, total)


# ---------------------------------------------------------------------------------- detection (stage-wise) --
def _snapshot_dtype(n: int) -> np.dtype:
    return np.dtype([("edges", "<u8"), ("score", "<f4", (n,)), ("cluster", "<i4", (n,)), ("anomaly", "u1", (n,))])


def write_detection(run_dir: Path, layout: Layout, stage_list: np.ndarray, model_index: np.ndarray, models,
                    state_of: Callable[[int, int], np.ndarray], complete_of: Optional[Callable[[int], np.ndarray]],
                    snapshot_every: int, group_size: int, seed: int, num_prototypes: int) -> Dict[str, Any]:
    """Stage-wise detection of `leads-core detect --stage-models` on given states.

    state_of(i, q): vector of test graph i (index in layout.gids) after q edges, for every stage q <= its length;
    models[model_index[j]] classifies the graphs that reach stage_list[j] (``classify(X, leads.stages.TOLERANCE)``).
    Writes snapshots.bin, snapshot_stages.bin, detect_stats.json and (with complete_of) test_vectors.tsv.
    Returns the per-(graph, stage) decision table."""
    from leads.stages import TOLERANCE

    run_dir = Path(run_dir)
    stage_list = np.asarray(stage_list, dtype=np.int64)
    n = layout.gids.size
    lengths = layout.lengths
    n_stage = np.searchsorted(stage_list, lengths, side="right")  # stages reached by every graph
    J = int(n_stage.max()) if n else 0
    score = np.full((n, max(J, 1)), np.nan, dtype=np.float32)
    distance = np.full((n, max(J, 1)), np.nan, dtype=np.float64)
    cluster = np.full((n, max(J, 1)), -2, dtype=np.int32)
    anomaly = np.zeros((n, max(J, 1)), dtype=np.uint8)
    for j in range(J):
        rows = np.flatnonzero(n_stage > j)
        q = int(stage_list[j])
        X = np.vstack([np.asarray(state_of(int(i), q), dtype=np.float64) for i in rows])
        d, cl, an = models[int(model_index[j])].classify(X, TOLERANCE)
        distance[rows, j] = d
        score[rows, j] = d.astype(np.float32)
        cluster[rows, j] = cl
        anomaly[rows, j] = an
    jidx = np.searchsorted(stage_list, layout.seen, side="right") - 1  # (S, n): stage of the last classification
    S = layout.edges.size
    rec = np.zeros(S, dtype=_snapshot_dtype(n))
    rec["edges"] = layout.edges.astype(np.uint64)
    cols = np.arange(n)[None, :]
    jj = np.maximum(jidx, 0)
    unseen = jidx < 0
    sc = score[cols, jj]
    sc[unseen] = np.nan
    cl = cluster[cols, jj]
    cl[unseen] = -2
    an = anomaly[cols, jj]
    an[unseen] = 0
    rec["score"], rec["cluster"], rec["anomaly"] = sc, cl, an
    rec.tofile(run_dir / "snapshots.bin")
    st = np.zeros(S, dtype=np.dtype([("edges", "<u8"), ("stage", "<i4", (n,))]))
    st["edges"] = layout.edges.astype(np.uint64)
    st["stage"] = jidx.astype(np.int32)
    st.tofile(run_dir / "snapshot_stages.bin")

    first_alarm = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        hit = np.flatnonzero(anomaly[i, :n_stage[i]])
        if hit.size:
            first_alarm[i] = int(stage_list[hit[0]])
    num_clusters = int(models[int(model_index[-1])].k)
    stats = {
        "version": "isgad.leadsproto",
        "num_test_graphs": int(n),
        "num_edges": int(layout.total),
        "num_snapshots": int(S),
        "snapshot_every": int(snapshot_every),
        "group_size": int(group_size),
        "seed": int(seed),
        "num_prototypes": int(num_prototypes),
        "num_clusters": num_clusters,
        "stage_mode": True,
        "num_stages": int(stage_list.size),
        "num_stage_models": int(len(models)),
        "num_classifications": int(n_stage.sum()),
        "load_seconds": None,
        "stream_seconds": None,
        "edges_per_second": None,
        "max_rss_mb": None,
        "group_start_edges": [int(x) for x in layout.group_start],
        "missing_gids": [int(g) for g, L in zip(layout.gids, lengths) if L <= 0],
        "gids": [int(g) for g in layout.gids],
        "graph_num_edges": [int(x) for x in lengths],
        "complete_at": [int(x) for x in layout.complete_at],
        "first_alarm_edges": [int(x) for x in first_alarm],
    }
    with open(run_dir / "detect_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    if complete_of is not None:
        with open(run_dir / "test_vectors.tsv", "w") as fh:
            for i in layout.order:
                fh.write(_vector_line([int(layout.gids[i])], complete_of(int(i))))
    return {"score": score, "distance": distance, "cluster": cluster, "anomaly": anomaly, "n_stage": n_stage,
            "first_alarm_edges": first_alarm}


def _vector_line(head: Sequence[int], v: np.ndarray) -> str:
    return "\t".join([str(int(h)) for h in head] + [repr(float(x)) for x in np.asarray(v, dtype=np.float64)]) + "\n"


# ------------------------------------------------------------------- leads-core `prefixes` from a vector file --
def _arg(args: List[str], key: str) -> Optional[str]:
    return args[args.index(key) + 1] if key in args else None


def _unique_gids(path: str) -> List[int]:
    from leads.splits import read_gid_file

    out, seen = [], set()
    for g in read_gid_file(Path(path)):
        if g not in seen:
            seen.add(g)
            out.append(int(g))
    return out


class PrefixServer:
    """Stands in for `leads-core prefixes` inside LEADS's own Python functions (``fit_stage_models``,
    ``prefix_vectors``): writes the requested prefix vectors from a provider instead of embedding edges.

    rows_of(gid) -> (q, vectors) of every stored state of the graph (complete graph last), or None if unknown."""

    def __init__(self, rows_of: Callable[[int], Optional[Tuple[np.ndarray, np.ndarray]]]):
        self.rows_of = rows_of
        self.calls: List[List[str]] = []

    def __call__(self, args, log=None, echo: bool = True) -> None:
        args = [str(a) for a in args]
        self.calls.append(args)
        if not args or args[0] != "prefixes":
            raise RuntimeError(f"leadsproto: unexpected leads-core call {args[:1]}")
        complete = "--complete" in args
        with open(_arg(args, "--stages")) as fh:
            stage_list = np.array([int(t) for line in fh for t in line.split("#", 1)[0].split()], dtype=np.int64)
        out_path = _arg(args, "--vectors-out")
        n_lines = 0
        with open(out_path, "w") as fh:
            for g in _unique_gids(_arg(args, "--gids")):
                r = self.rows_of(g)
                if r is None:
                    continue
                qs, V = r
                L = int(qs[-1])
                keep = np.isin(qs, stage_list)
                if complete:
                    keep[-1] = True
                for q, v in zip(qs[keep], V[keep]):
                    fh.write(_vector_line([g, int(q)], v))
                    n_lines += 1
        if log is not None:
            log.write(f"[leadsproto] prefixes served from the vector file: {n_lines} vectors -> {out_path}\n")


# --------------------------------------------------------------------------------------- ISGAD detectors --
def isgad_stage_scores(vf: VectorFile, train: Sequence[int], test: Sequence[int], kind: str = "lof", k: int = 5,
                       alpha: float = 0.01, folds: int = 5, seed: int = 23, tie_rule: bool = True,
                       standardize: bool = False, exclude: Sequence[int] = (), per_doubling: int = 4) -> Dict[str, Any]:
    """Scores and alarms of ISGAD's stage-wise detector on the states of `vf`, exactly as
    :func:`isgad.experiment.evaluate_stagewise` computes them (reference graphs = `train` minus `exclude`, one fold
    assignment of all training graphs, one :class:`StageModel` per stage q <= the longest test graph on the states
    after min(q, |E_G|) edges, and the static model on the complete graphs)."""
    from .detectors import StageModel, StagewiseDetector, fold_assignment, stages

    train = [int(g) for g in train]
    test = [int(g) for g in test]
    fold_of = fold_assignment(np.array(train), folds, seed)
    ex = {int(g) for g in exclude}
    refg = [g for g in train if g not in ex]
    tlen = {g: vf.length(g) for g in train}
    lengths = np.array([vf.length(g) for g in test], dtype=np.int64)
    max_len = max(vf.length(g) for g in train + test)
    grid = stages(max_len, per_doubling)
    sm = StageModel(kind, k, alpha, folds, seed, standardize=standardize, tie_rule=tie_rule).fit(
        np.vstack([vf.complete(g) for g in refg]), np.array(refg), fold_of)
    static_score = sm.score(np.vstack([vf.complete(g) for g in test]))
    needed = sorted(set(int(q) for L in lengths for q in grid[grid <= L]))
    ref = {q: (np.vstack([vf.state(g, min(q, tlen[g])) for g in refg]), np.array(refg)) for q in needed}
    det = StagewiseDetector(kind, k, alpha, folds, seed, standardize=standardize, tie_rule=tie_rule).fit(ref, fold_of)
    S = {}
    for q in needed:
        ok = np.flatnonzero(lengths >= q)
        S[q] = (ok, det.score(q, np.vstack([vf.state(test[i], q) for i in ok])))
    return {
        "grid": grid, "needed": needed, "scores": S, "thresholds": {q: float(det.threshold(q)) for q in needed},
        "static_score": static_score, "static_threshold": float(sm.threshold),
        "static_alarm": sm.alarm(static_score),
        "k_effective": ({"static": sm.k_effective, "stages": {q: det.k_effective(q) for q in needed}}
                        if kind in ("lof", "knn") else None),
        "reference_graphs": refg, "folds": {int(g): int(f) for g, f in fold_of.items()},
    }


def _boundary(theta: float, tolerance: float) -> Tuple[float, float]:
    """(threshold t, effective boundary b): the double t such that LEADS's decision rule ``distance > t +
    tolerance`` is ``distance > theta`` (b = t + tolerance in floating point; theta itself when found)."""
    if tolerance == 0.0:
        return float(theta), float(theta)
    t = float(theta) - tolerance
    for _ in range(200):
        b = float(np.float64(t) + tolerance)
        if b == theta:
            return t, b
        t = float(np.nextafter(t, np.inf if b < theta else -np.inf))
    return t, float(np.float64(t) + tolerance)


def _encode(s: np.ndarray, alarm: np.ndarray, T: float, rank: str, kind: str, shift: float,
            tolerance: float) -> Tuple[np.ndarray, float]:
    """One-dimensional state r of ISGAD scores s (threshold T) and the threshold t of its one-cluster model, with
    r > t + tolerance exactly for the alarms (see the module docstring). `tolerance`: that of the LEADS decision
    rule where the model is used (1e-9 for the stage models, 0 for the static model)."""
    from leads.stages import TOLERANCE

    s = np.asarray(s, dtype=np.float64)
    if rank == "ratio":
        if kind == "lof":
            r = np.exp(s - T)
        else:
            if np.any(s < 0) or T < 0:
                raise ValueError(f"rank='ratio' needs non-negative scores for detector {kind!r} (use rank='raw')")
            r = s / (T + TOLERANCE)
        theta = 1.0
    else:
        r = s - shift
        theta = float(T - shift)
    t, b = _boundary(theta, tolerance)
    up = float(np.nextafter(np.float32(b), np.float32(np.inf)))
    r = np.where(alarm, np.maximum(r, up), np.minimum(r, b))
    if np.any(r < 0) or not np.all(np.isfinite(r)):
        raise ValueError("encoded scores must be finite and non-negative")
    return r, t


class _OneCluster:
    """A one-cluster model of dimension 1 centred at 0 (CentreModel), with threshold t."""

    def __new__(cls, t: float):
        from leads.clustering import CentreModel

        return CentreModel(centroids=np.zeros((1, 1)), thresholds=np.array([float(t)]))


# ------------------------------------------------------------------------------------------- configuration --
def leads_config(subset: Optional[str], tau: float, seed: int = 23, group_size: int = 50,
                 threshold: str = "cluster", workers: int = 1, config: Optional[Union[str, Path]] = None,
                 overrides: Sequence[str] = ()) -> Dict[str, Any]:
    """Configuration of `leads run <config> --subset .. --tau .. --seed .. --group-size .. [--set ...]`."""
    from leads.config import load_config

    over = [f"experiment.subset={subset}" if subset else "experiment.subset=null", f"experiment.tau={tau}",
            f"experiment.seed={seed}", f"stream.group_size={group_size}", "stagewise.enabled=true",
            f"stagewise.threshold={threshold}", f"stagewise.workers={workers}", *overrides]
    return load_config(str(config or _default_config()), over)


def _environment() -> Dict[str, Any]:
    import leads

    from . import __version__

    return {"isgad": __version__, "leads": leads.__version__, "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform()}


# ----------------------------------------------------------------------------------------------- evaluate --
def evaluate(vectors: Union[str, Path, VectorFile], backend: str, run_dir: Union[str, Path],
             subset: Optional[str] = None, tau: Optional[float] = None, seed: int = 23, group_size: int = 50,
             config: Optional[Union[str, Path]] = None, overrides: Sequence[str] = (), workers: int = 1,
             detector: str = "lof", k: int = 5, alpha: float = 0.01, folds: int = 5, tie_rule: bool = True,
             standardize: bool = False, rank: str = "ratio", columns: Optional[Sequence[Union[int, str]]] = None,
             original_vectors: Optional[Union[str, Path]] = None, exclude_prototypes: bool = True,
             representation: Optional[str] = None, echo: bool = False, ties: bool = True) -> Dict[str, Any]:
    """Evaluates the states of a vector file on the LEADS protocol into a LEADS run directory; returns summary.json.

    subset / tau default to the vector file's meta. `original_vectors`: a ``train_vectors.tsv`` (LEADS's batch
    embedding of the complete training graphs) to fit the original model on instead of the complete rows of the
    vector file (gate only: LEADS's engine computes the complete training graphs with its batch code, the vector
    file holds those of its streaming code, which can differ in the last bits)."""
    L = _leads()
    t_start = time.perf_counter()
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if rank not in RANKS:
        raise ValueError(f"rank must be one of {RANKS}")
    vf = vectors if isinstance(vectors, VectorFile) else load_vectors(vectors)
    vf = vf.select(columns)
    subset = subset if subset is not None else vf.meta.get("subset")
    tau = float(tau if tau is not None else vf.meta.get("tau"))
    if tau > 1:
        tau /= 100.0
    rep = representation or vf.meta.get("rep") or (vf.path.parent.name if vf.path else "vectors")
    threshold_rule = "oof" if backend == "leads-oof" else "cluster"
    extra = list(overrides)
    if backend == "external":
        extra.append(f"evaluation.score={'ratio' if rank == 'ratio' else 'distance'}")
    cfg = leads_config(subset, tau, seed, group_size, threshold_rule, workers, config, extra)
    cfg["embedding"]["M"] = int(vf.dim)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(cfg["_config_dir"]) if cfg.get("_config_dir") else None
    dataset = L.config.Dataset(cfg, base_dir)
    harness: Dict[str, Any] = {
        "representation": rep, "backend": backend, "vectors": str(vf.path) if vf.path else None,
        "vector_meta": vf.meta, "dimension": vf.dim, "feature_names": vf.feature_names,
        "columns": None if columns is None else [str(c) for c in columns],
        "exclude_prototypes": bool(exclude_prototypes),
    }
    saved = {kk: v for kk, v in cfg.items() if not kk.startswith("_")}
    saved["harness"] = {kk: harness[kk] for kk in ("representation", "backend", "vectors", "columns")}
    saved["harness"]["note"] = ("written by isgad.leadsproto from a vector file: `leads evaluate` works on this "
                                "directory, `leads run` on this file would run LEADS itself")
    with open(run_dir / "config.yaml", "w") as fh:
        yaml.safe_dump(saved, fh, sort_keys=False)

    timings: Dict[str, float] = {}
    with open(run_dir / "log.txt", "w") as log:

        def say(msg: str) -> None:
            log.write(msg + "\n")
            log.flush()
            if echo:
                print(msg, flush=True)

        say(f"== isgad.leadsproto | {rep} | backend {backend} | run {run_dir}")
        split = L.splits.make_split(dataset, cfg["experiment"].get("subset"), tau, seed,
                                    cfg["experiment"].get("split_file"), base_dir)
        train_path, test_path = split.write(run_dir)
        train_all = [int(g) for g, _ in split.train]
        test = [int(g) for g in split.test]
        missing = [g for g in train_all + test if g not in vf.index]
        if missing:
            raise ValueError(f"{vf.path}: no state for graphs {missing[:10]} ({len(missing)} missing)")
        if vf.train_gids.size and set(vf.train_gids.tolist()) != set(train_all):
            raise ValueError(f"{vf.path}: train_gids differ from the split of {subset} tau={tau}")
        protos = {int(g) for g in vf.prototype_gids.tolist()} if exclude_prototypes else set()
        ref = [g for g in train_all if g not in protos]
        harness["reference_graphs"] = len(ref)
        harness["excluded_prototypes"] = sorted(g for g in protos if g in set(train_all))
        say(f"[split] subset={subset} tau={tau}: {len(train_all)} training graphs ({len(ref)} reference graphs, "
            f"{len(train_all) - len(ref)} prototype graphs left out), {len(test)} test graphs")
        test_len = np.array([vf.length(g) for g in test], dtype=np.int64)
        t = time.perf_counter()
        layout = stream_layout(test, test_len, int(cfg["stream"]["group_size"]), int(cfg["stream"]["snapshot_every"]),
                               seed)
        timings["layout"] = time.perf_counter() - t
        detect_extra = dict(snapshot_every=int(cfg["stream"]["snapshot_every"]),
                            group_size=int(cfg["stream"]["group_size"]), seed=int(seed), num_prototypes=vf.dim)
        index_of = {g: i for i, g in enumerate(test)}

        if backend in ("leads-cluster", "leads-oof"):
            # original model: clusters of the complete reference graphs (run_experiment, step 3)
            if original_vectors is not None:
                og, oX = L.clustering.read_vectors(Path(original_vectors))
                pos = {int(g): i for i, g in enumerate(og)}
                Xc = np.vstack([oX[pos[g]] for g in ref])
                harness["original_vectors"] = str(original_vectors)
            else:
                Xc = np.vstack([vf.complete(g) for g in ref])
            with open(run_dir / "train_vectors.tsv", "w") as fh:
                for g, x in zip(ref, Xc):
                    fh.write(_vector_line([g], x))
            t = time.perf_counter()
            gids, X = L.clustering.read_vectors(run_dir / "train_vectors.tsv")
            model = L.clustering.fit(gids, X, **L.pipeline.clustering_options(cfg))
            model.save(run_dir)
            timings["cluster"] = time.perf_counter() - t
            say(f"[cluster] k={model.k} (silhouette {model.silhouette:.3f}), "
                f"sizes {np.bincount(model.labels).tolist()}")
            server = PrefixServer(lambda g: vf.rows(g) if g in vf.index else None)
            t = time.perf_counter()
            with mock.patch.object(L.pipeline, "run_core", server):
                L.pipeline.fit_stage_models(run_dir, cfg, dataset.edges, train_path, model, log, echo, say)
            timings["stagewise"] = time.perf_counter() - t
            st_list, st_index, st_models = L.stages.read_stage_models(run_dir / "stage_models.tsv")
            t = time.perf_counter()
            table = write_detection(run_dir, layout, st_list, st_index, st_models,
                                    lambda i, q: vf.state(test[i], q), lambda i: vf.complete(test[i]),
                                    **detect_extra)
            timings["detect"] = time.perf_counter() - t
            prefix_server = server
        else:
            t = time.perf_counter()
            sc = isgad_stage_scores(vf, train_all, test, detector, k, alpha, folds, seed, tie_rule, standardize,
                                    sorted(protos), int(cfg["stagewise"]["per_doubling"]))
            timings["isgad_detector"] = time.perf_counter() - t
            needed = sc["needed"]
            allscores = np.concatenate([s for _, s in sc["scores"].values()] + [sc["static_score"]])
            allT = np.array(list(sc["thresholds"].values()) + [sc["static_threshold"]])
            finite_T = allT[np.isfinite(allT)]
            shift = min(0.0, float(np.min(allscores)), float(np.min(finite_T)) if finite_T.size else 0.0)
            enc: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}  # q -> (graph indices, r, t)
            for q in needed:
                ok, s = sc["scores"][q]
                Tq = sc["thresholds"][q]
                r, tq = _encode(s, s > Tq, Tq, rank, detector, shift, L.stages.TOLERANCE)
                enc[q] = (ok, r, tq)
            r_static, t_static = _encode(sc["static_score"], sc["static_alarm"], sc["static_threshold"], rank,
                                         detector, shift, 0.0)
            if not np.array_equal(_OneCluster(t_static).classify(r_static[:, None])[2], sc["static_alarm"]):
                raise AssertionError("encoded static decisions differ from the ISGAD alarms")
            enc_state = {q: {int(i): float(x) for i, x in zip(ok, r)} for q, (ok, r, _) in enc.items()}
            grid = L.stages.stages(L.stages.ENGINE_MAX_EDGES, int(cfg["stagewise"]["per_doubling"]))
            last = int(np.searchsorted(grid, needed[-1], side="right"))  # stages > the longest test graph: last model
            st_index = np.minimum(np.arange(grid.size), last - 1)
            models = [_OneCluster(enc[int(q)][2]) for q in grid[:last]]
            L.stages.write_stage_models(run_dir / "stage_models.tsv", grid, st_index, models)
            st_list, st_index, st_models = L.stages.read_stage_models(run_dir / "stage_models.tsv")
            refl = np.array([vf.length(g) for g in sc["reference_graphs"]])
            above = grid[grid >= refl.max()]
            meta = {
                "per_doubling": int(cfg["stagewise"]["per_doubling"]),
                "q_last": int(above[0]),
                "threshold": f"isgad-{detector}" + (f"-k{k}" if detector in ("lof", "knn") else ""),
                "num_stage_models": int(len(models)),
                "rank": rank,
                "detector": {"kind": detector, "k": k, "alpha": alpha, "folds": folds, "seed": seed,
                             "tie_rule": tie_rule, "standardize": standardize},
                "train_lengths": {"min": int(refl.min()), "max": int(refl.max())},
                "stages": [{"q": int(q), "isgad_threshold": sc["thresholds"][int(q)],
                            "model_threshold": enc[int(q)][2],
                            "k_effective": None if sc["k_effective"] is None else sc["k_effective"]["stages"][int(q)]}
                           for q in grid[:last]],
                "static": {"isgad_threshold": sc["static_threshold"], "model_threshold": t_static},
                "note": "external detector (isgad.leadsproto): one-dimensional encoding of the ISGAD score, one "
                        "cluster centred at 0 per stage; anomalous iff the ISGAD score exceeds its out-of-fold "
                        "threshold",
            }
            with open(run_dir / "stage_models.json", "w") as fh:
                json.dump(meta, fh, indent=2)
            # static model: one cluster, the encoded ISGAD static detector
            refg = sc["reference_graphs"]
            with open(run_dir / "model.tsv", "w") as fh:
                fh.write("# LEADS cluster model: header '<k> <M> <global threshold>', then one line per cluster:\n")
                fh.write("# <threshold> <centre_1> ... <centre_M>\n")
                fh.write(_OneCluster(t_static).tsv_block())
            with open(run_dir / "model.json", "w") as fh:
                json.dump({"k": 1, "silhouette": float("nan"), "global_threshold": None,
                           "clusters": [{"medoid_gid": int(refg[0]), "threshold": t_static, "size": len(refg),
                                         "gids": [int(g) for g in refg]}],
                           "note": "external detector: encoded static model (see stage_models.json)"}, fh, indent=2)

            def state_enc(i: int, q: int) -> np.ndarray:
                return np.array([enc_state[int(q)][int(i)]])

            t = time.perf_counter()
            table = write_detection(run_dir, layout, st_list, st_index, st_models, state_enc,
                                    lambda i: np.array([r_static[int(i)]]), **detect_extra)
            timings["detect"] = time.perf_counter() - t
            # the decisions written are ISGAD's alarms
            for j, q in enumerate(st_list[:table["anomaly"].shape[1]]):
                ok, s = sc["scores"][int(q)]
                if not np.array_equal(table["anomaly"][ok, j].astype(bool), s > sc["thresholds"][int(q)]):
                    raise AssertionError(f"stage {q}: encoded decisions differ from the ISGAD alarms")
            harness["isgad"] = {"thresholds": {str(q): v for q, v in sc["thresholds"].items()},
                                "static_threshold": sc["static_threshold"], "k_effective": sc["k_effective"],
                                "rank": rank, "shift": shift}

            def rows_enc(g: int):
                if g not in index_of:
                    return None
                i = index_of[g]
                qs = np.array([q for q in needed if vf.length(g) >= q], dtype=np.int64)
                return qs, np.array([[enc_state[int(q)][i]] for q in qs])

            prefix_server = PrefixServer(rows_enc)

        # prefix-matched evaluation (run_experiment, step 4b)
        if cfg["evaluation"].get("prefix", True):
            t = time.perf_counter()
            with mock.patch.object(L.pipeline, "run_core", prefix_server):
                L.pipeline.prefix_vectors(run_dir, cfg, dataset.edges, test_path, log, echo, say)
            timings["prefix"] = time.perf_counter() - t
        t = time.perf_counter()
        summary = L.pipeline.evaluate_run(run_dir, cfg, dataset)
        timings["evaluate"] = time.perf_counter() - t
        if ties:
            harness["ties"] = tie_report(run_dir, cfg, dataset)
        timings["total"] = time.perf_counter() - t_start
        summary["timings_seconds"] = timings
        summary["environment"] = _environment()
        summary["harness"] = harness
        with open(run_dir / "summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        with open(run_dir / "harness.json", "w") as fh:
            json.dump(harness, fh, indent=2, default=float)
        for line in L.pipeline.stream_report(summary):
            say(line)
    return summary


# --------------------------------------------------------------------------------------------------- ties --
def _run_scores(run_dir: Path, cfg: Dict[str, Any]):
    """Per-snapshot ranking scores of a stage-wise run, exactly as ``evaluate_run`` computes them."""
    from leads import evaluation, stages

    snaps = evaluation.load_snapshots(run_dir)
    score = evaluation.resolve_score(cfg.get("evaluation", {}).get("score", "auto"), True)
    st_list, st_index, st_models = stages.read_stage_models(run_dir / "stage_models.tsv")
    out = snaps.score.copy()
    if score == "ratio":
        thr = evaluation.stage_thresholds(snaps, st_index, st_models)
        seen = ~np.isnan(snaps.score)
        out[seen] = evaluation.ratio_score(snaps.score[seen], thr[seen], stages.TOLERANCE)
    return snaps, out, score


def tie_report(run_dir: Union[str, Path], cfg: Optional[Dict[str, Any]] = None, dataset=None) -> Dict[str, Any]:
    """AUC along the stream with the ranking scores of the run as they are and rounded by
    :func:`isgad.evaluation.round_scores`: largest change at a snapshot, change of the mean over the stream, of the
    mean before the first complete attack and at the end, and the number of snapshots where the ranking has ties
    between an attack and a benign graph."""
    from leads import evaluation
    from leads.config import Dataset
    from sklearn.metrics import roc_auc_score

    from .evaluation import round_scores

    run_dir = Path(run_dir)
    if cfg is None:
        with open(run_dir / "config.yaml") as fh:
            cfg = yaml.safe_load(fh)
    if dataset is None:
        dataset = Dataset(cfg)
    snaps, sc, kind = _run_scores(run_dir, cfg)
    y_all = np.isin(snaps.gids, np.asarray(dataset.attack_gids()))
    complete_at = np.asarray(snaps.stats["complete_at"])
    att_done = complete_at[y_all & (complete_at >= 0)]
    first_complete = int(att_done.min()) if att_done.size else None
    a0, a1, tied, pre0, pre1 = [], [], 0, [], []
    for s in range(snaps.edges.size):
        seen = ~np.isnan(snaps.score[s])
        y = y_all[seen]
        if not (0 < y.sum() < y.size):
            continue
        x = evaluation._finite_scores(sc[s, seen])
        xr = round_scores(x)
        u0, u1 = float(roc_auc_score(y, x)), float(roc_auc_score(y, xr))
        a0.append(u0)
        a1.append(u1)
        if np.intersect1d(xr[y], xr[~y]).size:
            tied += 1
        if first_complete is None or snaps.edges[s] < first_complete:
            pre0.append(u0)
            pre1.append(u1)
    a0, a1 = np.array(a0), np.array(a1)
    return {
        "ranking_score": kind,
        "rounding": "isgad.evaluation.round_scores (6 significant digits, then 6 decimals)",
        "snapshots_with_auc": int(a0.size),
        "max_abs_auc_change": float(np.max(np.abs(a1 - a0))) if a0.size else None,
        "mean_auc_change": float(a1.mean() - a0.mean()) if a0.size else None,
        "mean_auc_before_first_attack_complete_change": (float(np.mean(pre1) - np.mean(pre0)) if pre0 else None),
        "final_auc_change": float(a1[-1] - a0[-1]) if a0.size else None,
        "snapshots_with_attack_benign_ties_after_rounding": int(tied),
    }


# ------------------------------------------------------------------ LEADS runs: vectors and comparison --
#: detect_stats.json fields that depend on the engine's clock and build, not on the detection
TIMING_KEYS = ("load_seconds", "stream_seconds", "edges_per_second", "max_rss_mb", "version")
#: summary.json entries left out of a comparison (timings, environment, names, harness metadata)
SUMMARY_SKIP = ("timings_seconds", "environment", "run", "harness", "edges_per_second", "stream_seconds",
                "max_rss_mb")


def _gid_column(path: Path) -> List[int]:
    return [int(line.split()[0]) for line in Path(path).read_text().splitlines() if line.strip() and line[0] != "#"]


def leads_run_vectors(run_dir: Union[str, Path], out: Union[str, Path], gids: Optional[Sequence[int]] = None,
                      keep_tsv: bool = False) -> Path:
    """Vector file of LEADS's embedding with the prototypes of a LEADS run: every graph of the run (training and
    test graphs, or `gids`) after every stage q < |E_G| and complete (``leads-core prefixes --complete``, the
    engine's streaming embedding)."""
    from leads.config import Dataset
    from leads.core import run_core
    from leads.stages import ENGINE_MAX_EDGES, read_prefix_vectors, stages, write_stage_file

    run_dir, out = Path(run_dir), Path(out)
    with open(run_dir / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    dataset = Dataset(cfg)
    train = _gid_column(run_dir / "train_gids.tsv")
    if gids is None:
        gids = sorted(set(train) | set(_gid_column(run_dir / "test_gids.tsv")))
    work = out.parent / (out.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    (work / "gids.txt").write_text("".join(f"{int(g)}\n" for g in gids))
    per_doubling = int((cfg.get("stagewise") or {}).get("per_doubling", 4))
    write_stage_file(work / "stages.txt", stages(ENGINE_MAX_EDGES, per_doubling))
    t0, c0 = time.perf_counter(), time.process_time()
    with open(work / "log.txt", "w") as log:
        run_core(["prefixes", "--edges", dataset.edges, "--gids", work / "gids.txt", "--prototypes",
                  run_dir / "prototypes.tsv", "--stages", work / "stages.txt", "--vectors-out", work / "prefix.tsv",
                  "--complete"], log, echo=False)
    prefix = read_prefix_vectors(work / "prefix.tsv")
    M = int(cfg["embedding"]["M"])
    meta = {"rep": "leads", "subset": cfg["experiment"].get("subset"), "tau": cfg["experiment"]["tau"],
            "seed": cfg["experiment"]["seed"], "parameters": {"M": M, "per_doubling": per_doubling,
                                                              "prototypes": str(run_dir / "prototypes.tsv")},
            "seconds_wall": time.perf_counter() - t0,
            "note": "leads-core prefixes --complete with the prototypes of the LEADS run " + str(run_dir)}
    save_vectors(out, list(prefix), None, prefix, train, [], [f"e{j + 1}" for j in range(M)], meta)
    if not keep_tsv:
        (work / "prefix.tsv").unlink()
    return out


def _flatten(x: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = x
    return out


def _is_num(v: Any) -> bool:
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))


def _num_diff(a: Any, b: Any) -> Tuple[bool, float]:
    """(equal, |a - b|): numbers compared exactly (NaN == NaN == None), anything else by equality."""
    if _is_num(a) and _is_num(b):
        fa = math.nan if a is None else float(a)
        fb = math.nan if b is None else float(b)
        if (math.isnan(fa) and math.isnan(fb)) or fa == fb:
            return True, 0.0
        return False, (abs(fa - fb) if not (math.isnan(fa) or math.isnan(fb)) else math.inf)
    return (a == b), (0.0 if a == b else math.inf)


def compare_summaries(ref: Dict[str, Any], got: Dict[str, Any], skip: Sequence[str] = SUMMARY_SKIP) -> Dict[str, Any]:
    """Every leaf of two summary.json, compared exactly; max |difference| per metric name (last key)."""
    fr = _flatten({k: v for k, v in ref.items() if k not in skip})
    fg = _flatten({k: v for k, v in got.items() if k not in skip})
    diffs, per_metric = [], {}
    for k in sorted(set(fr) & set(fg)):
        eq, d = _num_diff(fr[k], fg[k])
        metric = k.rsplit(".", 1)[-1]
        per_metric[metric] = max(per_metric.get(metric, 0.0), d)
        if not eq:
            diffs.append({"key": k, "leads": fr[k], "harness": fg[k], "abs_diff": d})
    return {"fields": len(set(fr) & set(fg)), "differing_fields": len(diffs),
            "only_in_reference": sorted(set(fr) - set(fg)), "only_in_harness": sorted(set(fg) - set(fr)),
            "max_abs_diff_per_metric": per_metric, "differences": diffs[:100]}


def compare_runs(ref_dir: Union[str, Path], got_dir: Union[str, Path]) -> Dict[str, Any]:
    """Compares a harness run with a LEADS run of the same setting: summary.json leaf by leaf, the decisions (and
    scores, clusters, stages) of every test graph at every snapshot, and the files of the run."""
    from leads.evaluation import load_snapshots

    ref_dir, got_dir = Path(ref_dir), Path(got_dir)
    out: Dict[str, Any] = {"summary": compare_summaries(json.loads((ref_dir / "summary.json").read_text()),
                                                        json.loads((got_dir / "summary.json").read_text()))}
    a, b = load_snapshots(ref_dir), load_snapshots(got_dir)
    same = a.score.shape == b.score.shape and np.array_equal(a.gids, b.gids) and np.array_equal(a.edges, b.edges)
    dec: Dict[str, Any] = {"same_layout": bool(same)}
    if same:
        diff = a.anomaly != b.anomaly
        both = ~np.isnan(a.score) & ~np.isnan(b.score)
        dec.update({
            "snapshots": int(a.edges.size), "graphs": int(a.gids.size), "decisions": int(a.anomaly.size),
            "differing_decisions": int(diff.sum()), "graphs_with_a_differing_decision": int(diff.any(axis=0).sum()),
            "differing_clusters": int(np.sum(a.cluster != b.cluster)),
            "differing_scores_float32": int(np.sum(a.score[both] != b.score[both])
                                            + np.sum(np.isnan(a.score) != np.isnan(b.score))),
            "max_abs_score_diff": float(np.max(np.abs(a.score[both] - b.score[both]))) if both.any() else 0.0,
            "differing_stages": (int(np.sum(a.stage != b.stage)) if a.stage is not None and b.stage is not None
                                 else None)})
    out["decisions"] = dec
    files: Dict[str, Any] = {}
    for name in ("snapshots.bin", "snapshot_stages.bin", "model.tsv", "stage_models.tsv", "stage_models.json",
                 "metrics.csv", "final_scores.csv", "train_gids.tsv", "test_gids.tsv", "prefix_stages.txt"):
        pa, pb = ref_dir / name, got_dir / name
        files[name] = (pa.read_bytes() == pb.read_bytes()) if pa.exists() and pb.exists() else None
    for name in ("test_vectors.tsv", "prefix_vectors.tsv", "train_prefix_vectors.tsv", "train_vectors.tsv"):
        pa, pb = ref_dir / name, got_dir / name
        if not (pa.exists() and pb.exists()):
            files[name] = None
            continue
        A, B = np.loadtxt(pa, ndmin=2, comments="#"), np.loadtxt(pb, ndmin=2, comments="#")
        if name.startswith("train"):  # the harness writes the reference graphs only (prototype graphs left out)
            width = 2 if name.startswith("train_prefix") else 1
            pos = {tuple(r[:width]): i for i, r in enumerate(A)}
            keys = [tuple(r[:width]) for r in B]
            if any(k not in pos for k in keys):
                files[name] = False
                continue
            A = A[[pos[k] for k in keys]]
        files[name] = bool(A.shape == B.shape and np.array_equal(A, B))
    if (ref_dir / "model.json").exists() and (got_dir / "model.json").exists():
        from leads.clustering import ClusterModel

        ma, mb = ClusterModel.load(ref_dir), ClusterModel.load(got_dir)
        ca = [sorted(c["gids"]) for c in json.loads((ref_dir / "model.json").read_text())["clusters"]]
        cb = [sorted(c["gids"]) for c in json.loads((got_dir / "model.json").read_text())["clusters"]]
        same_k = ma.k == mb.k and ma.centroids.shape == mb.centroids.shape
        out["original_model"] = {
            "same_k": bool(same_k), "same_clusters": ca == cb,
            "max_abs_centroid_diff": float(np.max(np.abs(ma.centroids - mb.centroids))) if same_k else None,
            "max_abs_threshold_diff": float(np.max(np.abs(ma.thresholds - mb.thresholds))) if same_k else None}
    sa = json.loads((ref_dir / "detect_stats.json").read_text())
    sb = json.loads((got_dir / "detect_stats.json").read_text())
    files["detect_stats.json"] = {k: sa[k] == sb.get(k) for k in sa if k not in TIMING_KEYS}
    files["detect_stats.json (all equal)"] = all(files["detect_stats.json"].values())
    out["files"] = files
    return out


def embedding_difference(train_vectors: Union[str, Path], vf: VectorFile) -> Dict[str, Any]:
    """LEADS's batch embedding of the complete training graphs (``train_vectors.tsv``) against the complete rows of a
    vector file (the engine's streaming embedding): the two computations agree up to the last bits."""
    from leads.clustering import read_vectors

    g, X = read_vectors(Path(train_vectors))
    Y = np.vstack([vf.complete(int(x)) for x in g])
    d = np.abs(X - Y)
    return {"graphs": int(g.size), "values": int(X.size), "differing_values": int(np.sum(X != Y)),
            "graphs_with_a_difference": int(np.sum((X != Y).any(axis=1))), "max_abs_diff": float(d.max()),
            "max_rel_diff": float(np.max(d / np.maximum(np.abs(X), 1e-300)))}
