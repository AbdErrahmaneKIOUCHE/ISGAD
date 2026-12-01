"""Experiments: one split x one representation x one or several detectors, on three protocols.

1. *static*: complete test graphs, scored against the complete benign training graphs;
2. *prefix*: every test graph truncated to the same number of edges q, for every stage q below the length of the
   shortest test graph, scored against the training graphs truncated to q edges (the size of a graph cannot
   reveal its class); summarised by the AUC curve over q;
3. *stream*: replay of the interleaved test stream of HADAPT / LEADS (all test graphs evolve simultaneously,
   snapshot every 10,000 edges, same layout as HADAPT for the same seed). With a representation + a stage-wise
   detector (ISGAD and the feature baselines), a graph that has received n edges is represented by its state at
   stage q(n) (see :mod:`isgad.detectors`); complete methods (original HADAPT and LEADS detectors) score the exact
   state at every snapshot.

The features of every graph are computed once, at every stage and at its complete length, and cached (with the
engine statistics of an engine-based representation, restored on a cache hit). One fold assignment of the training
graphs (:func:`isgad.detectors.fold_assignment` with ``cfg.folds`` and ``cfg.seed``) serves every out-of-fold
computation of a run: the out-of-fold thresholds and, for a representation with ``oof = True`` (a vocabulary of the
training graphs, :mod:`isgad.vocab`), the out-of-fold states of the training graphs.

Reference states. The reference sets (static and stage-wise) and the thresholds use the benign training graphs,
except, with ``cfg.exclude_prototypes`` (default), the training graphs whose states are in-sample for the
representation (``StateFeatures.in_sample``): the prototype graphs of a prototype-based representation (d_B, its
relaxations, the histogram distance, d_B+). The distance of a prototype to itself is 0 on the complete graph (and
d_B+ is 0 on all its prefixes), which no other graph can produce: these states get the largest out-of-fold scores and
would set the thresholds. They remain prototypes. The published runs (JSONs without the key) kept them.

Tie rule. With ``cfg.tie_rule`` (default), every score of a stage-wise detector is taken at the fixed precision of
:func:`isgad.evaluation.round_scores` before thresholds, alarms and metrics (see :mod:`isgad.detectors`), and the
scores of complete methods before their metrics (their alarms are their own decisions). The published runs (JSONs
without the key) used the full-precision scores.

Every detector entry of the result also stores, per test graph (``per_graph``): its id, label, activity or attack
campaign, length, its score and alarm at every stage up to the length of the longest test graph (None beyond its own
length) and on the complete graph, exactly as the metrics used them (prefix and static metrics are recomputed exactly
from them), and with a stream, the snapshot of its first alarm in the stream and the number of its own edges seen
then (``stream_first_alarm_snapshot`` / ``_edges``, None if it never alarms). For the stage-wise detectors, the
stream metrics are a function of the stage records (a graph with n edges is scored by its state at stage q(n)). For
complete methods (HADAPT, LEADS, edge count), the stream uses the exact state at every snapshot, so the stage
records have stage resolution only: their first alarms and delays are those of ``stream_first_alarm_*``. The
per-snapshot metrics (``stream_rows``) are stored only with ``cfg.stream_rows``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .data import Dataset, EdgeStream
from .detectors import StageModel, StagewiseDetector, fold_assignment, stages
from .evaluation import binary_metrics, round_scores, stream_metrics
from .features import StateFeatures
from .splits import RNG_STREAM, make_split, simulate

__all__ = ["Config", "run", "run_method", "prepare", "compute_features", "per_graph", "pre_completion",
           "first_alarms", "in_sample_graphs", "detector_params", "environment"]


@dataclass
class Config:
    subset: Optional[str] = "ALL"
    tau: float = 0.25
    seed: int = 0
    attack_rate: Optional[float] = None
    detector: str = "lof"
    k: int = 10
    alpha: float = 0.01
    folds: int = 5
    per_doubling: int = 4
    stream: bool = True
    snapshot_every: int = 10000
    group_size: Optional[int] = None
    standardize: bool = False
    #: scores at the fixed precision of isgad.evaluation.round_scores (published runs: False)
    tie_rule: bool = True
    #: prototype graphs left out of the reference states and thresholds (published runs: False)
    exclude_prototypes: bool = True
    #: store the per-snapshot stream metrics
    stream_rows: bool = False


def _key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


_ENGINE = ("seconds", "edges", "stats")  # statistics of an engine-based representation (GEDFeatures, relaxations)


def compute_features(feat: StateFeatures, es: EdgeStream, record: Dict[int, np.ndarray],
                     cache: Optional[Path] = None, tag: str = "",
                     folds: Optional[Mapping[int, int]] = None, info: Optional[dict] = None) -> Dict[int, np.ndarray]:
    """feat.transform with an optional .npz cache keyed by the representation, the tag and the record points.

    With `folds` (fold of every training graph), the graphs of `folds` get ``feat.transform_oof`` (out-of-fold
    states) and the others ``feat.transform``; the folds are part of the cache key.

    The engine statistics of a representation that has them (``seconds``, ``edges``, ``stats``) are written next to
    the cache file (``.engine.json``) and restored on a cache hit. `info` (optional dict) receives ``cache``
    ("hit", "miss" or None) and ``engine`` (the statistics, None when a cache hit has none)."""
    info = {} if info is None else info
    info.update(cache=None, engine=None)
    engine = all(hasattr(feat, k) for k in _ENGINE)
    path = None
    if cache is not None:
        parts = [tag, json.dumps(feat.describe(), sort_keys=True),
                 *[f"{g}:{hashlib.sha1(np.asarray(r).tobytes()).hexdigest()}" for g, r in sorted(record.items())]]
        if folds is not None:
            parts.append("oof:" + json.dumps(sorted((int(g), int(f)) for g, f in folds.items())))
        h = _key(*parts)
        path = Path(cache) / f"{feat.name}_{h}.npz"
        meta = path.with_name(path.stem + ".engine.json")
        if path.exists():
            info["cache"] = "hit"
            if engine and meta.exists():
                st = json.loads(meta.read_text())
                for k in _ENGINE:
                    setattr(feat, k, st[k])
                info["engine"] = {k: st[k] for k in _ENGINE}
            with np.load(path) as z:
                return {int(k[1:]): z[k] for k in z.files}
        info["cache"] = "miss"
    if folds is None:
        X = feat.transform(es, record)
    else:
        inner = {int(g) for g in folds}
        X = feat.transform_oof(es, {g: r for g, r in record.items() if int(g) in inner}, folds)
        X.update(feat.transform(es, {g: r for g, r in record.items() if int(g) not in inner}))
    if engine:
        info["engine"] = {k: getattr(feat, k) for k in _ENGINE}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"g{g}": x for g, x in X.items()})
        if engine:
            meta.write_text(json.dumps(info["engine"], default=float))
    return X


def in_sample_graphs(feat: StateFeatures) -> List[int]:
    """Training graphs whose states are in-sample for the representation (``feat.in_sample()``, e.g. its prototype
    graphs), left out of the reference states with ``cfg.exclude_prototypes``."""
    f = getattr(feat, "in_sample", None)
    return sorted(set(int(g) for g in f())) if callable(f) else []


def prepare(dataset: Dataset, es: EdgeStream, cfg: Config):
    """Split, groups of training graphs per activity, stage grid and stream layout."""
    split = make_split(dataset, cfg.subset, cfg.tau, cfg.seed, attack_rate=cfg.attack_rate)
    train = [g for g in split.train if es.num_edges(g)]
    test = [g for g in split.test if es.num_edges(g)]
    groups = {c.name: [g for g in train if g in set(c.gids)] for c in dataset.benign_classes(cfg.subset)}
    lengths = np.array([es.num_edges(g) for g in test], dtype=np.int64)
    max_len = max(es.num_edges(g) for g in train + test)
    grid = stages(max_len, cfg.per_doubling)
    layout = None
    if cfg.stream:
        layout = simulate(lengths, cfg.group_size, cfg.snapshot_every, np.random.default_rng([cfg.seed, RNG_STREAM]))
    return train, test, groups, lengths, grid, layout


def stage_record(es: EdgeStream, gids: Sequence[int], grid: np.ndarray) -> Dict[int, np.ndarray]:
    """Every stage of the grid up to the length of each graph, plus its length."""
    out = {}
    for g in gids:
        L = es.num_edges(g)
        out[g] = np.unique(np.concatenate([grid[grid <= L], [L]])).astype(np.int64)
    return out


def _summ(prefix: Dict[int, dict], keys=(1000, 2000, 5000, 10000, 15000, 20000)) -> Dict[int, float]:
    qs = np.array(sorted(prefix))
    out = {}
    for k in keys:
        if qs.size and k <= qs.max() * 1.1:
            q = int(qs[np.argmin(np.abs(np.log(qs) - np.log(k)))])
            out[k] = prefix[q]["auc"]
    return out


def _num(x) -> Optional[float]:
    """The float itself (None for NaN): the JSON keeps every digit, so the records reproduce the metrics."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def _group(dataset: Dataset, g: int) -> str:
    c = dataset.class_of.get(int(g))
    return c.name if c is not None else "unknown"


def per_graph(dataset: Dataset, test: Sequence[int], lengths: np.ndarray, grid: np.ndarray,
              score: Callable[[int, int], float], alarm: Callable[[int, int], bool], static_score: Sequence[float],
              static_alarm: Sequence[bool], first_alarm: Optional[np.ndarray] = None, layout=None) -> dict:
    """Per-graph scores and alarms of the test graphs at every stage q <= the longest test graph (None where the
    graph has fewer than q edges) and on the complete graphs. score(g, q) and alarm(g, q) for q <= length of g.
    With `first_alarm` (snapshot of the first alarm of every test graph in the stream `layout`, -1 if none): that
    snapshot and the number of edges of the graph seen then."""
    lengths = np.asarray(lengths, dtype=np.int64)
    qs = [int(q) for q in grid if q <= (lengths.max() if lengths.size else 0)]
    out = {"gid": [int(g) for g in test], "y": [int(dataset.is_attack(g)) for g in test],
           "group": [_group(dataset, g) for g in test], "length": [int(n) for n in lengths], "stages": qs,
           "score": {}, "alarm": {},
           "static_score": [_num(v) for v in static_score], "static_alarm": [int(bool(a)) for a in static_alarm]}
    for q in qs:
        out["score"][str(q)] = [_num(score(g, q)) if n >= q else None for g, n in zip(test, lengths)]
        out["alarm"][str(q)] = [int(bool(alarm(g, q))) if n >= q else None for g, n in zip(test, lengths)]
    if first_alarm is not None:
        first_alarm = np.asarray(first_alarm, dtype=np.int64)
        out["stream_first_alarm_snapshot"] = [int(s) if s >= 0 else None for s in first_alarm]
        out["stream_first_alarm_edges"] = [int(layout.seen[s, i]) if s >= 0 else None
                                           for i, s in enumerate(first_alarm)]
    return out


def first_alarms(layout, alarm_at: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Snapshot of the first alarm of every test graph of the stream layout (-1 if it never alarms), with the alarms
    of the stream replay: alarm_at(graphs, n) for every graph that has started (n = edges seen > 0), evaluated once
    per distinct (graph, n) pair. The edges seen of a graph never decrease, so its first alarm is the first snapshot
    at which it has seen the smallest alarming n."""
    seen = layout.seen
    S, G = seen.shape
    if S and np.any(np.diff(seen, axis=0) < 0):
        raise ValueError("the edges seen of a graph decrease along the stream")
    gg, nn = [], []
    for g in range(G):
        ns = np.unique(seen[:, g])
        ns = ns[ns > 0]
        gg.append(np.full(ns.size, g, dtype=np.int64))
        nn.append(ns)
    gg = np.concatenate(gg) if gg else np.zeros(0, np.int64)
    nn = np.concatenate(nn) if nn else np.zeros(0, np.int64)
    first = np.full(G, -1, dtype=np.int64)
    if gg.size == 0:
        return first
    al = np.asarray(alarm_at(gg, nn), dtype=bool)
    nmin = np.full(G, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(nmin, gg[al], nn[al])
    for g in np.flatnonzero(nmin < np.iinfo(np.int64).max):
        first[g] = int(np.searchsorted(seen[:, g], nmin[g], side="left"))
    return first


def pre_completion(y: np.ndarray, layout, lengths: np.ndarray,
                   alarm_at: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                   first: Optional[np.ndarray] = None) -> dict:
    """Graph-level rates over the snapshots taken before the first attack graph is complete (same snapshots as
    ``mean_before_first_attack_complete``): fraction of the attack graphs (TPR) and of the benign graphs (FPR) with
    at least one alarm in these snapshots. `first`: the first alarms of :func:`first_alarms` (computed from
    `alarm_at` when not given)."""
    y = np.asarray(y).astype(bool)
    seen = layout.seen
    lengths = np.asarray(lengths)
    complete = seen >= lengths[None, :]
    att_done = complete[:, y].any(axis=1) if y.any() else np.zeros(seen.shape[0], dtype=bool)
    stop = int(np.argmax(att_done)) if att_done.any() else seen.shape[0]
    if first is None:
        first = first_alarms(layout, alarm_at)
    first = np.asarray(first)
    ever = (first >= 0) & (first < stop)
    return {"attack_detected_before_first_attack_complete": float(ever[y].mean()) if y.any() else math.nan,
            "benign_alarmed_before_first_attack_complete": float(ever[~y].mean()) if (~y).any() else math.nan,
            "snapshots_before_first_attack_complete": stop}


def _stream_rows(rows) -> list:
    return [{k: r[k] for k in ("edges", "auc", "ap", "fpr", "fnr", "n_graphs", "before_first_attack_complete")}
            for r in rows]


def detector_params(cfg: Config) -> dict:
    """Parameters of the detector actually used (k only for lof / knn)."""
    p = {"detector": cfg.detector, "alpha": cfg.alpha, "folds": cfg.folds, "seed": cfg.seed,
         "tie_rule": bool(cfg.tie_rule)}
    if cfg.detector in ("lof", "knn"):
        p.update(k=cfg.k, standardize=bool(cfg.standardize))
    elif cfg.detector == "iforest":
        p.update(n_estimators=200)
    return p


def environment() -> dict:
    """Versions of the libraries, CPU model."""
    from importlib import metadata

    env = {"isgad": __version__, "python": platform.python_version(), "numpy": np.__version__}
    for dist in ("scipy", "scikit-learn", "numba", "POT"):
        try:
            env[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            env[dist] = None
    cpu = platform.processor() or None
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    env.update(cpu=cpu, cpu_count=os.cpu_count(), platform=platform.platform(),
               numba_threads=os.environ.get("NUMBA_NUM_THREADS"))
    return env


def evaluate_stagewise(cfg: Config, dataset: Dataset, train: Sequence[int], test: Sequence[int],
                       X: Dict[int, np.ndarray], rec: Dict[int, np.ndarray], grid: np.ndarray, layout,
                       lengths: np.ndarray, es: EdgeStream, exclude: Sequence[int] = (),
                       folds: Optional[Mapping[int, int]] = None) -> dict:
    """Static, prefix and stream evaluation of one stage-wise detector (cfg.detector) on the states X.

    The reference states are those of the training graphs not in `exclude`; `folds` (fold of every training graph,
    default ``fold_assignment`` of `train`) are the folds of the out-of-fold thresholds."""
    y = np.array([dataset.is_attack(g) for g in test])
    row = {g: {int(v): i for i, v in enumerate(rec[g])} for g in list(train) + list(test)}
    tlen = {g: es.num_edges(g) for g in train}
    if folds is None:
        folds = fold_assignment(np.array(train), cfg.folds, cfg.seed)
    ex = {int(g) for g in exclude}
    refg = [g for g in train if int(g) not in ex]

    def state(g, n):
        return X[g][row[g][int(n)]]

    t0 = time.perf_counter()
    out: dict = {}
    # static: complete graphs against complete training graphs
    std = bool(getattr(cfg, "standardize", False))
    tie = bool(getattr(cfg, "tie_rule", False))
    sm = StageModel(cfg.detector, cfg.k, cfg.alpha, cfg.folds, cfg.seed, standardize=std, tie_rule=tie).fit(
        np.vstack([state(g, tlen[g]) for g in refg]), np.array(refg), folds)
    sc = sm.score(np.vstack([state(g, L) for g, L in zip(test, lengths)]))
    out["static"] = binary_metrics(y, sm.alarm(sc), sc)
    out["static_scores"] = {int(g): float(s) for g, s in zip(test, sc)}
    # stage-wise models
    needed = sorted(set(int(q) for L in lengths for q in grid[grid <= L]))
    ref = {q: (np.vstack([state(g, min(q, tlen[g])) for g in refg]), np.array(refg)) for q in needed}
    det = StagewiseDetector(cfg.detector, cfg.k, cfg.alpha, cfg.folds, cfg.seed, standardize=std,
                            tie_rule=tie).fit(ref, folds)
    # scores and alarms of the test states: column j = stage grid[j] (NaN / False where not computed)
    col = {int(q): j for j, q in enumerate(grid)}
    S = np.full((len(test), grid.size), np.nan)
    A = np.zeros((len(test), grid.size), dtype=bool)
    for q in needed:
        ok = np.flatnonzero(lengths >= q)
        s = det.score(q, np.vstack([state(test[i], q) for i in ok]))
        S[ok, col[q]] = s
        A[ok, col[q]] = s > det.threshold(q)
    out["prefix"] = {}
    for q in needed:
        if q > lengths.min():
            break
        out["prefix"][q] = binary_metrics(y, A[:, col[q]], S[:, col[q]])
    out["prefix_auc"] = _summ(out["prefix"])
    first = None
    if layout is not None:
        def qcol(gg, nn):
            gg = np.asarray(gg, dtype=np.int64)
            n = np.minimum(np.asarray(nn, dtype=np.int64), lengths[gg])
            return gg, np.searchsorted(grid, n, side="right") - 1  # column of q(n), the largest stage <= n

        def score_at(gg, nn):
            g, j = qcol(gg, nn)
            return S[g, j]

        def alarm_at(gg, nn):
            g, j = qcol(gg, nn)
            return A[g, j]

        st = stream_metrics(y, layout.seen, layout.edges, lengths, score_at, None, alarm_at=alarm_at)
        rows = st.pop("rows")
        first = first_alarms(layout, alarm_at)
        st.update(pre_completion(y, layout, lengths, first=first))
        out["stream"] = st
        if getattr(cfg, "stream_rows", False):
            out["stream_rows"] = _stream_rows(rows)
    out["timing"] = {"detection_s": time.perf_counter() - t0}
    out["thresholds"] = {int(q): det.threshold(q) for q in needed}
    out["params"] = detector_params(cfg)
    out["reference_graphs"] = len(refg)
    if cfg.detector in ("lof", "knn"):
        out["k_effective"] = {"static": sm.k_effective, "stages": {int(q): det.k_effective(q) for q in needed}}
    index = {g: i for i, g in enumerate(test)}
    out["per_graph"] = per_graph(dataset, test, lengths, grid, lambda g, q: S[index[g], col[int(q)]],
                                 lambda g, q: A[index[g], col[int(q)]], sc, sm.alarm(sc), first, layout)
    return out


def _print(label, r):
    p = " ".join(f"{k // 1000}k:{v:.3f}" for k, v in r.get("prefix_auc", {}).items())
    st = r.get("stream", {})
    pre = st.get("mean_before_first_attack_complete", {})
    print(f"  {label}: static AUC {r['static']['auc']:.3f} FPR {r['static']['fpr']:.3f} FNR {r['static']['fnr']:.3f}"
          f" | prefix AUC {p} | stream mean AUC {st.get('mean', {}).get('auc', float('nan')):.3f}, before 1st "
          f"attack complete: AUC {pre.get('auc', float('nan')):.3f} FPR {pre.get('fpr', float('nan')):.3f} | "
          f"attacks detected {st.get('attack_detected', float('nan')):.3f}, median delay "
          f"{st.get('detection_delay_edges_median', float('nan')):.0f} edges, benign ever alarmed "
          f"{st.get('benign_ever_alarmed', float('nan')):.3f}", flush=True)


_COMPACT = ("per_graph", "stream_rows")  # large entries of a detector, written without indentation


def _dumps(results) -> str:
    """JSON of a result: indented, except the per-graph records and stream rows of every detector (one line each)."""
    blobs: Dict[str, str] = {}
    res = dict(results)
    if isinstance(res.get("detectors"), dict):
        res["detectors"] = {}
        for label, entry in results["detectors"].items():
            e = dict(entry)
            for key in _COMPACT:
                if key in e:
                    token = f"@@isgad-compact-{len(blobs)}@@"
                    blobs[token] = json.dumps(e[key], separators=(",", ":"), default=float)
                    e[key] = token
            res["detectors"][label] = e
    text = json.dumps(res, indent=1, default=float)
    for token, blob in blobs.items():
        quoted = json.dumps(token)
        if text.count(quoted) != 1:
            raise RuntimeError("placeholder collision while writing the result JSON")
        text = text.replace(quoted, blob)
    return text


def _write(results, out_path):
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_dumps(results))


def run(cfg: Config, dataset: Dataset, es: EdgeStream, feat: StateFeatures, cache: Optional[Path] = None,
        out_path: Optional[Path] = None, detectors: Sequence[Tuple[str, dict]] = (), verbose: bool = True,
        views: Optional[Dict[str, Optional[Sequence[int]]]] = None,
        view_detectors: Optional[Mapping[str, Sequence[Tuple[str, dict]]]] = None) -> dict:
    """One split, one representation, one or several detectors ((kind, {k, alpha}) pairs; default cfg).

    `views` maps names to column subsets of the representation (None = all columns), each evaluated separately;
    the features are computed only once. `view_detectors` gives the detectors of some views (default `detectors`)."""
    t0 = time.perf_counter()
    train, test, groups, lengths, grid, layout = prepare(dataset, es, cfg)
    t = time.perf_counter()
    feat.fit(es, train, groups, cfg.seed)
    t_fit = time.perf_counter() - t
    rec = stage_record(es, list(train) + list(test), grid)
    tag = f"{dataset.name}|{cfg.subset}|{cfg.tau}|{cfg.seed}|{cfg.attack_rate}|{cfg.per_doubling}"
    # one fold assignment of the training graphs for every out-of-fold computation of the run
    fold_of = {int(g): int(f) for g, f in fold_assignment(np.array(train), cfg.folds, cfg.seed).items()}
    folds = fold_of if getattr(feat, "oof", False) else None  # training states out of fold
    tset = set(int(g) for g in train)
    exclude = [g for g in in_sample_graphs(feat) if g in tset] if cfg.exclude_prototypes else []
    t = time.perf_counter()
    info: dict = {}
    X = compute_features(feat, es, rec, cache, tag, folds=folds, info=info)
    t_feat = time.perf_counter() - t
    if verbose:
        print(f"[{feat.name}] {dataset.name} {cfg.subset} seed {cfg.seed}: {len(train)} train / {len(test)} test "
              f"graphs; features: fit {t_fit:.0f}s, states {t_feat:.0f}s", flush=True)
    results = {"config": asdict(cfg), "dataset": dataset.name, "features": feat.describe(),
               "split": {"train": [int(g) for g in train], "test": [int(g) for g in test]},
               "timing": {"features_fit_s": t_fit, "features_s": t_feat},
               "environment": environment(),
               "detectors": {}}
    results["config"]["detector_params"] = {}
    if folds is not None:
        results["oof"] = {"folds": cfg.folds, "seed": cfg.seed,
                          "note": "training states computed with the vocabulary of the other folds (the folds of "
                                  "the out-of-fold thresholds)"}
    results["reference"] = {
        "graphs": len(train) - len(exclude), "excluded": exclude,
        "note": ("prototype graphs (in-sample states) left out of the reference states and thresholds"
                 if exclude else "every benign training graph")}
    if all(hasattr(feat, k) for k in _ENGINE):
        eng = info.get("engine")
        results["engine"] = dict(eng if eng is not None else {k: None for k in _ENGINE},
                                 from_cache=info.get("cache") == "hit")
        if eng is None:
            results["engine"]["note"] = "features read from a cache without engine statistics"
    for vname, cols in (views or {"": None}).items():
        Xv = X if cols is None else {g: x[:, list(cols)] for g, x in X.items()}
        dets = (view_detectors or {}).get(vname, detectors)
        for kind, kw in (list(dets) or [(cfg.detector, {})]):
            c = Config(**{**asdict(cfg), "detector": kind, **kw})
            r = evaluate_stagewise(c, dataset, train, test, Xv, rec, grid, layout, lengths, es, exclude=exclude,
                                   folds=fold_of)
            label = (f"{vname}/" if vname else "") + kind + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
            results["detectors"][label] = r
            results["config"]["detector_params"][label] = dict(r["params"], view=vname or None,
                                                              columns=None if cols is None else [int(c) for c in cols])
            if verbose:
                _print(label, r)
    results["timing"]["total_s"] = time.perf_counter() - t0
    _write(results, out_path)
    return results


def run_method(cfg: Config, dataset: Dataset, es: EdgeStream, method, out_path: Optional[Path] = None,
               verbose: bool = True, label: Optional[str] = None) -> dict:
    """A complete method (own representation, detector and decision rule), e.g. the original HADAPT or LEADS.

    `method` provides fit(es, train, groups, seed), score_records(es, record) -> {gid: scores} and either
    alarm_records(es, record) -> {gid: decisions} or threshold(n). The stream is scored at every snapshot."""
    t0 = time.perf_counter()
    train, test, groups, lengths, grid, layout = prepare(dataset, es, cfg)
    t = time.perf_counter()
    method.fit(es, train, groups, cfg.seed)
    t_fit = time.perf_counter() - t
    prefix_q = [int(q) for q in grid if q <= lengths.min()]
    # stages up to the length of every graph (per-graph scores), prefixes, complete graphs, stream snapshots
    need = {g: {int(L)} | set(prefix_q) | set(int(q) for q in grid[grid <= L]) for g, L in zip(test, lengths)}
    if layout is not None:
        for i, g in enumerate(test):
            s = np.unique(layout.seen[:, i])
            need[g].update(int(x) for x in s[s > 0])
    rec = {g: np.array(sorted(v), dtype=np.int64) for g, v in need.items()}
    t = time.perf_counter()
    scores = method.score_records(es, rec)
    alarms = method.alarm_records(es, rec) if hasattr(method, "alarm_records") else \
        {g: scores[g] >= method.threshold(rec[g]) for g in rec}
    t_score = time.perf_counter() - t
    if cfg.tie_rule:  # metrics from the scores at the tie rule (the alarms are the method's own decisions)
        scores = {g: round_scores(np.asarray(v, dtype=np.float64)) for g, v in scores.items()}
    y = np.array([dataset.is_attack(g) for g in test])
    idx = {g: {int(v): i for i, v in enumerate(rec[g])} for g in test}

    def at(table, gs, ns):
        return np.array([table[g][idx[g][int(k)]] for g, k in zip(gs, ns)])

    r: dict = {}
    sc = at(scores, test, lengths)
    r["static"] = binary_metrics(y, at(alarms, test, lengths), sc)
    r["static_scores"] = {int(g): float(s) for g, s in zip(test, sc)}
    r["prefix"] = {}
    for q in prefix_q:
        ns = np.full(len(test), q)
        r["prefix"][q] = binary_metrics(y, at(alarms, test, ns), at(scores, test, ns))
    r["prefix_auc"] = _summ(r["prefix"])
    first = None
    if layout is not None:
        tg = list(test)
        alarm_at = lambda gg, nn: at(alarms, [tg[int(i)] for i in gg], nn).astype(bool)  # noqa: E731
        st = stream_metrics(y, layout.seen, layout.edges, lengths,
                            lambda gg, nn: at(scores, [tg[int(i)] for i in gg], nn), None, alarm_at=alarm_at)
        rows = st.pop("rows")
        first = first_alarms(layout, alarm_at)
        st.update(pre_completion(y, layout, lengths, first=first))
        r["stream"] = st
        if cfg.stream_rows:
            r["stream_rows"] = _stream_rows(rows)
    r["timing"] = {"fit_s": t_fit, "scoring_s": t_score}
    r["params"] = {"tie_rule": bool(cfg.tie_rule)}
    r["per_graph"] = per_graph(dataset, test, lengths, grid, lambda g, q: scores[g][idx[g][int(q)]],
                               lambda g, q: alarms[g][idx[g][int(q)]], sc, at(alarms, test, lengths), first, layout)
    name = label or getattr(method, "name", "method")
    results = {"config": asdict(cfg), "dataset": dataset.name,
               "method": method.describe() if hasattr(method, "describe") else {"name": name},
               "split": {"train": [int(g) for g in train], "test": [int(g) for g in test]},
               "timing": {"total_s": time.perf_counter() - t0},
               "environment": environment(),
               "detectors": {name: r}}
    if verbose:
        print(f"[{name}] {dataset.name} {cfg.subset} seed {cfg.seed}:", flush=True)
        _print(name, r)
    _write(results, out_path)
    return results
