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

The features of every graph are computed once, at every stage and at its complete length, and cached.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .data import Dataset, EdgeStream
from .detectors import StageModel, StagewiseDetector, quantize, stages
from .evaluation import binary_metrics, stream_metrics
from .features import StateFeatures
from .splits import RNG_STREAM, make_split, simulate

__all__ = ["Config", "run", "run_method", "prepare", "compute_features"]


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


def _key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def compute_features(feat: StateFeatures, es: EdgeStream, record: Dict[int, np.ndarray],
                     cache: Optional[Path] = None, tag: str = "") -> Dict[int, np.ndarray]:
    """feat.transform with an optional .npz cache keyed by the representation, the tag and the record points."""
    path = None
    if cache is not None:
        h = _key(tag, json.dumps(feat.describe(), sort_keys=True),
                 *[f"{g}:{hashlib.sha1(np.asarray(r).tobytes()).hexdigest()}" for g, r in sorted(record.items())])
        path = Path(cache) / f"{feat.name}_{h}.npz"
        if path.exists():
            with np.load(path) as z:
                return {int(k[1:]): z[k] for k in z.files}
    X = feat.transform(es, record)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"g{g}": x for g, x in X.items()})
    return X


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


def evaluate_stagewise(cfg: Config, dataset: Dataset, train: Sequence[int], test: Sequence[int],
                       X: Dict[int, np.ndarray], rec: Dict[int, np.ndarray], grid: np.ndarray, layout,
                       lengths: np.ndarray, es: EdgeStream) -> dict:
    y = np.array([dataset.is_attack(g) for g in test])
    row = {g: {int(v): i for i, v in enumerate(rec[g])} for g in list(train) + list(test)}
    tlen = {g: es.num_edges(g) for g in train}

    def state(g, n):
        return X[g][row[g][int(n)]]

    t0 = time.perf_counter()
    out: dict = {}
    # static: complete graphs against complete training graphs
    sm = StageModel(cfg.detector, cfg.k, cfg.alpha, cfg.folds, cfg.seed).fit(
        np.vstack([state(g, tlen[g]) for g in train]), np.array(train))
    sc = sm.score(np.vstack([state(g, L) for g, L in zip(test, lengths)]))
    out["static"] = binary_metrics(y, sm.alarm(sc), sc)
    out["static_scores"] = {int(g): float(s) for g, s in zip(test, sc)}
    # stage-wise models
    needed = sorted(set(int(q) for L in lengths for q in grid[grid <= L]))
    ref = {q: (np.vstack([state(g, min(q, tlen[g])) for g in train]), np.array(train)) for q in needed}
    det = StagewiseDetector(cfg.detector, cfg.k, cfg.alpha, cfg.folds, cfg.seed).fit(ref)
    S: Dict[Tuple[int, int], float] = {}
    A: Dict[Tuple[int, int], bool] = {}
    for q in needed:
        gs = [g for g, L in zip(test, lengths) if L >= q]
        s = det.score(q, np.vstack([state(g, q) for g in gs]))
        thr = det.threshold(q)
        for g, v in zip(gs, s):
            S[(g, q)] = float(v)
            A[(g, q)] = bool(v > thr)
    out["prefix"] = {}
    for q in needed:
        if q > lengths.min():
            break
        out["prefix"][q] = binary_metrics(y, np.array([A[(g, q)] for g in test]),
                                          np.array([S[(g, q)] for g in test]))
    out["prefix_auc"] = _summ(out["prefix"])
    if layout is not None:
        tg = list(test)

        def qs(gg, nn):
            ln = lengths[np.asarray(gg, dtype=np.int64)]
            return quantize(np.minimum(nn, ln), grid)

        def score_at(gg, nn):
            return np.array([S[(tg[int(i)], int(q))] for i, q in zip(gg, qs(gg, nn))])

        def alarm_at(gg, nn):
            return np.array([A[(tg[int(i)], int(q))] for i, q in zip(gg, qs(gg, nn))])

        st = stream_metrics(y, layout.seen, layout.edges, lengths, score_at, None, alarm_at=alarm_at)
        rows = st.pop("rows")
        out["stream"] = st
        out["stream_rows"] = [{k: r[k] for k in ("edges", "auc", "ap", "fpr", "fnr", "n_graphs",
                                                  "before_first_attack_complete")} for r in rows]
    out["timing"] = {"detection_s": time.perf_counter() - t0}
    out["thresholds"] = {int(q): det.threshold(q) for q in needed}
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


def _write(results, out_path):
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=1, default=float)


def run(cfg: Config, dataset: Dataset, es: EdgeStream, feat: StateFeatures, cache: Optional[Path] = None,
        out_path: Optional[Path] = None, detectors: Sequence[Tuple[str, dict]] = (), verbose: bool = True,
        views: Optional[Dict[str, Optional[Sequence[int]]]] = None) -> dict:
    """One split, one representation, one or several detectors ((kind, {k, alpha}) pairs; default cfg).

    `views` maps names to column subsets of the representation (None = all columns), each evaluated separately;
    the features are computed only once."""
    t0 = time.perf_counter()
    train, test, groups, lengths, grid, layout = prepare(dataset, es, cfg)
    t = time.perf_counter()
    feat.fit(es, train, groups, cfg.seed)
    t_fit = time.perf_counter() - t
    rec = stage_record(es, list(train) + list(test), grid)
    tag = f"{dataset.name}|{cfg.subset}|{cfg.tau}|{cfg.seed}|{cfg.attack_rate}|{cfg.per_doubling}"
    t = time.perf_counter()
    X = compute_features(feat, es, rec, cache, tag)
    t_feat = time.perf_counter() - t
    if verbose:
        print(f"[{feat.name}] {dataset.name} {cfg.subset} seed {cfg.seed}: {len(train)} train / {len(test)} test "
              f"graphs; features: fit {t_fit:.0f}s, states {t_feat:.0f}s", flush=True)
    results = {"config": asdict(cfg), "dataset": dataset.name, "features": feat.describe(),
               "split": {"train": [int(g) for g in train], "test": [int(g) for g in test]},
               "timing": {"features_fit_s": t_fit, "features_s": t_feat},
               "environment": {"isgad": __version__, "python": platform.python_version(), "numpy": np.__version__},
               "detectors": {}}
    if getattr(feat, "stats", None):
        results["engine"] = {"seconds": feat.seconds, "edges": feat.edges, "stats": feat.stats}
    for vname, cols in (views or {"": None}).items():
        Xv = X if cols is None else {g: x[:, list(cols)] for g, x in X.items()}
        for kind, kw in (list(detectors) or [(cfg.detector, {})]):
            c = Config(**{**asdict(cfg), "detector": kind, **kw})
            r = evaluate_stagewise(c, dataset, train, test, Xv, rec, grid, layout, lengths, es)
            label = (f"{vname}/" if vname else "") + kind + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
            results["detectors"][label] = r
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
    need = {g: {int(L)} | set(prefix_q) for g, L in zip(test, lengths)}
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
    if layout is not None:
        tg = list(test)
        st = stream_metrics(y, layout.seen, layout.edges, lengths,
                            lambda gg, nn: at(scores, [tg[int(i)] for i in gg], nn), None,
                            alarm_at=lambda gg, nn: at(alarms, [tg[int(i)] for i in gg], nn).astype(bool))
        rows = st.pop("rows")
        r["stream"] = st
        r["stream_rows"] = [{k: x[k] for k in ("edges", "auc", "ap", "fpr", "fnr", "n_graphs",
                                                "before_first_attack_complete")} for x in rows]
    r["timing"] = {"fit_s": t_fit, "scoring_s": t_score}
    name = label or getattr(method, "name", "method")
    results = {"config": asdict(cfg), "dataset": dataset.name,
               "method": method.describe() if hasattr(method, "describe") else {"name": name},
               "split": {"train": [int(g) for g in train], "test": [int(g) for g in test]},
               "timing": {"total_s": time.perf_counter() - t0},
               "environment": {"isgad": __version__, "python": platform.python_version(), "numpy": np.__version__},
               "detectors": {name: r}}
    if verbose:
        print(f"[{name}] {dataset.name} {cfg.subset} seed {cfg.seed}:", flush=True)
        _print(name, r)
    _write(results, out_path)
    return results
