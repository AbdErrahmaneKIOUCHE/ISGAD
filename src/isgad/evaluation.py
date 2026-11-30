"""Metrics. Attacks are the positive class.

* ``binary_metrics``: FPR, FNR, precision, recall, F1, balanced accuracy, AP and AUC (same definitions as HADAPT).
* ``prefix_metrics``: every test graph truncated to its first n edges (the same n for all graphs), so that the
  size of a graph cannot separate the classes; n is taken below the length of the shortest test graph.
* ``stream_metrics``: replay of an interleaved stream (`splits.simulate`). At every snapshot, the graphs that have
  started are scored on the edges seen so far. Besides the per-snapshot metrics of HADAPT / LEADS, it reports the
  metrics restricted to the snapshots taken before the first attack graph is complete (afterwards, attacks are the
  shortest graphs of the stream and graph size alone separates them), the detection delay of every attack graph
  (edges of the graph seen before its first alarm) and the fraction of benign graphs that raise an alarm at least
  once along the stream.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = ["binary_metrics", "mean_metrics", "prefix_metrics", "stream_metrics", "METRICS"]

METRICS = ["auc", "ap", "bacc", "f1", "precision", "recall", "fpr", "fnr"]


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.nan


def binary_metrics(y_true, y_pred, score) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    score = np.asarray(score, dtype=np.float64)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    fpr, fnr = _ratio(fp, fp + tn), _ratio(fn, fn + tp)
    both = 0 < y_true.sum() < y_true.size
    return {
        "n_graphs": int(y_true.size), "n_attack": int(y_true.sum()), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "fpr": fpr, "fnr": fnr, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn > 0 else math.nan,
        "bacc": 1 - (fpr + fnr) / 2 if not (math.isnan(fpr) or math.isnan(fnr)) else math.nan,
        "ap": float(average_precision_score(y_true, score)) if both else math.nan,
        "auc": float(roc_auc_score(y_true, score)) if both else math.nan,
    }


def mean_metrics(rows: Sequence[Dict[str, float]], keys: Sequence[str] = METRICS) -> Dict[str, float]:
    out = {}
    for m in keys:
        v = np.array([r[m] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        out[m] = float(v.mean()) if v.size else math.nan
    return out


def prefix_metrics(y: np.ndarray, scores: np.ndarray, alarms: np.ndarray) -> Dict[str, float]:
    """Metrics of graphs truncated to the same number of edges (scores and alarms of the truncated graphs)."""
    return binary_metrics(y, alarms, scores)


def stream_metrics(y: np.ndarray, seen: np.ndarray, edges: np.ndarray, lengths: np.ndarray,
                   score_at: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   threshold_at: Callable[[np.ndarray], np.ndarray],
                   alarm_at: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None) -> Dict[str, object]:
    """Replays a stream layout.

    seen[s, g]: edges of test graph g seen at snapshot s; score_at(graphs, n) and threshold_at(n) give the score
    and the threshold of graphs after n edges (vectorised). Returns per-snapshot rows and summaries."""
    S, G = seen.shape
    y = np.asarray(y).astype(bool)
    lengths = np.asarray(lengths)
    # scores of every distinct (graph, n) pair, computed once
    cache: Dict[int, Dict[int, float]] = {g: {} for g in range(G)}
    need_g, need_n = [], []
    for g in range(G):
        ns = np.unique(seen[:, g])
        ns = ns[ns > 0]
        need_g.append(np.full(ns.size, g))
        need_n.append(ns)
    gg = np.concatenate(need_g)
    nn = np.concatenate(need_n)
    sc = score_at(gg, nn)
    alarm = alarm_at(gg, nn) if alarm_at is not None else sc >= threshold_at(nn)
    for g, n, s_, a in zip(gg, nn, sc, alarm):
        cache[int(g)][int(n)] = (float(s_), bool(a))
    complete = seen >= lengths[None, :]
    att_done = complete[:, y].any(axis=1) if y.any() else np.zeros(S, dtype=bool)
    first_done = int(np.argmax(att_done)) if att_done.any() else S
    rows: List[Dict[str, float]] = []
    ever_alarm = np.zeros(G, dtype=bool)
    first_alarm_edges = np.full(G, -1, dtype=np.int64)
    for s in range(S):
        active = np.flatnonzero(seen[s] > 0)
        if active.size == 0:
            continue
        vals = [cache[int(g)][int(seen[s, g])] for g in active]
        sc_s = np.array([v[0] for v in vals])
        al_s = np.array([v[1] for v in vals])
        newly = active[al_s & ~ever_alarm[active]]
        first_alarm_edges[newly] = seen[s, newly]
        ever_alarm[active[al_s]] = True
        row = {"snapshot": s, "edges": int(edges[s]), "before_first_attack_complete": s < first_done}
        row.update(binary_metrics(y[active], al_s, sc_s))
        rows.append(row)
    pre = [r for r in rows if r["before_first_attack_complete"]]
    delays = first_alarm_edges[y]
    detected = delays >= 0
    return {
        "rows": rows,
        "mean": mean_metrics(rows),
        "mean_before_first_attack_complete": mean_metrics(pre) if pre else {},
        "first_attack_complete_edges": int(edges[first_done]) if first_done < S else None,
        "final": rows[-1] if rows else {},
        "attack_detected": float(detected.mean()) if y.any() else math.nan,
        "detection_delay_edges_median": float(np.median(delays[detected])) if detected.any() else math.nan,
        "detection_delay_fraction_median": float(np.median(delays[detected] / lengths[y][detected]))
        if detected.any() else math.nan,
        "benign_ever_alarmed": float(ever_alarm[~y].mean()) if (~y).any() else math.nan,
    }
