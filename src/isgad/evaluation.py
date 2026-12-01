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

Campaign-aware statistics (StreamSpot's attacks are near-duplicates of a few campaigns, so a pooled AUC can be
driven by a single campaign):

* ``round_scores``: scores at a fixed precision (6 significant digits, as the per-graph records of
  :mod:`isgad.experiment`, then 6 decimal places), so that scores differing only by floating-point noise are tied.
  When the test graphs share a few feature states, the order of their scores can otherwise be decided by
  differences of 1e-11 (or of 1e-16 around log LOF = 0);
* ``auc``, ``auc_by_group``: AUC of all attack graphs, or of the graphs of one attack group (campaign), against all
  benign graphs (Mann-Whitney statistic, ties count 1/2, equal to ``sklearn.metrics.roc_auc_score``);
* ``tpr_at_fpr``: TPR at a fixed FPR on the (non-interpolated) ROC curve;
* ``rate_by_group``: alarm rate of every group (TPR of an attack campaign, FPR of a benign activity);
* ``bootstrap_ci`` and ``bootstrap_ci_runs``: percentile bootstrap intervals with resampling stratified by group
  (benign activities and attack campaigns), for one split or for the mean over several splits that share graphs;
* ``first_alarm``, ``graph_alarm_metrics``: graph-level metrics from per-stage alarms (benign graphs alarmed at
  least once, attack graphs detected, first alarm per group).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = ["binary_metrics", "mean_metrics", "prefix_metrics", "stream_metrics", "METRICS", "round_scores",
           "TIE_SIGNIFICANT", "TIE_DECIMALS", "auc", "auc_by_group", "tpr_at_fpr", "rate_by_group", "bootstrap_ci",
           "bootstrap_ci_runs", "first_alarm", "graph_alarm_metrics"]

METRICS = ["auc", "ap", "bacc", "f1", "precision", "recall", "fpr", "fnr"]
TIE_SIGNIFICANT = 6  # significant digits of the per-graph records (isgad.experiment)
TIE_DECIMALS = 6  # absolute resolution 1e-6 (log LOF: a relative difference of 1e-6 in LOF)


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


# ------------------------------------------------------------------------------------ campaign-aware metrics --

def _native(v):
    """Python scalar of a numpy scalar (dictionary keys)."""
    return v.item() if isinstance(v, np.generic) else v


def _sorted_unique(values: Sequence) -> List:
    u = list(dict.fromkeys(_native(v) for v in values))
    try:
        return sorted(u)
    except TypeError:
        return sorted(u, key=str)


def round_scores(score, significant: Optional[int] = TIE_SIGNIFICANT,
                 decimals: Optional[int] = TIE_DECIMALS) -> np.ndarray:
    """Scores at a fixed precision (tie rule): rounded to `significant` significant digits, exactly as the
    per-graph records of :mod:`isgad.experiment` store them (``float(f"{x:.6g}")``), then to `decimals` decimal
    places; None skips a step. NaN and infinite values are kept, -0.0 becomes 0.0.

    The rule is idempotent and gives the same values from the unrounded scores and from the 6-digit records, so
    statistics computed from either agree exactly. The absolute step merges the floating-point noise around 0
    (e.g. log LOF = +-1e-16 for LOF = 1), which relative rounding alone keeps apart."""
    s = np.array(score, dtype=np.float64)
    ok = np.isfinite(s)
    if significant is not None and ok.any():
        s[ok] = [float(f"{x:.{int(significant)}g}") for x in s[ok].tolist()]
    if decimals is not None:
        s[ok] = np.round(s[ok], int(decimals))
    return s + 0.0


def _scores(y, score) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=np.float64)
    if y.shape != score.shape or y.ndim != 1:
        raise ValueError("y and score must be 1-D arrays of the same length")
    return y, score


def _wins(pos: np.ndarray, neg_sorted: np.ndarray) -> np.ndarray:
    """Number of benign scores below every attack score, ties counting 1/2."""
    return 0.5 * (np.searchsorted(neg_sorted, pos, "left") + np.searchsorted(neg_sorted, pos, "right"))


def auc(y, score) -> float:
    """ROC AUC of the attack graphs (y = 1) against the benign graphs: probability that an attack graph scores higher
    than a benign graph, ties counting 1/2 (the value of sklearn's roc_auc_score). nan if a class is empty; the scores
    must not be NaN. Scores are compared exactly; apply :func:`round_scores` first for the tie rule."""
    y, score = _scores(y, score)
    pos, neg = score[y], np.sort(score[~y])
    if not pos.size or not neg.size:
        return math.nan
    return float(_wins(pos, neg).sum() / (pos.size * neg.size))


def auc_by_group(y, score, group) -> Dict[Hashable, float]:
    """{attack group: AUC of the attack graphs of that group against all benign graphs} (groups of attack graphs
    only; a group is expected to contain graphs of one class)."""
    y, score = _scores(y, score)
    group = np.asarray(group)
    neg = np.sort(score[~y])
    out: Dict[Hashable, float] = {}
    for g in _sorted_unique(group[y]):
        pos = score[y & (group == g)]
        out[g] = float(_wins(pos, neg).sum() / (pos.size * neg.size)) if neg.size else math.nan
    return out


def tpr_at_fpr(y, score, fprs: Sequence[float] = (0.01, 0.05)) -> Dict[float, float]:
    """{fpr: largest TPR of a threshold whose FPR is at most fpr}, read on the ROC curve without interpolation: the
    fraction of attack graphs scored strictly above the (floor(fpr * n_benign) + 1)-th highest benign score. With
    n_benign benign graphs the FPR grid is 1 / n_benign (e.g. 1 % FPR allows 3 false alarms among 375 graphs). The
    threshold is set on the test graphs themselves (an oracle operating point, unlike the detector's alarms). Scores
    are compared exactly; apply :func:`round_scores` first for the tie rule."""
    y, score = _scores(y, score)
    pos, neg = score[y], np.sort(score[~y])[::-1]
    out: Dict[float, float] = {}
    for f in fprs:
        if not pos.size or not neg.size:
            out[float(f)] = math.nan
            continue
        k = int(math.floor(float(f) * neg.size + 1e-9))
        out[float(f)] = 1.0 if k >= neg.size else float(np.mean(pos > neg[k]))
    return out


def rate_by_group(flag, group) -> Dict[Hashable, float]:
    """{group: mean of flag over the graphs of the group} (NaN entries ignored): with alarms, the TPR of an attack
    campaign or the FPR of a benign activity."""
    flag = np.asarray(flag, dtype=np.float64)
    group = np.asarray(group)
    out: Dict[Hashable, float] = {}
    for g in _sorted_unique(group):
        v = flag[(group == g) & ~np.isnan(flag)]
        out[g] = float(v.mean()) if v.size else math.nan
    return out


def _nanmean(values: Sequence[np.ndarray]) -> np.ndarray:
    v = np.stack([np.asarray(x, dtype=np.float64) for x in values])
    n = (~np.isnan(v)).sum(axis=0)
    s = np.where(np.isnan(v), 0.0, v).sum(axis=0)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _nanquantile(v: np.ndarray, q: float) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    v2 = v.reshape(v.shape[0], -1)
    out = np.array([np.quantile(c[~np.isnan(c)], q) if (~np.isnan(c)).any() else np.nan for c in v2.T])
    return out.reshape(v.shape[1:])


Stat = Callable[[np.ndarray, np.ndarray, np.ndarray], Union[float, np.ndarray]]


def bootstrap_ci_runs(runs: Sequence[Tuple[Sequence, Sequence, Sequence, Sequence]], stat: Stat, n_boot: int = 2000,
                      seed: int = 0, level: float = 0.95):
    """Mean of `stat` over several runs (e.g. the splits of several seeds) with a percentile bootstrap interval.

    A run is (gid, y, score, group) for its test graphs (score may be 2-D, one row per graph); stat(y, score, group)
    returns a float or a 1-D array (several statistics on the same resamples). The resampling is over graphs,
    stratified by group (benign activities and attack campaigns) and shared by the runs, because the splits of one
    dataset share graphs (every attack graph, most benign test graphs): in every replicate, the graphs of each group
    are drawn with replacement from the union of that group's graphs over the runs (as many draws as graphs in the
    union), and every run keeps its own graphs with the multiplicities drawn. A graph shared by several runs
    therefore has the same multiplicity in all of them.

    With a single run this is the ordinary bootstrap stratified by group, and every group keeps its size. With
    several runs whose groups do not hold the same graphs, the number of graphs of a group in a run varies between
    replicates (only the size of the union is fixed): e.g. 100 graphs of a benign activity over the runs, 75 of them
    in each split, give each split about 75 of them per replicate, not exactly 75. Statistics that depend on the
    group sizes (e.g. the number of false alarms allowed by :func:`tpr_at_fpr`) vary accordingly between
    replicates.

    The resamples depend only on the sets of graphs and groups and on `seed`, so two methods evaluated on the same
    graphs get the same resamples. NaN values of the stat are ignored in the means and quantiles. The interval covers
    the sampling of the test graphs for fixed trained models, not the variability of the training split. Returns
    (estimate, lo, hi), floats or arrays like the stat."""
    data = []
    group_of: Dict = {}
    for gid, y, score, group in runs:
        gid, group = np.asarray(gid), np.asarray(group)
        y, score = np.asarray(y).astype(bool), np.asarray(score, dtype=np.float64)
        if not (gid.ndim == y.ndim == group.ndim == 1 and gid.size == y.size == group.size == score.shape[0]):
            raise ValueError("gid, y, score and group must have one entry per graph")
        for a, b in zip(gid.tolist(), group.tolist()):
            if group_of.setdefault(a, b) != b:
                raise ValueError(f"graph {a} belongs to two groups")
        data.append((gid, y, score, group))
    if not data:
        raise ValueError("no run")
    est = _nanmean([np.asarray(stat(y, s, g), dtype=np.float64) for _, y, s, g in data])
    universe = _sorted_unique(group_of)
    pos = {a: i for i, a in enumerate(universe)}
    members: Dict = {}
    for a in universe:
        members.setdefault(group_of[a], []).append(pos[a])
    rng = np.random.default_rng(seed)
    counts = np.zeros((int(n_boot), len(universe)), dtype=np.int64)
    for g in _sorted_unique(members):
        mem = np.asarray(members[g], dtype=np.int64)
        m = mem.size
        draws = rng.integers(m, size=(int(n_boot), m)) + m * np.arange(int(n_boot))[:, None]
        counts[:, mem] = np.bincount(draws.ravel(), minlength=int(n_boot) * m).reshape(int(n_boot), m)
    index = [np.array([pos[a] for a in gid.tolist()], dtype=np.int64) for gid, *_ in data]
    reps = []
    for b in range(int(n_boot)):
        vals = []
        for (_, y, s, g), ix in zip(data, index):
            take = np.repeat(np.arange(ix.size), counts[b, ix])
            vals.append(np.asarray(stat(y[take], s[take], g[take]), dtype=np.float64))
        reps.append(_nanmean(vals))
    reps = np.asarray(reps)
    a = (1.0 - float(level)) / 2
    lo, hi = _nanquantile(reps, a), _nanquantile(reps, 1.0 - a)
    if est.ndim == 0:
        return float(est), float(lo), float(hi)
    return est, lo, hi


def bootstrap_ci(y, score, group, stat: Stat, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """stat(y, score, group) and its percentile bootstrap interval for one split, resampling the graphs with
    replacement within each group (every benign activity and attack campaign keeps its size in every replicate).
    Returns (estimate, lo, hi); see :func:`bootstrap_ci_runs` for several splits (where the group sizes of a split
    vary between replicates)."""
    y = np.asarray(y)
    return bootstrap_ci_runs([(np.arange(y.size), y, score, group)], stat, n_boot, seed, level)


def first_alarm(stages: Sequence[int], alarm) -> np.ndarray:
    """First stage (number of edges) at which every graph raises an alarm, -1 if never.

    alarm[i, j] is 1 / 0 for graph i at stage stages[j], NaN where the graph is shorter than the stage."""
    stages = np.asarray(stages)
    a = np.nan_to_num(np.asarray(alarm, dtype=np.float64), nan=0.0) > 0
    if a.ndim != 2 or a.shape[1] != stages.size:
        raise ValueError("alarm must be (graphs, stages)")
    hit = a.any(axis=1)
    return np.where(hit, stages[np.argmax(a, axis=1)] if stages.size else -1, -1).astype(np.int64)


def graph_alarm_metrics(y, group, stages: Sequence[int], alarm, lengths=None) -> Dict[str, object]:
    """Graph-level metrics of per-stage alarms (a graph is scored at every stage it reaches, see
    :func:`first_alarm`): fraction of benign graphs alarmed at least once, fraction of attack graphs detected, and
    per group the fraction of graphs alarmed at least once and the median / mean first-alarm stage of the alarmed
    graphs (in edges, and as a fraction of the graph length if `lengths` is given)."""
    y = np.asarray(y).astype(bool)
    group = np.asarray(group)
    fa = first_alarm(stages, alarm)
    if fa.size != y.size or group.size != y.size:
        raise ValueError("one entry per graph expected")
    ever = fa >= 0
    lengths = None if lengths is None else np.asarray(lengths, dtype=np.float64)
    out: Dict[str, object] = {
        "benign_ever_alarmed": float(ever[~y].mean()) if (~y).any() else math.nan,
        "attack_detected": float(ever[y].mean()) if y.any() else math.nan,
        "groups": {},
    }
    for g in _sorted_unique(group):
        m = group == g
        d = fa[m & ever].astype(np.float64)
        r = {"n": int(m.sum()), "attack": bool(y[m].all()), "ever_alarmed": float(ever[m].mean()),
             "first_alarm_median": float(np.median(d)) if d.size else math.nan,
             "first_alarm_mean": float(d.mean()) if d.size else math.nan}
        if lengths is not None:
            r["first_alarm_fraction_median"] = float(np.median(d / lengths[m & ever])) if d.size else math.nan
        out["groups"][g] = r
    return out
