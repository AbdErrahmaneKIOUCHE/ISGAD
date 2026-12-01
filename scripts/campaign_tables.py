"""Per-campaign tables of the StreamSpot experiments, with bootstrap confidence intervals.

The attack graphs of StreamSpot are near-duplicates of two campaigns (drive-by download, Java), so an AUC pooled over
all attack graphs can be decided by a single campaign. For every method and detector (mean over the seeds), this
script reports per campaign:

* the prefix AUC and the TPR at 1 % FPR (ROC, threshold set on the benign test graphs) at the stages closest to
  4.9k, 6.9k, 9.7k, 13.8k and 19.5k edges, and on the complete graphs;
* the operating point of the detector itself (thresholds learnt on the training graphs): FPR on the benign graphs
  and TPR per campaign;
* graph-level metrics over every stage a graph reaches: benign graphs alarmed at least once (overall and per
  activity), attack graphs detected and first alarm per campaign;
* the per-campaign AUC at every prefix stage from 2k edges, and the first stage from which it stays >= 0.9;
* ties at the prefix stages: distinct scores (and, for recomputed runs, distinct feature states, attack graphs whose
  state is also the state of a benign graph, and the AUCs of the unrounded scores).

Tie rule: every AUC and TPR is computed from the scores at a fixed precision, :func:`isgad.evaluation.round_scores`
(6 significant digits, the precision of the per-graph records, then 6 decimal places), so that scores that differ
only by floating-point noise are tied. Both sources therefore give the same tables. Cells of a method at a stage where
its scores of the test graphs take fewer than ``FEW`` = 50 distinct values (mean over seeds) are marked: their AUC is
decided by how a handful of states are ranked. The AUCs are also compared with the prefix AUCs stored in the JSONs (computed
by the experiments from unrounded scores).

Intervals: 95 % percentile bootstrap of the mean over seeds, resampling the test graphs within every benign activity
and attack campaign, the resamples being shared by the seeds (:func:`isgad.evaluation.bootstrap_ci_runs`; the
number of graphs of a group in a split varies between replicates). They reflect the sampling of the test graphs for
fixed trained models, not the variability of the training split, and cannot reflect the small number of campaigns.

Two sources:

``new``       result JSONs whose detectors store per-graph scores and alarms (the "per_graph" entry written by
              :mod:`isgad.experiment`)::

                  python scripts/campaign_tables.py new --results results/streamspot --out CAMPAIGNS.md

``existing``  the published results, whose JSONs keep only aggregated metrics: the per-graph scores are recomputed
              from the cached features (``results/streamspot/cache``, read only; the cache file of every run is
              found from its key, as in :func:`isgad.experiment.compute_features`) with the same stage-wise
              detector, and checked against the prefix AUC / FPR / FNR, the thresholds and the static scores of the
              JSONs before the tables are written::

                  python scripts/campaign_tables.py existing --results results/streamspot \\
                      --out results/streamspot/CAMPAIGNS.md

``--save-per-graph DIR`` (existing) writes the recomputed per-graph entries as result JSONs that ``new`` reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # the parallelism comes from the worker processes

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.evaluation import (TIE_DECIMALS, TIE_SIGNIFICANT, auc, auc_by_group, binary_metrics,  # noqa: E402
                              bootstrap_ci_runs, first_alarm, round_scores, tpr_at_fpr)

TARGETS = (4900, 6900, 9700, 13800, 19500)
CURVE_FROM = 2000
FPR = 0.01
FEW = 50  # fewer distinct scores (tie rule) among the test graphs of a stage: the cell is marked
MARK = "†"
# (JSON stem, detector label, name) of the representations analysed from the published results
EXISTING = [("ged-m10", "both/lof_k5", "ISGAD (d_B, m = 10)"),
            ("hist-m10", "lof_k5", "branch histogram, no assignment"),
            ("trivial", "lof_k5", "trivial features"),
            ("size", "lof_k5", "sizes"),
            ("leadsfeat", "lof_k5", "LEADS embedding")]
STEM = re.compile(r"^(?P<tag>.+)_(?P<subset>[^_]+)_seed(?P<seed>\d+)_(?P<method>.+)$")


def _sig(x, digits: int = 6):
    """Float rounded to `digits` significant digits (None for None / NaN)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return float(f"{float(x):.{digits}g}")


# ---------------------------------------------------------------------------------------------- per-graph runs --

@dataclass
class Run:
    """Per-graph scores and alarms of one detector on one split (contract of the "per_graph" entry)."""

    dataset: str
    subset: str
    seed: int
    method: str
    detector: str
    name: str
    gid: np.ndarray
    y: np.ndarray
    group: np.ndarray
    length: np.ndarray
    stages: np.ndarray
    score: np.ndarray  # (graphs, stages) at the tie rule (round_scores), NaN where the graph is shorter
    alarm: np.ndarray  # alarms of the detector (its scores compared with its thresholds at full precision)
    static_score: np.ndarray  # tie rule
    static_alarm: np.ndarray
    ref_auc: Optional[Dict[int, float]] = None  # prefix AUCs stored in the result JSON (unrounded scores)
    states: Optional[Dict[int, dict]] = None  # distinct feature states at the prefix stages (recomputed runs)
    raw_score: Optional[np.ndarray] = None  # unrounded scores (recomputed runs)
    raw_static: Optional[np.ndarray] = None

    @classmethod
    def from_per_graph(cls, pg: dict, dataset: str, subset: str, seed: int, method: str, detector: str,
                       name: Optional[str] = None) -> "Run":
        st = np.asarray(pg["stages"], dtype=np.int64)

        def mat(key):
            return np.array([[np.nan if v is None else float(v) for v in pg[key][str(int(q))]] for q in st],
                            dtype=np.float64).T.reshape(len(pg["gid"]), st.size)

        def vec(key):
            return np.array([np.nan if v is None else float(v) for v in pg[key]], dtype=np.float64)

        return cls(dataset, subset, int(seed), method, detector, name or f"{method} {detector}",
                   np.asarray(pg["gid"]), np.asarray(pg["y"]).astype(bool), np.asarray(pg["group"]).astype(str),
                   np.asarray(pg["length"], dtype=np.float64), st, round_scores(mat("score")), mat("alarm"),
                   round_scores(vec("static_score")), vec("static_alarm"))

    def to_per_graph(self) -> dict:
        """The "per_graph" entry of isgad.experiment (scores rounded to 6 significant digits)."""
        def col(a):
            return [None if np.isnan(v) else _sig(v) for v in a]

        def flag(a):
            return [None if np.isnan(v) else int(v) for v in a]

        score = self.score if self.raw_score is None else self.raw_score
        static = self.static_score if self.raw_static is None else self.raw_static
        return {"gid": [int(g) for g in self.gid], "y": [int(v) for v in self.y], "group": [str(g) for g in self.group],
                "length": [int(v) for v in self.length], "stages": [int(q) for q in self.stages],
                "score": {str(int(q)): col(score[:, j]) for j, q in enumerate(self.stages)},
                "alarm": {str(int(q)): flag(self.alarm[:, j]) for j, q in enumerate(self.stages)},
                "static_score": col(static), "static_alarm": flag(self.static_alarm)}


def load_new_runs(results: Path, methods: Optional[Sequence[str]] = None,
                  detectors: Optional[Sequence[str]] = None) -> List[Run]:
    """Runs of every result JSON of `results` whose detectors store "per_graph"."""
    runs = []
    for p in sorted(Path(results).glob("*.json")):
        m = STEM.match(p.stem)
        if not m or (methods and m["method"] not in methods):
            continue
        d = json.loads(p.read_text())
        for label, r in d.get("detectors", {}).items():
            if "per_graph" not in r or (detectors and label not in detectors):
                continue
            cfg = d.get("config", {})
            run = Run.from_per_graph(r["per_graph"], d.get("dataset", m["tag"]), cfg.get("subset", m["subset"]),
                                     cfg.get("seed", int(m["seed"])), m["method"], label)
            run.ref_auc = {int(q): v["auc"] for q, v in r.get("prefix", {}).items()}
            runs.append(run)
    return runs


# ------------------------------------------------------------------------- recomputation from cached features --

def graph_lengths(edges: Path, cache_dir: Path) -> Dict[int, int]:
    """Number of edges of every graph (from the offsets of the parsed edge cache when it exists)."""
    from isgad.data import _cache_key, load_edges

    path = None
    if Path(edges).exists():
        p = Path(cache_dir) / f"edges_{Path(edges).stem}_{_cache_key(Path(edges))}.npz"
        path = p if p.exists() else None
    if path is None:
        cands = sorted(Path(cache_dir).glob(f"edges_{Path(edges).stem}_*.npz"))
        path = cands[0] if len(cands) == 1 else None
    if path is not None:
        with np.load(path) as z:
            gids, off = z["gids"], z["offsets"]
    else:
        es = load_edges(Path(edges), cache_dir=Path(cache_dir), verbose=True)
        gids, off = es.gids, es.offsets
    return {int(g): int(off[i + 1] - off[i]) for i, g in enumerate(gids)}


def _parse_label(label: str) -> Tuple[str, str, dict]:
    """'both/lof_k5' -> ('both', 'lof', {'k': 5}) (inverse of the labels of isgad.experiment.run)."""
    view, _, det = label.rpartition("/")
    kind, *opts = det.split("_")
    kw = {}
    for o in opts:
        m = re.fullmatch(r"([a-z]+)([0-9.]+)", o)
        if not m or m[1] not in ("k", "alpha"):
            raise ValueError(f"cannot parse detector label {label!r}")
        kw[m[1]] = int(m[2]) if m[1] == "k" else float(m[2])
    return view, kind, kw


def _load_cache(path: Path) -> Dict[int, np.ndarray]:
    with np.load(path) as z:
        return {int(k[1:]): z[k] for k in z.files}


def _find_cache(d: dict, rec: Dict[int, np.ndarray], cache_dir: Path, probe) -> Tuple[Dict[int, np.ndarray], str]:
    """Feature cache of a run: the file named by its key (same key as isgad.experiment.compute_features),
    otherwise the cache of the same graphs whose recomputed prefix AUCs match the JSON (`probe`)."""

    def _key(*parts) -> str:
        return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]

    c = d["config"]
    tag = f"{d['dataset']}|{c['subset']}|{c['tau']}|{c['seed']}|{c['attack_rate']}|{c['per_doubling']}"
    h = _key(tag, json.dumps(d["features"], sort_keys=True),
             *[f"{g}:{hashlib.sha1(np.asarray(r).tobytes()).hexdigest()}" for g, r in sorted(rec.items())])
    name = d["features"]["name"]
    p = Path(cache_dir) / f"{name}_{h}.npz"
    if p.exists():
        X = _load_cache(p)
        if set(X) >= set(rec) and all(X[g].shape[0] == rec[g].size for g in rec):
            return X, f"key {p.name}"
    for p in sorted(Path(cache_dir).glob(f"{name}_*.npz")):
        X = _load_cache(p)
        if set(X) != set(rec) or any(X[g].shape[0] != rec[g].size for g in rec):
            continue
        if probe(X):
            return X, f"match {p.name}"
    raise FileNotFoundError(f"no feature cache of {name} for {tag}")


def recompute(job: Tuple[Path, str, str, Path, Dict[int, int], Dict[int, str]]) -> Tuple[Run, dict]:
    """Per-graph scores and alarms of one published run, recomputed from its cached features, and the largest
    deviations from the metrics stored in its JSON."""
    from isgad.data import streamspot
    from isgad.detectors import StageModel, stages

    path, label, name, cache_dir, lengths, group_of = job
    d = json.loads(Path(path).read_text())
    cfg = d["config"]
    train, test = [int(g) for g in d["split"]["train"]], [int(g) for g in d["split"]["test"]]
    ref = d["detectors"][label]
    view, kind, kw = _parse_label(label)
    k, alpha = kw.get("k", cfg["k"]), kw.get("alpha", cfg["alpha"])
    folds, seed = cfg["folds"], cfg["seed"]
    m = d["features"].get("m")
    cols = {"norm": list(range(m)), "resid": list(range(m, 2 * m))}.get(view) if m else None
    ds = streamspot()
    y = np.array([ds.is_attack(g) for g in test])
    L = np.array([lengths[g] for g in test], dtype=np.int64)
    grid = stages(max(lengths[g] for g in train + test), cfg["per_doubling"])
    rec = {g: np.unique(np.concatenate([grid[grid <= lengths[g]], [lengths[g]]])).astype(np.int64)
           for g in train + test}
    row = {g: {int(v): i for i, v in enumerate(r)} for g, r in rec.items()}

    def model(Xr):
        return StageModel(kind, k, alpha, folds, seed).fit(Xr, np.array(train))

    def prefix_auc(X, q):
        sel = (lambda a: a) if cols is None else (lambda a: a[..., cols])
        mm = model(np.vstack([sel(X[g][row[g][min(q, lengths[g])]]) for g in train]))
        return auc(y, mm.score(np.vstack([sel(X[g][row[g][q]]) for g in test])))

    probes = [int(q) for q in list(ref["prefix"])[-2:]]
    X, how = _find_cache(d, rec, cache_dir, lambda X: all(
        abs(prefix_auc(X, q) - ref["prefix"][str(q)]["auc"]) < 1e-9 for q in probes))
    if cols is not None:
        X = {g: x[:, cols] for g, x in X.items()}

    def state(g, n):
        return X[g][row[g][int(n)]]

    sm = model(np.vstack([state(g, lengths[g]) for g in train]))
    static = sm.score(np.vstack([state(g, n) for g, n in zip(test, L)]))
    static_alarm = sm.alarm(static)
    needed = grid[grid <= L.max()]
    S = np.full((len(test), needed.size), np.nan)
    A = np.full((len(test), needed.size), np.nan)
    thr = {}
    states = {}
    group = np.array([group_of[g] for g in test])
    for j, q in enumerate(needed):
        Xr = np.vstack([state(g, min(int(q), lengths[g])) for g in train])
        mq = model(Xr)
        ok = np.flatnonzero(L >= q)
        Xt = np.vstack([state(test[i], q) for i in ok])
        S[ok, j] = mq.score(Xt)
        A[ok, j] = S[ok, j] > mq.threshold
        thr[int(q)] = mq.threshold
        if ok.size == len(test):  # prefix stage: distinct states, attack states equal to a benign state
            benign = {x.tobytes() for x in np.vstack([Xr, Xt[~y]])}
            same = np.array([x.tobytes() in benign for x in Xt])
            states[int(q)] = {"distinct": int(np.unique(Xt, axis=0).shape[0]),
                              "shared": {c: float(same[group == c].mean()) for c in sorted(set(group[y]))}}
    # deviations from the JSON (unrounded scores, as the experiment computed them)
    col = {int(q): j for j, q in enumerate(needed)}
    dev = {"auc": 0.0, "fpr": 0.0, "fnr": 0.0, "threshold": 0.0, "static_score": 0.0, "static_auc": 0.0,
           "n_prefix": 0}
    for qs, r in ref["prefix"].items():
        j = col[int(qs)]
        bm = binary_metrics(y, A[:, j].astype(bool), S[:, j])
        for key in ("auc", "fpr", "fnr"):
            dev[key] = max(dev[key], abs(bm[key] - r[key]))
        dev["n_prefix"] += 1
    for qs, t in ref.get("thresholds", {}).items():
        t0 = thr[int(qs)]
        if not (math.isinf(t) and math.isinf(t0) and t == t0):
            dev["threshold"] = max(dev["threshold"], abs(t - t0))
    ss = np.array([ref["static_scores"][str(g)] for g in test])
    dev["static_score"] = float(np.max(np.abs(ss - static)))
    dev["static_auc"] = abs(binary_metrics(y, static_alarm, static)["auc"] - ref["static"]["auc"])
    dev["cache"] = how
    # alarms of the detector that the tie rule would change (scores and threshold compared after round_scores)
    Sr = round_scores(S)
    flips = []
    for j, q in enumerate(needed):
        ok = ~np.isnan(S[:, j])
        flips.append(int(np.sum((Sr[ok, j] > round_scores([thr[int(q)]])[0]) != (A[ok, j] > 0))))
    dev["alarm_flips"] = {"decisions": int((~np.isnan(S)).sum()), "changed": int(sum(flips)),
                          "stages": int(sum(f > 0 for f in flips)), "max_per_stage": max(flips, default=0)}
    mstem = STEM.match(Path(path).stem)["method"]
    run = Run(d["dataset"], cfg["subset"], int(seed), mstem, label, name, np.array(test), y, group,
              L.astype(np.float64), needed.astype(np.int64), Sr, A, round_scores(static),
              static_alarm.astype(np.float64), ref_auc={int(q): float(r["auc"]) for q, r in ref["prefix"].items()},
              states=states, raw_score=S, raw_static=static.astype(np.float64))
    return run, dev


def existing_runs(results: Path, reps: Sequence[Tuple[str, str, str]], edges: Path, data_cache: Path,
                  workers: int) -> Tuple[List[Run], List[dict]]:
    from isgad.data import streamspot

    lengths = graph_lengths(edges, data_cache)
    group_of = {g: c.name for c in streamspot().classes for g in c.gids}
    jobs = []
    for stem, label, name in reps:
        for p in sorted(Path(results).glob(f"*_{stem}.json")):
            m = STEM.match(p.stem)
            if m and m["method"] == stem:
                jobs.append((p, label, name, Path(results) / "cache", lengths, group_of))
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        out = list(ex.map(recompute, jobs))
    return [r for r, _ in out], [{"file": j[0].name, "label": j[1], **dev} for j, (_, dev) in zip(jobs, out)]


# ------------------------------------------------------------------------------------------------- statistics --

def _arrays(run: Run, j: Optional[int], what: str = "score"):
    """(gid, y, values, group) of the graphs scored at stage column j (None: complete graphs)."""
    if j is None:
        v = run.static_score if what == "score" else run.static_alarm
    else:
        v = (run.score if what == "score" else run.alarm)[:, j]
    ok = ~np.isnan(v)
    return run.gid[ok], run.y[ok], v[ok], run.group[ok]


def _score_stat(campaigns: Sequence[str]):
    """[AUC, TPR@FPR] of all attacks, then of every campaign against all benign graphs."""
    def stat(y, s, g):
        a = auc_by_group(y, s, g)
        out = [auc(y, s), tpr_at_fpr(y, s, (FPR,))[FPR]]
        for c in campaigns:
            m = ~y | (g == c)
            out += [a.get(c, math.nan), tpr_at_fpr(y[m], s[m], (FPR,))[FPR] if (g == c).any() else math.nan]
        return np.array(out)
    return stat


def _alarm_stat(campaigns: Sequence[str]):
    """[FPR on benign graphs, TPR of all attacks, TPR of every campaign]."""
    def stat(y, a, g):
        out = [a[~y].mean() if (~y).any() else math.nan, a[y].mean() if y.any() else math.nan]
        out += [a[g == c].mean() if (g == c).any() else math.nan for c in campaigns]
        return np.array(out)
    return stat


def _graph_stat(campaigns: Sequence[str]):
    """[benign alarmed at least once, attacks detected, per campaign: detected, median first alarm (edges)]."""
    def stat(y, v, g):
        ever, fa = v[:, 0] > 0, v[:, 1]
        out = [ever[~y].mean() if (~y).any() else math.nan, ever[y].mean() if y.any() else math.nan]
        for c in campaigns:
            m = g == c
            out += [ever[m].mean() if m.any() else math.nan,
                    float(np.median(fa[m & ever])) if (m & ever).any() else math.nan]
        return np.array(out)
    return stat


def _closest(stages: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.log(stages) - math.log(target))))


def _distinct(v: np.ndarray) -> int:
    """Number of distinct values of the graphs scored (NaN: not scored)."""
    return int(np.unique(v[~np.isnan(v)]).size)


def _labelled_aucs(y, s, g, campaigns: Sequence[str]) -> List[float]:
    """[AUC of all attacks] + [AUC of every campaign], against all benign graphs."""
    a = auc_by_group(y, s, g)
    return [auc(y, s)] + [a.get(c, math.nan) for c in campaigns]


def summarize(runs: List[Run], targets: Sequence[int], n_boot: int, seed: int) -> dict:
    """Statistics of the runs of one (dataset, subset, method, detector) over its seeds."""
    runs = sorted(runs, key=lambda r: r.seed)
    camps = sorted({str(g) for r in runs for g in r.group[r.y]})
    benign = sorted({str(g) for r in runs for g in r.group[~r.y]})
    out = {"seeds": [r.seed for r in runs], "campaigns": camps, "benign": benign,
           "n_benign": int(np.mean([(~r.y).sum() for r in runs])), "n_attack": int(np.mean([r.y.sum() for r in runs])),
           "columns": [], "score": [], "alarm": []}
    cols: List[Tuple[str, Optional[List[int]]]] = []
    for t in targets:
        js = [_closest(r.stages, t) for r in runs]
        qs = sorted({int(r.stages[j]) for r, j in zip(runs, js)})
        cols.append(("/".join(f"{q:,}" for q in qs), js))
    cols.append(("complete", None))
    out["distinct"] = []  # mean number of distinct scores (tie rule) of the test graphs, per column
    for head, js in cols:
        out["columns"].append(head)
        out["distinct"].append(float(np.mean([_distinct(r.static_score if js is None else r.score[:, js[i]])
                                              for i, r in enumerate(runs)])))
        for what, stat, key in (("score", _score_stat(camps), "score"), ("alarm", _alarm_stat(camps), "alarm")):
            data = [_arrays(r, None if js is None else js[i], what) for i, r in enumerate(runs)]
            est, lo, hi = bootstrap_ci_runs(data, stat, n_boot, seed)
            out[key].append((est, lo, hi))
    # graph level: alarms at every stage reached
    data = []
    for r in runs:
        fa = first_alarm(r.stages, r.alarm)
        data.append((r.gid, r.y, np.c_[fa >= 0, fa].astype(np.float64), r.group))
    out["graph"] = bootstrap_ci_runs(data, _graph_stat(camps), n_boot, seed)
    out["benign_activity"] = {b: float(np.mean([(first_alarm(r.stages, r.alarm)[r.group == b] >= 0).mean()
                                                for r in runs if (r.group == b).any()])) for b in benign}
    # per-campaign AUC at every common prefix stage where every test graph is scored
    common = sorted(set.intersection(*[set(int(q) for j, q in enumerate(r.stages)
                                           if not np.isnan(r.score[:, j]).any()) for r in runs]))
    curve, curve_distinct = {}, {}
    for q in common:
        vals, nd = [], []
        for r in runs:
            j = int(np.flatnonzero(r.stages == q)[0])
            vals.append(_labelled_aucs(r.y, r.score[:, j], r.group, camps))
            nd.append(_distinct(r.score[:, j]))
        curve[q] = np.nanmean(np.array(vals), axis=0)
        curve_distinct[q] = float(np.mean(nd))
    out["curve"], out["curve_distinct"] = curve, curve_distinct
    # ties at the target stages: distinct scores with and without the tie rule, and (runs recomputed from features)
    # distinct states, attack graphs whose state equals the state of a benign graph, AUCs of the unrounded scores
    out["ties"] = []
    for _, js in cols[:-1]:
        nd, nraw, araw, st, sh = [], [], [], [], defaultdict(list)
        for r, j in zip(runs, js):
            v = r.score[:, j]
            ok = ~np.isnan(v)
            nd.append(_distinct(v))
            if r.raw_score is not None:
                nraw.append(_distinct(r.raw_score[:, j]))
                araw.append(_labelled_aucs(r.y[ok], r.raw_score[ok, j], r.group[ok], camps))
            q = int(r.stages[j])
            if r.states and q in r.states:
                st.append(r.states[q]["distinct"])
                for c, f in r.states[q]["shared"].items():
                    sh[c].append(f)
        full = len(nraw) == len(runs)
        out["ties"].append({"distinct_scores": float(np.mean(nd)),
                            "distinct_raw": float(np.mean(nraw)) if full else None,
                            "auc_raw": np.nanmean(np.array(araw), axis=0).tolist() if full else None,
                            "distinct_states": float(np.mean(st)) if len(st) == len(runs) else None,
                            "shared": {c: float(np.mean(f)) for c, f in sh.items() if len(f) == len(runs)}})
    # AUCs at the tie rule against the prefix AUCs stored in the JSONs (unrounded scores)
    dev = []
    for r in runs:
        for q, a in (r.ref_auc or {}).items():
            j = np.flatnonzero(r.stages == q)
            if j.size:
                v = r.score[:, j[0]]
                ok = ~np.isnan(v)
                dev.append((abs(auc(r.y[ok], v[ok]) - a), q, _distinct(v)))
    many = [d for d, _, n in dev if n >= FEW]
    out["ref_dev"] = None if not dev else {
        "n": len(dev), "max": max(d for d, _, _ in dev), "n_off": sum(d > 1e-3 for d, _, _ in dev),
        "stages_off": sorted({q for d, q, _ in dev if d > 1e-3}), "n_many": len(many),
        "max_many": max(many, default=math.nan)}
    return out


def _summarize_job(args):
    key, runs, targets, n_boot, seed = args
    return key, summarize(runs, targets, n_boot, seed)


# --------------------------------------------------------------------------------------------------- markdown --

def _ci(e, lo, hi, digits=3) -> str:
    if e is None or np.isnan(e):
        return "-"
    return f"{e:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _edges(e, lo, hi) -> str:
    if np.isnan(e):
        return "-"
    return f"{e:,.0f} [{lo:,.0f}, {hi:,.0f}]"


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def render(stats: Dict[Tuple[str, str, str, str], dict], names: Dict[Tuple[str, str], str],
           order: Sequence[Tuple[str, str]], curve_from: int = CURVE_FROM) -> List[str]:
    lines: List[str] = []
    by_sub: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for (ds, sub, meth, det) in stats:
        by_sub[(ds, sub)].append((meth, det))
    sub_order = ["ALL", "GFC", "YDC", "YDG"]
    for ds, sub in sorted(by_sub, key=lambda k: (k[0], sub_order.index(k[1]) if k[1] in sub_order else 99, k[1])):
        mds = sorted(by_sub[(ds, sub)], key=lambda md: (order.index(md) if md in order else len(order), md))
        S = {md: stats[(ds, sub) + md] for md in mds}
        first = S[mds[0]]
        camps = first["campaigns"]
        seeds = sorted({s for v in S.values() for s in v["seeds"]})
        lines += [f"## {ds} {sub}", "",
                  f"Seeds {', '.join(map(str, seeds))}; {first['n_benign']} benign test graphs "
                  f"({', '.join(first['benign'])}) and {first['n_attack']} attack graphs "
                  f"({', '.join(camps)}) per split. Mean over seeds [95 % bootstrap interval].", ""]
        head = ["method", "attack graphs"] + first["columns"]
        labels = ["all"] + camps

        def mark(md, k):  # column k of the target stages: few distinct scores
            return MARK if S[md]["distinct"][k] < FEW else ""

        rows = []
        for md in mds:
            v = S[md]
            for i, c in enumerate(labels):
                rows.append([names.get(md, " ".join(md)) if i == 0 else "", c] +
                            [_ci(e[2 * i], lo[2 * i], hi[2 * i]) + mark(md, k)
                             for k, (e, lo, hi) in enumerate(v["score"])])
        lines += [f"**Prefix AUC against all benign graphs** (graphs truncated to the same number of edges; "
                  f"last column: complete graphs; {MARK}: fewer than {FEW} distinct scores among the test graphs)",
                  ""] + _table(head, rows) + [""]
        rows = []
        for md in mds:
            t = S[md]["ties"]
            sub_rows = []
            if all(x["distinct_states"] is not None for x in t):
                sub_rows.append(("distinct states of the test graphs", [f"{x['distinct_states']:.0f}" for x in t]))
                for c in camps:
                    if all(c in x["shared"] for x in t):
                        sub_rows.append((f"{c} graphs whose state is a benign state",
                                         [f"{x['shared'][c]:.2f}" for x in t]))
            if all(x["distinct_raw"] is not None for x in t):
                sub_rows.append(("distinct scores, full precision", [f"{x['distinct_raw']:.0f}" for x in t]))
            sub_rows.append(("distinct scores, tie rule", [f"{x['distinct_scores']:.0f}" for x in t]))
            if all(x["auc_raw"] is not None for x in t):
                for i, c in enumerate(labels):
                    sub_rows.append((f"AUC at full precision, {c}", [f"{x['auc_raw'][i]:.3f}" for x in t]))
            for i, (lab, vals) in enumerate(sub_rows):
                rows.append([names.get(md, " ".join(md)) if i == 0 else "", lab] + vals)
        lines += ["**Ties at the prefix stages** (mean over seeds). A state is the feature vector of a graph at the "
                  "stage; an attack graph whose state is also the state of a benign graph (training or test) cannot "
                  "be ranked above it by any detector on this representation. When the test graphs share a handful "
                  "of states, the scores of different states can differ by 1e-11 or less (1e-16 around log LOF = 0), "
                  "and an AUC computed at full precision is decided by these differences: compare the AUCs at full "
                  "precision with the AUCs at the tie rule of the table above.", ""]
        lines += _table(["method", "quantity"] + first["columns"][:-1], rows) + [""]
        rows = []
        for md in mds:
            v = S[md]
            for i, c in enumerate(labels):
                rows.append([names.get(md, " ".join(md)) if i == 0 else "", c] +
                            [_ci(e[2 * i + 1], lo[2 * i + 1], hi[2 * i + 1], 2) + mark(md, k)
                             for k, (e, lo, hi) in enumerate(v["score"])])
        lines += [f"**TPR at {FPR:.0%} FPR** (ROC read without interpolation; the threshold is set on the benign "
                  f"test graphs, an oracle operating point; {MARK}: fewer than {FEW} distinct scores)", ""]
        lines += _table(head, rows) + [""]
        rows = []
        for md in mds:
            v = S[md]
            for i, c in enumerate(["benign (FPR)", "all attacks (TPR)"] + [f"{c} (TPR)" for c in camps]):
                rows.append([names.get(md, " ".join(md)) if i == 0 else "", c] +
                            [_ci(e[i], lo[i], hi[i], 2) for e, lo, hi in v["alarm"]])
        lines += ["**Operating point of the detector** (stage thresholds learnt on the training graphs: (1 - alpha) "
                  "quantile of their out-of-fold scores)", ""] + _table(["method", "graphs"] + first["columns"], rows)
        lines += [""]
        rows = []
        for md in mds:
            e, lo, hi = S[md]["graph"]
            r = [names.get(md, " ".join(md)), _ci(e[0], lo[0], hi[0], 2), _ci(e[1], lo[1], hi[1], 2)]
            for i in range(len(camps)):
                r += [_ci(e[2 + 2 * i], lo[2 + 2 * i], hi[2 + 2 * i], 2),
                      _edges(e[3 + 2 * i], lo[3 + 2 * i], hi[3 + 2 * i])]
            rows.append(r)
        gh = ["method", "benign alarmed at least once", "attacks detected"]
        for c in camps:
            gh += [f"{c} detected", f"{c} first alarm (median edges)"]
        lines += ["**Graph level** (alarms at every stage a graph reaches, up to its complete length)", ""]
        lines += _table(gh, rows) + [""]
        rows = [[names.get(md, " ".join(md))] + [f"{S[md]['benign_activity'].get(b, math.nan):.2f}"
                                                  for b in first["benign"]] for md in mds]
        lines += ["**Benign graphs alarmed at least once, per activity** (mean over seeds)", ""]
        lines += _table(["method"] + first["benign"], rows) + [""]
        qs = sorted(set.intersection(*[set(S[md]["curve"]) for md in mds]))
        qs = [q for q in qs if q >= curve_from] or qs
        if not qs:
            continue
        def cmark(md, q):  # curve stage q: few distinct scores
            return MARK if S[md]["curve_distinct"][q] < FEW else ""

        rows = []
        for md in mds:
            for i, c in enumerate(labels):
                rows.append([names.get(md, " ".join(md)) if i == 0 else "", c] +
                            [f"{S[md]['curve'][q][i]:.2f}" + cmark(md, q) for q in qs])
        lines += [f"**Prefix AUC at every stage from {qs[0]:,} edges** (mean over seeds; {MARK}: fewer than {FEW} "
                  f"distinct scores among the test graphs)", ""]
        lines += _table(["method", "attack graphs"] + [f"{q:,}" for q in qs], rows) + [""]
        rows = []
        for md in mds:
            r = [names.get(md, " ".join(md))]
            for i in range(len(labels)):
                a = np.array([S[md]["curve"][q][i] for q in qs])
                above = a >= 0.9
                q0 = qs[int(np.argmax(above))] if above.any() else None
                stay = [q for j, q in enumerate(qs) if above[j:].all()]
                r += [f"{q0:,}{cmark(md, q0)}" if q0 else "never",
                      f"{stay[0]:,}{cmark(md, stay[0])}" if stay else "never"]
            rows.append(r)
        hh = ["method"]
        for c in labels:
            hh += [f"{c}: first", f"{c}: from"]
        lines += [f"**First prefix stage with mean AUC >= 0.9, and stage from which it stays >= 0.9** "
                  f"(stages {qs[0]:,}-{qs[-1]:,}; {MARK}: fewer than {FEW} distinct scores at that stage)", ""]
        lines += _table(hh, rows) + [""]
    return lines


def tables(runs: List[Run], targets: Sequence[int], n_boot: int, seed: int, workers: int,
           order: Sequence[Tuple[str, str]] = (), curve_from: int = CURVE_FROM) -> Tuple[List[str], dict]:
    groups: Dict[Tuple[str, str, str, str], List[Run]] = defaultdict(list)
    names = {}
    for r in runs:
        groups[(r.dataset, r.subset, r.method, r.detector)].append(r)
        names[(r.method, r.detector)] = r.name
    jobs = [(k, v, targets, n_boot, seed) for k, v in groups.items()]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        stats = dict(ex.map(_summarize_job, jobs))
    return render(stats, names, order, curve_from), stats


def _check_json(stats: dict) -> List[str]:
    """Prefix AUCs at the tie rule against the prefix AUCs stored in the JSONs (unrounded scores)."""
    rows = []
    for (ds, sub, meth, det), v in sorted(stats.items()):
        r = v.get("ref_dev")
        if not r:
            continue
        rows.append([f"{ds} {sub}", f"{meth} {det}", str(r["n"]), f"{r['max']:.3f}", str(r["n_off"]),
                     ", ".join(f"{q:,}" for q in r["stages_off"]) or "-", str(r["n_many"]),
                     "-" if math.isnan(r["max_many"]) else f"{r['max_many']:.1e}"])
    if not rows:
        return []
    return ["## Tie rule against the prefix AUCs of the JSONs", "",
            "Prefix AUC with the tie rule (this file) against the prefix AUC stored in the result JSONs, which the "
            "experiments compute from unrounded scores, over every (run, prefix stage) pair. The two differ at "
            f"stages where the test graphs take few distinct scores; the last two columns restrict the comparison to "
            f"the pairs with at least {FEW} distinct scores (tie rule).", ""] + _table(
        ["dataset", "method", "(run, stage) pairs", "max deviation", "pairs deviating by > 0.001",
         "stages deviating by > 0.001", f"pairs with >= {FEW} distinct scores", "max deviation there"], rows) + [""]


HEADER = """# Per-campaign results

The {n_attack} attack graphs of StreamSpot are near-duplicates of two campaigns (drive-by download, graphs 300-399;
Java, graphs 600-699), so an AUC pooled over all attack graphs can be decided by one campaign. This file splits the
results by campaign: AUC and TPR of every campaign against all benign graphs, on prefixes (all test graphs truncated
to the same number of edges) and on complete graphs.

* Tie rule: every AUC and TPR of this file is computed from the scores (log LOF) at a fixed precision: rounded to
  {sig} significant digits (the precision of the per-graph records of the experiments), then to {dec} decimal places
  (`isgad.evaluation.round_scores`); scores equal at this precision are tied (a tie counts 1/2 in the AUC). At some
  stages the test graphs share a handful of feature states, and the scores of different states can differ by 1e-11
  or less (1e-16 around log LOF = 0): at full precision these differences would decide the AUC. {mark} marks the cells
  of a method at a stage where its scores of the test graphs take fewer than {few} distinct values (tie rule, mean
  over seeds): these values depend on how a handful of states are ranked and say little about the method. The ties
  tables give the values at full precision, and the last sections compare the AUCs with those stored in the JSONs.
* Intervals: 95 % percentile bootstrap ({n_boot} resamples) of the mean over seeds. In every replicate, the graphs of
  each benign activity and attack campaign are drawn with replacement from the union of that group's test graphs
  over the seeds, and every split keeps the draws of its own graphs (a graph shared by several splits, as every
  attack graph and most benign test graphs are, gets the same multiplicity in all of them). Only the union keeps its
  size: the number of graphs of a group in a split varies between replicates. The intervals reflect the sampling of
  the test graphs for fixed trained models; they do not include the variability of the training split, and with two
  campaigns they cannot say how the methods would behave on other attacks.
* TPR at 1 % FPR: largest TPR of a threshold whose FPR on the benign test graphs is at most 1 % (floor(0.01 n)
  false alarms among the n benign test graphs of a split: 3 among 375 on ALL, 2 among 225 on GFC/YDC/YDG for the
  observed splits; n, hence the number of false alarms allowed, varies between bootstrap replicates), an oracle
  operating point; its bootstrap intervals are coarse, since the threshold is an extreme order statistic of the
  benign scores. The operating point of the detector itself is given separately: its own alarms, i.e. its scores
  compared with its stage thresholds at full precision, as in the experiments.
* Graph level: a graph is scored at every stage it reaches (the stages are the numbers of edges round(2^(i/4)));
  a benign graph counts once if any of its stages raises an alarm; first alarm = number of edges of the graph at
  its first alarm.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="source", required=True)
    for name in ("new", "existing"):
        p = sub.add_parser(name)
        p.add_argument("--results", default="results/streamspot")
        p.add_argument("--out", required=True, help="markdown file")
        p.add_argument("--targets", nargs="+", type=int, default=list(TARGETS), help="prefix stages (edges)")
        p.add_argument("--curve-from", type=int, default=CURVE_FROM, help="first stage of the AUC curve table")
        p.add_argument("--n-boot", type=int, default=2000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=4)
        if name == "new":
            p.add_argument("--methods", nargs="+", help="JSON stems (e.g. ged-m10 trivial)")
            p.add_argument("--detectors", nargs="+", help="detector labels (e.g. both/lof_k5 lof_k5)")
        else:
            p.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
            p.add_argument("--data-cache", default="data/cache")
            p.add_argument("--reps", nargs="+", metavar="STEM:LABEL",
                           help="representations (default: " + " ".join(f"{s}:{lab}" for s, lab, _ in EXISTING) + ")")
            p.add_argument("--save-per-graph", help="directory for the recomputed per-graph entries")
    a = ap.parse_args()
    t0 = time.time()
    order: List[Tuple[str, str]] = []
    if a.source == "new":
        runs = load_new_runs(Path(a.results), a.methods, a.detectors)
        if not runs:
            sys.exit(f"no result JSON with per-graph entries in {a.results}")
        cmd = f"python scripts/campaign_tables.py new --results {a.results} --out {a.out}"
        verification: List[str] = []
    else:
        reps = EXISTING if not a.reps else [(s.split(":")[0], s.split(":")[1], s) for s in a.reps]
        order = [(s, lab) for s, lab, _ in reps]
        runs, devs = existing_runs(Path(a.results), reps, Path(a.edges), Path(a.data_cache), a.workers)
        if a.save_per_graph:
            out = Path(a.save_per_graph)
            out.mkdir(parents=True, exist_ok=True)
            for r in runs:
                p = out / f"{r.dataset}_{r.subset}_seed{r.seed}_{r.method}.json"
                d = json.loads(p.read_text()) if p.exists() else {
                    "config": {"subset": r.subset, "seed": r.seed}, "dataset": r.dataset, "detectors": {}}
                d["detectors"][r.detector] = {"per_graph": r.to_per_graph(), "prefix": {
                    str(q): {"auc": v} for q, v in (r.ref_auc or {}).items()}}
                p.write_text(json.dumps(d))
        cmd = f"python scripts/campaign_tables.py existing --results {a.results} --out {a.out}"
        agg: Dict[Tuple[str, str], dict] = {}
        for dv in devs:
            m = STEM.match(Path(dv["file"]).stem)
            k = (m["subset"], f"{m['method']} {dv['label']}")
            g = agg.setdefault(k, {"runs": 0, "n_prefix": 0, "auc": 0.0, "fpr": 0.0, "fnr": 0.0, "threshold": 0.0,
                                   "static_score": 0.0, "static_auc": 0.0, "key": 0, "decisions": 0, "changed": 0,
                                   "max_per_stage": 0})
            g["runs"] += 1
            g["key"] += dv["cache"].startswith("key")
            for f in ("n_prefix",):
                g[f] += dv[f]
            for f in ("auc", "fpr", "fnr", "threshold", "static_score", "static_auc"):
                g[f] = max(g[f], dv[f])
            for f in ("decisions", "changed"):
                g[f] += dv["alarm_flips"][f]
            g["max_per_stage"] = max(g["max_per_stage"], dv["alarm_flips"]["max_per_stage"])
        worst = max(dv["auc"] for dv in devs)
        rows = [[s, meth, str(g["runs"]), f"{g['key']}/{g['runs']}", str(g["n_prefix"]), f"{g['auc']:.1e}",
                 f"{max(g['fpr'], g['fnr']):.1e}", f"{g['threshold']:.1e}", f"{g['static_score']:.1e}",
                 f"{g['static_auc']:.1e}", f"{g['changed']} of {g['decisions']:,} ({g['max_per_stage']})"]
                for (s, meth), g in sorted(agg.items())]
        verification = ["## Verification against the published JSONs", "",
                        "The published JSONs keep only aggregated metrics. The per-graph scores above are recomputed "
                        "from the cached features of every run (cache file found from its key) with the same "
                        "stage-wise detector; the table gives the largest absolute deviation from the metrics "
                        "stored in the JSONs, computed like the experiments at full precision, over every prefix "
                        "stage of every run (prefix AUC, FPR and FNR of the detector's alarms, stage thresholds) and "
                        "over the complete test graphs (static scores, static AUC). Largest prefix AUC deviation "
                        f"overall: {worst:.1e}. Last column: alarm decisions of the detector (graph, stage) that would "
                        "change if its scores and thresholds were compared at the tie rule (in brackets, the largest "
                        "number at one stage of one run); the operating-point tables use the detector's own alarms.",
                        ""]
        verification += _table(["subset", "method", "runs", "cache by key", "prefix stages", "AUC", "FPR, FNR",
                                "threshold", "static score", "static AUC", "alarms changed by the tie rule"],
                               rows) + [""]
    body, stats = tables(runs, a.targets, a.n_boot, a.seed, a.workers, order, a.curve_from)
    verification += _check_json(stats)
    n_attack = int(np.mean([r.y.sum() for r in runs]))
    text = [HEADER.format(n_attack=n_attack, n_boot=a.n_boot, sig=TIE_SIGNIFICANT, dec=TIE_DECIMALS, mark=MARK,
                          few=FEW), f"Generated by `{cmd}` ({len(runs)} runs).", ""]
    if a.source == "existing":
        text += ["Representations (all with the stage-wise LOF, k = 5, of the published runs): " + "; ".join(
            f"{n} (`{s}`, `{lab}`)" for s, lab, n in reps) + ".", ""]
    text += body + verification
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(text).rstrip() + "\n")
    print(f"wrote {a.out} ({len(runs)} runs) in {time.time() - t0:.0f} s", flush=True)
    if a.source == "existing":
        print(f"largest prefix AUC deviation from the JSONs: {worst:.2e}")


if __name__ == "__main__":
    main()
