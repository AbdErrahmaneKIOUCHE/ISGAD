"""Head-to-head of ISGAD and LEADS on LEADS's own StreamSpot protocol (driver of isgad.leadsproto).

Everything runs on the vector files of the shared contract (``results/leads_protocol/vectors/<rep>/<SUBSET>_tau<T>.npz``)
through the harness :mod:`isgad.leadsproto`, which evaluates them with LEADS's own code (split, k-medoids models,
stage models, thresholds, ``leads.pipeline.evaluate_run``). Settings: sub-datasets ALL / GFC / YDC / YDG x training
rates tau = 25 / 50 / 75 % (paper split files), seed 23, groups of P = 50 graphs, a snapshot every 10,000 edges, stage
grid q_i = round(2^(i/4)).

Representations
    ``leads``         LEADS embedding, M = 25 (the vectors of the seed-23 LEADS run of the setting)
    ``isgad-dB``      ISGAD's canonical d_B feature vector, m = 10 prototype graphs (20 columns)
    ``isgad-dBplus``  ISGAD's d_B+ (one-sided containment) feature vector, m = 10 (11 columns)
    ``concat``        leads (+) isgad-dB, built here (``concat`` command). Scaling: every column is z-scored with the
                      mean and the population standard deviation of the reference states of the setting, i.e. every
                      row (every stage state and the complete state) of the training graphs that are not ISGAD
                      prototypes (test graphs never enter the fit); a column with standard deviation 0 is only
                      centred. Each block is then divided by sqrt(its number of columns) (25 and 20), so that both
                      blocks have the same total variance on the reference states and weigh the same in the
                      Euclidean distances of every detector. One affine map per setting for all rows: the contract
                      stores a single row for a graph that is shorter than a stage (its complete state serves every
                      later stage), so a per-stage scaling could not give that row the scaling of each stage that uses
                      it. Its prototype graphs are those of isgad-dB (left out of every reference set).

Controls (``controls`` command; the same states, other reference sets or columns)
    ``leads-eqref``        leads with ISGAD's 10 prototype graphs left out of every reference set, i.e. the same
                           reference graphs as the isgad-dB / isgad-dBplus / concat cells
    ``leads-randref``      leads with 10 random training graphs left out (same number per activity, one fixed draw)
    ``concat-leadsblock``  the 25 LEADS columns of concat (same z-scoring, same reference set as concat)

Detectors (backends of the harness)
    ``leads-cluster`` LEADS stage-wise detector, k-medoids per stage, per-cluster thresholds (the default of LEADS's
                      optional stage-wise mode, which is not in the LEADS paper; the published detector is LEADS's
                      original one, available only from LEADS's own runs)
    ``leads-oof``     LEADS stage-wise detector, one out-of-fold threshold per stage
    ``lof-k5``        ISGAD stage detector, log LOF k = 5, out-of-fold thresholds (alpha = 0.01, 5 folds, tie rule)
    ``knn-k1``        ISGAD stage detector, distance to the nearest reference state, same thresholds
    Ranking score of the stream AUC / AP: distance / threshold of the stage model (LEADS's convention, ``ratio``).

Reference rows: LEADS's original detector (clusters of complete graphs, every test graph classified after each edge)
and LEADS's stage-wise detectors, from LEADS's own runs (``results/leads_protocol/leads_reference``).

Commands (run from the ISGAD repository with PYTHONPATH=src):

    python scripts/leads_protocol_run.py concat                 # vectors/concat/*.npz
    python scripts/leads_protocol_run.py controls               # vectors/{leads-eqref,leads-randref,concat-leadsblock}
    python scripts/leads_protocol_run.py grid --workers 12      # 7 reps x 4 detectors x 12 settings, seed 23
    python scripts/leads_protocol_run.py gate                   # leads x leads-{cluster,oof} vs LEADS's own runs
    python scripts/leads_protocol_run.py seeds --workers 12 --best isgad-dBplus:knn-k1 \\
        --extra leads:lof-k5 leads:knn-k1 leads-eqref:leads-cluster leads-eqref:lof-k5 leads-eqref:knn-k1
    python scripts/leads_protocol_run.py ties --workers 12      # AUC / AP on scores rounded to 9 significant digits
    python scripts/leads_protocol_run.py tables                 # HEAD2HEAD.md, head2head.json, RESULTS.md

Run directories go to --runs-dir (large: snapshots.bin); summary.json, harness.json and the driver record of every
run are copied to results/leads_protocol/head2head/runs/<run>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results" / "leads_protocol"
VECTORS = RESULTS / "vectors"
OUT = RESULTS / "head2head"
REFERENCE = RESULTS / "leads_reference"
SCRATCH = Path("/tmp/claude-1000/-home-kiouche-leads-master/ad3bee55-2c64-4a03-ae0a-03e92e2e398d/scratchpad/impl3")
DEFAULT_RUNS = SCRATCH / "evaluate" / "runs"
DEFAULT_LEADS_RUNS = SCRATCH / "leads-reference" / "runs"

SUBSETS = ["ALL", "GFC", "YDC", "YDG"]
TAUS = [25, 50, 75]
SETTINGS = [(s, t) for s in SUBSETS for t in TAUS]
REPS = ["leads", "isgad-dB", "isgad-dBplus", "concat"]
#: controls built by the `controls` command (same states, other reference sets / columns)
CONTROL_REPS = ["leads-eqref", "leads-randref", "concat-leadsblock"]
ALL_REPS = REPS + CONTROL_REPS
DETECTORS = ["leads-cluster", "leads-oof", "lof-k5", "knn-k1"]
SEEDS_EXTRA = [24, 25, 26, 27]
TARGETS = ["5000", "10000", "15000", "20000"]

REP_LABEL = {"leads": "LEADS (M=25)", "isgad-dB": "ISGAD d_B (m=10)", "isgad-dBplus": "ISGAD d_B+ (m=10)",
             "concat": "LEADS (+) d_B",
             "leads-eqref": "LEADS (M=25), ISGAD's reference set",
             "leads-randref": "LEADS (M=25), 10 random graphs out",
             "concat-leadsblock": "concat, LEADS block only"}
DET_LABEL = {"leads-cluster": "LEADS stage-wise, per-cluster thr.", "leads-oof": "LEADS stage-wise, OOF thr.",
             "lof-k5": "ISGAD LOF k=5, OOF thr.", "knn-k1": "ISGAD kNN k=1, OOF thr."}


def _threads_one() -> None:
    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"


# --------------------------------------------------------------------------------------------------- metrics --
#: (key, label, path in summary.json, better: +1 higher is better / -1 lower is better, digits)
STREAM_METRICS = [
    ("auc_stream", "AUC (stream)", ("mean_over_stream", "auc"), +1, 3),
    ("auc_pre", "AUC (pre-compl.)", ("stream", "mean_before_first_attack_complete", "auc"), +1, 3),
    ("fpr_pre", "FPR (pre-compl.)", ("stream", "mean_before_first_attack_complete", "fpr"), -1, 3),
    ("fpr_growing", "FPR (growing benign)", ("stream", "growing_benign_fpr"), -1, 3),
    ("benign_ever", "benign ever alarmed", ("stream", "benign_ever_alarmed"), -1, 3),
    ("attacks_detected", "attacks detected", ("stream", "attacks_detected"), +1, 3),
    ("delay", "median delay (edges)", ("stream", "detection_delay_edges_median"), -1, 0),
    ("auc_4.9k", "AUC@4.9k", ("prefix_auc", "5000"), +1, 3),
    ("auc_9.7k", "AUC@9.7k", ("prefix_auc", "10000"), +1, 3),
    ("auc_13.8k", "AUC@13.8k", ("prefix_auc", "15000"), +1, 3),
    ("auc_19.5k", "AUC@19.5k", ("prefix_auc", "20000"), +1, 3),
]
STATIC_METRICS = [
    ("static_bacc", "BACC", ("static", "bacc"), +1, 3),
    ("static_f1", "F1", ("static", "f1"), +1, 3),
    ("static_ap", "AP", ("static", "ap"), +1, 3),
    ("static_auc", "AUC", ("static", "auc"), +1, 3),
    ("static_fpr", "FPR", ("static", "fpr"), -1, 3),
    ("static_fnr", "FNR", ("static", "fnr"), -1, 3),
]
EXTRA_METRICS = [
    ("final_auc", "final AUC", ("final", "auc"), +1, 3),
    ("final_fpr", "final FPR", ("final", "fpr"), -1, 3),
    ("final_fnr", "final FNR", ("final", "fnr"), -1, 3),
    ("ap_stream", "AP (stream)", ("mean_over_stream", "ap"), +1, 3),
    ("ap_pre", "AP (pre-compl.)", ("stream", "mean_before_first_attack_complete", "ap"), +1, 3),
]
#: Metrics derived here from summary["prefix"] and from the per-graph records of final_scores.csv (first_alarm_edges
#: = edges of the graph seen at its first alarm, -1 = never flagged). LEADS's own "median delay" is a median over
#: the *detected* attacks only, so a method that misses the slow family looks faster; these count every attack.
#: A delay of +inf means "never flagged" (a median is +inf when at least half of the graphs are never flagged).
PREFIX_MEAN_FROM = 1024
FLAGGED_BY = (4096, 8192, 16384, 32768)
FAMILIES = {"drive-by": 3, "java": 6}  # gid // 100
DERIVED_METRICS = [
    ("auc_prefix_mean", "mean prefix AUC (q >= 1,024)", None, +1, 3),
    ("delay_all", "median delay, misses = never", None, -1, 0),
    ("delay_java", "Java median delay, misses = never", None, -1, 0),
    ("delay_driveby", "drive-by median delay, misses = never", None, -1, 0),
    ("missed_java", "Java attacks never flagged", None, -1, 0),
    ("missed_driveby", "drive-by attacks never flagged", None, -1, 0),
] + [(f"flagged_{q // 1024}k", f"attacks flagged within {q:,} edges", None, +1, 3) for q in FLAGGED_BY]
ALL_METRICS = STREAM_METRICS + STATIC_METRICS + EXTRA_METRICS + DERIVED_METRICS
METRIC = {m[0]: m for m in ALL_METRICS}
KEY_METRICS = ["auc_stream", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever", "attacks_detected", "delay",
               "auc_9.7k", "static_auc", "static_bacc"]


def _get(d: Any, path: Sequence[str]) -> Any:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def prefix_mean(auc_by_stage: Dict[str, Optional[float]]) -> Optional[float]:
    """Mean of the per-stage prefix AUCs over the stages q >= PREFIX_MEAN_FROM (stages every test graph reaches)."""
    v = [a for q, a in auc_by_stage.items() if int(q) >= PREFIX_MEAN_FROM and a is not None]
    return float(np.mean(v)) if v else None


def derived_metrics(summary: Dict[str, Any], record_dir: Optional[Path]) -> Dict[str, Optional[float]]:
    """DERIVED_METRICS of a run (None when the source is missing)."""
    import csv

    out: Dict[str, Optional[float]] = {m[0]: None for m in DERIVED_METRICS}
    out["auc_prefix_mean"] = prefix_mean({q: v.get("auc") for q, v in (summary.get("prefix") or {}).items()})
    f = None if record_dir is None else Path(record_dir) / "final_scores.csv"
    if f is None or not f.exists():
        return out
    with open(f) as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["gid"]) // 100 in FAMILIES.values() and int(r["n_edges"]) > 0]
    fa = np.array([int(r["first_alarm_edges"]) for r in rows], dtype=np.int64)
    fam = np.array([int(r["gid"]) // 100 for r in rows])
    delay = np.where(fa >= 0, fa.astype(float), np.inf)
    out["delay_all"] = float(np.median(delay))
    for name, key in (("drive-by", "driveby"), ("java", "java")):
        sel = fam == FAMILIES[name]
        out[f"delay_{key}"] = float(np.median(delay[sel])) if sel.any() else None
        out[f"missed_{key}"] = float(np.sum(fa[sel] < 0))
    for q in FLAGGED_BY:
        out[f"flagged_{q // 1024}k"] = float(np.mean((fa >= 0) & (fa <= q)))
    return out


def metrics_of(summary: Dict[str, Any], record_dir: Optional[Path] = None) -> Dict[str, Optional[float]]:
    out = {}
    for key, _, path, _, _ in ALL_METRICS:
        if path is None:
            continue
        v = _get(summary, path)
        out[key] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    out.update(derived_metrics(summary, record_dir))
    return out


def jsonable(x: Any) -> Any:
    """+inf (a delay: never flagged) -> "never", other non-finite floats -> None, recursively (strict JSON)."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isinf(x) and x > 0:
            return "never"
        return x if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ------------------------------------------------------------------------------------------------ run names --
def setting_name(subset: str, tau: int) -> str:
    return f"{subset}_tau{tau}"


def run_name(rep: str, det: str, subset: str, tau: int, seed: int) -> str:
    backend = det if det.startswith("leads-") else f"isgad-{det}-ratio"
    return f"{rep}_{backend}_{subset}_tau{tau}_seed{seed}"


def vector_path(rep: str, subset: str, tau: int) -> Path:
    return VECTORS / rep / f"{subset}_tau{tau}.npz"


def reference_run_dir(leads_runs: Path, detector: str, subset: str, tau: int, seed: int = 23) -> Path:
    name = f"streamspot_{subset}_tau{tau}_M25_seed{seed}" + ("" if detector == "original" else "_stagewise")
    if seed == 23:
        return leads_runs / "seed23" / detector / name
    return leads_runs / "seeds" / detector / name


def reference_summary(detector: str, subset: str, tau: int, seed: int = 23) -> Dict[str, Any]:
    return json.loads((REFERENCE / "summaries" / detector / f"{subset}_tau{tau}_seed{seed}.json").read_text())


# ------------------------------------------------------------------------------------------------ concat rep --
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_concat(subset: str, tau: int, out_dir: Path = VECTORS / "concat") -> Dict[str, Any]:
    """concat = leads (+) isgad-dB with the block-balanced reference z-score of the module docstring."""
    from isgad.leadsproto import load_vectors, save_vectors

    a = load_vectors(vector_path("leads", subset, tau))
    b = load_vectors(vector_path("isgad-dB", subset, tau))
    for key in ("gids", "lengths", "ptr", "q", "train_gids"):
        if not np.array_equal(getattr(a, key), getattr(b, key)):
            raise ValueError(f"{subset} tau{tau}: leads and isgad-dB vector files differ in {key}")
    protos = set(int(g) for g in b.prototype_gids.tolist())
    ref = [int(g) for g in b.train_gids.tolist() if int(g) not in protos]
    rows = np.concatenate([np.arange(a.ptr[a.index[g]], a.ptr[a.index[g] + 1]) for g in ref])
    blocks, mus, sds = [], {}, {}
    for name, vf in (("leads", a), ("isgad-dB", b)):
        R = vf.X[rows]
        mu = R.mean(axis=0)
        sd = R.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        blocks.append((vf.X - mu) / sd / math.sqrt(vf.dim))
        mus[name], sds[name] = mu.tolist(), sd.tolist()
    X = np.hstack(blocks)
    names = [f"leads:{n}" for n in a.feature_names] + [f"dB:{n}" for n in b.feature_names]
    cpu_a = a.meta.get("cpu_seconds")
    cpu_b = (b.meta.get("cpu_seconds") or {}).get("engine_dB")
    meta = {
        "rep": "concat", "subset": subset, "tau": tau, "seed": 23,
        "parameters": {
            "blocks": {"leads": a.dim, "isgad-dB": b.dim},
            "scaling": ("per-column z-score on the reference states (every row of the training graphs that are not "
                        "ISGAD prototypes), population std (0 -> 1), each block divided by sqrt(its columns); one "
                        "affine map for all rows of the setting"),
            "reference_graphs": len(ref), "reference_rows": int(rows.size),
            "mean": mus, "std": sds,
            "sources": {"leads": str(a.path), "isgad-dB": str(b.path),
                        "sha256": {"leads": _sha256(a.path), "isgad-dB": _sha256(b.path)}},
        },
        "cpu_seconds": {"leads_embedding": cpu_a, "isgad_engine_dB": cpu_b},
        "isgad_meta": {k: b.meta.get(k) for k in ("parameters",)},
    }
    rows_of = {int(g): (a.rows(g)[0], X[a.ptr[a.index[g]]:a.ptr[a.index[g] + 1]]) for g in a.gids.tolist()}
    path = save_vectors(out_dir / f"{subset}_tau{tau}.npz", a.gids.tolist(),
                        {int(g): int(L) for g, L in zip(a.gids.tolist(), a.lengths.tolist())}, rows_of,
                        a.train_gids.tolist(), sorted(protos), names, meta)
    c = load_vectors(path)  # contract check
    assert np.array_equal(c.q, a.q) and np.array_equal(c.ptr, a.ptr) and np.array_equal(c.X, X)
    zr = c.X[rows]
    return {"setting": setting_name(subset, tau), "path": str(path), "dims": int(c.dim),
            "reference_rows": int(rows.size),
            "block_variance_on_reference": [float(zr[:, :a.dim].var(axis=0).sum()),
                                            float(zr[:, a.dim:].var(axis=0).sum())],
            "constant_columns": {k: int(np.sum(np.array(sds[k]) == 1.0)) for k in sds}}


def cmd_concat(args) -> int:
    report = [build_concat(s, t) for s, t in SETTINGS]
    for r in report:
        print(json.dumps(r))
    (VECTORS / "concat" / "concat_build.json").write_text(json.dumps(report, indent=2))
    return 0


# ----------------------------------------------------------------------------------------- control reps --
def _rewrite_vectors(src: Path, out: Path, prototype_gids: Sequence[int], rep: str, note: str,
                     columns: Optional[int] = None) -> Dict[str, Any]:
    """Copy of a vector file with another `prototype_gids` (the graphs the harness leaves out of every reference
    set) and optionally only its first `columns` columns; the states themselves are not changed."""
    from isgad.leadsproto import load_vectors

    with np.load(src, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta"]))
    meta.update(rep=rep, control=note, source_vectors=str(src), source_sha256=_sha256(src))
    d["prototype_gids"] = np.asarray(sorted(int(g) for g in prototype_gids), dtype=np.int64)
    if columns is not None:
        d["X"] = np.ascontiguousarray(d["X"][:, :columns])
        d["feature_names"] = d["feature_names"][:columns]
        meta["columns"] = [str(s) for s in d["feature_names"].tolist()]
    d["meta"] = np.asarray(json.dumps(meta))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **d)
    vf = load_vectors(out)  # contract check
    return {"rep": rep, "path": str(out), "dims": int(vf.dim), "prototype_gids": vf.prototype_gids.tolist(),
            "reference_graphs": int(len(set(vf.train_gids.tolist()) - set(vf.prototype_gids.tolist())))}


def build_controls(subset: str, tau: int) -> List[Dict[str, Any]]:
    """The control representations of CONTROL_REPS for one setting (see their labels)."""
    dB = np.load(vector_path("isgad-dB", subset, tau))
    protos = [int(g) for g in dB["prototype_gids"].tolist()]
    train = [int(g) for g in dB["train_gids"].tolist()]
    out = [_rewrite_vectors(vector_path("leads", subset, tau), vector_path("leads-eqref", subset, tau), protos,
                            "leads-eqref", "LEADS vectors; ISGAD's prototype graphs (isgad-dB prototype_gids) left "
                            "out of every reference set, as in the isgad-dB / isgad-dBplus / concat cells")]
    # 10 random training graphs, as many per activity (gid // 100) as ISGAD's prototypes, one fixed draw
    rng = np.random.default_rng([23, SUBSETS.index(subset), tau])
    draw = []
    for act in sorted({g // 100 for g in protos}):
        pool = sorted(g for g in train if g // 100 == act)
        n = sum(1 for g in protos if g // 100 == act)
        draw += [int(g) for g in rng.choice(pool, size=n, replace=False)]
    out.append(_rewrite_vectors(vector_path("leads", subset, tau), vector_path("leads-randref", subset, tau), draw,
                                "leads-randref", "LEADS vectors; 10 random training graphs (same number per activity "
                                "as ISGAD's prototypes, numpy default_rng([23, subset index, tau])) left out of "
                                "every reference set"))
    nL = int(np.load(vector_path("leads", subset, tau))["X"].shape[1])
    out.append(_rewrite_vectors(vector_path("concat", subset, tau), vector_path("concat-leadsblock", subset, tau),
                                protos, "concat-leadsblock", "first 25 columns of concat (the LEADS block after the "
                                "concat scaling), same reference set as concat", columns=nL))
    return out


def cmd_controls(args) -> int:
    report = []
    for s, t in SETTINGS:
        rows = build_controls(s, t)
        for r in rows:
            print(json.dumps({"setting": setting_name(s, t), **r}))
        report += [{"setting": setting_name(s, t), **r} for r in rows]
    (VECTORS / "controls_build.json").write_text(json.dumps(report, indent=2))
    return 0


# ------------------------------------------------------------------------------------------------------ jobs --
def make_job(rep: str, det: str, subset: str, tau: int, seed: int, runs_dir: Path, force: bool = False) -> Dict:
    return {"rep": rep, "det": det, "subset": subset, "tau": tau, "seed": seed,
            "vectors": str(vector_path(rep, subset, tau)), "name": run_name(rep, det, subset, tau, seed),
            "run_dir": str(runs_dir / run_name(rep, det, subset, tau, seed)), "force": force}


def _copy_record(run_dir: Path, name: str) -> None:
    dst = OUT / "runs" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("summary.json", "harness.json", "driver.json", "final_scores.csv", "detect_stats.json"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, dst / f)


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    _threads_one()
    from isgad import leadsproto

    run_dir = Path(job["run_dir"])
    if (run_dir / "summary.json").exists() and (run_dir / "driver.json").exists() and not job["force"]:
        _copy_record(run_dir, job["name"])
        return dict(json.loads((run_dir / "driver.json").read_text()), skipped=True)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    det = job["det"]
    if det.startswith("leads-"):
        kw = dict(backend=det)
    else:
        kind, k = det.split("-k")
        kw = dict(backend="external", detector=kind, k=int(k), rank="ratio")
    c0, w0 = time.process_time(), time.perf_counter()
    summary = leadsproto.evaluate(job["vectors"], run_dir=run_dir, seed=job["seed"], group_size=50, workers=1,
                                  representation=job["rep"], ties=True, **kw)
    rec = {**{k: job[k] for k in ("rep", "det", "subset", "tau", "seed", "name", "vectors")},
           "cpu_seconds": time.process_time() - c0, "wall_seconds": time.perf_counter() - w0,
           "timings_seconds": summary.get("timings_seconds"), "metrics": jsonable(metrics_of(summary, run_dir)),
           "reference_graphs": (summary.get("harness") or {}).get("reference_graphs"),
           "k": (summary.get("experiment") or {}).get("k")}
    (run_dir / "driver.json").write_text(json.dumps(rec, indent=2))
    _copy_record(run_dir, job["name"])
    return rec


def run_pool(jobs: List[Dict[str, Any]], workers: int, log_every: int = 1) -> List[Dict[str, Any]]:
    import multiprocessing as mp

    _threads_one()
    out, t0 = [], time.perf_counter()
    if workers <= 1:
        for j in jobs:
            out.append(run_job(j))
            print(f"[{len(out)}/{len(jobs)}] {j['name']} done", flush=True)
        return out
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
            except Exception as exc:  # report and continue
                print(f"[error] {j['name']}: {type(exc).__name__}: {exc}", flush=True)
                out.append({"name": j["name"], "error": f"{type(exc).__name__}: {exc}"})
                continue
            out.append(r)
            m = r.get("metrics") or {}
            print(f"[{len(out)}/{len(jobs)} {time.perf_counter() - t0:.0f}s] {j['name']}"
                  f"{' (cached)' if r.get('skipped') else ''}: AUC stream {m.get('auc_stream')}, "
                  f"pre {m.get('auc_pre')}, FPR pre {m.get('fpr_pre')}", flush=True)
    return out


def cmd_grid(args) -> int:
    runs_dir = Path(args.runs_dir)
    reps = args.reps or ALL_REPS
    dets = args.detectors or DETECTORS
    settings = [s for s in SETTINGS if not args.settings or setting_name(*s) in args.settings]
    jobs = []
    # slowest first (oof, long settings) so the pool drains evenly
    order = {"leads-oof": 0, "leads-cluster": 1, "lof-k5": 2, "knn-k1": 3}
    for det in sorted(dets, key=lambda d: order[d]):
        for rep in reps:
            for subset, tau in settings:
                jobs.append(make_job(rep, det, subset, tau, 23, runs_dir, args.force))
    res = run_pool(jobs, args.workers)
    bad = [r for r in res if "error" in r]
    print(f"{len(res) - len(bad)} runs ok, {len(bad)} failed")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------------ gate --
def cmd_gate(args) -> int:
    """leads x leads-cluster / leads-oof (contract vectors) against LEADS's own stage-wise runs, all 12 settings."""
    from isgad.leadsproto import compare_runs, compare_summaries

    runs_dir, leads_runs = Path(args.runs_dir), Path(args.leads_runs)
    report: Dict[str, Any] = {"runs": [], "criterion": (
        "0 differing summary.json fields (every leaf, timings / environment / harness metadata excluded) and 0 "
        "differing decisions at every snapshot; float32 scores, clusters and stages also compared")}
    ok_all = True
    for det, ref_det in (("leads-cluster", "stagewise"), ("leads-oof", "stagewise_oof")):
        for subset, tau in SETTINGS:
            name = run_name("leads", det, subset, tau, 23)
            got = runs_dir / name
            ref = reference_run_dir(leads_runs, ref_det, subset, tau)
            c = compare_runs(ref, got)
            stored = compare_summaries(reference_summary(ref_det, subset, tau),
                                       json.loads((got / "summary.json").read_text()))
            dec = c["decisions"]
            ok = (c["summary"]["differing_fields"] == 0 and stored["differing_fields"] == 0
                  and dec.get("same_layout") and dec.get("differing_decisions") == 0)
            ok_all &= bool(ok)
            files = {k: v for k, v in c["files"].items() if k != "detect_stats.json"}
            row = {"run": name, "reference": str(ref), "ok": bool(ok),
                   "summary_fields": c["summary"]["fields"],
                   "differing_summary_fields": c["summary"]["differing_fields"],
                   "differing_fields_vs_stored_reference_summary": stored["differing_fields"],
                   "max_abs_diff_per_metric_nonzero": {k: v for k, v in c["summary"]["max_abs_diff_per_metric"].items()
                                                       if v},
                   "summary_differences": c["summary"]["differences"][:20],
                   "decisions": dec, "files": files,
                   "detect_stats_fields_differing": [k for k, v in c["files"]["detect_stats.json"].items() if not v],
                   "original_model": c.get("original_model")}
            report["runs"].append(row)
            print(f"{name}: ok={ok} fields {row['summary_fields']} differing {row['differing_summary_fields']} "
                  f"(stored {row['differing_fields_vs_stored_reference_summary']}), decisions "
                  f"{dec.get('differing_decisions')}/{dec.get('decisions')}, float32 scores differing "
                  f"{dec.get('differing_scores_float32')}, clusters {dec.get('differing_clusters')}, stages "
                  f"{dec.get('differing_stages')}", flush=True)
    report["passed"] = bool(ok_all)
    report["num_runs"] = len(report["runs"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_leads_reference.json").write_text(json.dumps(report, indent=2, default=str))
    print("GATE", "PASSED" if ok_all else "FAILED")
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------------------------------- seeds --
def cell_means(det: str, rep: str, seed: int = 23) -> Dict[str, Optional[float]]:
    vals = [load_metrics(rep, det, s, t, seed) for s, t in SETTINGS]
    return {k: _mean([v[k] for v in vals]) for k in METRIC}


def best_isgad_cell(metric: str = "auc_stream") -> Tuple[str, str, float]:
    cand = [(rep, det) for rep in ("isgad-dB", "isgad-dBplus") for det in ("lof-k5", "knn-k1")]
    scored = [(rep, det, cell_means(det, rep)[metric]) for rep, det in cand]
    return max(scored, key=lambda x: x[2])


def seed_cells(best: Optional[str] = None, extra: Sequence[str] = ()) -> List[Tuple[str, str]]:
    if best:
        rep, det = best.split(":")
    else:
        rep, det, _ = best_isgad_cell()
    cells = [("leads", "leads-cluster"), ("isgad-dB", "leads-cluster")]
    for c in [(rep, det)] + [tuple(e.split(":")) for e in extra]:
        if c not in cells:
            cells.append(c)
    return cells


def cmd_seeds(args) -> int:
    runs_dir = Path(args.runs_dir)
    cells = seed_cells(args.best, args.extra or ())
    print("cells:", cells, flush=True)
    jobs = [make_job(rep, det, s, t, seed, runs_dir, args.force) for seed in SEEDS_EXTRA for rep, det in cells
            for s, t in SETTINGS]
    res = run_pool(jobs, args.workers)
    bad = [r for r in res if "error" in r]
    (OUT / "seed_cells.json").write_text(json.dumps({"cells": cells, "selection": (
        "leads x leads-cluster, isgad-dB x leads-cluster, and the ISGAD-detector cell (isgad-dB / isgad-dBplus x "
        "lof-k5 / knn-k1) with the highest mean AUC along the stream over the 12 settings at seed 23; extra cells: "
        + ", ".join(args.extra or ["none"]))}, indent=2))
    print(f"{len(res) - len(bad)} runs ok, {len(bad)} failed")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------------ ties --
def round_sig(x: np.ndarray, digits: int = 9) -> np.ndarray:
    """Exact rounding to `digits` significant digits (float(f"{x:.9g}")); +-inf and NaN kept."""
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    ok = np.isfinite(x)
    if ok.any():
        u, inv = np.unique(x[ok], return_inverse=True)
        r = np.array([float(f"{v:.{digits}g}") for v in u.tolist()])
        out[ok] = r[inv]
    return out + 0.0


def _tied_pairs(score: np.ndarray, y: np.ndarray) -> int:
    """Number of (attack, benign) pairs with equal scores."""
    ua, ca = np.unique(score[y], return_counts=True)
    ub, cb = np.unique(score[~y], return_counts=True)
    _, ia, ib = np.intersect1d(ua, ub, return_indices=True)
    return int(np.sum(ca[ia].astype(np.int64) * cb[ib]))


EVAL_FILES = ("config.yaml", "snapshots.bin", "snapshot_stages.bin", "detect_stats.json", "model.tsv", "model.json",
              "stage_models.tsv", "stage_models.json", "prefix_vectors.tsv", "test_vectors.tsv", "summary.json",
              "prefix_stages.txt")


def tie_check(run_dir: str, digits: int = 9) -> Dict[str, Any]:
    """Re-evaluates a run (LEADS's evaluate_run, unchanged) with every AP / AUC computed on ranking scores rounded to
    `digits` significant digits, and counts the attack/benign ties of the raw and rounded scores at every ranking
    (snapshots of the stream, prefix stages, static)."""
    _threads_one()
    import yaml
    from unittest import mock

    import leads.evaluation as ev
    import leads.pipeline as pl
    from leads.config import Dataset

    from isgad.leadsproto import compare_summaries

    run_dir = Path(run_dir)
    raw = json.loads((run_dir / "summary.json").read_text())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg.setdefault("evaluation", {})["plot"] = False
    dataset = Dataset(cfg)
    counts: Dict[str, Dict[str, int]] = {}
    ctx = {"name": "static"}
    orig_bm, orig_fin = ev.binary_metrics, ev._finite_scores
    orig_es, orig_pm = ev.evaluate_snapshots, ev.prefix_metrics

    def bm(y_true, y_pred, score):
        y = np.asarray(y_true).astype(bool)
        s = np.asarray(score, dtype=np.float64)
        c = counts.setdefault(ctx["name"], {"rankings": 0, "raw_ties": 0, "rounded_ties": 0, "order_changed": 0,
                                            "raw_tied_pairs": 0, "rounded_tied_pairs": 0, "pairs": 0})
        if 0 < y.sum() < y.size:
            r = np.where(np.isfinite(s), round_sig(s, digits), s)
            f0, f1 = orig_fin(s), orig_fin(r)
            p0, p1 = _tied_pairs(f0, y), _tied_pairs(f1, y)
            c["rankings"] += 1
            c["pairs"] += int(y.sum()) * int((~y).sum())
            c["raw_ties"] += int(p0 > 0)
            c["rounded_ties"] += int(p1 > 0)
            c["raw_tied_pairs"] += p0
            c["rounded_tied_pairs"] += p1
            # rounding is monotone: it changes an AUC only by tying an attack score with a benign score
            c["order_changed"] += int(p1 > p0)
            return orig_bm(y_true, y_pred, r)
        return orig_bm(y_true, y_pred, score)

    def es(*a, **k):
        ctx["name"] = "stream"
        try:
            return orig_es(*a, **k)
        finally:
            ctx["name"] = "static"

    def pm(*a, **k):
        ctx["name"] = "prefix"
        try:
            return orig_pm(*a, **k)
        finally:
            ctx["name"] = "static"

    with tempfile.TemporaryDirectory(dir=str(SCRATCH / "evaluate")) as tmp:
        tmp = Path(tmp) / run_dir.name
        tmp.mkdir()
        for f in EVAL_FILES:
            if (run_dir / f).exists():
                os.symlink(run_dir / f, tmp / f) if f.endswith((".bin", ".tsv")) else shutil.copy2(run_dir / f, tmp / f)
        (tmp / "summary.json").unlink()
        with mock.patch.object(ev, "binary_metrics", bm), mock.patch.object(ev, "evaluate_snapshots", es), \
                mock.patch.object(ev, "prefix_metrics", pm):
            rounded = pl.evaluate_run(tmp, cfg, dataset)
    cmp = compare_summaries(raw, rounded)
    ranking_keys = ("auc", "ap")
    non_ranking = [d for d in cmp["differences"] if d["key"].rsplit(".", 1)[-1] not in ranking_keys]
    m0, m1 = metrics_of(raw), metrics_of(rounded)
    changed = {k: (m0[k], m1[k]) for k in m0 if not ((m0[k] is None and m1[k] is None) or m0[k] == m1[k])}
    return {"run": run_dir.name, "digits": digits, "differing_summary_fields": cmp["differing_fields"],
            "differences": cmp["differences"][:30],
            "differing_non_ranking_fields": len(non_ranking),
            "max_abs_diff_per_metric": {k: v for k, v in cmp["max_abs_diff_per_metric"].items() if v},
            "reported_metrics_changed": changed,
            "reported_metrics_changed_at_3_decimals": {k: v for k, v in changed.items() if
                                                       v[0] is not None and v[1] is not None and
                                                       round(v[0], 3) != round(v[1], 3)},
            "tie_counts": counts,
            "prefix_auc_rounded": {str(q): v.get("auc") for q, v in (rounded.get("prefix") or {}).items()}}


def all_run_dirs(runs_dir: Path, leads_runs: Path) -> List[Path]:
    dirs = sorted(p for p in runs_dir.iterdir() if (p / "summary.json").exists())
    for det in ("original", "stagewise", "stagewise_oof"):
        for s, t in SETTINGS:
            dirs.append(reference_run_dir(leads_runs, det, s, t))
    return dirs


def tie_key(d: Path, runs_dir: Path) -> str:
    """Harness runs by name, LEADS's own runs as ref:<detector>/<name> (stage-wise and OOF runs share names)."""
    return d.name if d.parent == runs_dir else f"ref:{d.parent.name}/{d.name}"


def cmd_ties(args) -> int:
    import multiprocessing as mp

    runs_dir, leads_runs = Path(args.runs_dir), Path(args.leads_runs)
    dirs = all_run_dirs(runs_dir, leads_runs)
    out: Dict[str, Any] = {}
    cache = OUT / "ties9.json"
    if cache.exists() and not args.force:
        out = json.loads(cache.read_text())
    todo = [d for d in dirs if tie_key(d, runs_dir) not in out]
    print(f"{len(dirs)} runs, {len(todo)} to check", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(tie_check, str(d)): d for d in todo}
        for i, f in enumerate(as_completed(futs)):
            d = futs[f]
            try:
                r = f.result()
            except Exception as exc:
                print(f"[error] {d.name}: {type(exc).__name__}: {exc}", flush=True)
                continue
            r["path"] = str(d)
            out[tie_key(d, runs_dir)] = r
            print(f"[{i + 1}/{len(todo)} {time.perf_counter() - t0:.0f}s] {d.name}: changed "
                  f"{len(r['reported_metrics_changed'])} ({len(r['reported_metrics_changed_at_3_decimals'])} at 3 dec.)"
                  f", non-ranking diffs {r['differing_non_ranking_fields']}", flush=True)
            if (i + 1) % 20 == 0:
                cache.write_text(json.dumps(out, indent=1))
    cache.write_text(json.dumps(out, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------- tables --
_METRICS_CACHE: Dict[str, Dict[str, Optional[float]]] = {}


def load_summary(rep: str, det: str, subset: str, tau: int, seed: int = 23) -> Dict[str, Any]:
    return json.loads((OUT / "runs" / run_name(rep, det, subset, tau, seed) / "summary.json").read_text())


def load_metrics(rep: str, det: str, subset: str, tau: int, seed: int = 23) -> Dict[str, Optional[float]]:
    """Metrics of a cell; rep 'LEADS-ref' reads LEADS's own runs (det: original / stagewise / stagewise_oof)."""
    key = f"{rep}|{det}|{subset}|{tau}|{seed}"
    if key not in _METRICS_CACHE:
        if rep == "LEADS-ref":
            s = reference_summary(det, subset, tau, seed)
        else:
            s = load_summary(rep, det, subset, tau, seed)
        m = metrics_of(s, record_dir(rep, det, subset, tau, seed))
        # the mean prefix AUC is reported on scores rounded to 9 significant digits (tie check, `ties`), so that
        # float noise between identical early states is not ranked; LEADS's own metrics are kept as LEADS computes them
        tr = tie_records().get(tie_record_key(rep, det, subset, tau, seed)) or {}
        if tr.get("prefix_auc_rounded"):
            m["auc_prefix_mean"] = prefix_mean(tr["prefix_auc_rounded"])
        _METRICS_CACHE[key] = m
    return _METRICS_CACHE[key]


_TIES: Optional[Dict[str, Any]] = None


def tie_records() -> Dict[str, Any]:
    global _TIES
    if _TIES is None:
        p = OUT / "ties9.json"
        _TIES = json.loads(p.read_text()) if p.exists() else {}
    return _TIES


def tie_record_key(rep: str, det: str, subset: str, tau: int, seed: int = 23) -> str:
    """Key of a cell in ties9.json (see tie_key)."""
    if rep == "LEADS-ref":
        return f"ref:{det}/{reference_run_dir(Path('.'), det, subset, tau, seed).name}"
    return run_name(rep, det, subset, tau, seed)


def record_dir(rep: str, det: str, subset: str, tau: int, seed: int = 23) -> Optional[Path]:
    """Directory holding final_scores.csv / detect_stats.json of a cell (None if not kept)."""
    if rep != "LEADS-ref":
        return OUT / "runs" / run_name(rep, det, subset, tau, seed)
    if seed == 23:
        return REFERENCE / "runs_seed23" / det / setting_name(subset, tau)
    d = reference_run_dir(DEFAULT_LEADS_RUNS, det, subset, tau, seed)
    return d if d.exists() else None


def has_cell(rep: str, det: str, seed: int = 23) -> bool:
    if rep == "LEADS-ref":
        return all((REFERENCE / "summaries" / det / f"{s}_tau{t}_seed{seed}.json").exists() for s, t in SETTINGS)
    return all((OUT / "runs" / run_name(rep, det, s, t, seed) / "summary.json").exists() for s, t in SETTINGS)


def _mean(v: Sequence[Optional[float]]) -> Optional[float]:
    a = np.array([x for x in v if x is not None], dtype=float)
    return float(a.mean()) if a.size else None


def _agg(v: Sequence[Optional[float]], ddof: int = 0) -> Dict[str, Any]:
    a = np.array([x for x in v if x is not None], dtype=float)
    if not a.size:
        return {"mean": None, "sd": None, "n": 0}
    if not np.all(np.isfinite(a)):  # a delay that is "never" in some settings
        return {"mean": float("inf"), "sd": None, "n": int(a.size), "n_never": int(np.sum(np.isinf(a)))}
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=ddof)) if a.size > ddof else None, "n": int(a.size)}


def fmt(x: Optional[float], digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "never" if x > 0 else "-inf"
    if digits == 0:
        return f"{x:,.0f}"
    return f"{x:.{digits}f}"


def fmt_agg(a: Dict[str, Any], digits: int = 3) -> str:
    if a["mean"] is None:
        return "-"
    if a.get("n_never"):
        return f"never in {a['n_never']}/{a['n']}"
    s = f"{fmt(a['mean'], digits)} ± {fmt(a['sd'], digits)}"
    return s + (f" (n={a['n']})" if a["n"] != 12 else "")


def cells_seed23() -> List[Tuple[str, str, str]]:
    """(label, rep, det) of every row of the main table."""
    rows = [("LEADS original (reference run)", "LEADS-ref", "original"),
            ("LEADS stage-wise, per-cluster thr. (reference run)", "LEADS-ref", "stagewise"),
            ("LEADS stage-wise, OOF thr. (reference run)", "LEADS-ref", "stagewise_oof")]
    for rep in ALL_REPS:
        for det in DETECTORS:
            if has_cell(rep, det):
                rows.append((f"{REP_LABEL[rep]} x {DET_LABEL[det]}", rep, det))
    return rows


def signed_rank_p(d: np.ndarray) -> Tuple[Optional[float], int]:
    """Exact two-sided Wilcoxon signed-rank p-value of the finite non-zero differences d, by enumerating all 2^n sign
    assignments with mid-ranks (exact with ties among |d|; zeros are dropped, as in zero_method="wilcox").
    Returns (p, n_nonzero); p is None when every difference is zero."""
    from scipy.stats import rankdata

    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    n = int(d.size)
    if n == 0:
        return None, 0
    r2 = np.rint(2 * rankdata(np.abs(d))).astype(np.int64)  # mid-ranks are multiples of 1/2
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
    T = signs @ r2  # 2 x (sum of the ranks given a + sign)
    mid = int(r2.sum())  # 2 x (2 x E[T]) -> compare 2T - sum with the observed one
    obs = abs(2 * int(r2[d > 0].sum()) - mid)
    return float(np.mean(np.abs(2 * T - mid) >= obs)), n


def paired(rep_a: str, det_a: str, rep_b: str, det_b: str, metric: str, seed: int = 23,
           values: Optional[Tuple[Sequence[Optional[float]], Sequence[Optional[float]]]] = None) -> Dict[str, Any]:
    """b - a over the 12 settings; wins of b according to the direction of the metric. A delay of +inf ("never") is
    compared as larger than every finite delay (inf vs inf is a tie); mean / median differences and the p-value use
    the settings where both values are finite. p = exact signed-rank test (signed_rank_p) on the non-zero
    differences; n_nonzero says on how many settings it rests."""
    better = METRIC[metric][3]
    if values is None:
        xa = [load_metrics(rep_a, det_a, s, t, seed)[metric] for s, t in SETTINGS]
        xb = [load_metrics(rep_b, det_b, s, t, seed)[metric] for s, t in SETTINGS]
    else:
        xa, xb = list(values[0]), list(values[1])
    pairs = [(a, b) for a, b in zip(xa, xb) if a is not None and b is not None]
    wins = sum(1 for a, b in pairs if (b > a if better > 0 else b < a))
    losses = sum(1 for a, b in pairs if (b < a if better > 0 else b > a))
    ties = sum(1 for a, b in pairs if a == b)
    fin = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    d = np.array([b - a for a, b in fin], dtype=float)
    p, n_nz = signed_rank_p(d)
    return {"metric": metric, "a": f"{rep_a}|{det_a}", "b": f"{rep_b}|{det_b}", "n": len(pairs),
            "n_finite": int(d.size), "n_nonzero": n_nz,
            "mean_a": _mean([a for a, _ in pairs]), "mean_b": _mean([b for _, b in pairs]),
            "mean_diff": float(d.mean()) if d.size else None, "median_diff": float(np.median(d)) if d.size else None,
            "wins_b": wins, "ties": ties, "losses_b": losses, "wilcoxon_p": p,
            "diffs": dict(zip([setting_name(s, t) for s, t in SETTINGS],
                              [None if a is None or b is None else (b - a if math.isfinite(a) and math.isfinite(b)
                                                                    else (0.0 if a == b else
                                                                          (math.inf if b > a else -math.inf)))
                               for a, b in zip(xa, xb)]))}


def two_by_two(metric: str, leads_rep: str = "leads") -> Dict[str, Any]:
    """Representation x detector reading on the 12-setting means: 2 x 2 (leads_rep / isgad-dB x LEADS detectors /
    ISGAD detectors, each family the mean of its two detectors) and the sums of squares of the 4 x 4 grid of cell
    means (leads_rep, isgad-dB, isgad-dBplus, concat x the 4 detectors). leads_rep = "leads-eqref" gives the reading
    with the same reference graphs in every cell."""
    reps = [leads_rep, "isgad-dB", "isgad-dBplus", "concat"]
    M = np.array([[cell_means(det, rep)[metric] for det in DETECTORS] for rep in reps], dtype=float)
    fam = {"LEADS detectors": [0, 1], "ISGAD detectors": [2, 3]}
    two = {}
    for rep in (leads_rep, "isgad-dB"):
        i = reps.index(rep)
        two[rep] = {f: float(np.mean(M[i, j])) for f, j in fam.items()}
    rep_effect = 0.5 * sum(two["isgad-dB"][f] - two[leads_rep][f] for f in fam)
    det_effect = 0.5 * sum(two[r]["ISGAD detectors"] - two[r]["LEADS detectors"] for r in two)
    inter = ((two["isgad-dB"]["ISGAD detectors"] - two["isgad-dB"]["LEADS detectors"])
             - (two[leads_rep]["ISGAD detectors"] - two[leads_rep]["LEADS detectors"]))
    g = M.mean()
    ss_rep = M.shape[1] * float(np.sum((M.mean(axis=1) - g) ** 2))
    ss_det = M.shape[0] * float(np.sum((M.mean(axis=0) - g) ** 2))
    ss_tot = float(np.sum((M - g) ** 2))
    ss_int = ss_tot - ss_rep - ss_det
    per_setting = {}
    for det in DETECTORS:
        per_setting[f"rep effect (isgad-dB - {leads_rep}), {det}"] = paired(leads_rep, det, "isgad-dB", det, metric)
    return {"metric": metric, "leads_rep": leads_rep,
            "grid": {rep: dict(zip(DETECTORS, M[i].tolist())) for i, rep in enumerate(reps)},
            "two_by_two": two, "rep_effect": rep_effect, "detector_effect": det_effect, "interaction": inter,
            "ss_4x4": {"rep": ss_rep, "detector": ss_det, "interaction": ss_int, "total": ss_tot},
            "rep_effect_by_detector": {det: float(M[1, j] - M[0, j]) for j, det in enumerate(DETECTORS)},
            "detector_effect_by_rep": {rep: {det: float(M[i, j] - M[i, 0]) for j, det in enumerate(DETECTORS)}
                                       for i, rep in enumerate(reps)},
            "per_setting": {k: {kk: v[kk] for kk in ("mean_diff", "wins_b", "ties", "losses_b", "wilcoxon_p",
                                                     "n_nonzero")}
                            for k, v in per_setting.items()}}


def cpu_table() -> Dict[str, Any]:
    """CPU cost of producing the states (vector meta) and of the detection (LEADS detect stats, driver records)."""
    thr = json.loads((REFERENCE / "throughput.json").read_text())
    out = {}
    for s, t in SETTINGS:
        sn = setting_name(s, t)
        mL = json.loads(str(np.load(vector_path("leads", s, t))["meta"]))
        mB = json.loads(str(np.load(vector_path("isgad-dB", s, t))["meta"]))
        cpuB = mB["cpu_seconds"]
        edges = int(cpuB["edges_streamed_per_model"])
        row = {"edges_all_graphs": edges, "leads_embedding_cpu_s": mL.get("cpu_seconds"),
               "isgad_dB_engine_cpu_s": cpuB["engine_dB"], "isgad_dBplus_engine_cpu_s": cpuB["engine_dBplus"],
               "isgad_prototype_selection_cpu_s": cpuB.get("prototype_selection_pairs"),
               "isgad_class_histograms_cpu_s": cpuB.get("prototype_selection_class_histograms")}
        row["leads_embedding_edges_per_cpu_s"] = edges / row["leads_embedding_cpu_s"]
        row["isgad_dB_edges_per_cpu_s"] = edges / row["isgad_dB_engine_cpu_s"]
        row["isgad_dBplus_edges_per_cpu_s"] = edges / row["isgad_dBplus_engine_cpu_s"]
        det_cpu = {}
        for rep in REPS:
            for det in DETECTORS:
                p = OUT / "runs" / run_name(rep, det, s, t, 23) / "driver.json"
                if p.exists():
                    det_cpu[f"{rep}|{det}"] = json.loads(p.read_text())["cpu_seconds"]
        row["harness_run_cpu_s"] = det_cpu
        row["leads_detect"] = _throughput_rows(thr, sn)
        out[sn] = row
    return out


def _throughput_rows(thr: Dict[str, Any], sn: str) -> Dict[str, Any]:
    """`leads-core detect` of LEADS's own seed-23 runs (results/leads_protocol/leads_reference/throughput.json)."""
    res = {}
    for det, per_setting in (thr.get("per_run") or {}).items():
        v = per_setting.get(sn)
        if v:
            res[det] = {k: v.get(k) for k in ("num_edges", "edges_per_second", "stream_seconds", "load_seconds",
                                              "max_rss_mb", "train_seconds", "timings_seconds")}
    return res


def md_table(header: List[str], rows: List[List[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def _fd(x: Optional[float], digits: int) -> str:
    """Signed difference."""
    if x is None:
        return "-"
    return f"{x:+.4f}" if digits else f"{x:+,.0f}"


def _wtl(r: Dict[str, Any]) -> str:
    return f"{r['wins_b']}/{r['ties']}/{r['losses_b']}"


def _p(r: Dict[str, Any]) -> str:
    """p of the exact signed-rank test with the number of non-zero differences it rests on."""
    return "-" if r["wilcoxon_p"] is None else f"{r['wilcoxon_p']:.3f} ({r['n_nonzero']})"


def paired_rows(name: str, res: Dict[str, Dict[str, Any]], metrics: Sequence[str]) -> List[List[str]]:
    rows = []
    for m in metrics:
        r = res[m]
        d = METRIC[m][4]
        rows.append([name, METRIC[m][1], fmt(r["mean_a"], d), fmt(r["mean_b"], d), _fd(r["mean_diff"], d),
                     _fd(r["median_diff"], d), _wtl(r), _p(r)])
    return rows


PAIRED_HEADER = ["comparison", "metric", "A", "B", "mean B - A", "median B - A", "W/T/L (B)", "p (n non-zero)"]
COMP_METRICS = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                "attacks_detected", "missed_driveby", "delay", "delay_all", "delay_java", "delay_driveby",
                "flagged_4k", "flagged_8k", "flagged_16k", "flagged_32k", "auc_4.9k", "auc_9.7k", "auc_13.8k",
                "auc_19.5k", "final_auc", "final_fnr", "static_auc", "static_bacc"]
SHOW_METRICS = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                "attacks_detected", "delay_all", "auc_9.7k", "final_auc", "static_auc"]
MAIN_KEYS = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
             "attacks_detected", "delay", "delay_all", "auc_9.7k", "final_auc", "final_fnr", "static_auc"]
FAMILY_CELLS = [("leads", "leads-cluster"), ("leads-eqref", "leads-cluster"), ("isgad-dB", "leads-cluster"),
                ("isgad-dBplus", "leads-cluster"), ("isgad-dB", "knn-k1"), ("isgad-dBplus", "knn-k1"),
                ("leads", "lof-k5"), ("leads", "knn-k1")]
ISGAD_CELLS = [(r, d) for r in ("isgad-dB", "isgad-dBplus") for d in DETECTORS]


def cell_label(rep: str, det: str) -> str:
    if rep == "LEADS-ref":
        return {"original": "LEADS original (published detector)", "stagewise": "LEADS stage-wise, per-cluster thr.",
                "stagewise_oof": "LEADS stage-wise, OOF thr."}[det] + " (LEADS's own run)"
    return f"{REP_LABEL[rep]} x {DET_LABEL[det]}"


def first_group(seed: int = 23) -> Dict[str, Any]:
    """Composition of the first group of P = 50 test graphs (the window of the 'before the first complete attack'
    metrics) from the detect_stats.json of the leads x leads-cluster run of every setting (the layout is the same for
    every representation and detector at a given seed)."""
    out: Dict[str, Any] = {}
    for s, t in SETTINGS:
        p = record_dir("leads", "leads-cluster", s, t, seed) / "detect_stats.json"
        if not p.exists():
            return {}
        st = json.loads(p.read_text())
        gs = st["group_start_edges"]
        end = gs[1] if len(gs) > 1 else st["num_edges"]
        first = [int(g) for g, c in zip(st["gids"], st["complete_at"]) if 0 <= c <= end]
        att = sorted(g for g in first if g // 100 in FAMILIES.values())
        out[setting_name(s, t)] = {"graphs": len(first), "attacks": len(att),
                                   "drive-by": sum(1 for g in att if g // 100 == 3),
                                   "java": sum(1 for g in att if g // 100 == 6), "benign": len(first) - len(att),
                                   "attack_gids": att}
    same = {}
    for t in TAUS:
        sets = [tuple(out[setting_name(s, t)]["attack_gids"]) for s in ("GFC", "YDC", "YDG")]
        same[f"tau{t}"] = bool(sets[0] == sets[1] == sets[2])
    out["_same_attacks_GFC_YDC_YDG"] = same
    return out


def seed_avg(rep: str, det: str, metric: str, seeds: Sequence[int]) -> List[Optional[float]]:
    """Per setting, mean of the metric over the seeds (None if a seed is missing)."""
    out = []
    for s, t in SETTINGS:
        v = []
        for sd in seeds:
            try:
                v.append(load_metrics(rep, det, s, t, sd)[metric])
            except FileNotFoundError:
                v.append(None)
        out.append(None if any(x is None for x in v) else float(np.mean(v)))
    return out


# ---------------------------------------------------------------------------------------------- RESULTS.md --
#: RESULTS.md is rendered from head2head/RESULTS.template.md by `tables`: the prose is written by hand, every number
#: in it is a placeholder filled from the run records (the same functions as head2head.json) or from the JSON files of
#: the gate, the cost benchmark and the mimicry study, so the numbers are exact and regenerated with the tables.
#:   {{m:REP|DET:metric}}            12-setting mean (seed 23), digits of the metric ("never" for an infinite delay)
#:   {{msd:REP|DET:metric}}          mean ± sd over the 12 settings
#:   {{tot:REP|DET:metric}}          sum over the 12 settings (counts)
#:   {{v:REP|DET:metric:SETTING}}    value of one setting
#:   {{d:A|DA:B|DB:metric}}          paired mean difference B - A over the 12 settings (finite pairs)
#:   {{md:A|DA:B|DB:metric}}         paired median difference
#:   {{w:A|DA:B|DB:metric}}          won / tied / lost by B
#:   {{p:A|DA:B|DB:metric}}          exact signed-rank p with its number of non-zero differences
#:   {{s:REP|DET:metric}}            mean ± sd over the seeds 23-27 (of the 12-setting means)
#:   {{sa:A|DA:B|DB:metric}}         seed-averaged paired difference and W/T/L
#:   {{ps:A|DA:B|DB:metric:SEED}}    paired difference and W/T/L at one seed
#:   {{ss:LEADSREP:metric}}          SS shares rep / det / interaction of the 4 x 4 grid (two_by_two)
#:   {{j:SOURCE:a/b/c:FMT}}          a value of a JSON file (SOURCE: h2h = head2head.json, cost, mim, gate, hgate,
#:                                   parse), Python format FMT
#:   {{c:NAME}}                      a value computed in results_context (cost and mimicry summaries)
#:   {{block:NAME}}                  a generated table (results_blocks)
RESULTS_TEMPLATE = OUT / "RESULTS.template.md"
RESULT_CELLS = [("LEADS-ref", "original"), ("leads", "leads-cluster"), ("leads", "leads-oof"),
                ("leads-eqref", "leads-cluster"), ("leads", "lof-k5"), ("leads", "knn-k1"),
                ("leads-eqref", "lof-k5"), ("leads-eqref", "knn-k1")] + ISGAD_CELLS
RESULT_METRICS = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                  "attacks_detected", "delay_all", "final_auc", "static_auc"]


def _lab(m: str) -> str:
    """Column label of a metric in RESULTS.md (the static and final AUCs named explicitly)."""
    return {"static_auc": "static AUC (complete graphs)", "final_auc": "final AUC (end of stream)",
            "auc_prefix_mean": "mean prefix AUC"}.get(m, METRIC[m][1])


def _short(rep: str, det: str) -> str:
    r = {"LEADS-ref": "LEADS", "leads": "LEADS", "leads-eqref": "LEADS, ISGAD's ref. set", "isgad-dB": "ISGAD d_B",
         "isgad-dBplus": "ISGAD d_B+", "leads-randref": "LEADS, 10 random out", "concat": "LEADS (+) d_B",
         "concat-leadsblock": "concat LEADS block"}[rep]
    d = {"original": "original (published)", "leads-cluster": "stage-wise per-cluster",
         "leads-oof": "stage-wise OOF", "lof-k5": "ISGAD LOF k=5", "knn-k1": "ISGAD kNN k=1",
         "stagewise": "stage-wise per-cluster", "stagewise_oof": "stage-wise OOF"}[det]
    return f"{r} x {d}"


def results_blocks(report: Dict[str, Any]) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    ta = report["table_a"]
    rows = []
    for rep, det in RESULT_CELLS:
        rec = ta.get(f"{rep}|{det}")
        if rec is None:
            continue
        rows.append([_short(rep, det)] + [fmt_agg(rec[m], METRIC[m][4]) for m in RESULT_METRICS])
    blocks["main"] = md_table(["cell (representation x detector)"] + [_lab(m) for m in RESULT_METRICS], rows)
    # per setting: key cells
    kc = [("leads", "leads-cluster"), ("leads-eqref", "leads-cluster"), ("isgad-dB", "leads-cluster"),
          ("isgad-dBplus", "knn-k1")]
    rows = []
    for s, t in SETTINGS:
        row = [setting_name(s, t)]
        for m in ("auc_stream", "benign_ever", "attacks_detected"):
            row.append(" / ".join(fmt(load_metrics(rep, det, s, t)[m], METRIC[m][4]) for rep, det in kc))
        row.append(" / ".join(fmt(load_metrics(rep, det, s, t)["missed_driveby"], 0) for rep, det in kc))
        rows.append(row)
    blocks["per_setting"] = md_table(
        ["setting", "AUC (stream)", "benign ever alarmed", "attacks detected", "drive-by never flagged"], rows)
    # reference-set controls
    rows = []
    for rep in ("leads-eqref", "leads-randref"):
        for det in DETECTORS:
            r = report["table_c"]["reference_set"].get(f"{rep} vs leads, {det}")
            if r is None:
                continue
            rows.append([_short(rep, det)] + [f"{fmt(r[m]['mean_b'], METRIC[m][4])} ({_fd(r[m]['mean_diff'], 1)}, "
                                              f"{_wtl(r[m])})" for m in ("auc_stream", "benign_ever", "fpr_growing",
                                                                         "fpr_pre", "static_auc")])
    blocks["refset"] = md_table(["cell", "AUC (stream)", "benign ever alarmed", "FPR (growing benign)",
                                 "FPR (pre-compl.)", "static AUC"], rows)
    # same detector, as run and with equal reference sets
    rows = []
    for det in DETECTORS:
        for rep in ("isgad-dB", "isgad-dBplus"):
            r0 = report["table_c"]["same_detector"].get(f"{rep} vs leads, {det}")
            r1 = report["table_c"]["same_detector_equal_reference"].get(f"{rep} vs leads-eqref, {det}")
            if r0 is None or r1 is None:
                continue
            cells_ = []
            for m in ("auc_stream", "auc_prefix_mean", "fpr_pre", "benign_ever", "fpr_growing", "attacks_detected"):
                cells_.append(f"{_fd(r0[m]['mean_diff'], 1)} ({_wtl(r0[m])}) / {_fd(r1[m]['mean_diff'], 1)} "
                              f"({_wtl(r1[m])})")
            rows.append([f"{REP_LABEL[rep]}, {DET_LABEL[det]}"] + cells_)
    blocks["same_detector"] = md_table(["ISGAD cell minus LEADS vectors, same detector", "AUC (stream)",
                                        "mean prefix AUC", "FPR (pre-compl.)", "benign ever alarmed",
                                        "FPR (growing benign)", "attacks detected"], rows)
    # 2 x 2
    rows = []
    for leads_rep, recs in report["table_d"].items():
        for m, r in recs.items():
            ss = r["ss_4x4"]
            d = METRIC[m][4]
            rows.append([("as run" if leads_rep == "leads" else "equal reference sets"), _lab(m),
                         fmt(r["two_by_two"][leads_rep]["LEADS detectors"], d),
                         fmt(r["two_by_two"][leads_rep]["ISGAD detectors"], d),
                         fmt(r["two_by_two"]["isgad-dB"]["LEADS detectors"], d),
                         fmt(r["two_by_two"]["isgad-dB"]["ISGAD detectors"], d),
                         _fd(r["rep_effect"], d), _fd(r["detector_effect"], d), _fd(r["interaction"], d),
                         " / ".join(f"{100 * ss[k] / ss['total']:.0f}%" if ss["total"] > 0 else "-"
                                    for k in ("rep", "detector", "interaction"))])
    blocks["twobytwo"] = md_table(["LEADS cells", "metric", "LEADS vec. x LEADS det.", "LEADS vec. x ISGAD det.",
                                   "d_B x LEADS det.", "d_B x ISGAD det.", "rep. effect", "det. effect",
                                   "interaction", "SS share rep / det / inter (4 x 4)"], rows)
    # families
    fam_cells = [c for c in FAMILY_CELLS if has_cell(*c)]
    rows = []
    for rep, det in fam_cells:
        v = [load_metrics(rep, det, s, t) for s, t in SETTINGS]
        never = sum(1 for x in v if math.isinf(x["delay_driveby"]))
        dfin = [x["delay_driveby"] for x in v if math.isfinite(x["delay_driveby"])]
        rows.append([_short(rep, det), fmt(_mean([x["delay_java"] for x in v]), 0),
                     (f"{fmt(float(np.mean(dfin)), 0)}" if dfin else "-") + (f" (never in {never})" if never else ""),
                     fmt(sum(x["missed_java"] for x in v), 0), fmt(sum(x["missed_driveby"] for x in v), 0),
                     ", ".join(f"{setting_name(s, t)} {int(x['missed_driveby'])}" for (s, t), x in zip(SETTINGS, v)
                               if x["missed_driveby"]) or "-",
                     fmt(_mean([x["delay"] for x in v]), 0), fmt(_mean([x["delay_all"] for x in v]), 0)])
    blocks["families"] = md_table(["cell", "Java median delay (mean over settings)",
                                   "drive-by median delay (mean over the settings where finite)",
                                   "Java never flagged (12 settings)", "drive-by never flagged (12 settings)",
                                   "settings with drive-by misses", "LEADS's median delay (detected only)",
                                   "median delay, misses = never"], rows)
    # seeds
    if "seeds" in report:
        rec_s = report["seeds"]
        smet = ["auc_stream", "auc_pre", "fpr_pre", "benign_ever", "attacks_detected", "auc_prefix_mean"]
        rows = []
        for key, v in rec_s.items():
            if "|" not in key or key.startswith(("paired",)):
                continue
            rep, det = key.split("|")
            rows.append([_short(rep, det) + (" (LEADS's own runs)" if rep == "LEADS-ref" else "")]
                        + [fmt_agg(v["aggregate"][m], METRIC[m][4]).replace(" (n=5)", "") for m in smet])
        blocks["seeds"] = md_table(["cell"] + [METRIC[m][1] for m in smet], rows)
    return blocks


def results_context(report: Dict[str, Any]) -> Dict[str, str]:
    """Named values for {{c:NAME}}: cost (cost.json), ties and first-group summaries."""
    ctx: Dict[str, str] = {}
    cp = RESULTS / "cost.json"
    if cp.exists():
        c = json.loads(cp.read_text())
        rat = c["ratios_isgad_over_leads_update"]
        for k in ("dB_m10", "dBplus_m10", "dB_m5", "dB_m20"):
            ctx[f"cost_{k}"] = f"{rat[k]['pooled_time_ratio']:.0f}"
            ctx[f"cost_{k}_pergraph"] = f"{rat[k]['per_graph_min']:.0f}-{rat[k]['per_graph_max']:.0f}"
        r = [g["scratch_seconds"] / g["incremental_seconds"] for model in ("dB", "dBplus")
             for g in c["scratch"][model]["graphs"]]
        ctx["cost_scratch_ratio"] = f"{min(r):.2f}-{max(r):.2f}"
        mib = 1 << 20
        lm = float(np.median([v["live_bytes"] for v in c["leads"]["memory"].values()])) / mib
        im = float(np.median([v["memory"]["live_bytes"] for v in c["isgad"]["dB_m10"]["per_graph"].values()])) / mib
        ctx["cost_leads_mem_mb"] = f"{lm:.1f}"
        ctx["cost_isgad_mem_mb"] = f"{im:.1f}"
        ctx["cost_mem_ratio"] = f"{im / lm:.0f}"
        ctx["cost_leads_eps"] = f"{c['leads']['timing']['modes']['update']['edges_per_second'] / 1e6:.2f} M"
        ctx["cost_isgad_eps"] = f"{c['isgad']['dB_m10']['edges_per_second'] / 1e3:.1f} k"
        ctx["cost_isgadp_eps"] = f"{c['isgad']['dBplus_m10']['edges_per_second'] / 1e3:.1f} k"
    t = report.get("ties")
    if t:
        import collections

        ch = t["runs_with_a_changed_reported_metric"]
        ctx["ties_runs"] = str(t["runs_checked"])
        ctx["ties_changed"] = str(len(ch))
        ctx["ties_changed3"] = str(len(t["runs_with_a_change_at_3_decimals"]))
        ctx["ties_metrics3"] = ", ".join(sorted({m for v in t["runs_with_a_change_at_3_decimals"].values()
                                                 for m in v})) or "none"
        ctx["ties_nonranking"] = str(len(t["runs_with_non_ranking_changes"]))
        by: Dict[str, List[float]] = collections.defaultdict(list)
        for v in ch.values():
            for m, (x, y) in v.items():
                if x is not None and y is not None:
                    by[m].append(abs(y - x))
        ctx["ties_by_metric"] = "; ".join(f"{m}: {len(d)} runs, largest change {max(d):.2g}"
                                          for m, d in sorted(by.items())) or "none"
        reps = {k.split("/")[0] if k.startswith("ref:") else k.split("_")[0] for k in ch}
        ctx["ties_isgad"] = str(sum(1 for k in ch if k.split("_")[0].startswith("isgad")))
        ctx["ties_reps"] = ", ".join(sorted(reps)) or "none"
    fg = report.get("first_group_seed23")
    if fg:
        att = [v["attacks"] for k, v in fg.items() if not k.startswith("_")]
        ctx["fg_attacks"] = f"{min(att)}-{max(att)}"
        ctx["fg_graphs"] = "/".join(sorted({str(v["graphs"]) for k, v in fg.items() if not k.startswith("_")}))
        ctx["fg_same"] = "yes" if all(fg["_same_attacks_GFC_YDC_YDG"].values()) else "no"
    return ctx


def render_results(template: str, report: Dict[str, Any]) -> str:
    import re

    blocks = results_blocks(report)
    ctx = results_context(report)
    jsons = {"h2h": report, "cost": RESULTS / "cost.json", "mim": RESULTS / "mimicry" / "mimicry_results.json",
             "gate": OUT / "gate_leads_reference.json", "hgate": RESULTS / "gate" / "gate.json",
             "parse": RESULTS / "gate" / "parsing.json"}
    seeds = [23] + SEEDS_EXTRA

    def cell(x: str) -> Tuple[str, str]:
        rep, det = x.split("|")
        return rep, det

    def jget(src: str, path: str) -> Any:
        obj = jsons[src]
        if isinstance(obj, Path):
            obj = jsons[src] = json.loads(obj.read_text())
        for k in path.split("/"):
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        return obj

    def repl(mo) -> str:
        kind, rest = mo.group(1), mo.group(2)
        a = rest.split(":")
        if kind == "block":
            return blocks[rest]
        if kind == "c":
            return ctx[rest]
        if kind == "j":
            src, path, spec = a[0], a[1], (a[2] if len(a) > 2 else "")
            v = jget(src, path)
            return format(v, spec) if spec else str(v)
        if kind in ("m", "msd", "tot", "v", "s"):
            rep, det = cell(a[0])
            m = a[1]
            dg = METRIC[m][4]
            if kind == "m":
                return fmt(cell_means(det, rep)[m], dg)
            if kind == "msd":
                return fmt_agg(_agg([load_metrics(rep, det, s, t)[m] for s, t in SETTINGS]), dg)
            if kind == "tot":
                return fmt(sum(load_metrics(rep, det, s, t)[m] for s, t in SETTINGS), dg)
            if kind == "v":
                s, t = a[2].split("_tau")
                return fmt(load_metrics(rep, det, s, int(t))[m], dg)
            if kind == "s":
                vals = [_mean([load_metrics(rep, det, s, t, sd)[m] for s, t in SETTINGS]) for sd in seeds]
                return fmt_agg(_agg(vals, ddof=1), dg).replace(" (n=5)", "")
        if kind in ("d", "md", "w", "p", "sa", "ps"):
            (ra, da), (rb, db), m = cell(a[0]), cell(a[1]), a[2]
            dg = METRIC[m][4]
            if kind == "sa":
                r = paired(ra, da, rb, db, m, values=(seed_avg(ra, da, m, seeds), seed_avg(rb, db, m, seeds)))
                return f"{_fd(r['mean_diff'], dg)} ({_wtl(r)})"
            if kind == "ps":
                r = paired(ra, da, rb, db, m, int(a[3]))
                return f"{_fd(r['mean_diff'], dg)} ({_wtl(r)})"
            r = paired(ra, da, rb, db, m)
            if kind == "d":
                return _fd(r["mean_diff"], dg)
            if kind == "md":
                return _fd(r["median_diff"], dg)
            if kind == "w":
                return _wtl(r)
            if kind == "p":
                return "-" if r["wilcoxon_p"] is None else f"p = {r['wilcoxon_p']:.3f}, n = {r['n_nonzero']}"
        if kind == "ss":
            r = report["table_d"][a[0]][a[1]]["ss_4x4"]
            return " / ".join(f"{100 * r[k] / r['total']:.0f} %" for k in ("rep", "detector", "interaction"))
        raise KeyError(f"unknown placeholder {mo.group(0)}")

    out = re.sub(r"\{\{(\w+):([^}]*)\}\}", repl, template)
    left = re.findall(r"\{\{[^}]*\}\}", out)
    if left:
        raise ValueError(f"unresolved placeholders: {left[:5]}")
    return out


def cmd_tables(args) -> int:
    report: Dict[str, Any] = {"protocol": {
        "settings": [setting_name(s, t) for s, t in SETTINGS], "seed": 23, "group_size": 50,
        "snapshot_every": 10000, "stage_grid": "leads.stages.stages(., 4)", "ranking": "ratio (stage-wise runs)",
        "aggregation": "mean and population sd (ddof = 0, as the README's stage-wise table) over the 12 settings; "
                       "median delays = mean over settings of the per-setting median",
        "paired_test": "exact two-sided Wilcoxon signed-rank test on the non-zero finite differences over the 12 "
                       "settings (all 2^n sign assignments, mid-ranks); n_nonzero = number of differences it rests on;"
                       " descriptive only (the settings share graphs)",
        "derived_metrics": {"auc_prefix_mean": f"mean of summary['prefix'][q]['auc'] over the stages q >= "
                                               f"{PREFIX_MEAN_FROM} that every test graph reaches",
                            "delay_*": "median over the attack graphs (all, or one family) of the edges seen at the "
                                       "first alarm, a never-flagged graph counted as +inf ('never')",
                            "missed_*": "attack graphs never flagged (count)",
                            "flagged_Nk": "fraction of the 200 attack graphs flagged within N x 1,024 of their "
                                          "edges"},
        "reps": REP_LABEL, "detectors": DET_LABEL}}
    md: List[str] = []
    cells = [(rep, det) for _, rep, det in cells_seed23()]
    # ---- main table
    rec_a = {}
    for rep, det in cells:
        vals = [load_metrics(rep, det, s, t) for s, t in SETTINGS]
        rec_a[f"{rep}|{det}"] = {"label": cell_label(rep, det), **{k: _agg([v[k] for v in vals]) for k in METRIC}}
    report["table_a"] = rec_a
    md.append("## Main table: means over the 12 settings (seed 23)\n")
    md.append("`median delay` is LEADS's own metric (median over the attacks that are flagged); `median delay, "
              "misses = never` counts every attack graph (a graph never flagged counts as +inf). `final` = the "
              "deployed detector's decisions at the end of the stream (LEADS's Table 4 setting); static AUC = "
              "complete test graphs scored by each detector's own complete-graph model. The first three rows are "
              "LEADS's own runs; the `original` detector is the one of the published paper. Exact values in "
              "`head2head.json` (`table_a`).\n")
    md.append(md_table(["cell"] + [METRIC[m][1] for m in MAIN_KEYS],
                       [[cell_label(rep, det)] + [fmt(rec_a[f"{rep}|{det}"][m]["mean"], METRIC[m][4])
                                                  if not rec_a[f"{rep}|{det}"][m].get("n_never")
                                                  else fmt_agg(rec_a[f"{rep}|{det}"][m]) for m in MAIN_KEYS]
                        for rep, det in cells]))
    # ---- (a) mean +- sd
    md.append("\n## (a) Mean ± sd over the 12 settings (seed 23)\n")
    md.append("Detection of growing graphs (`leads summarize --stream` metrics):\n")
    md.append(md_table(["cell"] + [m[1] for m in STREAM_METRICS],
                       [[cell_label(rep, det)] + [fmt_agg(rec_a[f"{rep}|{det}"][m[0]], m[4]) for m in STREAM_METRICS]
                        for rep, det in cells]))
    md.append("\nEarly ranking over the whole prefix curve, misses and delays per attack family (derived from "
              "summary.json and final_scores.csv):\n")
    md.append(md_table(["cell"] + [m[1] for m in DERIVED_METRICS],
                       [[cell_label(rep, det)] + [fmt_agg(rec_a[f"{rep}|{det}"][m[0]], m[4]) for m in DERIVED_METRICS]
                        for rep, det in cells]))
    md.append("\nEnd of the stream (deployed detector) and complete test graphs (each detector's own static model):\n")
    endm = [METRIC[k] for k in ("final_auc", "final_fpr", "final_fnr")] + STATIC_METRICS
    md.append(md_table(["cell"] + [m[1] for m in endm],
                       [[cell_label(rep, det)] + [fmt_agg(rec_a[f"{rep}|{det}"][m[0]], m[4]) for m in endm]
                        for rep, det in cells]))
    # ---- (b) per setting
    md.append("\n## (b) Per setting, same detector: leads / leads with ISGAD's reference set / isgad-dB / "
              "isgad-dBplus\n")
    per_metrics = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                   "missed_driveby", "delay_all"]
    breps = ["leads", "leads-eqref", "isgad-dB", "isgad-dBplus"]
    rec_b: Dict[str, Any] = {}
    for det in DETECTORS:
        md.append(f"\n### {DET_LABEL[det]}\n")
        rows = []
        for s, t in SETTINGS:
            row = [setting_name(s, t)]
            for m in per_metrics:
                v = [load_metrics(rep, det, s, t)[m] for rep in breps]
                row.append(" / ".join(fmt(x, METRIC[m][4]) for x in v))
                rec_b.setdefault(det, {}).setdefault(setting_name(s, t), {})[m] = dict(zip(breps, v))
            rows.append(row)
        md.append(md_table(["setting"] + [f"{METRIC[m][1]} L / L-eq / dB / dB+" for m in per_metrics], rows))
    report["table_b"] = rec_b
    # ---- (c) paired comparisons
    md.append("\n## (c) Paired comparisons over the 12 settings\n")
    md.append("B minus A per setting; W/T/L counted for B in the direction of the metric (higher AUC / attacks "
              "flagged, lower FPR / alarms / misses / delay); ties are exact equality; a delay 'never' is larger "
              "than every finite delay. p = exact two-sided Wilcoxon signed-rank test on the non-zero differences "
              "(all 2^n sign assignments, mid-ranks), with n, the number of non-zero differences, in brackets. The "
              "12 settings share graphs (the 200 attacks are in every test set, the sub-datasets overlap, the "
              "training sets of the three tau are nested, and GFC / YDC / YDG at the same tau put the same attack "
              "graphs in the first group), so the p-values are descriptive only.\n")
    rec_c: Dict[str, Any] = {"reference_set": {}, "same_detector": {}, "same_detector_equal_reference": {},
                             "concat_controls": {}, "same_representation": {}, "best_vs_best": {},
                             "published_leads_vs_isgad": {}}
    md.append("\n### Reference-set controls: the same LEADS vectors with other graphs left out of the reference "
              "sets (B) against all training graphs (A)\n")
    rows = []
    for rep in ("leads-eqref", "leads-randref"):
        for det in DETECTORS:
            if not (has_cell(rep, det) and has_cell("leads", det)):
                continue
            key = f"{rep} vs leads, {det}"
            res = {m: paired("leads", det, rep, det, m) for m in COMP_METRICS}
            rec_c["reference_set"][key] = res
            rows += paired_rows(key, res, ["auc_stream", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                                           "attacks_detected", "static_auc"])
    md.append(md_table(PAIRED_HEADER, rows))
    for title, base, store in (("Same detector, as run: A = leads (all training graphs), B = ISGAD representation "
                                "(ISGAD's 10 prototype graphs left out)", "leads", "same_detector"),
                               ("Same detector, equal reference sets: A = leads with ISGAD's 10 prototype graphs "
                                "left out (leads-eqref), B = ISGAD representation", "leads-eqref",
                                "same_detector_equal_reference")):
        md.append(f"\n### {title}\n")
        rows = []
        for det in DETECTORS:
            for rep in ("isgad-dB", "isgad-dBplus", "concat"):
                if not (has_cell(base, det) and has_cell(rep, det)):
                    continue
                key = f"{rep} vs {base}, {det}"
                res = {m: paired(base, det, rep, det, m) for m in COMP_METRICS}
                rec_c[store][key] = res
                rows += paired_rows(key, res, SHOW_METRICS)
        md.append(md_table(PAIRED_HEADER, rows))
    md.append("\n### concat: what adding the d_B block changes (A = concat restricted to its LEADS block, same "
              "z-scoring and reference set; B = concat), and what the z-scoring changes (A = leads-eqref, B = "
              "concat LEADS block)\n")
    rows = []
    for det in DETECTORS:
        if not has_cell("concat-leadsblock", det):
            continue
        for a, b in (("concat-leadsblock", "concat"), ("leads-eqref", "concat-leadsblock")):
            key = f"{b} vs {a}, {det}"
            res = {m: paired(a, det, b, det, m) for m in COMP_METRICS}
            rec_c["concat_controls"][key] = res
            rows += paired_rows(key, res, ["auc_stream", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                                           "static_auc"])
    md.append(md_table(PAIRED_HEADER, rows))
    md.append("\n### Same representation: ISGAD's detector (B) against LEADS's stage-wise per-cluster detector (A)\n")
    rows = []
    for rep in ("leads", "leads-eqref", "isgad-dB", "isgad-dBplus", "concat"):
        for det in ("lof-k5", "knn-k1"):
            if not (has_cell(rep, det) and has_cell(rep, "leads-cluster")):
                continue
            key = f"{det} vs leads-cluster, {rep}"
            res = {m: paired(rep, "leads-cluster", rep, det, m) for m in COMP_METRICS}
            rec_c["same_representation"][key] = res
            rows += paired_rows(key, res, ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing",
                                           "benign_ever", "attacks_detected", "delay_all", "auc_9.7k"])
    md.append(md_table(PAIRED_HEADER, rows))
    # best vs best
    sel_metric = "auc_stream"
    pick = lambda cands, met=sel_metric: max(cands, key=lambda c: cell_means(c[1], c[0])[met])  # noqa: E731
    bests = {}
    for base in ("leads", "leads-eqref"):
        if not all(has_cell(base, d) for d in DETECTORS):
            continue
        tag = "" if base == "leads" else " (equal reference sets)"
        bests[f"LEADS method (own stage-wise detectors) vs best ISGAD cell{tag}"] = (
            pick([(base, d) for d in ("leads-cluster", "leads-oof")]), pick(ISGAD_CELLS))
        bests[f"best LEADS-vector cell (4 detectors) vs best ISGAD cell{tag}"] = (
            pick([(base, d) for d in DETECTORS]), pick(ISGAD_CELLS))
        bests[f"selection on AUC (pre-compl.): LEADS own vs ISGAD{tag}"] = (
            pick([(base, d) for d in ("leads-cluster", "leads-oof")], "auc_pre"), pick(ISGAD_CELLS, "auc_pre"))
    md.append(f"\n### Best against best (A = LEADS side, B = ISGAD side, each picked on the 12-setting mean of "
              f"{METRIC[sel_metric][1]} at seed 23 unless stated)\n")
    md.append("The selection is made on the test results. It favours the ISGAD side, which picks among 8 cells "
              "(d_B / d_B+ x 4 detectors) against 2 (LEADS's own detectors) or 4 (LEADS's vectors x 4 detectors): "
              "an ISGAD loss here is conservative, an ISGAD gain optimistic.\n")
    rows = []
    for name, ((ra, da), (rb, db)) in bests.items():
        res = {m: paired(ra, da, rb, db, m) for m in COMP_METRICS}
        rec_c["best_vs_best"][name] = {"leads_cell": f"{ra}|{da}", "isgad_cell": f"{rb}|{db}", "comparisons": res}
        rows += paired_rows(f"{name}: {ra} x {da} vs {rb} x {db}", res, SHOW_METRICS)
    md.append(md_table(PAIRED_HEADER, rows))
    md.append("\n### The published LEADS detector (A = LEADS original, LEADS's own runs) against every ISGAD cell "
              "(B)\n")
    rows = []
    for rb, db in ISGAD_CELLS:
        key = f"{rb} x {db} vs LEADS original"
        res = {m: paired("LEADS-ref", "original", rb, db, m) for m in COMP_METRICS}
        rec_c["published_leads_vs_isgad"][key] = res
        rows += paired_rows(key, res, ["auc_stream", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                                       "attacks_detected", "auc_prefix_mean", "final_auc"])
    md.append(md_table(PAIRED_HEADER, rows))
    report["table_c"] = rec_c
    # ---- (d) representation x detector
    md.append("\n## (d) Representation or detector?\n")
    md.append("2 x 2 on the 12-setting means: representation (LEADS vectors / isgad-dB) x detector family (LEADS "
              "detectors = mean of the per-cluster and OOF stage-wise k-medoids cells; ISGAD detectors = mean of the "
              "LOF k=5 and kNN k=1 cells). rep effect = mean over the two families of (d_B - LEADS); detector effect "
              "= mean over the two representations of (ISGAD - LEADS); interaction = (d_B: ISGAD - LEADS) - (LEADS: "
              "ISGAD - LEADS). Last column: share of the sum of squares of the 4 x 4 grid of cell means (LEADS, d_B, "
              "d_B+, concat x the 4 detectors). Two readings: with the LEADS cells as run (all training graphs in "
              "the reference sets) and with equal reference sets (leads-eqref). Each detector family was designed "
              "for its own representation (LEADS's k-medoids for the LEADS embedding, ISGAD's LOF / kNN on ISGAD's "
              "features, kNN k = 1 chosen on StreamSpot ablations), so the split is not a clean measure of either "
              "factor.\n")
    rec_d: Dict[str, Any] = {}
    rows = []
    for leads_rep in ("leads", "leads-eqref"):
        if not all(has_cell(leads_rep, d) for d in DETECTORS):
            continue
        for m in ("auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever", "delay_all",
                  "auc_9.7k", "static_auc"):
            r = two_by_two(m, leads_rep)
            rec_d.setdefault(leads_rep, {})[m] = r
            ss = r["ss_4x4"]
            d = METRIC[m][4]
            rows.append([leads_rep, METRIC[m][1],
                         fmt(r["two_by_two"][leads_rep]["LEADS detectors"], d),
                         fmt(r["two_by_two"][leads_rep]["ISGAD detectors"], d),
                         fmt(r["two_by_two"]["isgad-dB"]["LEADS detectors"], d),
                         fmt(r["two_by_two"]["isgad-dB"]["ISGAD detectors"], d),
                         _fd(r["rep_effect"], d), _fd(r["detector_effect"], d), _fd(r["interaction"], d),
                         " / ".join(f"{100 * ss[k] / ss['total']:.0f}%" if ss["total"] > 0 else "-"
                                    for k in ("rep", "detector", "interaction"))])
    md.append(md_table(["LEADS cells", "metric", "LEADS vec., LEADS det.", "LEADS vec., ISGAD det.",
                        "d_B, LEADS det.", "d_B, ISGAD det.", "rep effect (d_B - LEADS)",
                        "detector effect (ISGAD - LEADS)", "interaction", "SS share rep / det / inter"], rows))
    md.append("\nRepresentation effect (isgad-dB minus LEADS vectors) under each detector, 12-setting mean (W/T/L "
              "for isgad-dB, p (n non-zero)):\n")
    rows = []
    for leads_rep, recs in rec_d.items():
        for m, r in recs.items():
            cells_ = []
            for det in DETECTORS:
                ps = r["per_setting"][f"rep effect (isgad-dB - {leads_rep}), {det}"]
                cells_.append(_fd(ps["mean_diff"], METRIC[m][4]) + f" ({ps['wins_b']}/{ps['ties']}/{ps['losses_b']}"
                              + (f", p={ps['wilcoxon_p']:.3f} ({ps['n_nonzero']})" if ps["wilcoxon_p"] is not None
                                 else "") + ")")
            rows.append([leads_rep, METRIC[m][1]] + cells_)
    md.append(md_table(["LEADS cells", "metric"] + [DET_LABEL[d] for d in DETECTORS], rows))
    report["table_d"] = rec_d
    # ---- (e) attack families
    md.append("\n## (e) Attack families: misses and delays per setting (seed 23)\n")
    md.append("Per cell: median of the edges seen at the first alarm over the 100 graphs of the family, a graph "
              "never flagged counted as +inf ('never' when at least half of them are never flagged), and in brackets"
              " the number never flagged. Java graphs are flagged after about 4k edges by every cell; drive-by "
              "graphs after 1k to 28k. LEADS's pooled median (`median delay`) sits between the two families, so it "
              "drops when drive-by graphs are missed.\n")
    rec_e: Dict[str, Any] = {"per_setting": {}, "paired_vs_leads_cluster": {}}
    fam_cells = [c for c in FAMILY_CELLS if has_cell(*c)]
    for fam, key in (("drive-by", "driveby"), ("java", "java")):
        md.append(f"\n{fam}:\n")
        rows = []
        for s, t in SETTINGS:
            row = [setting_name(s, t)]
            for rep, det in fam_cells:
                v = load_metrics(rep, det, s, t)
                row.append(f"{fmt(v[f'delay_{key}'], 0)} ({fmt(v[f'missed_{key}'], 0)})")
                rec_e["per_setting"].setdefault(f"{rep}|{det}", {}).setdefault(setting_name(s, t), {})[fam] = {
                    "median_delay": v[f"delay_{key}"], "missed": v[f"missed_{key}"]}
            rows.append(row)
        tot = ["total missed"] + [fmt(sum(load_metrics(rep, det, s, t)[f"missed_{key}"] for s, t in SETTINGS), 0)
                                  for rep, det in fam_cells]
        md.append(md_table(["setting"] + [f"{rep} x {det}" for rep, det in fam_cells], rows + [tot]))
    md.append("\nPer family, ISGAD-side cell (B) against LEADS x per-cluster (A) and against leads-eqref x per-cluster:"
              " settings where B flags the family earlier / at the same median / later (misses = never):\n")
    rows = []
    for rep, det in [c for c in fam_cells if c[0].startswith("isgad")] + [("leads", "lof-k5"), ("leads", "knn-k1")]:
        for base in ("leads", "leads-eqref"):
            if not has_cell(base, "leads-cluster"):
                continue
            r = {m: paired(base, "leads-cluster", rep, det, m) for m in ("delay_java", "delay_driveby", "delay_all",
                                                                          "missed_driveby", "flagged_8k",
                                                                          "flagged_16k")}
            rec_e["paired_vs_leads_cluster"][f"{rep}|{det} vs {base}|leads-cluster"] = r
            rows.append([f"{rep} x {det} vs {base} x leads-cluster"]
                        + [_wtl(r[m]) for m in ("delay_java", "delay_driveby", "delay_all")]
                        + [_fd(r[m]["mean_diff"], METRIC[m][4]) + f" ({_wtl(r[m])})"
                           for m in ("missed_driveby", "flagged_8k", "flagged_16k")])
    md.append(md_table(["comparison", "Java median delay W/T/L", "drive-by median delay W/T/L",
                        "median delay (misses = never) W/T/L", "drive-by missed, mean diff (W/T/L)",
                        "flagged within 8,192 edges", "flagged within 16,384 edges"], rows))
    report["families"] = rec_e
    # ---- (f) first group
    fg = first_group(23)
    if fg:
        report["first_group_seed23"] = fg
        md.append("\n## (f) The window of the 'before the first complete attack' metrics (seed 23)\n")
        md.append("AUC (pre-compl.) and FPR (pre-compl.) are means over the snapshots taken before the first attack "
                  "graph is complete. In every setting that is inside the first group of P = 50 test graphs, so "
                  "these two metrics rest on 50 graphs per setting:\n")
        md.append(md_table(["setting", "graphs", "benign", "attacks", "drive-by", "Java"],
                           [[k, str(v["graphs"]), str(v["benign"]), str(v["attacks"]), str(v["drive-by"]),
                             str(v["java"])] for k, v in fg.items() if not k.startswith("_")]))
        md.append("\nSame attack graphs in the first group of GFC, YDC and YDG at the same tau: "
                  + ", ".join(f"{k}: {v}" for k, v in fg["_same_attacks_GFC_YDC_YDG"].items()) + ".")
    # ---- seeds
    sc_path = OUT / "seed_cells.json"
    if sc_path.exists():
        scells = [tuple(c) for c in json.loads(sc_path.read_text())["cells"]]
        scells = [c for c in scells if all(has_cell(c[0], c[1], sd) for sd in [23] + SEEDS_EXTRA)]
        seeds = [23] + SEEDS_EXTRA
        rec_s: Dict[str, Any] = {"cells": scells}
        md.append("\n## Seed spread (seeds 23-27; vectors fixed, the seed sets the stream layout, the k-medoids "
                  "initialisation and the folds)\n")
        md.append("The vectors, the graphs and the test labels are the same at every seed: these runs measure the "
                  "sensitivity to the stream layout, the clustering and the folds, not out-of-sample performance. "
                  "Mean over the 12 settings for each seed, then mean ± sample sd (ddof = 1) over the 5 seeds. LEADS "
                  "reference: LEADS's own runs of seeds 23-27, where the seed also re-draws LEADS's 25 prototypes.\n")
        smet = ["auc_stream", "auc_prefix_mean", "auc_pre", "fpr_pre", "fpr_growing", "benign_ever",
                "attacks_detected", "delay_all", "auc_9.7k"]
        rows = []
        for rep, det in scells + [("LEADS-ref", "stagewise")]:
            per_seed = {sd: {m: _mean([load_metrics(rep, det, s, t, sd)[m] for s, t in SETTINGS]) for m in smet}
                        for sd in seeds}
            agg = {m: _agg([per_seed[sd][m] for sd in seeds], ddof=1) for m in smet}
            rec_s[f"{rep}|{det}"] = {"per_seed": per_seed, "aggregate": agg}
            rows.append([cell_label(rep, det)] + [fmt_agg(agg[m], METRIC[m][4]).replace(" (n=5)", "")
                                                  for m in smet])
        md.append(md_table(["cell"] + [METRIC[m][1] for m in smet], rows))
        md.append("\nPaired per seed (12 settings), B = cell, A = the LEADS cell named; mean diff (W/T/L for B):\n")
        pmet = ["auc_stream", "auc_pre", "fpr_pre", "benign_ever", "attacks_detected"]
        comparisons = []
        for rep, det in scells:
            if rep.startswith("isgad"):
                comparisons += [("leads", "leads-cluster", rep, det), ("leads-eqref", "leads-cluster", rep, det)]
                if det != "leads-cluster":
                    comparisons += [("leads", det, rep, det), ("leads-eqref", det, rep, det)]
            elif det != "leads-cluster":
                comparisons += [(rep, "leads-cluster", rep, det)]
        comparisons = [c for c in comparisons if (c[0], c[1]) in scells and (c[2], c[3]) in scells]
        rows = []
        for ra, da, rb, db in comparisons:
            for sd in seeds:
                res = {m: paired(ra, da, rb, db, m, sd) for m in pmet}
                rec_s.setdefault("paired_per_seed", {})[f"{rb}|{db} vs {ra}|{da}|seed{sd}"] = res
                rows.append([f"{rb} x {db} vs {ra} x {da}", str(sd)]
                            + [_fd(res[m]["mean_diff"], METRIC[m][4]) + f" ({_wtl(res[m])})" for m in pmet])
        md.append(md_table(["comparison", "seed"] + [METRIC[m][1] for m in pmet], rows))
        md.append("\nSeed-averaged: per setting the mean over the 5 seeds, then paired over the 12 settings (B minus "
                  "A, W/T/L for B, p (n non-zero)):\n")
        rows = []
        for ra, da, rb, db in comparisons:
            for m in pmet + ["auc_prefix_mean", "fpr_growing"]:
                res = paired(ra, da, rb, db, m, values=(seed_avg(ra, da, m, seeds), seed_avg(rb, db, m, seeds)))
                rec_s.setdefault("paired_seed_averaged", {})[f"{rb}|{db} vs {ra}|{da}|{m}"] = res
                d = METRIC[m][4]
                rows.append([f"{rb} x {db} vs {ra} x {da}", METRIC[m][1], fmt(res["mean_a"], d),
                             fmt(res["mean_b"], d), _fd(res["mean_diff"], d), _wtl(res), _p(res)])
        md.append(md_table(["comparison", "metric", "A", "B", "mean B - A", "W/T/L (B)", "p (n non-zero)"], rows))
        report["seeds"] = rec_s
    # ---- ties
    tp = OUT / "ties9.json"
    if tp.exists():
        ties = json.loads(tp.read_text())
        n = len(ties)
        changed = {k: v["reported_metrics_changed"] for k, v in ties.items() if v["reported_metrics_changed"]}
        changed3 = {k: v["reported_metrics_changed_at_3_decimals"] for k, v in ties.items()
                    if v["reported_metrics_changed_at_3_decimals"]}
        nonrank = {k: v["differing_non_ranking_fields"] for k, v in ties.items() if v["differing_non_ranking_fields"]}
        maxd = {}
        for v in ties.values():
            for m, d in v["max_abs_diff_per_metric"].items():
                maxd[m] = max(maxd.get(m, 0.0), d)
        tie_tot = {}
        for v in ties.values():
            for ctxn, c in v["tie_counts"].items():
                t = tie_tot.setdefault(ctxn, {"rankings": 0, "raw_ties": 0, "rounded_ties": 0, "order_changed": 0})
                for k in t:
                    t[k] += c[k]
        report["ties"] = {"runs_checked": n, "runs_with_a_changed_reported_metric": changed,
                          "runs_with_a_change_at_3_decimals": changed3, "runs_with_non_ranking_changes": nonrank,
                          "max_abs_diff_per_metric": maxd, "tie_counts_total": tie_tot}
        md.extend(ties_md(report["ties"], ties))
    # ---- CPU
    try:
        report["cpu"] = cpu_table()
        md.extend(cpu_md(report["cpu"]))
    except Exception as exc:  # keep the tables even if a CPU source is missing
        report["cpu_error"] = f"{type(exc).__name__}: {exc}"
    gp = OUT / "gate_leads_reference.json"
    gate = json.loads(gp.read_text()) if gp.exists() else None
    if gate:
        report["gate"] = {"passed": gate["passed"], "num_runs": gate["num_runs"],
                          "differing_summary_fields": sum(r["differing_summary_fields"] for r in gate["runs"]),
                          "summary_fields_compared": sum(r["summary_fields"] for r in gate["runs"]),
                          "differing_decisions": sum(r["decisions"]["differing_decisions"] for r in gate["runs"]),
                          "decisions_compared": sum(r["decisions"]["decisions"] for r in gate["runs"]),
                          "differing_float32_scores": sum(r["decisions"]["differing_scores_float32"]
                                                          for r in gate["runs"]),
                          "max_abs_centroid_diff": max((r["original_model"] or {}).get("max_abs_centroid_diff") or 0
                                                       for r in gate["runs"]),
                          "max_abs_threshold_diff": max((r["original_model"] or {}).get("max_abs_threshold_diff") or 0
                                                        for r in gate["runs"]),
                          "same_original_clusters": all((r["original_model"] or {}).get("same_clusters")
                                                        for r in gate["runs"])}
        g = report["gate"]
        md = ["## Gate: the harness reproduces LEADS's own stage-wise runs\n",
              f"The 24 runs `leads` x `leads-cluster` / `leads-oof` (12 settings, seed 23, everything taken from the "
              f"vector files) against LEADS's own `leads run` directories of the same settings: "
              f"{'PASSED' if g['passed'] else 'FAILED'}. {g['differing_summary_fields']} differing summary.json "
              f"fields out of {g['summary_fields_compared']:,} compared (every leaf except timings and environment, "
              f"exact equality); {g['differing_decisions']:,} differing decisions out of "
              f"{g['decisions_compared']:,} (test graph x snapshot); {g['differing_float32_scores']} differing "
              f"float32 scores. The original models differ only in the last bits (LEADS clusters a batch embedding "
              f"of the complete training graphs, the vector files hold the streaming one): same clusters in all 24 "
              f"runs: {g['same_original_clusters']}, centroids within {g['max_abs_centroid_diff']:.2g}, thresholds "
              f"within {g['max_abs_threshold_diff']:.2g}. Report: `results/leads_protocol/head2head/"
              f"gate_leads_reference.json`.\n"] + md
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (RESULTS / "head2head.json").write_text(json.dumps(jsonable(report), indent=1, allow_nan=False))
    head = OUT / "head.md"
    verdict = OUT / "verdict.md"
    parts = []
    if head.exists():
        parts.append(head.read_text().rstrip() + "\n")
    if verdict.exists():
        parts.append(verdict.read_text().rstrip() + "\n")
    parts.append("\n".join(md) + "\n")
    (RESULTS / "HEAD2HEAD.md").write_text("\n".join(parts))
    print(f"wrote {OUT / 'tables.md'}, {RESULTS / 'head2head.json'}, {RESULTS / 'HEAD2HEAD.md'}")
    if RESULTS_TEMPLATE.exists():
        (RESULTS / "RESULTS.md").write_text(render_results(RESULTS_TEMPLATE.read_text(), report))
        print(f"wrote {RESULTS / 'RESULTS.md'}")
    return 0


def ties_md(t: Dict[str, Any], per_run: Dict[str, Any]) -> List[str]:
    import collections

    md = ["\n## Ties: AUC / AP on ranking scores rounded to 9 significant digits\n",
          f"Every run ({t['runs_checked']}: every harness run of the seed-23 grid, the controls and the seed runs, "
          "and LEADS's own 36 seed-23 reference runs) was re-evaluated with LEADS's `evaluate_run`, unchanged except "
          "that every AP / AUC (snapshots of the stream, prefix stages, static) is computed on the ranking scores "
          "rounded to 9 significant digits (`float(f\"{x:.9g}\")`, infinities kept). The mean prefix AUC (a metric "
          "derived here) is reported on the rounded scores; every metric of LEADS is reported as LEADS computes it, "
          "and the list below gives what the rounding would change.\n"]
    changed = t["runs_with_a_changed_reported_metric"]
    by_metric: Dict[str, List[float]] = collections.defaultdict(list)
    for v in changed.values():
        for m, (a, b) in v.items():
            if a is not None and b is not None:
                by_metric[m].append(abs(b - a))
    md.append(f"- runs where a reported number changes at all: {len(changed)} of {t['runs_checked']}"
              + ("; by metric: " + ", ".join(f"{m} {len(d)} runs (largest change {max(d):.2g})"
                                             for m, d in sorted(by_metric.items())) if by_metric else ""))
    ch3 = t["runs_with_a_change_at_3_decimals"]
    md.append(f"- at the 3 decimals shown: {len(ch3)} runs ("
              + (", ".join(sorted({m for v in ch3.values() for m in v})) or "-") + f"); non-ranking fields changed: "
              f"{len(t['runs_with_non_ranking_changes'])}")
    reps_changed = collections.Counter(k.split("/")[0] if k.startswith("ref:") else k.split("_")[0] for k in changed)
    md.append("- runs with a change, by representation: " + (", ".join(f"{r} {n}" for r, n in sorted(
        reps_changed.items())) or "none") + ". Rankings of the d_B / d_B+ cells change "
        + ("in " + str(sum(n for r, n in reps_changed.items() if r.startswith("isgad"))) + " runs"
           if any(r.startswith("isgad") for r in reps_changed) else "in no run") + ".")
    stages_hit = collections.Counter()
    for v in per_run.values():
        for d in v["differences"]:
            if d["abs_diff"] > 1e-12 and d["key"].startswith("prefix."):
                stages_hit[int(d["key"].split(".")[1])] += 1
    if stages_hit:
        md.append("- per-stage prefix values changed (first 30 differences of each run) at stages q = "
                  + ", ".join(map(str, sorted(stages_hit))) + "; the four reported prefix stages are 4871 / 9742 / "
                  "13777 / 19484. On LEADS's embedding, graphs whose vectors differ only by float noise (checked on "
                  "leads x leads-cluster ALL_tau75, stage 6889: vectors within 1.7e-16, ratio scores 0.15778959156905 "
                  "vs 0.15778959156902) are ordered by the raw ranking.")
    rows = []
    for ctxn, c in sorted(t["tie_counts_total"].items()):
        rows.append([ctxn, f"{c['rankings']:,}", f"{c['raw_ties']:,}", f"{c['rounded_ties']:,}",
                     f"{c['order_changed']:,}"])
    md.append("\n" + md_table(["ranking", "rankings with both classes", "with an attack/benign tie (raw)",
                               "with an attack/benign tie (rounded)", "where rounding created a new tie"], rows))
    other = {k: {m: ab for m, ab in v.items() if m != "auc_prefix_mean"} for k, v in changed.items()}
    other = {k: v for k, v in other.items() if v}
    if other:
        md.append("\nRuns whose LEADS metrics change (raw -> rounded):\n")
        for k, v in sorted(other.items()):
            md.append(f"- {k}: " + "; ".join(f"{m} {a!r} -> {b!r}" for m, (a, b) in v.items()))
    return md


def cpu_md(cpu: Dict[str, Any]) -> List[str]:
    md = ["\n## CPU cost\n",
          "States: CPU seconds to compute every state of every graph of the setting (training and test graphs, all "
          "stages) from the vector meta: LEADS = `leads-core prefixes --complete` (M = 25); ISGAD = process CPU time "
          "of `StreamGED.add_edges` summed over graphs (m = 10 prototypes, one model each for d_B and d_B+), "
          "prototype selection apart. Detection: `leads-core detect` stream time of LEADS's own runs (test edges "
          "only, single thread). Harness run: process CPU of one harness evaluation (stage models / ISGAD "
          "detector fit, stream replay, evaluation; it does not embed any edge). Shared machine (load 6-17).\n"]
    rows = []
    tot = {"edges": 0, "leads": 0.0, "dB": 0.0, "dBp": 0.0}
    for sn, r in cpu.items():
        tot["edges"] += r["edges_all_graphs"]
        tot["leads"] += r["leads_embedding_cpu_s"]
        tot["dB"] += r["isgad_dB_engine_cpu_s"]
        tot["dBp"] += r["isgad_dBplus_engine_cpu_s"]
        det = r["leads_detect"]
        rows.append([sn, f"{r['edges_all_graphs']:,}", f"{r['leads_embedding_cpu_s']:.1f}",
                     f"{r['isgad_dB_engine_cpu_s']:,.0f}", f"{r['isgad_dBplus_engine_cpu_s']:,.0f}",
                     f"{r['leads_embedding_edges_per_cpu_s'] / 1e6:.2f} M",
                     f"{r['isgad_dB_edges_per_cpu_s'] / 1e3:.1f} k", f"{r['isgad_dBplus_edges_per_cpu_s'] / 1e3:.1f} k",
                     f"{r['isgad_dB_engine_cpu_s'] / r['leads_embedding_cpu_s']:.0f}x",
                     " / ".join(f"{det[d]['stream_seconds']:.1f}" for d in ("original", "stagewise", "stagewise_oof")
                                if d in det)])
    md.append(md_table(["setting", "edges (all graphs)", "LEADS states CPU s", "d_B CPU s", "d_B+ CPU s",
                        "LEADS edges/CPU s", "d_B edges/CPU s", "d_B+ edges/CPU s", "d_B / LEADS CPU",
                        "LEADS detect stream s (orig. / stage-wise / OOF)"], rows))
    md.append(f"\nTotal over the 12 settings: LEADS states {tot['leads']:,.0f} CPU s, d_B {tot['dB']:,.0f} CPU s, "
              f"d_B+ {tot['dBp']:,.0f} CPU s ({tot['edges']:,} edges per representation). ISGAD's prototype "
              "selection (d_B between complete training graphs, POT) adds 677 CPU s once for all settings.")
    rows = []
    for rep in REPS:
        for det in DETECTORS:
            v = [cpu[sn]["harness_run_cpu_s"].get(f"{rep}|{det}") for sn in cpu]
            a = _agg(v)
            rows.append([REP_LABEL[rep], DET_LABEL[det], fmt(a["mean"], 1), fmt(min(x for x in v if x is not None), 1),
                         fmt(max(x for x in v if x is not None), 1)])
    md.append("\nHarness run (detector fit + stream replay + LEADS evaluation), process CPU s per setting:\n")
    md.append(md_table(["representation", "detector", "mean", "min", "max"], rows))
    return md


# ------------------------------------------------------------------------------------------------------ main --
def main() -> int:
    _threads_one()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    ap.add_argument("--leads-runs", default=str(DEFAULT_LEADS_RUNS), help="LEADS's own run directories")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("concat").set_defaults(func=cmd_concat)
    sub.add_parser("controls").set_defaults(func=cmd_controls)
    g = sub.add_parser("grid")
    g.add_argument("--workers", type=int, default=12)
    g.add_argument("--reps", nargs="+", choices=ALL_REPS)
    g.add_argument("--detectors", nargs="+", choices=DETECTORS)
    g.add_argument("--settings", nargs="+")
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_grid)
    sub.add_parser("gate").set_defaults(func=cmd_gate)
    s = sub.add_parser("seeds")
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--best", help="rep:detector of the ISGAD-detector cell (default: best mean AUC along the stream)")
    s.add_argument("--extra", nargs="+", help="further rep:detector cells")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_seeds)
    t = sub.add_parser("ties")
    t.add_argument("--workers", type=int, default=12)
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=cmd_ties)
    sub.add_parser("tables").set_defaults(func=cmd_tables)
    a = ap.parse_args()
    Path(a.runs_dir).mkdir(parents=True, exist_ok=True)
    (SCRATCH / "evaluate").mkdir(parents=True, exist_ok=True)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
