"""Revision measurements of the engine paper: timings at low load with interleaved repetitions, the generic
re-optimisation baselines with the Jonker-Volgenant early exit, the relaxation MLB along complete streams, lazy
certified recomputation re-timed in the same process as the engine, the optimality certificate after every edge,
a bound on the number of stages, and the throughput over every StreamSpot graph.

Same 14 StreamSpot graphs and prototype banks (m = 5, 10, 20) as results/leads_protocol/COST.md (read from its work
directory, results/leads_protocol/work/cost). Every engine run streams every edge with the time-stamp counter read
around the edge and records the m values after every edge outside the timed region; the values are compared with
those of the default engine of the same bound and m at every edge, and the certificate (I1)-(I4) is checked at the
end of the run.

Phases:

* ``timing`` (one fresh process per graph, ``--workers`` in parallel, largest graphs first): interleaved
  repetitions (the order of the runs is rotated between repetitions) of
  - d_B and d_B+, m = 10: ``default`` (16 initial slots, doubling), ``prealloc`` (1,024 preallocated slots), one rule
    off (``no_delta_rows``, ``no_saturated``, ``no_inplace``, ``no_early_stop``), ``ged_off`` (the three GED-specific
    rules off, the Jonker-Volgenant early exit on: generic successive-shortest-path re-optimisation as a
    LAPJV-style code would do it) and ``all_off`` (textbook stage, no early exit); 3 repetitions for d_B, 2 for d_B+;
  - d_B and d_B+, m = 5 and 20: ``default`` and ``prealloc``, 3 repetitions;
  - lazy certified recomputation (scripts/usecase_monitoring.py, same thresholds): d_B with fixed and trajectory
    thresholds, d_B+ with fixed thresholds, 5 quantiles, every run with at most --max-solves planned solves,
    2 repetitions;
  - the relaxations along the stream (isgad.bounds), MLB alone and all five, 3 repetitions.
  Also: the per-edge values of MLB and of the maximum of the five relaxations (for the ``report`` phase), and the
  stage-count bound of the paper (stages <= sum over vertices of 1 + min(moves on a side, h_max + sum_l l_max(l))).
* ``certificate``: default engine, d_B and d_B+, m = 5, the certificate (I1)-(I4) of every prototype after every edge.
* ``checkpoints``: recomputation from scratch at the checkpoints of scripts/usecase_monitoring.py (stage grid, every
  100 / 1,000 / 10,000 edges; cost rows cached), re-timed under the conditions of the timing phase.
* ``allgraphs``: default engine, d_B, m = 10, every StreamSpot graph that is not one of the 10 prototypes (whole
  graph timed with add_edges; one process per worker, graphs dealt round-robin by size).
* ``report``: results/algo/revision.json and results/algo/REVISION.md.

    PYTHONPATH=src python scripts/bench_revision.py --phases timing --workers 4
    PYTHONPATH=src python scripts/bench_revision.py --phases certificate,allgraphs --workers 4
    PYTHONPATH=src python scripts/bench_revision.py --phases report

Per-task outputs, per-edge times (float32 microseconds) and values are in results/algo/work/revision (not
versioned).
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_baselines as bb  # noqa: E402

OUT_DIR = ROOT / "results/algo"
USECASE_WORK = ROOT / "results/algo/work/usecase"
SEED = 0
VARIANTS = {
    "default": {},
    "prealloc": {"class_capacity": 1024},
    "no_delta_rows": {"delta_rows": False},
    "no_saturated": {"saturated": False},
    "no_inplace": {"inplace": False},
    "no_early_stop": {"early_stop": False},
    "ged_off": {"delta_rows": False, "saturated": False, "inplace": False},
    "all_off": {"delta_rows": False, "saturated": False, "inplace": False, "early_stop": False},
}
SAVE_TICKS = {("dB", 10, "default"), ("dB", 10, "prealloc"), ("dB", 10, "ged_off"), ("dB", 10, "all_off"),
              ("dBplus", 10, "default"), ("dBplus", 10, "prealloc"), ("dB", 5, "default"), ("dB", 20, "default"),
              ("dBplus", 5, "default"), ("dBplus", 20, "default"), ("dB", 5, "prealloc"), ("dB", 20, "prealloc"),
              ("dBplus", 5, "prealloc"), ("dBplus", 20, "prealloc")}
PCTS = (50, 90, 99, 99.9)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_banks() -> Dict[int, object]:
    return {m: bb.load_bank(bb.COST_WORK / f"bank_m{m}.npz") for m in (5, 10, 20)}


def edge_stats(us: np.ndarray) -> dict:
    """Distribution of per-edge times (microseconds)."""
    s = np.sort(us)
    tot = float(s.sum())
    top = s[int(np.floor(0.99 * s.size)):]
    out = {"mean": float(s.mean()), "max": float(s[-1]), "le_100us": float(np.mean(s <= 100.0)),
           "le_1ms": float(np.mean(s <= 1000.0)), "top1pct_time_share": float(top.sum() / tot) if tot else 0.0}
    for p in PCTS:
        out[f"p{p}"] = float(np.percentile(s, p))
    return out


# ------------------------------------------------------------------------------- numba helpers ---
@njit
def _check_every_edge(e, src, st, dst, dt, et, worst):
    """Engine e over the edges; worst[k] = largest violation of (I1)-(I4) over the prototypes after edge k."""
    for k in range(src.size):
        e.add_edge(src[k], st[k], dst[k], dt[k], et[k])
        w = 0
        for j in range(e.m):
            a, b, c, d = e.check(j)
            if a > w:
                w = a
            if b > w:
                w = b
            if c > w:
                w = c
            if d > w:
                w = d
        worst[k] = w


def stage_bound(edges, bank, onesided: bool) -> dict:
    """Bound of the paper on the number of stages for every prototype: a stage runs only at an insertion or at a
    move whose row is not saturated, and a vertex makes at most h_max + sum_l l_max(l) non-saturated moves per side
    (h_max = 0 for d_B+). Returns the bound summed over the prototypes, the number of events and per-prototype
    bounds."""
    src, _, dst, _, _ = edges
    n = src.size
    seq = np.empty(2 * n, dtype=np.int64)
    seq[0::2] = src
    seq[1::2] = dst
    ids, first, inv = np.unique(seq, return_index=True, return_inverse=True)
    inv = inv.ravel()
    nv = ids.size
    loop = src == dst
    # moves per side: every incidence except the one of the insertion event (a self-loop on a new vertex inserts
    # both incidences at once; a self-loop on an existing vertex is one out-move and one in-move)
    out_inc = np.bincount(inv[0::2], minlength=nv)
    in_inc = np.bincount(inv[1::2], minlength=nv)
    first_edge = first // 2
    first_is_src = first % 2 == 0
    first_loop = loop[first_edge]
    out_moves = out_inc - (first_is_src | first_loop).astype(np.int64)
    in_moves = in_inc - ((~first_is_src) | first_loop).astype(np.int64)
    events = nv + int(out_moves.sum() + in_moves.sum())
    per = []
    for j in range(bank.m):
        a, b = int(bank.offsets[j]), int(bank.offsets[j + 1])
        cin = bank.cin[a:b].astype(np.int64)
        cout = bank.cout[a:b].astype(np.int64)
        if b > a:
            s_in = int(cin.max(axis=0).sum()) + (0 if onesided else int(cin.sum(axis=1).max()))
            s_out = int(cout.max(axis=0).sum()) + (0 if onesided else int(cout.sum(axis=1).max()))
        else:
            s_in = s_out = 0
        per.append(int(nv + np.minimum(out_moves, s_out).sum() + np.minimum(in_moves, s_in).sum()))
    return {"vertices": int(nv), "events": int(events), "bound_sum": int(sum(per)), "bound_per_prototype": per,
            "events_times_m": int(events * bank.m)}


# ----------------------------------------------------------------------------------- task: timing ---
def task_timing(t: dict) -> dict:
    import ot  # noqa: F401  (imported before timing)

    import usecase_monitoring as um
    from isgad.bounds import BOUNDS, _bank_arrays, _run_stream
    from isgad.engine import StreamGED

    work = Path(t["work"])
    gid = t["gid"]
    reps_db, reps_dbp, reps_m, reps_lazy, reps_relax = t["reps"]
    banks = load_banks()
    edges, _ = bb.load_graph(gid)
    if t.get("max_edges"):
        edges = tuple(x[: t["max_edges"]] for x in edges)
    n = edges[0].size
    _, _, overhead, now, timed_caps = bb.numba_timer()
    # compile (the switches are runtime flags; one compilation of the engine class per process)
    for m, bank in banks.items():
        for os_ in (False, True):
            StreamGED(bank, seed=SEED, onesided=os_).add_edges(*(x[:300] for x in edges))
    timed_caps(StreamGED(banks[10], seed=SEED)._e, *(x[:300] for x in edges), np.zeros(300, np.uint64),
               np.zeros((300, 10), np.int32), np.zeros(300, np.int64))
    T = int(max(banks[10].L, edges[1].max() + 1, edges[3].max() + 1, banks[10].vtype.max() + 1))
    ba = _bank_arrays(banks[10], T)
    _run_stream(tuple(x[:300] for x in edges), np.array([300]), banks[10].L, ba)
    _run_stream(tuple(x[:300] for x in edges), np.array([300]), banks[10].L, ba, ("MLB",))
    for model in ("dB", "dBplus"):  # compiles the kernels of the lazy strategy
        pcs, caches = um._solver(banks[10], model)
        h = bb.new_hist(banks[10].L)
        h.add_edges(*edges, 0, 300)
        sl = h.live()
        for pc, rc in zip(pcs, caches):
            bb.solve_class(h, sl, pc, rc.get(h, sl))
    ov = np.zeros(200_000, np.uint64)
    overhead(ov)
    overhead(ov)
    tpn = bb.tsc_per_ns(now)
    out = {"gid": gid, "edges": int(n), "tsc_per_ns": tpn, "tsc_overhead_ticks": float(np.median(ov)),
           "loadavg_before": bb.loadavg(), "engine_runs": [], "lazy_runs": [], "relax_runs": []}
    (work / "ticks").mkdir(parents=True, exist_ok=True)
    (work / "values").mkdir(parents=True, exist_ok=True)

    configs = []
    for v in VARIANTS:
        configs.append(("dB", 10, v, reps_db))
        configs.append(("dBplus", 10, v, reps_dbp))
    for m in (5, 20):
        for v in ("default", "prealloc"):
            configs.append(("dB", m, v, reps_m))
            configs.append(("dBplus", m, v, reps_m))
    ref: Dict[tuple, np.ndarray] = {}

    def engine_run(model, m, v, rep):
        kw = dict(VARIANTS[v])
        bank = banks[m]
        eng = StreamGED(bank, seed=SEED, onesided=(model == "dBplus"), **kw)
        ticks = np.zeros(n, np.uint64)
        vals = np.zeros((n, m), np.int32)
        caps = np.zeros(n, np.int64)
        la = bb.loadavg()
        c0, t0 = time.process_time(), time.perf_counter()
        timed_caps(eng._e, *edges, ticks, vals, caps)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        key = (model, m)
        if key not in ref:
            if v != "default":
                raise RuntimeError("the first run of a bound and m must be the default engine")
            ref[key] = vals
            same = True
            if m == 10 and rep == 0:
                np.save(work / "values" / f"g{gid}_{model}.npy", vals)
        else:
            same = bool(np.array_equal(vals, ref[key]))
        us = ticks.astype(np.float64) / tpn / 1000.0
        cap0 = VARIANTS[v].get("class_capacity", 16)
        grow = np.flatnonzero(np.diff(np.concatenate([[cap0], caps])) != 0)
        r = {"model": model, "m": m, "variant": v, "rep": rep, "seconds": wall, "cpu_seconds": cpu,
             "us_per_edge": wall / n * 1e6, "edges_per_second": n / wall, "loadavg_1min_before": la[0],
             "loadavg_1min_after": bb.loadavg()[0], "same_values_every_edge": same,
             "certificate_max_violation": int(np.abs(eng.check()).max()), "stats": eng.stats(),
             "memory": eng.memory(), "per_edge": edge_stats(us),
             "doublings": {"edges": grow.tolist(), "slots_after": caps[grow].tolist(),
                           "us": us[grow].tolist()}}
        if grow.size:
            mask = np.ones(n, dtype=bool)
            mask[grow] = False
            r["max_us_without_doublings"] = float(us[mask].max())
        if rep == 0 and (model, m, v) in SAVE_TICKS:
            np.save(work / "ticks" / f"g{gid}_{model}_m{m}_{v}.npy", us.astype(np.float32))
        if rep == 0 and v == "default" and m == 10:
            r["stage_bound"] = stage_bound(edges, bank, model == "dBplus")
        out["engine_runs"].append(r)
        log(f"[timing] g{gid} {model} m={m} {v} rep {rep}: {wall / n * 1e6:.2f} us/edge, same {same} "
            f"(load {la[0]:.2f})")
        del eng, ticks, vals, caps
        gc.collect()

    # thresholds and certificate for the lazy strategy (same as scripts/usecase_monitoring.py)
    th = json.loads((USECASE_WORK / "thresholds.json").read_text())
    Ccum = um.certificate_cumsum(edges).astype(np.float64)

    def lazy_run(model, regime, qi, rep):
        onesided = model == "dBplus"
        bank = banks[10]
        V = np.vstack([um.initial_values(bank, model)[None, :], ref[(model, 10)].astype(np.int64)])
        v_init = um.initial_values(bank, model).astype(np.float64)
        thr = [um.threshold_of(th, regime, model, qi, j, n) for j in range(10)]
        sim = [um.lazy_schedule(V[:, j], Ccum, thr[j], onesided) for j in range(10)]
        planned = int(sum(x.size for x in sim))
        run = {"model": model, "regime": regime, "q": um.QS[qi], "rep": rep, "planned_solves": planned}
        if planned > t["max_solves"]:
            run["executed"] = False
            out["lazy_runs"].append(run)
            return
        pcs, caches = um._solver(bank, model)
        h = bb.new_hist(bank.L)
        la = bb.loadavg()
        hist_s, solve_s = 0.0, 0.0
        v0 = v_init.copy()
        sched: List[List[int]] = [[] for _ in range(10)]
        same_vals = True
        nt = np.array([um.next_failure(Ccum, thr[j], 0, v0[j], 0, onesided, n) for j in range(10)], dtype=np.int64)
        prev = 0
        wall0 = time.perf_counter()
        while True:
            tn = int(nt.min())
            if tn > n:
                break
            a0 = time.perf_counter()
            h.add_edges(*edges, prev, tn)
            a1 = time.perf_counter()
            hist_s += a1 - a0
            prev = tn
            sl = h.live()
            for j in np.flatnonzero(nt == tn):
                val = bb.solve_class(h, sl, pcs[j], caches[j].get(h, sl))
                same_vals &= bool(val == V[tn, j])
                v0[j] = val
                sched[j].append(tn)
                nt[j] = um.next_failure(Ccum, thr[j], tn, float(val), tn, onesided, n)
            solve_s += time.perf_counter() - a1
        a0 = time.perf_counter()
        h.add_edges(*edges, prev, n)
        hist_s += time.perf_counter() - a0
        wall = time.perf_counter() - wall0
        run.update({"executed": True, "seconds": wall, "histogram_seconds": hist_s, "solve_seconds": solve_s,
                    "solves": int(sum(len(x) for x in sched)),
                    "same_schedule_as_simulated": bool(all(np.array_equal(np.asarray(sched[j], np.int64), sim[j])
                                                           for j in range(10))),
                    "same_values_as_engine": bool(same_vals), "loadavg_1min_before": la[0],
                    "loadavg_1min_after": bb.loadavg()[0]})
        out["lazy_runs"].append(run)
        log(f"[timing] g{gid} lazy {model} {regime} q={um.QS[qi]} rep {rep}: {run['solves']} solves, {wall:.2f} s")

    def relax_run(which, rep):
        bounds = ("MLB",) if which == "MLB" else BOUNDS
        la = bb.loadavg()
        t0 = time.perf_counter()
        _run_stream(edges, np.array([n], dtype=np.int64), banks[10].L, ba, bounds)
        wall = time.perf_counter() - t0
        out["relax_runs"].append({"bounds": which, "rep": rep, "seconds": wall, "us_per_edge": wall / n * 1e6,
                                  "loadavg_1min_before": la[0]})

    # d_B+ with trajectory thresholds needs more than --max-solves solves on 60 of the 70 (graph, quantile) cases
    # (results/algo/USECASE.md); it is not re-timed here
    lazy_list = [(model, regime, qi) for model, regime in (("dB", "final"), ("dB", "stage"), ("dBplus", "final"))
                 for qi in range(len(um.QS))]
    rmax = max(reps_db, reps_dbp, reps_m, reps_lazy, reps_relax)
    for rep in range(rmax):
        # the default runs first in repetition 0 (they are the references); afterwards the order is rotated
        order = list(configs)
        if rep > 0:
            k = (rep * 7) % len(order)
            order = order[k:] + order[:k]
        else:
            order.sort(key=lambda c: c[2] != "default")
        for model, m, v, reps in order:
            if rep < reps:
                engine_run(model, m, v, rep)
        if rep < reps_lazy:
            for model, regime, qi in (lazy_list if rep % 2 == 0 else lazy_list[::-1]):
                lazy_run(model, regime, qi, rep)
        if rep < reps_relax:
            relax_run("MLB", rep)
            relax_run("all5", rep)

    # per-edge values of the relaxations against the m = 10 prototypes (for the report phase)
    rec = np.arange(1, n + 1, dtype=np.int64)
    rv, _ = _run_stream(edges, rec, banks[10].L, ba)  # (n, 5, m) half units
    np.save(work / "values" / f"g{gid}_MLB.npy", rv[:, BOUNDS.index("MLB"), :].astype(np.int32))
    np.save(work / "values" / f"g{gid}_maxrelax.npy", rv.max(axis=1).astype(np.int32))
    d2 = ref[("dB", 10)]
    out["relax_le_2dB_every_edge"] = bool(np.all(rv <= d2[:, None, :]))
    out["loadavg_after"] = bb.loadavg()
    return out


# ------------------------------------------------------------------------------ task: certificate ---
def task_certificate(t: dict) -> dict:
    from isgad.engine import StreamGED

    gid, model = t["gid"], t["model"]
    bank = bb.load_bank(bb.COST_WORK / f"bank_m{t['m']}.npz")
    edges, _ = bb.load_graph(gid)
    if t.get("max_edges"):
        edges = tuple(x[: t["max_edges"]] for x in edges)
    n = edges[0].size
    w = np.zeros(300, np.int64)
    _check_every_edge(StreamGED(bank, seed=SEED, onesided=model == "dBplus")._e, *(x[:300] for x in edges), w)
    eng = StreamGED(bank, seed=SEED, onesided=model == "dBplus")
    worst = np.zeros(n, np.int64)
    t0 = time.perf_counter()
    _check_every_edge(eng._e, *edges, worst)
    wall = time.perf_counter() - t0
    ref = None
    vpath = Path(t["work"]) / "values" / f"g{gid}_{model}.npy"
    if t["m"] == 10 and vpath.exists():
        ref = bool(np.array_equal(eng.values_half(), np.load(vpath)[-1]))
    log(f"[certificate] g{gid} {model}: {n} edges, max violation {int(worst.max())}, {wall:.0f} s")
    return {"gid": gid, "model": model, "m": t["m"], "edges": int(n), "checks": int(n * bank.m),
            "max_violation": int(worst.max()), "seconds": wall, "final_equal_to_timing_run": ref}


# -------------------------------------------------------------------------------- task: allgraphs ---
def task_allgraphs(t: dict) -> dict:
    from isgad.data import load_edges
    from isgad.engine import StreamGED

    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    es = load_edges(ROOT / "data/streamspot-dataset-001.tsv", ROOT / "data/cache")
    if es.L != bank.L:
        raise RuntimeError("vocabulary of the bank and of the data differ")
    e0 = es.edges(int(t["gids"][0]), 300)
    StreamGED(bank, seed=SEED).add_edges(*e0)
    rows = []
    for g in t["gids"]:
        e = tuple(np.ascontiguousarray(x, dtype=np.int64) for x in es.edges(int(g)))
        if t.get("max_edges"):
            e = tuple(x[: t["max_edges"]] for x in e)
        eng = StreamGED(bank, seed=SEED)
        la = bb.loadavg()
        t0 = time.perf_counter()
        eng.add_edges(*e)
        wall = time.perf_counter() - t0
        st = eng.stats()
        rows.append({"gid": int(g), "edges": int(e[0].size), "vertices": int(eng.num_vertices), "seconds": wall,
                     "loadavg_1min_before": la[0], "stages": int(st["stages"]),
                     "insertions": int(st["insertions"]), "moves": int(st["moves"]),
                     "saturated": int(st["saturated"]), "admissible": int(st["admissible"]),
                     "pops": int(st["pops"]), "reached_rows": int(st["reached_rows"]),
                     "live_classes": int(st["live_classes"]),
                     "certificate_max_violation": int(np.abs(eng.check()).max())})
        del eng
    log(f"[allgraphs] worker {t['worker']}: {len(rows)} graphs")
    return {"worker": t["worker"], "rows": rows, "loadavg_after": bb.loadavg()}


def task_checkpoints(t: dict) -> dict:
    """Recomputation from scratch (class histogram kept up to date, cost rows cached, POT) at the checkpoints of
    scripts/usecase_monitoring.py (stage grid, every 100 / 1,000 / 10,000 edges), re-timed at the load of the
    timing phase; also the solve-time model of the lazy and hybrid estimates."""
    import usecase_monitoring as um

    return um.task_checkpoints(t)


TASKS = {"timing": task_timing, "certificate": task_certificate, "allgraphs": task_allgraphs,
         "checkpoints": task_checkpoints}


def run_task(python: str, name: str, t: dict, out: Path) -> dict:
    """Runs a task in a fresh process; skipped if its output exists."""
    if out.exists():
        return json.loads(out.read_text())
    tmp = out.with_suffix(".tmp")
    logf = out.with_suffix(".log")
    cmd = [python, str(Path(__file__).resolve()), "--task", name, "--task-json", json.dumps(t), "--task-out",
           str(tmp)]
    with open(logf, "w") as fh:
        subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT, env=bb.task_env())
    tmp.rename(out)
    return json.loads(out.read_text())


def run_pool(python: str, name: str, tasks: List[tuple], workers: int) -> None:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, python, name, t, out) for t, out in tasks]
        for f in futs:
            f.result()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default=str(OUT_DIR / "work" / "revision"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--phases", default="timing")
    ap.add_argument("--reps", default="3,2,3,2,3", help="repetitions: d_B m=10, d_B+ m=10, m=5/20, lazy, relax")
    ap.add_argument("--max-solves", type=int, default=45000)
    ap.add_argument("--max-edges", type=int, default=0, help="truncate every graph (smoke test)")
    ap.add_argument("--gids", default="", help="restrict to these graphs (comma separated)")
    ap.add_argument("--task")
    ap.add_argument("--task-json")
    ap.add_argument("--task-out")
    a = ap.parse_args()
    if a.task:
        res = TASKS[a.task](json.loads(a.task_json))
        Path(a.task_out).write_text(json.dumps(res, indent=1))
        return
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    graphs = bb.setup_graphs()
    if a.gids:
        keep = {int(x) for x in a.gids.split(",")}
        graphs = [g for g in graphs if g["gid"] in keep]
    graphs = sorted(graphs, key=lambda g: -g["edges"])
    reps = [int(x) for x in a.reps.split(",")]
    phases = a.phases.split(",")
    if "timing" in phases:
        d = work / "timing"
        d.mkdir(exist_ok=True)
        tasks = [({"gid": g["gid"], "work": str(work), "reps": reps, "max_solves": a.max_solves,
                   "max_edges": a.max_edges}, d / f"g{g['gid']}.json") for g in graphs]
        log(f"timing: {len(tasks)} graphs, {a.workers} workers, load {bb.loadavg()}")
        run_pool(a.python, "timing", tasks, a.workers)
    if "checkpoints" in phases:
        d = work / "checkpoints"
        d.mkdir(exist_ok=True)
        tasks = [({"gid": g["gid"]}, d / f"g{g['gid']}.json") for g in graphs]
        log(f"checkpoints: {len(tasks)} graphs, {a.workers} workers, load {bb.loadavg()}")
        run_pool(a.python, "checkpoints", tasks, a.workers)
    if "certificate" in phases or "allgraphs" in phases:
        tasks_c, tasks_a = [], []
        if "certificate" in phases:
            d = work / "certificate"
            d.mkdir(exist_ok=True)
            tasks_c = [({"gid": g["gid"], "model": mo, "m": 5, "work": str(work), "max_edges": a.max_edges},
                        d / f"g{g['gid']}_{mo}.json") for g in graphs for mo in ("dB", "dBplus")]
        if "allgraphs" in phases:
            from isgad.data import load_edges

            d = work / "allgraphs"
            d.mkdir(exist_ok=True)
            es = load_edges(ROOT / "data/streamspot-dataset-001.tsv", ROOT / "data/cache")
            z = np.load(bb.COST_WORK / "bank_m10.npz")
            protos = set(json.loads((bb.COST_WORK / "setup.json").read_text())["prototypes"]["10"])
            del z
            gids = sorted((int(g) for g in es.gids if int(g) not in protos), key=lambda g: -es.num_edges(g))
            nw = a.workers
            tasks_a = [({"gids": gids[w::nw], "worker": w, "max_edges": a.max_edges}, d / f"w{w}.json")
                       for w in range(nw)]
            del es
        log(f"certificate: {len(tasks_c)} tasks; allgraphs: {len(tasks_a)} workers; load {bb.loadavg()}")
        with ThreadPoolExecutor(max_workers=2) as ex:
            fs = []
            if tasks_c:
                fs.append(ex.submit(run_pool, a.python, "certificate", tasks_c, a.workers))
            if tasks_a:
                fs.append(ex.submit(run_pool, a.python, "allgraphs", tasks_a, a.workers))
            for f in fs:
                f.result()
    if "report" in phases:
        import revision_report

        revision_report.report(work)


if __name__ == "__main__":
    main()
