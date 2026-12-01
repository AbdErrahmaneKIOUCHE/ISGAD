"""Use case of the per-edge values: continuous threshold (range) monitoring and nearest-prototype tracking on
growing StreamSpot graphs, and lazy certified recomputation as a strong baseline.

Inputs: the per-edge values d_B(G_t, P_j) and d_B+(G_t, P_j) (half units, m = 10 prototypes, every edge t) recorded
by scripts/bench_baselines.py (phase ``engine``) for the 14 graphs of results/leads_protocol/COST.md, and the
final values of the benign training graphs of the setting ALL / tau = 75 % (results/leads_protocol/vectors/
isgad-raw/ALL_tau75.npz; the prototypes themselves are left out), whose per-prototype quantiles q in QS give the
thresholds tau_j(q).

Monitoring task. For every graph, prototype j and threshold tau: report every edge t at which the predicate
d(G_t, P_j) > tau changes (a *crossing*), with t = 0 the empty graph (d_B(empty, P) = |V_P| + |E_P|,
d_B+(empty, P) = 0). d_B+ is monotone along the stream (Proposition 5), so it crosses at most once and the first
crossing is final; d_B can cross several times.

Strategies, all exact at the edges where they compute a value:

* ``incremental``: the engine (every value after every edge); its cost is the engine's time for the graph.
* ``lazy``: certified lazy recomputation. Proposition 1(v) gives |d_B(G', P) - d_B(G, P)| <= GED(G, G'), and for
  a growing graph GED(G_s, G_t) = (|E_t| - |E_s|) + (|V_t| - |V_s|) (one edge plus its new end vertices per edge:
  at most 1, 2 or 3 per edge, as in docs/method.md Section 3); for d_B+ Proposition 5(iii, v) gives
  0 <= d_B+(G_t) - d_B+(G_s) <= the same quantity. After an exact value V0 at edge s, the predicate is certified
  at every later edge t while the accumulated bound L(s, t) cannot reach the threshold (d_B: L < V0 - tau if
  V0 > tau, L <= tau - V0 otherwise; d_B+: V0 + L <= tau, and nothing is left to do once V0 > tau); at the first
  edge where it cannot be excluded, the value is recomputed from scratch (class histogram kept up to date,
  ``bench_baselines.BranchHist``; cost rows cached per live class, ``RowCache``; POT network simplex) for that
  prototype only. Every edge is then decided exactly (certified or computed), so the reported crossing edges must
  equal the exact ones (checked).
* ``checkpoint``: recompute (same solver) only at checkpoints: LEADS's stage grid round(2^(i/4)) (then the last
  edge), or every k edges (k = 100, 1000, 10000; then the last edge). A crossing between two checkpoints is seen
  at the next checkpoint (delay in edges) if the predicate differs there, and missed otherwise (a transient
  excursion: an even number of crossings between two checkpoints).

Nearest-prototype tracking: argmin_j d_B(G_t, P_j) (raw, ties to the smallest j) and argmin_j of the normalised
d_B / (|V_G| + |E_G| + |V_P| + |E_P|) of the detector features, after every edge: how often it changes, and how many
of the edges a checkpoint strategy reports a stale nearest prototype.

    PYTHONPATH=src python scripts/usecase_monitoring.py --workers 4

Outputs: results/algo/usecase.json, results/algo/USECASE.md, paper/figures/usecase_*.pdf; per-task files in
results/algo/work/usecase (not versioned).
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_baselines as bb  # noqa: E402

BASE_WORK = ROOT / "results/algo/work/baselines"
VECTORS = ROOT / "results/leads_protocol/vectors/isgad-raw/ALL_tau75.npz"
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
EVERY_K = (100, 1000, 10000)
MODELS = ("dB", "dBplus")
M = bb.M


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------ inputs ---
def new_vertices(edges) -> np.ndarray:
    """Number of end vertices of every edge that are new (0, 1 or 2; a self-loop on a new vertex counts 1)."""
    src, _, dst, _, _ = edges
    seq = np.empty(2 * src.size, dtype=np.int64)
    seq[0::2] = src
    seq[1::2] = dst
    _, first = np.unique(seq, return_index=True)
    f = np.zeros(seq.size, dtype=np.int64)
    f[first] = 1
    return f[0::2] + f[1::2]


def certificate_cumsum(edges) -> np.ndarray:
    """C[t] = 2 GED(G_0, G_t) = 2 (t + |V_t|) in half units, C[0] = 0 (GED between nested prefixes)."""
    nv = new_vertices(edges)
    return np.concatenate([[0], np.cumsum(2 * (1 + nv))]).astype(np.int64)


def vertex_counts(edges) -> np.ndarray:
    return np.cumsum(new_vertices(edges)).astype(np.int64)  # |V_t| for t = 1..n


def thresholds(bank) -> dict:
    """Thresholds in half units, from the benign training graphs of ALL / tau = 75 % (prototypes excluded):

    * ``final``: tau_j(q) = q-quantile of the final d_B (d_B+) of the training graphs to P_j (one threshold for
      the whole stream);
    * ``stage``: tau_j(q, s) = q-quantile of d_B (d_B+) to P_j of the training graphs after min(s, |E|) edges, for
      every stage s of the grid (the reference states of the stage-conditional detector, docs/method.md Section
      10); at edge t the threshold of the largest stage s <= t applies (stage 1 at t = 0)."""
    z = np.load(VECTORS)
    protos = set(int(g) for g in z["prototype_gids"])
    train = [int(g) for g in z["train_gids"] if int(g) not in protos]
    idx = np.searchsorted(z["gids"], train)
    last = z["ptr"][idx + 1] - 1
    if not np.array_equal(z["q"][last], z["lengths"][idx]):
        raise RuntimeError("the last state of a training graph is not the complete graph")
    grid = bb.stage_grid(int(z["lengths"].max()) + 1)[:-1]  # every stage up to the longest graph
    out = {"train_graphs": len(train), "quantiles": list(QS), "prototype_gids": [int(g) for g in z["prototype_gids"]],
           "grid": grid.tolist(), "final": {}, "stage": {}}
    for model, cols in (("dB", slice(2, 12)), ("dBplus", slice(12, 22))):
        X = np.rint(2 * z["X"][:, cols]).astype(np.int64)  # half units
        F = X[last]
        # inverted_cdf: every threshold is an observed value (an integer in half units), so that the predicate
        # d > tau is evaluated exactly in every strategy (no floating-point ties with interpolated quantiles)
        out["final"][model] = [[float(np.quantile(F[:, j], q, method="inverted_cdf")) for j in range(M)] for q in QS]
        # state of every training graph at every stage (min(stage, |E|) edges)
        S = np.empty((grid.size, len(train), M), dtype=np.int64)
        for k, g in enumerate(idx):
            qg = z["q"][z["ptr"][g]:z["ptr"][g + 1]]
            rows = z["ptr"][g] + np.searchsorted(qg, np.minimum(grid, z["lengths"][g]))
            S[:, k, :] = X[rows]
        out["stage"][model] = [np.quantile(S, q, axis=1, method="inverted_cdf").T.tolist() for q in QS]  # [q][j][s]
    return out


class Threshold:
    """Step function t -> tau(t) in half units: value ``vals[k]`` on [bps[k], bps[k + 1]) (bps[0] = 0)."""

    def __init__(self, bps, vals):
        self.bps = np.asarray(bps, dtype=np.int64)
        self.vals = np.asarray(vals, dtype=np.float64)

    def array(self, n: int) -> np.ndarray:
        """tau(t) for t = 0..n."""
        k = np.searchsorted(self.bps, np.arange(n + 1), side="right") - 1
        return self.vals[k]


def threshold_of(th: dict, regime: str, model: str, qi: int, j: int, n: int) -> Threshold:
    if regime == "final":
        return Threshold([0], [th["final"][model][qi][j]])
    grid = np.asarray(th["grid"], dtype=np.int64)
    vals = np.asarray(th["stage"][model][qi][j], dtype=np.float64)
    keep = grid <= n
    bps = np.concatenate([[0], grid[keep][1:]])  # t in [0, 2): stage 1
    return Threshold(bps, vals[keep])


def initial_values(bank, model: str) -> np.ndarray:
    """Values (half units) for the empty graph: every vertex and edge of P inserted (d_B), nothing (d_B+)."""
    if model == "dBplus":
        return np.zeros(M, dtype=np.int64)
    return (2 * (bank.nV + bank.nE)).astype(np.int64)


def load_values(gid: int, model: str, bank) -> np.ndarray:
    """(n + 1) x m values in half units, row t = after t edges (row 0: the empty graph)."""
    v = np.load(BASE_WORK / "values" / f"g{gid}_{model}.npy").astype(np.int64)
    return np.vstack([initial_values(bank, model)[None, :], v])


# --------------------------------------------------------------------------------- exact events ---
def crossings(V: np.ndarray, Tarr) -> np.ndarray:
    """Edges t >= 1 at which [V_t > tau(t)] changes (V: (n + 1,) values, row 0 = empty graph; Tarr: tau(t) for
    t = 0..n, or a number)."""
    s = V > Tarr
    return np.flatnonzero(s[1:] != s[:-1]) + 1


def next_failure(C: np.ndarray, thr: Threshold, t0: int, v0: float, cur: int, onesided: bool, n: int) -> int:
    """First edge t > cur at which the certificate, started at edge t0 with the exact value v0, cannot decide
    [d_t > tau(t)] (n + 1 if none). The accumulated bound is L(t0, t) = C[t] - C[t0] (C non-decreasing).
    d_B: decided while L < v0 - tau (if v0 > tau) or L <= tau - v0 (otherwise); d_B+ (monotone): decided if
    v0 > tau, else while v0 + L <= tau."""
    bps, vals = thr.bps, thr.vals
    k = int(np.searchsorted(bps, cur + 1, side="right")) - 1
    while k < bps.size:
        lo = max(cur + 1, int(bps[k]))
        hi = int(bps[k + 1]) - 1 if k + 1 < bps.size else n  # segment [lo, hi]
        if lo <= hi:
            T = vals[k]
            if onesided and v0 > T:
                t = n + 1  # d_B+ >= v0 > tau on the whole segment
            elif v0 > T and not onesided:
                t = int(np.searchsorted(C, C[t0] + (v0 - T), side="left"))
            else:
                t = int(np.searchsorted(C, C[t0] + (T - v0), side="right"))
            t = max(t, lo)
            if t <= hi:
                return t
        k += 1
    return n + 1


def lazy_schedule(V: np.ndarray, C: np.ndarray, thr: Threshold, onesided: bool) -> np.ndarray:
    """Recomputation edges of the certified lazy strategy, simulated with the exact values V (n + 1,)."""
    n = V.size - 1
    out = []
    t0, v0 = 0, float(V[0])
    cur = 0
    while True:
        t = next_failure(C, thr, t0, v0, cur, onesided, n)
        if t > n:
            break
        out.append(t)
        t0, v0, cur = t, float(V[t]), t
    return np.asarray(out, dtype=np.int64)


def lazy_reports(vals_at: Dict[int, float], sched, v_init: float, thr: Threshold, onesided: bool, n: int) -> List[int]:
    """Crossing edges reported by the lazy strategy from its own values: the predicate is decided at every
    recomputation edge (computed value) and at every threshold change (certified: it has the side of the last
    computed value); between two such edges it is constant."""
    pts = sorted(set(int(t) for t in sched) | set(int(b) for b in thr.bps if 0 < b <= n))
    rep = []
    tarr = thr.array(n)
    last_v = v_init
    prev = v_init > tarr[0]
    sched_set = set(int(t) for t in sched)
    for t in pts:
        if t in sched_set:
            last_v = vals_at[t]
        s = last_v > tarr[t]
        if s != prev:
            rep.append(t)
        prev = s
    return rep


def checkpoint_sets(n: int) -> Dict[str, np.ndarray]:
    sets = {"grid": bb.stage_grid(n)}
    for k in EVERY_K:
        p = np.arange(k, n + 1, k, dtype=np.int64)
        sets[f"every{k}"] = p if (p.size and p[-1] == n) else np.append(p, n).astype(np.int64)
    return sets


def checkpoint_view(V: np.ndarray, Tarr: np.ndarray, cps: np.ndarray) -> dict:
    """What a checkpoint strategy reports for the predicate [V_t > tau(t)]: reported changes (at checkpoints),
    delays of the crossings it sees, missed crossings and the fraction of edges at which its last answer is
    wrong (it answers with the predicate at its last checkpoint)."""
    n = V.size - 1
    s = V > Tarr
    cr = np.flatnonzero(s[1:] != s[:-1]) + 1
    c = np.concatenate([[0], cps])
    idx = np.searchsorted(c, np.arange(1, n + 1), side="right") - 1
    belief = s[c[idx]]
    stale = float(np.mean(belief != s[1:])) if n else 0.0
    k = np.searchsorted(c, cr, side="left")  # interval (c_{k-1}, c_k] of every crossing
    delays, missed, seen = [], 0, 0
    for i in np.unique(k[k < c.size]):
        ts = cr[k == i]
        if ts.size % 2 == 1:
            seen += 1
            delays.append(int(c[i] - ts[0]))
            missed += ts.size - 1
        else:
            missed += ts.size
    missed += int(np.sum(k >= c.size))
    first = int(cr[0]) if cr.size else None
    first_delay = None
    if first is not None:
        ch = cps[s[cps] != s[0]]  # the first change a checkpoint strategy reports
        first_delay = int(ch[0] - first) if ch.size else None
    return {"crossings": int(cr.size), "reported": seen, "missed": int(missed), "delays": delays, "stale": stale,
            "first": first, "first_delay": first_delay}


# ---------------------------------------------------------------------------- real executions ---
def _solver(bank, model: str):
    P = bb.bank_classes(bank)
    pcs = [bb.ProtoCosts(Pj, model == "dBplus") for Pj in P]
    return pcs, [bb.RowCache(pc) for pc in pcs]


def task_checkpoints(t: dict) -> dict:
    """Recomputation at the union of the checkpoint sets (stage grid, every 100 / 1000 / 10000 edges), every
    prototype, d_B and d_B+: time of each position, values checked against the engine's."""
    import ot  # noqa: F401

    gid = t["gid"]
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    edges, _ = bb.load_graph(gid)
    n = edges[0].size
    sets = checkpoint_sets(n)
    pos = np.unique(np.concatenate(list(sets.values())))
    out = {"gid": gid, "edges": int(n), "loadavg_before": bb.loadavg(), "models": {}}
    for model in MODELS:
        V = load_values(gid, model, bank)
        pcs, caches = _solver(bank, model)
        h = bb.new_hist(bank.L)
        h.add_edges(*edges, 0, 200)  # compile
        sl = h.live()
        for pc, rc in zip(pcs, caches):
            bb.solve_class(h, sl, pc, rc.get(h, sl))
        pcs, caches = _solver(bank, model)
        h = bb.new_hist(bank.L)
        prev = 0
        hist_s, solve_s, same = 0.0, [], True
        for q in pos:
            t0 = time.perf_counter()
            h.add_edges(*edges, prev, int(q))
            t1 = time.perf_counter()
            hist_s += t1 - t0
            prev = int(q)
            sl = h.live()
            per = []
            for j in range(M):
                a0 = time.perf_counter()
                v = bb.solve_class(h, sl, pcs[j], caches[j].get(h, sl))
                per.append(time.perf_counter() - a0)
                same &= bool(v == V[q, j])
            solve_s.append(per)
        t0 = time.perf_counter()
        h.add_edges(*edges, prev, n)
        hist_s += time.perf_counter() - t0
        out["models"][model] = {"positions": pos.tolist(), "solve_seconds": solve_s, "histogram_seconds": hist_s,
                                "same_values": same, "rows_computed": [rc.computed for rc in caches]}
        log(f"[checkpoints] g{gid} {model}: {pos.size} positions, {np.sum(solve_s):.1f} s, same {same}")
    out["loadavg_after"] = bb.loadavg()
    return out


def task_lazy(t: dict) -> dict:
    """Certified lazy recomputation, run for real (its own exact values decide the schedule) for every threshold
    regime and quantile; the m prototypes are monitored together on one class histogram, and a prototype is
    re-solved only at an edge where its own certificate fails."""
    import ot  # noqa: F401

    gid, model = t["gid"], t["model"]
    onesided = model == "dBplus"
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    edges, _ = bb.load_graph(gid)
    n = edges[0].size
    C = certificate_cumsum(edges).astype(np.float64)
    V = load_values(gid, model, bank)
    th = json.loads((Path(t["work"]) / "thresholds.json").read_text())
    v_init = initial_values(bank, model).astype(np.float64)
    out = {"gid": gid, "model": model, "edges": int(n), "loadavg_before": bb.loadavg(), "runs": []}
    pcs, caches = _solver(bank, model)  # compiles the kernels
    h = bb.new_hist(bank.L)
    h.add_edges(*edges, 0, 200)
    sl = h.live()
    for pc, rc in zip(pcs, caches):
        bb.solve_class(h, sl, pc, rc.get(h, sl))
    for regime in t.get("regimes", ("final", "stage")):
        for qi, q in enumerate(QS):
            thr = [threshold_of(th, regime, model, qi, j, n) for j in range(M)]
            sim = [lazy_schedule(V[:, j], C, thr[j], onesided) for j in range(M)]
            planned = int(sum(x.size for x in sim))
            run = {"regime": regime, "q": q, "planned_solves": planned,
                   "planned_per_prototype": [int(x.size) for x in sim]}
            budget = t.get("max_solves")
            if budget is not None and planned > budget:
                run["executed"] = False
                out["runs"].append(run)
                log(f"[lazy] g{gid} {model} {regime} q={q}: {planned} solves planned, over the budget")
                continue
            pcs, caches = _solver(bank, model)
            h = bb.new_hist(bank.L)
            la = bb.loadavg()
            hist_s, solve_s = 0.0, 0.0
            v0 = v_init.copy()
            vals_at: List[Dict[int, float]] = [dict() for _ in range(M)]
            sched: List[List[int]] = [[] for _ in range(M)]
            nt = np.array([next_failure(C, thr[j], 0, v0[j], 0, onesided, n) for j in range(M)], dtype=np.int64)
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
                    v = bb.solve_class(h, sl, pcs[j], caches[j].get(h, sl))
                    v0[j] = v
                    vals_at[j][tn] = v
                    sched[j].append(tn)
                    nt[j] = next_failure(C, thr[j], tn, float(v), tn, onesided, n)
                solve_s += time.perf_counter() - a1
            a0 = time.perf_counter()
            h.add_edges(*edges, prev, n)
            hist_s += time.perf_counter() - a0
            wall = time.perf_counter() - wall0
            same_sched = all(np.array_equal(np.asarray(sched[j], dtype=np.int64), sim[j]) for j in range(M))
            same_vals = all(vals_at[j][tt] == V[tt, j] for j in range(M) for tt in sched[j])
            same_cross, n_cross = True, 0
            for j in range(M):
                rep = lazy_reports(vals_at[j], sched[j], float(v_init[j]), thr[j], onesided, n)
                exact = crossings(V[:, j], thr[j].array(n)).tolist()
                same_cross &= rep == exact
                n_cross += len(exact)
            run.update({"executed": True, "seconds": wall, "histogram_seconds": hist_s, "solve_seconds": solve_s,
                        "solves": int(sum(len(x) for x in sched)), "crossings": n_cross,
                        "same_schedule_as_simulated": bool(same_sched), "same_values_as_engine": bool(same_vals),
                        "same_crossings": bool(same_cross), "loadavg_1min_before": la[0],
                        "loadavg_1min_after": bb.loadavg()[0],
                        "rows_computed": int(sum(rc.computed for rc in caches))})
            out["runs"].append(run)
            log(f"[lazy] g{gid} {model} {regime} q={q}: {run['solves']} solves, {wall:.2f} s, "
                f"{n_cross} crossings, same crossings {run['same_crossings']}")
    out["loadavg_after"] = bb.loadavg()
    return out


TASKS = {"checkpoints": task_checkpoints, "lazy": task_lazy}


def run_task(python: str, name: str, t: dict, out: Path) -> dict:
    if out.exists():
        return json.loads(out.read_text())
    tmp = out.with_suffix(".tmp")
    cmd = [python, str(Path(__file__).resolve()), "--task", name, "--task-json", json.dumps(t), "--task-out",
           str(tmp)]
    with open(out.with_suffix(".log"), "w") as fh:
        subprocess.run(cmd, check=True, env=bb.task_env(), cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    os.replace(tmp, out)
    return json.loads(out.read_text())


# ------------------------------------------------------------------------------------------ analysis ---
def nearest_view(A: np.ndarray, cps: Dict[str, np.ndarray]) -> dict:
    """A: (n + 1,) argmin after every edge (row 0 = empty graph). Changes along the stream and, for every
    checkpoint strategy, the changes it sees and the fraction of edges at which its last answer is stale."""
    n = A.size - 1
    ch = np.flatnonzero(A[2:] != A[1:-1]) + 2  # changes between consecutive edges t - 1 -> t, t >= 2
    out = {"changes": int(ch.size), "distinct": int(np.unique(A[1:]).size),
           "first_change": int(ch[0]) if ch.size else None, "last_change": int(ch[-1]) if ch.size else None,
           "changes_after_1000": int(np.sum(ch > 1000)), "final": int(A[-1]), "strategies": {}}
    for name, c in cps.items():
        c0 = np.concatenate([[1], c])  # the first edge is computed by every strategy
        idx = np.searchsorted(c0, np.arange(1, n + 1), side="right") - 1
        belief = A[c0[idx]]
        seen = int(np.sum(A[c][1:] != A[c][:-1])) + int(A[c[0]] != A[1]) if c.size else 0
        out["strategies"][name] = {"stale": float(np.mean(belief != A[1:])), "seen_changes": seen,
                                   "checkpoints": int(c.size)}
    return out


def analyze_graph(gid: int, th: dict, bank) -> dict:
    edges, _ = bb.load_graph(gid)
    n = edges[0].size
    C = certificate_cumsum(edges)
    nv = vertex_counts(edges)
    cps = checkpoint_sets(n)
    res = {"gid": gid, "edges": int(n), "vertices": int(nv[-1]), "certificate_total_half": int(C[-1]),
           "checkpoints": {k: int(v.size) for k, v in cps.items()}, "monitor": {}, "nearest": {}}
    dC = np.diff(C)  # certificate of every edge, half units
    res["lipschitz"] = {}
    for model in MODELS:
        V = load_values(gid, model, bank)
        dV = np.diff(V, axis=0)
        res["lipschitz"][model] = {
            "max_excess_half": int((np.abs(dV) - dC[:, None]).max()),  # <= 0: the certificate holds at every edge
            "min_change_half": int(dV.min()),  # >= 0 for d_B+ (monotone)
            "tight_fraction": float(np.mean(np.abs(dV) == dC[:, None])),
            "mean_abs_change_over_bound": float(np.mean(np.abs(dV) / dC[:, None])),
            "zero_change_fraction": float(np.mean(dV == 0))}
        for regime in ("final", "stage"):
            for qi, q in enumerate(QS):
                rows = []
                for j in range(M):
                    thr = threshold_of(th, regime, model, qi, j, n)
                    Tarr = thr.array(n)
                    cr = crossings(V[:, j], Tarr)
                    sched = lazy_schedule(V[:, j], C, thr, model == "dBplus")
                    # the certificate decides every other edge: its reports (from the values at its schedule)
                    # must be the exact crossings
                    rep = lazy_reports({int(t): float(V[t, j]) for t in sched}, sched, float(V[0, j]), thr,
                                       model == "dBplus", n)
                    views = {name: checkpoint_view(V[:, j], Tarr, c) for name, c in cps.items()}
                    rows.append({"j": j, "crossings": cr.tolist() if cr.size <= 50 else cr[:50].tolist(),
                                 "lazy_simulated_same_crossings": rep == cr.tolist(),
                                 "n_crossings": int(cr.size), "lazy_solves": int(sched.size),
                                 "lazy_schedule": sched.tolist() if sched.size <= 20000 else None,
                                 "final_value": int(V[-1, j]), "views": views})
                res["monitor"][f"{model}|{regime}|{q}"] = rows
    V = load_values(gid, "dB", bank)
    sizes = np.concatenate([[0], nv + np.arange(1, n + 1)])  # |V_t| + |E_t|
    psize = (bank.nV + bank.nE)[None, :]
    raw = np.argmin(V, axis=1)
    norm = np.argmin(V / (2.0 * (sizes[:, None] + psize)), axis=1)
    res["nearest"]["raw"] = nearest_view(raw, cps)
    res["nearest"]["normalized"] = nearest_view(norm, cps)
    return res


def phase_analyze(work: Path, graphs: List[dict]) -> dict:
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    th = json.loads((work / "thresholds.json").read_text())
    out = {}
    for g in graphs:
        out[str(g["gid"])] = analyze_graph(g["gid"], th, bank)
        log(f"[analyze] g{g['gid']} done")
    (work / "analysis.json").write_text(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default=str(ROOT / "results/algo/work/usecase"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-solves", type=int, default=45000,
                    help="lazy runs that would need more solves are not executed (their cost is estimated)")
    ap.add_argument("--phases", default="thresholds,checkpoints,lazy,analyze,report")
    ap.add_argument("--task")
    ap.add_argument("--task-json")
    ap.add_argument("--task-out")
    a = ap.parse_args()
    if a.task:
        res = TASKS[a.task](json.loads(a.task_json))
        Path(a.task_out).write_text(json.dumps(res))
        return
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    graphs = bb.setup_graphs()
    order = sorted(graphs, key=lambda g: -g["edges"])
    phases = a.phases.split(",")
    if "thresholds" in phases:
        bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
        (work / "thresholds.json").write_text(json.dumps(thresholds(bank)))
        log("[thresholds] done")
    jobs = []
    if "checkpoints" in phases:
        (work / "checkpoints").mkdir(exist_ok=True)
        jobs += [("checkpoints", {"work": str(work), "gid": g["gid"]}, work / "checkpoints" / f"g{g['gid']}.json")
                 for g in order]
    if "lazy" in phases:
        (work / "lazy").mkdir(exist_ok=True)
        jobs += [("lazy", {"work": str(work), "gid": g["gid"], "model": mo, "max_solves": a.max_solves},
                  work / "lazy" / f"g{g['gid']}_{mo}.json") for mo in MODELS for g in order]
    if jobs:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda jb: run_task(a.python, *jb), jobs))
        log("[tasks] done")
    if "analyze" in phases:
        phase_analyze(work, graphs)
    if "report" in phases:
        report(work)


def engine_seconds(gid: int, model: str) -> float:
    """Time of the default engine over the whole graph (sequential re-timing if available)."""
    seqf = BASE_WORK / "engine_seq.json"
    if seqf.exists():
        g = next(x for x in json.loads(seqf.read_text())["graphs"] if x["gid"] == gid)
        return float(g[model]["seconds"])
    e = json.loads((BASE_WORK / "engine" / f"g{gid}.json").read_text())["runs"]
    return float(e["default" if model == "dB" else "dBplus"]["seconds"])


def solve_time_model(cp: dict, model: str):
    """Measured time of one solve of prototype j at the checkpoint positions (every 100 edges, stage grid):
    returns f(t, j) = time at the first measured position >= t (step interpolation)."""
    d = cp["models"][model]
    pos = np.asarray(d["positions"], dtype=np.int64)
    T = np.asarray(d["solve_seconds"], dtype=np.float64)  # positions x m

    def f(ts: np.ndarray, j: int) -> np.ndarray:
        i = np.minimum(np.searchsorted(pos, ts, side="left"), pos.size - 1)
        return T[i, j]

    return f


def collect(work: Path) -> dict:
    graphs = bb.setup_graphs()
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    th = json.loads((work / "thresholds.json").read_text())
    an = json.loads((work / "analysis.json").read_text())
    res = {"graphs": [], "thresholds": th, "checks": {"lazy_same_crossings": True, "lazy_same_schedule": True,
                                                       "lazy_same_values": True, "checkpoint_same_values": True},
           "cost": {}, "quality": {}, "nearest": {}, "estimator_check": []}
    for g in graphs:
        gid = g["gid"]
        n = g["edges"]
        cp = json.loads((work / "checkpoints" / f"g{gid}.json").read_text())
        edges, _ = bb.load_graph(gid)
        C = certificate_cumsum(edges).astype(np.float64)
        sets = checkpoint_sets(n)
        gres = {"gid": gid, "activity": g["activity"], "edges": n, "incremental": {}, "checkpoint": {}, "lazy": {}}
        res.setdefault("loads", []).extend([cp["loadavg_before"][0], cp["loadavg_after"][0]])
        for model in MODELS:
            res["checks"]["checkpoint_same_values"] &= bool(cp["models"][model]["same_values"])
            gres["incremental"][model] = engine_seconds(gid, model)
            d = cp["models"][model]
            pos = np.asarray(d["positions"])
            per_pos = np.asarray(d["solve_seconds"]).sum(axis=1)
            at = {int(x): i for i, x in enumerate(pos)}
            gres["checkpoint"][model] = {name: {"checkpoints": int(c.size), "seconds": float(
                per_pos[[at[int(x)] for x in c]].sum() + d["histogram_seconds"])} for name, c in sets.items()}
            f = solve_time_model(cp, model)
            V = load_values(gid, model, bank)
            lz = json.loads((work / "lazy" / f"g{gid}_{model}.json").read_text())
            for run in lz["runs"]:
                regime, q = run["regime"], run["q"]
                qi = QS.index(q)
                est = d["histogram_seconds"]
                for j in range(M):
                    sch = lazy_schedule(V[:, j], C, threshold_of(th, regime, model, qi, j, n), model == "dBplus")
                    est += float(f(sch, j).sum()) if sch.size else 0.0
                key = f"{regime}|{q}"
                r = {"solves": run["planned_solves"], "executed": run["executed"], "estimated_seconds": est}
                if run["executed"]:
                    res["loads"].append(run["loadavg_1min_before"])
                    r.update({"seconds": run["seconds"], "solve_seconds": run["solve_seconds"],
                              "histogram_seconds": run["histogram_seconds"], "crossings": run["crossings"]})
                    res["checks"]["lazy_same_crossings"] &= bool(run["same_crossings"])
                    res["checks"]["lazy_same_schedule"] &= bool(run["same_schedule_as_simulated"])
                    res["checks"]["lazy_same_values"] &= bool(run["same_values_as_engine"])
                    if run["planned_solves"] >= 100:
                        res["estimator_check"].append({"gid": gid, "model": model, "regime": regime, "q": q,
                                                       "solves": run["planned_solves"], "measured": run["seconds"],
                                                       "estimated": est})
                r["cost_seconds"] = r.get("seconds", est)
                r["x_incremental"] = r["cost_seconds"] / gres["incremental"][model]
                gres["lazy"].setdefault(model, {})[key] = r
        a_ = an[str(gid)]
        gres["lipschitz"] = a_["lipschitz"]
        gres["nearest"] = a_["nearest"]
        gres["vertices"] = a_["vertices"]
        res["graphs"].append(gres)
    # quality of the checkpoint strategies (and counts), aggregated over graphs, prototypes and quantiles
    for model in MODELS:
        for regime in ("final", "stage"):
            agg = {"crossings": 0, "cases": 0, "cases_with_crossing": 0, "strategies": {}}
            per_q = {}
            for name in ("grid",) + tuple(f"every{k}" for k in EVERY_K):
                agg["strategies"][name] = {"reported": 0, "missed": 0, "delays": [], "rel_delays": [], "stale": [],
                                           "first_delays": [], "first_missed": 0}
            for q in QS:
                pq = {"crossings": 0, "lazy_solves": 0}
                for g in graphs:
                    for row in an[str(g["gid"])]["monitor"][f"{model}|{regime}|{q}"]:
                        agg["cases"] += 1
                        agg["crossings"] += row["n_crossings"]
                        pq["crossings"] += row["n_crossings"]
                        pq["lazy_solves"] += row["lazy_solves"]
                        if row["n_crossings"]:
                            agg["cases_with_crossing"] += 1
                        res["checks"]["lazy_simulated_same_crossings_all_cases"] = bool(
                            res["checks"].get("lazy_simulated_same_crossings_all_cases", True)
                            and row["lazy_simulated_same_crossings"])
                        for name, v in row["views"].items():
                            st = agg["strategies"][name]
                            st["reported"] += v["reported"]
                            st["missed"] += v["missed"]
                            st["delays"] += v["delays"]
                            st["stale"].append(v["stale"])
                            if v["first"] is not None:
                                if v["first_delay"] is None:
                                    st["first_missed"] += 1
                                else:
                                    st["first_delays"].append(v["first_delay"])
                                    st["rel_delays"].append(v["first_delay"] / v["first"])
                per_q[str(q)] = pq
            for name, st in agg["strategies"].items():
                dl = np.asarray(st.pop("delays"), dtype=np.float64)
                fd = np.asarray(st.pop("first_delays"), dtype=np.float64)
                rd = np.asarray(st.pop("rel_delays"), dtype=np.float64)
                stl = np.asarray(st.pop("stale"), dtype=np.float64)
                st.update({"delay_median": float(np.median(dl)) if dl.size else None,
                           "delay_p90": float(np.quantile(dl, 0.9)) if dl.size else None,
                           "delay_max": float(dl.max()) if dl.size else None,
                           "first_delay_median": float(np.median(fd)) if fd.size else None,
                           "first_delay_max": float(fd.max()) if fd.size else None,
                           "first_rel_delay_median": float(np.median(rd)) if rd.size else None,
                           "first_rel_delay_max": float(rd.max()) if rd.size else None,
                           "first_detected": int(fd.size),
                           "stale_mean": float(stl.mean()), "stale_max": float(stl.max()),
                           "cases_stale": int(np.sum(stl > 0))})
            agg["per_q"] = per_q
            res["quality"][f"{model}|{regime}"] = agg
    return res


def report(work: Path) -> None:
    R = collect(work)
    out_dir = ROOT / "results/algo"
    (out_dir / "usecase.json").write_text(json.dumps(R, indent=1))
    usecase_figures(work, R)
    G = R["graphs"]
    L = []
    w = L.append
    fmt_t, fmt_x = bb.fmt_t, bb.fmt_x
    w("# Use case: exact threshold monitoring and nearest-prototype tracking on growing graphs")
    w("")
    w("Generated by `scripts/usecase_monitoring.py` (raw numbers: `usecase.json`; per-task files in "
      "`results/algo/work/usecase`, not versioned) from the per-edge values recorded by "
      "`scripts/bench_baselines.py` (BASELINES.md): the 14 StreamSpot graphs of COST.md, m = 10 prototypes, "
      "d_B and d_B+ after every edge. This is an algorithmic use case (what the exact per-edge values give and what "
      "they cost against cheaper strategies), not a detection experiment.")
    w("")
    w("**Task.** For every graph, prototype P_j and threshold tau, report every edge t at which the predicate "
      "d(G_t, P_j) > tau changes (a *crossing*); t = 0 is the empty graph (d_B = |V_P| + |E_P|, d_B+ = 0). "
      "d_B+ is non-decreasing along the stream (Proposition 5(iii); checked after every edge), so it crosses a "
      "fixed threshold at most once and the first crossing is final; d_B is not monotone (it first decreases "
      "while G grows towards the size of P) and can cross several times. Thresholds (half units in the code), "
      f"from the {R['thresholds']['train_graphs']} benign training graphs of ALL / tau = 75 % (prototypes left "
      "out), per prototype, quantiles q = " + ", ".join(f"{q:g}" for q in QS) + ":")
    w("")
    w("* **final**: tau_j(q) = q-quantile of the final distances of the benign graphs to P_j (one threshold for "
      "the whole stream);")
    w("* **stage**: tau_j(q, s) = q-quantile of the distances to P_j of the benign graphs after min(s, |E|) "
      "edges, for every stage s = round(2^(i/4)) (the reference of the stage-conditional detector, method.md "
      "Section 10); at edge t the threshold of the largest stage s <= t applies. These thresholds follow the "
      "benign trajectories, so the values stay close to them.")
    w("")
    w("**Strategies** (all exact where they compute; the same class histogram kept up to date along the stream, "
      "the same solver: cost rows cached per live class, POT network simplex, one prototype per solve):")
    w("")
    w("* **incremental**: the engine, every value after every edge (its time over the graph, all 10 prototypes; "
      "the threshold test is free);")
    w("* **lazy (certified)**: by Proposition 1(v), |d_B(G_t, P) - d_B(G_s, P)| <= GED(G_s, G_t), and for nested "
      "prefixes GED(G_s, G_t) = (|E_t| - |E_s|) + (|V_t| - |V_s|): one per edge plus one per new end vertex (at "
      "most 1, 2 or 3 per edge, method.md Section 3); for d_B+, Proposition 5(iii, v) gives 0 <= d_B+(G_t) - "
      "d_B+(G_s) <= the same quantity. After an exact value v at edge s, the predicate is certified while the "
      "accumulated bound L cannot reach the threshold (d_B: L < v - tau if v > tau, L <= tau - v otherwise; "
      "d_B+: v > tau, or v + L <= tau); at the first edge where it cannot be excluded (or where a stage "
      "threshold changes and the certificate does not cover the new value), P_j alone is re-solved from scratch. "
      "Every edge is decided exactly, so it must report the same crossing edges as the engine (checked). It was "
      "run for real (its own values decide its schedule) whenever it needed at most 45,000 solves for one "
      "(graph, model, threshold) setting; above that its cost is *estimated*: the planned solves (simulated with "
      "the engine's values, the same schedule as a real run) times the measured time of a solve of the same "
      "prototype at the next checkpoint position (every 100 edges) of the same graph;")
    w("* **checkpoint**: recompute every prototype at checkpoints only, either LEADS's stage grid round(2^(i/4)) "
      "(55-69 checkpoints per graph) or every k = 100, 1,000, 10,000 edges, plus the last edge; between "
      "checkpoints it answers with its last result. A crossing is seen at the next checkpoint where the predicate "
      "differs (delay in edges); crossings that cancel out between two checkpoints are missed.")
    w("")
    c = R["checks"]
    w(f"**Checks.** Lazy runs executed for real report exactly the engine's crossing edges: "
      f"{c['lazy_same_crossings']}; their schedules equal the simulated ones: {c['lazy_same_schedule']}; their "
      f"values at every recomputation equal the engine's: {c['lazy_same_values']}; checkpoint values equal the "
      f"engine's at every checkpoint (both models): {c['checkpoint_same_values']}. In all "
      "2 models x 2 threshold regimes x 5 quantiles x 14 graphs x 10 prototypes = 2,800 cases, the crossings that the "
      "certificate implies from the values at its recomputation edges (simulated with the engine's values) are the "
      f"exact ones: {c.get('lazy_simulated_same_crossings_all_cases')}.")
    w(" Thresholds are observed values (`np.quantile(..., method='inverted_cdf')`, integers in half units), so "
      "that every strategy evaluates d > tau exactly. A first run with interpolated quantiles gave 3 of the 2,800 "
      "cases a crossing one edge off (a threshold such as 1438.9999999999998 made the floating-point sum in the "
      "certificate test round to the integer); it is kept in `results/algo/work/usecase/old_float_thresholds`.")
    w(f" Timing: checkpoint and lazy runs ran three processes at once, beside three processes of "
      "`bench_baselines.py` (b) and jobs of other users (1-min load average "
      f"{min(R['loads']):.1f}-{max(R['loads']):.1f}); the engine's times are those of BASELINES.md (sequential "
      "re-timing, load 7.0).")
    ec = R["estimator_check"]
    if ec:
        rr = np.asarray([x["estimated"] / x["measured"] for x in ec])
        w(f" Cost estimator on the {len(ec)} executed lazy runs with at least 100 solves: estimated / measured "
          f"time median {np.median(rr):.2f} (range {rr.min():.2f}-{rr.max():.2f}).")
    w("")
    w("**The certificate along the streams.** Per edge t and prototype j, |d(G_t) - d(G_{t-1})| against the "
      "bound 1 + (new end vertices of the edge), over the 14 graphs (17.5 M (edge, prototype) pairs per model):")
    w("")
    w("| model | max of change - bound (half units; <= 0 required) | min change (half units) | change = bound | "
      "change = 0 | mean change / bound |")
    w("|---|---|---|---|---|---|")
    for model in MODELS:
        tot_e = sum(g_["edges"] for g_ in G)
        lp = [g_["lipschitz"][model] for g_ in G]
        wt = np.asarray([g_["edges"] for g_ in G], dtype=np.float64) / tot_e
        w(f"| {'d_B' if model == 'dB' else 'd_B+'} | {max(x['max_excess_half'] for x in lp)} | "
          f"{min(x['min_change_half'] for x in lp)} | "
          f"{100 * float(np.dot(wt, [x['tight_fraction'] for x in lp])):.2f} % | "
          f"{100 * float(np.dot(wt, [x['zero_change_fraction'] for x in lp])):.2f} % | "
          f"{float(np.dot(wt, [x['mean_abs_change_over_bound'] for x in lp])):.3f} |")
    w("")
    # ------------------------------------------------------------------ cost: lazy vs incremental
    w("## Cost: lazy certified recomputation against the incremental engine")
    w("")
    w("Time to monitor all 10 prototypes over the 14 graphs (1,748,015 edges) at one quantile; lazy = histogram + "
      "solves (measured if every graph's run was executed, otherwise partly estimated, see the column); "
      "incremental = the engine (d_B or d_B+) over every edge.")
    w("")
    w("| model | thresholds | q | lazy solves (14 graphs) | lazy time | incremental time | lazy / incremental | "
      "graphs where lazy is faster | runs estimated |")
    w("|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for regime in ("final", "stage"):
            for q in QS:
                key = f"{regime}|{q}"
                lz = [g_["lazy"][model][key] for g_ in G]
                inc = [g_["incremental"][model] for g_ in G]
                tl = sum(x["cost_seconds"] for x in lz)
                ti = sum(inc)
                faster = sum(x["cost_seconds"] < i for x, i in zip(lz, inc))
                nest = sum(not x["executed"] for x in lz)
                w(f"| {'d_B' if model == 'dB' else 'd_B+'} | {regime} | {q:g} | {sum(x['solves'] for x in lz):,} | "
                  f"{fmt_t(tl)} | {fmt_t(ti)} | {fmt_x(tl / ti)} | {faster}/14 | {nest} |")
    w("")
    w("Per graph, lazy / incremental time (median over the 5 quantiles; min-max):")
    w("")
    w("| gid | activity | edges | d_B final | d_B stage | d_B+ final | d_B+ stage |")
    w("|---|---|---|---|---|---|---|")
    for g_ in G:
        cells = []
        for model in MODELS:
            for regime in ("final", "stage"):
                xr = np.asarray([g_["lazy"][model][f"{regime}|{q}"]["x_incremental"] for q in QS])
                est = sum(not g_["lazy"][model][f"{regime}|{q}"]["executed"] for q in QS)
                cells.append(f"{fmt_x(np.median(xr))} ({fmt_x(xr.min())}-{fmt_x(xr.max())})" + ("*" if est else ""))
        w(f"| {g_['gid']} | {g_['activity']} | {g_['edges']:,} | " + " | ".join(cells) + " |")
    w("")
    w("\\* some quantiles estimated (more than 45,000 solves).")
    w("")
    # ------------------------------------------------------------------ cost of checkpoints
    w("## Cost of the checkpoint strategies")
    w("")
    w("Measured (every checkpoint solved for real, all 10 prototypes, values checked), 14 graphs; independent of "
      "the thresholds.")
    w("")
    w("| strategy | checkpoints (14 graphs) | d_B time | × incremental | d_B+ time | × incremental |")
    w("|---|---|---|---|---|---|")
    ti = {mo: sum(g_["incremental"][mo] for g_ in G) for mo in MODELS}
    names = ("grid",) + tuple(f"every{k}" for k in EVERY_K)
    label = {"grid": "stage grid round(2^(i/4))", "every100": "every 100 edges", "every1000": "every 1,000 edges",
             "every10000": "every 10,000 edges"}
    for name in names:
        ncp = sum(g_["checkpoint"]["dB"][name]["checkpoints"] for g_ in G)
        t1 = sum(g_["checkpoint"]["dB"][name]["seconds"] for g_ in G)
        t2 = sum(g_["checkpoint"]["dBplus"][name]["seconds"] for g_ in G)
        w(f"| {label[name]} | {ncp:,} | {fmt_t(t1)} | {fmt_x(t1 / ti['dB'])} | {fmt_t(t2)} | "
          f"{fmt_x(t2 / ti['dBplus'])} |")
    w(f"| incremental (every edge) | 1,748,015 | {fmt_t(ti['dB'])} | 1.00 | {fmt_t(ti['dBplus'])} | 1.00 |")
    w("")
    # ------------------------------------------------------------------ quality of checkpoints
    w("## What the checkpoint strategies miss")
    w("")
    w("Over 14 graphs x 10 prototypes x 5 quantiles = 700 (graph, prototype, threshold) cases per row. *crossings*: "
      "exact crossing edges (engine = lazy). *missed*: crossings never reported (an even number between two "
      "checkpoints, i.e. a transient excursion, or the surplus of an odd number). *delay*: edges between a "
      "reported crossing and the checkpoint that reports it. *stale*: fraction of the edges of a stream at which "
      "the strategy's current answer is wrong (mean over the cases; max).")
    w("")
    w("| model | thresholds | cases with a crossing | crossings | strategy | reported | missed | delay median / p90 / "
      "max (edges) | first crossing: delay median / max (edges), median relative delay | stale: mean / max |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for regime in ("final", "stage"):
            a_ = R["quality"][f"{model}|{regime}"]
            for name in names:
                st = a_["strategies"][name]

                def d(x):
                    return "n/a" if x is None else f"{x:,.0f}"

                rel = st["first_rel_delay_median"] if regime == "final" else None
                w(f"| {'d_B' if model == 'dB' else 'd_B+'} | {regime} | {a_['cases_with_crossing']}/{a_['cases']} | "
                  f"{a_['crossings']:,} | {label[name]} | {st['reported']:,} | {st['missed']:,} "
                  f"({100 * st['missed'] / max(a_['crossings'], 1):.0f} %) | {d(st['delay_median'])} / "
                  f"{d(st['delay_p90'])} / {d(st['delay_max'])} | {d(st['first_delay_median'])} / "
                  f"{d(st['first_delay_max'])}, {'n/a' if rel is None else f'{100 * rel:.1f} %'} | "
                  f"{100 * st['stale_mean']:.2f} % / {100 * st['stale_max']:.1f} % |")
    w("")
    # ------------------------------------------------------------------ nearest prototype
    w("## Nearest prototype along the stream")
    w("")
    w("argmin_j d_B(G_t, P_j) after every edge (raw; ties to the smallest j), and argmin_j of the normalised "
      "d_B / (|V_G| + |E_G| + |V_P| + |E_P|) of the detector features. *changes*: number of edges at which the "
      "nearest prototype differs from the one after the previous edge; *stale*: fraction of the edges at which a "
      "checkpoint strategy reports another prototype than the true nearest one.")
    w("")
    w("| gid | activity | edges | raw: changes (distinct, last change) | raw stale: grid / every 1,000 | "
      "normalised: changes (distinct, last change) | normalised stale: grid / every 1,000 |")
    w("|---|---|---|---|---|---|---|")
    for g_ in G:
        a_, b_ = g_["nearest"]["raw"], g_["nearest"]["normalized"]
        w(f"| {g_['gid']} | {g_['activity']} | {g_['edges']:,} | {a_['changes']} ({a_['distinct']}, "
          f"{a_['last_change'] if a_['last_change'] is not None else '-'}) | "
          f"{100 * a_['strategies']['grid']['stale']:.2f} % / {100 * a_['strategies']['every1000']['stale']:.2f} % | "
          f"{b_['changes']} ({b_['distinct']}, {b_['last_change'] if b_['last_change'] is not None else '-'}) | "
          f"{100 * b_['strategies']['grid']['stale']:.2f} % / {100 * b_['strategies']['every1000']['stale']:.2f} % |")
    w("")
    w("## Reading")
    w("")
    for line in usecase_readings(R):
        w(line)
    w("")
    (out_dir / "USECASE.md").write_text("\n".join(L) + "\n")
    log("[report] results/algo/USECASE.md written")


def usecase_readings(R: dict) -> List[str]:
    """The reading of the tables, numbers taken from R."""
    fmt_t, fmt_x = bb.fmt_t, bb.fmt_x
    G = R["graphs"]
    out = []
    ti = {mo: sum(g_["incremental"][mo] for g_ in G) for mo in MODELS}

    def ratio(model, regime, q):
        return sum(g_["lazy"][model][f"{regime}|{q}"]["cost_seconds"] for g_ in G) / ti[model]

    def faster(model, regime, q):
        return sum(g_["lazy"][model][f"{regime}|{q}"]["cost_seconds"] < g_["incremental"][model] for g_ in G)

    lp = {mo: [g_["lipschitz"][mo] for g_ in G] for mo in MODELS}
    wt = np.asarray([g_["edges"] for g_ in G], dtype=np.float64)
    wt /= wt.sum()
    tight = {mo: float(np.dot(wt, [x["tight_fraction"] for x in lp[mo]])) for mo in MODELS}
    zero = {mo: float(np.dot(wt, [x["zero_change_fraction"] for x in lp[mo]])) for mo in MODELS}
    nexec = sum(r_["executed"] for g_ in G for mo in MODELS for r_ in g_["lazy"][mo].values())
    c = R["checks"]
    out.append(f"* **Exactness.** The lazy strategy and the engine report the same crossing edges in every executed "
               f"run ({nexec} of 280 (graph, model, regime, quantile) runs: {c['lazy_same_crossings']}) and in all "
               f"2,800 simulated cases ({c.get('lazy_simulated_same_crossings_all_cases')}). The per-edge "
               "certificate is never violated, and it is tight: d_B moves by exactly the bound on "
               f"{100 * tight['dB']:.0f} % of the (edge, prototype) pairs (while G is smaller than P, every edge "
               "removes one insertion), d_B+ on " + f"{100 * tight['dBplus']:.0f} % (and not at all on "
               f"{100 * zero['dBplus']:.0f} %). A per-edge certificate cannot be much tighter for d_B; over a "
               "stretch of edges, a tighter bound than the accumulated one would need d_B(G_s, G_t) (a "
               "transportation problem of its own), which we did not try.")
    rf = [ratio("dB", "final", q) for q in QS]
    rs = [ratio("dB", "stage", q) for q in QS]
    rpf = [ratio("dBplus", "final", q) for q in QS]
    rps = [ratio("dBplus", "stage", q) for q in QS]
    est = sum(not g_["lazy"]["dBplus"][f"stage|{q}"]["executed"] for g_ in G for q in QS)
    out.append(f"* **Where lazy recomputation wins.** With one fixed threshold per prototype (*final*), the values "
               "are far from the threshold for most of the stream and the certificate skips almost every edge: for "
               f"d_B the lazy strategy costs {min(rf):.2f}-{max(rf):.2f} x the engine over the 14 graphs (faster on "
               f"{min(faster('dB', 'final', q) for q in QS)}-{max(faster('dB', 'final', q) for q in QS)} of the 14 "
               "graphs, depending on the quantile), and for d_B+ "
               f"{min(rpf):.2f}-{max(rpf):.2f} x (faster at the high quantiles, "
               f"{rpf[-2]:.2f} x and {rpf[-1]:.2f} x at q = 0.75 and 0.9; slower at q <= 0.25, "
               f"{rpf[0]:.2f} x and {rpf[1]:.2f} x, where d_B+ grows slowly from 0 and stays within reach of a low "
               "threshold for long stretches). This is an honest negative result for incremental maintenance: "
               "for sparse alarms on a fixed threshold, the Lipschitz certificate plus occasional recomputation is "
               "cheaper than the engine, and exact.")
    out.append(f"* **Where the engine wins.** When the thresholds follow the benign trajectories (*stage*: the "
               "reference of the stage-conditional detector), the values stay close to the threshold: the threshold "
               "steps at every stage while d_B moves by up to one operation per edge, so the predicate flips at many "
               "stages and back a few edges later ("
               f"{R['quality']['dB|stage']['crossings'] / R['quality']['dB|stage']['cases']:.0f} crossings per "
               "(graph, prototype, quantile) on average for d_B), and the certificate rarely skips: the lazy "
               "strategy costs "
               f"{min(rs):.1f}-{max(rs):.1f} x the engine for d_B (slower on every graph) and "
               f"{min(rps):.0f}-{max(rps):.0f} x for d_B+ ({est} of its 70 runs estimated from planned solves, "
               "see Checks). The same holds for any use that needs the values themselves after every edge "
               "(nearest prototype, features), where no threshold certificate applies.")
    names = ("grid",) + tuple(f"every{k}" for k in EVERY_K)
    cp = {mo: {nm: sum(g_["checkpoint"][mo][nm]["seconds"] for g_ in G) / ti[mo] for nm in names} for mo in MODELS}
    qd = R["quality"]
    gF, gS = qd["dB|final"]["strategies"]["grid"], qd["dB|stage"]["strategies"]["grid"]
    n1k = sum(g_["checkpoint"]["dB"]["every1000"]["checkpoints"] for g_ in G)
    per_cp = sum(g_["checkpoint"]["dB"]["every1000"]["seconds"] for g_ in G) / n1k
    be = sum(g_["edges"] for g_ in G) / (ti["dB"] / per_cp)
    pF = qd["dBplus|final"]["strategies"]["grid"]
    out.append(f"* **Checkpoints.** Recomputing at LEADS's stage grid costs {cp['dB']['grid']:.2f} x the engine "
               f"(d_B; {cp['dBplus']['grid']:.2f} x for d_B+) and every 10,000 edges about as much "
               f"({cp['dB']['every10000']:.2f} x), but every 1,000 edges already costs {cp['dB']['every1000']:.1f} x "
               f"and every 100 edges {cp['dB']['every100']:.0f} x. What the stage grid gives up: with the fixed "
               f"thresholds it misses {gF['missed']} of the {qd['dB|final']['crossings']} d_B crossings "
               f"({100 * gF['missed'] / max(qd['dB|final']['crossings'], 1):.0f} %, transient excursions between two "
               f"stages) and reports the others {gF['delay_median']:,.0f} edges late (median; max "
               f"{gF['delay_max']:,.0f}); for the monotone d_B+ it misses none (a crossing is final) but reports "
               f"the {qd['dBplus|final']['crossings']} crossings {pF['delay_median']:,.0f} edges late (median, "
               f"{100 * pF['first_rel_delay_median']:.1f} % of the edges before the crossing; max "
               f"{pF['delay_max']:,.0f} edges). With the stage thresholds, the grid misses "
               f"{100 * gS['missed'] / max(qd['dB|stage']['crossings'], 1):.0f} % of the "
               f"{qd['dB|stage']['crossings']:,} d_B crossings and its answer is wrong on "
               f"{100 * gS['stale_mean']:.0f} % of the edges on average. Denser checkpoints shorten the delay "
               "(at most k - 1 edges) but still miss excursions shorter than k edges, and they cost more than the "
               f"engine once they are denser than about one every {be:,.0f} edges (break-even of the d_B "
               "checkpoints at the measured mean cost per checkpoint); only the engine and the lazy strategy are "
               "exact at every edge.")
    ch = [g_["nearest"]["raw"]["changes"] for g_ in G]
    stl = [g_["nearest"]["raw"]["strategies"]["grid"]["stale"] for g_ in G]
    stl1k = [g_["nearest"]["raw"]["strategies"]["every1000"]["stale"] for g_ in G]
    last = [g_["nearest"]["raw"]["last_change"] / g_["edges"] for g_ in G if g_["nearest"]["raw"]["last_change"]]
    out.append(f"* **Nearest prototype.** The raw nearest prototype changes {min(ch)}-{max(ch)} times per graph "
               f"(never on {sum(x == 0 for x in ch)} of the 14 graphs: the Gmail, drive-by and Java graphs stay "
               "closest to the same prototype); the changes happen late (last change at "
               f"{100 * min(last):.0f}-{100 * max(last):.0f} % of the stream), where the stage grid is sparse, so a "
               f"stage-grid strategy reports a stale nearest prototype on up to {100 * max(stl):.0f} % of the edges "
               f"of a graph (every 1,000 edges: up to {100 * max(stl1k):.1f} %). With few changes, nearest-prototype "
               "tracking alone is not a case for per-edge maintenance; it is one when combined with thresholds or "
               "per-edge features.")
    return out


def usecase_figures(work: Path, R: dict, example=(93, None)) -> None:
    """paper/figures/usecase_trajectory.pdf (one graph and prototype: d_B and d_B+ after every edge, the stage
    thresholds, the exact crossings and the stage grid), usecase_lazy.pdf (lazy / incremental time) and
    usecase_delay.pdf (share of the exact crossings that each checkpoint strategy reports within a given delay)."""
    plt = bb.mpl_style()
    S, INK, INK2 = bb.SERIES, bb.INK, bb.INK2
    bb.FIG_DIR.mkdir(parents=True, exist_ok=True)
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    th = R["thresholds"]
    an = json.loads((work / "analysis.json").read_text())
    gid, j = example
    n = next(g["edges"] for g in R["graphs"] if g["gid"] == gid)
    qi = QS.index(0.5)
    if j is None:  # the prototype with the most d_B crossings of the stage thresholds at q = 0.5
        rows = an[str(gid)]["monitor"][f"dB|stage|0.5"]
        j = int(max(rows, key=lambda r: (r["n_crossings"], -r["j"]))["j"])
    grid = bb.stage_grid(n)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    for ax, model, name in ((axes[0], "dB", "$d_B$"), (axes[1], "dBplus", "$d_B^+$")):
        V = load_values(gid, model, bank)[:, j] / 2.0
        t = np.arange(V.size)
        thr = threshold_of(th, "stage", model, qi, j, n)
        Tarr = thr.array(n) / 2.0
        ax.plot(t[1:], V[1:], color=S[0], lw=1.2, label=f"{name}$(G_t, P_{{{j + 1}}})$")
        ax.step(t[1:], Tarr[1:], where="post", color=S[1], lw=1.0, label="stage threshold ($q$ = 0.5)")
        tf = th["final"][model][qi][j] / 2.0
        ax.axhline(tf, color=INK2, lw=0.8, ls=(0, (3, 2)), label="final threshold ($q$ = 0.5)")
        cr = crossings(V * 2.0, Tarr * 2.0)
        ax.plot(cr, V[cr], "o", ms=3.2, color=S[1], mec="white", mew=0.4, label=f"exact crossings ({cr.size})")
        y0, y1 = ax.get_ylim()
        ax.vlines(grid, y0, y0 + 0.04 * (y1 - y0), color=INK2, lw=0.5)
        ax.set_ylim(y0, y1)
        ax.set_xscale("log")
        ax.set_ylabel(f"{name} (edit operations)")
        ax.grid(True, axis="y")
        ax.legend(loc="lower left" if model == "dB" else "upper left", fontsize=6, handlelength=1.6)
    axes[1].set_xlabel(f"edges of graph {gid} (ticks: stage grid)")
    fig.tight_layout(pad=0.3)
    fig.savefig(bb.FIG_DIR / "usecase_trajectory.pdf")
    plt.close(fig)
    # lazy / incremental
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    groups = [("dB", "final"), ("dB", "stage"), ("dBplus", "final"), ("dBplus", "stage")]
    for gi, (model, regime) in enumerate(groups):
        for k, q in enumerate(QS):
            xs, ys, est = [], [], []
            for g_ in R["graphs"]:
                r = g_["lazy"][model][f"{regime}|{q}"]
                xs.append(gi + (k - 2) * 0.13)
                ys.append(max(r["x_incremental"], 1e-4))
                est.append(not r["executed"])
            xs, ys, est = np.asarray(xs), np.asarray(ys), np.asarray(est)
            col = S[0] if model == "dB" else S[1]
            ax.plot(xs[~est], ys[~est], "o", ms=3.0, color=col, mec="white", mew=0.3, alpha=0.9)
            if est.any():
                ax.plot(xs[est], ys[est], "o", ms=3.0, mfc="none", mec=col, mew=0.7)
    ax.axhline(1.0, color=INK, lw=0.7)
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["$d_B$\nfinal", "$d_B$\nstage", "$d_B^+$\nfinal", "$d_B^+$\nstage"])
    ax.set_ylabel("lazy / incremental time")
    ax.grid(True, axis="y")
    ax.text(3.45, 1.15, "lazy slower", fontsize=6, color=INK2, ha="right", va="bottom")
    ax.text(3.45, 0.87, "lazy faster", fontsize=6, color=INK2, ha="right", va="top")
    fig.tight_layout(pad=0.3)
    fig.savefig(bb.FIG_DIR / "usecase_lazy.pdf")
    plt.close(fig)
    # every exact crossing: reported within a delay of x edges (the plateau below 1 is the fraction missed)
    names = ("grid", "every100", "every1000", "every10000")
    label = {"grid": "stage grid", "every100": "every 100 edges", "every1000": "every 1,000 edges",
             "every10000": "every 10,000 edges"}
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.9), sharex=True, sharey=True)
    for r_, model in enumerate(MODELS):
        for c_, regime in enumerate(("final", "stage")):
            ax = axes[r_, c_]
            for i, name in enumerate(names):
                dl, tot = [], 0
                for g in R["graphs"]:
                    for q in QS:
                        for row in an[str(g["gid"])]["monitor"][f"{model}|{regime}|{q}"]:
                            v = row["views"][name]
                            tot += v["crossings"]
                            dl += v["delays"]
                x = np.sort(np.asarray(dl, dtype=np.float64)) + 1.0
                y = np.arange(1, x.size + 1) / max(tot, 1)
                ax.step(np.concatenate([[1.0], x, [3e5]]), np.concatenate([[0.0], y, [y[-1] if y.size else 0]]),
                        where="post", color=S[i], lw=1.3, label=label[name])
            mname = "$d_B$" if model == "dB" else "$d_B^+$"
            ax.set_title(f"{mname}, {regime} thresholds ({tot:,} crossings)")
            ax.set_xscale("log")
            ax.set_xlim(1, 3e5)
            ax.set_ylim(0, 1.02)
            ax.grid(True)
    for ax in axes[1]:
        ax.set_xlabel("delay + 1 (edges)")
    for ax in axes[:, 0]:
        ax.set_ylabel("crossings reported")
    axes[0, 1].legend(loc="upper right", fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(bb.FIG_DIR / "usecase_delay.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
