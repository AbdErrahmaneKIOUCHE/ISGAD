"""Report of scripts/bench_revision.py: results/algo/revision.json, results/algo/REVISION.md and the figures
paper/figures/revision_baselines.pdf and paper/figures/revision_lazy.pdf.

Every number is computed from the per-task files of the work directory (results/algo/work/revision): timing
(engine, ablation, generic baselines, lazy recomputation, relaxations), certificate, allgraphs and checkpoints, plus
the per-edge values recorded by the timing phase. The class-level and vertex-level recomputation baselines (a) and
(b) are taken from results/algo/baselines.json (extrapolated there from sampled positions); only their ratio to the
re-timed engine is recomputed.

The hybrid ``lazy + MLB screen`` strategy is simulated, not executed: the lazy certified recomputation of
scripts/usecase_monitoring.py, where in addition an edge is certified when the relaxation MLB (maintained in O(1) per
event) exceeds the threshold (MLB <= 2 d_B, so MLB > tau implies 2 d_B > tau). Its cost is estimated as the measured
histogram and MLB times plus, for every simulated solve, the measured time of one solve of that prototype at the next
checkpoint position (checkpoints phase); the same estimator is checked against the executed lazy runs.

    PYTHONPATH=src python scripts/bench_revision.py --phases report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_baselines as bb  # noqa: E402
import usecase_monitoring as um  # noqa: E402

OUT_DIR = ROOT / "results/algo"
FIG_DIR = ROOT / "paper/figures"
M = 10
QS = um.QS
ABL = ("no_delta_rows", "no_saturated", "no_inplace", "no_early_stop", "ged_off", "all_off")
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # categorical slots 1-4 (validated, with markers)


def rng(x) -> List[float]:
    x = np.asarray(x, dtype=np.float64)
    return [float(x.min()), float(x.max())] if x.size else [None, None]


@njit(cache=True)
def _lazy_sim(V, R, C, tau, onesided, screen):
    """Solve edges of the certified lazy strategy (optionally with the MLB screen) for one prototype: V, R (n + 1,)
    exact values and MLB (half units, row 0 = empty graph), C the certificate cumsum, tau (n + 1,) thresholds."""
    n = V.size - 1
    out = np.empty(n, dtype=np.int64)
    k = 0
    t0 = 0
    v0 = V[0]
    for t in range(1, n + 1):
        L = C[t] - C[t0]
        T = tau[t]
        if onesided:
            dec = v0 > T or v0 + L <= T
        else:
            dec = (v0 > T and L < v0 - T) or (v0 <= T and L <= T - v0)
        if (not dec) and screen and R[t] > T:
            dec = True
        if not dec:
            out[k] = t
            k += 1
            t0 = t
            v0 = V[t]
    return out[:k]


def pooled_stats(us: np.ndarray) -> dict:
    s = np.sort(us)
    top = s[int(np.floor(0.99 * s.size)):]
    return {"mean": float(s.mean()), "p50": float(np.percentile(s, 50)), "p90": float(np.percentile(s, 90)),
            "p99": float(np.percentile(s, 99)), "p99.9": float(np.percentile(s, 99.9)), "max": float(s[-1]),
            "le_100us": float(np.mean(s <= 100)), "le_1ms": float(np.mean(s <= 1000)),
            "top1pct_time_share": float(top.sum() / s.sum())}


def collect(work: Path) -> dict:
    graphs = bb.setup_graphs()
    gids = [g["gid"] for g in graphs]
    act = {g["gid"]: g["activity"] for g in graphs}
    T = {gid: json.loads((work / "timing" / f"g{gid}.json").read_text()) for gid in gids}
    R: Dict[str, object] = {"graphs": [{"gid": g["gid"], "activity": g["activity"], "edges": g["edges"]}
                                       for g in graphs]}
    edges = {gid: T[gid]["edges"] for gid in gids}
    E = float(sum(edges.values()))
    loads = [x for gid in gids for r in T[gid]["engine_runs"] for x in (r["loadavg_1min_before"],
                                                                        r["loadavg_1min_after"])]
    R["load_engine_runs"] = rng(loads)
    checks = {"engine_same_values_every_edge": all(r["same_values_every_edge"] for gid in gids
                                                     for r in T[gid]["engine_runs"]),
              "engine_certificates_zero": all(r["certificate_max_violation"] == 0 for gid in gids
                                              for r in T[gid]["engine_runs"]),
              "relaxations_le_2dB_every_edge": all(T[gid]["relax_le_2dB_every_edge"] for gid in gids),
              "engine_runs": sum(len(T[gid]["engine_runs"]) for gid in gids)}
    # cross-check with the per-edge values of results/algo/work/baselines (engine before the sparse row builder)
    same_old = []
    for gid in gids:
        for model in ("dB", "dBplus"):
            old = ROOT / "results/algo/work/baselines/values" / f"g{gid}_{model}.npy"
            if old.exists():
                same_old.append(bool(np.array_equal(np.load(old), np.load(work / "values" / f"g{gid}_{model}.npy"))))
    checks["same_values_as_previous_engine_every_edge"] = [sum(same_old), len(same_old)]

    # medians over the repetitions
    med: Dict[tuple, float] = {}
    reps: Dict[tuple, int] = {}
    runs: Dict[tuple, list] = {}
    for gid in gids:
        for r in T[gid]["engine_runs"]:
            runs.setdefault((gid, r["model"], r["m"], r["variant"]), []).append(r)
    for k, rs in runs.items():
        med[k] = float(np.median([r["seconds"] for r in rs]))
        reps[k] = len(rs)

    def tot(model, m, v):
        return sum(med[(g, model, m, v)] for g in gids)

    # ---- throughput and latency (default: 16 initial slots; prealloc: 1,024)
    thr = {}
    for model in ("dB", "dBplus"):
        for m in (5, 10, 20):
            for v in ("default", "prealloc"):
                us = np.concatenate([np.load(work / "ticks" / f"g{g}_{model}_m{m}_{v}.npy").astype(np.float64)
                                     for g in gids])
                st = pooled_stats(us)
                r0 = [runs[(g, model, m, v)][0] for g in gids]
                no_dbl = [rr.get("max_us_without_doublings", rr["per_edge"]["max"]) for rr in r0]
                dbl = [u for rr in r0 for u in rr["doublings"]["us"]]
                dbl_by = {}
                for rr in r0:
                    for sl, u in zip(rr["doublings"]["slots_after"], rr["doublings"]["us"]):
                        dbl_by.setdefault(str(sl), []).append(u)
                mem = [rr["memory"] for rr in r0]
                ratios = [med[(g, model, m, v)] / med[(g, model, m, "default")] for g in gids]
                per_graph_eps = [edges[g] / med[(g, model, m, v)] for g in gids]
                thr[f"{model}|{m}|{v}"] = {
                    "edges_per_second": E / tot(model, m, v), "us_per_edge": tot(model, m, v) / E * 1e6,
                    "repetitions": reps[(gids[0], model, m, v)], "per_edge": st,
                    "per_graph_edges_per_second": rng(per_graph_eps),
                    "max_us_without_doublings": float(max(no_dbl)), "doublings_per_graph": rng(
                        [len(rr["doublings"]["us"]) for rr in r0]),
                    "doubling_us_by_slots": {k: rng(x) for k, x in sorted(dbl_by.items(), key=lambda z: int(z[0]))},
                    "doubling_max_us": float(max(dbl)) if dbl else None,
                    "arrays_mib": {"median": float(np.median([x["arrays_bytes"] for x in mem]) / 2 ** 20),
                                   "range": [x / 2 ** 20 for x in rng([x["arrays_bytes"] for x in mem])]},
                    "cost_flow_mib": {"median": float(np.median([x["cost_flow_bytes"] for x in mem]) / 2 ** 20),
                                      "range": [x / 2 ** 20 for x in rng([x["cost_flow_bytes"] for x in mem])]},
                    "class_capacity": sorted({x["class_capacity"] for x in mem}),
                    "time_over_default": {"median": float(np.median(ratios)), "range": rng(ratios)}}
    R["throughput"] = thr
    R["engine_us_per_edge_per_graph"] = {str(g): {f"{mo}|{m}": med[(g, mo, m, "default")] / edges[g] * 1e6
                                                  for mo in ("dB", "dBplus") for m in (5, 10, 20)} for g in gids}
    # scaling in m
    R["m_scaling"] = {mo: {str(m): tot(mo, m, "default") for m in (5, 10, 20)} for mo in ("dB", "dBplus")}

    # ---- ablation and generic baselines (same process, medians)
    abl = {}
    for model in ("dB", "dBplus"):
        for v in ABL:
            r_ = [med[(g, model, 10, v)] / med[(g, model, 10, "default")] for g in gids]
            abl[f"{model}|{v}"] = {"per_graph": {str(g): x for g, x in zip(gids, r_)}, "range": rng(r_),
                                   "median": float(np.median(r_)),
                                   "pooled": tot(model, 10, v) / tot(model, 10, "default"),
                                   "repetitions": reps[(gids[0], model, 10, v)]}
    R["ablation"] = abl
    st0 = {g: runs[(g, "dB", 10, "default")][0]["stats"] for g in gids}
    stv = {v: {g: runs[(g, "dB", 10, v)][0]["stats"] for g in gids} for v in ABL}
    R["stage_work"] = {v: {"pops": sum(stv[v][g]["pops"] for g in gids), "stages": sum(stv[v][g]["stages"]
                                                                                      for g in gids),
                           "reached_rows": sum(stv[v][g]["reached_rows"] for g in gids)} for v in ABL}
    R["stage_work"]["default"] = {"pops": sum(st0[g]["pops"] for g in gids),
                                  "stages": sum(st0[g]["stages"] for g in gids),
                                  "reached_rows": sum(st0[g]["reached_rows"] for g in gids)}
    base = json.loads((OUT_DIR / "baselines.json").read_text())
    d_tot = tot("dB", 10, "default")
    us_d = np.concatenate([np.load(work / "ticks" / f"g{g}_dB_m10_default.npy").astype(np.float64) for g in gids])
    us_c1 = np.concatenate([np.load(work / "ticks" / f"g{g}_dB_m10_ged_off.npy").astype(np.float64) for g in gids])
    us_c = np.concatenate([np.load(work / "ticks" / f"g{g}_dB_m10_all_off.npy").astype(np.float64) for g in gids])
    a_tot = float(base["pooled"]["class_scratch"]["total_seconds"])
    a_emd = float(base["pooled"]["class_scratch_emd"]["total_seconds"])
    b_tot = float(base["pooled"]["vertex_scratch"]["total_seconds"])
    c1_tot = tot("dB", 10, "ged_off")
    c_tot = tot("dB", 10, "all_off")
    a_pg = {str(g): float(base["per_graph"][str(g)]["class_scratch"]["seconds_extrapolated"]) / med[(g, "dB", 10,
                                                                                                      "default")]
            for g in gids}
    R["baselines"] = {
        "d_engine": {"total_seconds": d_tot, "per_edge": pooled_stats(us_d)},
        "c1_generic_jv": {"total_seconds": c1_tot, "per_edge": pooled_stats(us_c1),
                          "x_engine": c1_tot / d_tot, "x_engine_per_graph": abl["dB|ged_off"]["range"]},
        "c_generic_textbook": {"total_seconds": c_tot, "per_edge": pooled_stats(us_c),
                               "x_engine": c_tot / d_tot, "x_engine_per_graph": abl["dB|all_off"]["range"]},
        "a_class_scratch": {"total_seconds": a_tot, "x_engine": a_tot / d_tot, "emd_only_total_seconds": a_emd,
                            "emd_only_x_engine": a_emd / d_tot, "x_engine_per_graph": rng(list(a_pg.values())),
                            "per_edge": {k: base["pooled"]["class_scratch"][k] for k in ("mean", "p50", "p99", "max")},
                            "note": "measured in results/algo/baselines.json at 1,757 sampled positions, extrapolated"},
        "b_vertex_scratch": {"total_seconds": b_tot, "x_engine": b_tot / d_tot,
                             "per_edge": {k: base["pooled"]["vertex_scratch"][k] for k in ("mean", "p50", "max")},
                             "note": "Riesen-Bunke square matrix, scipy, 20 positions, extrapolated"},
        "factors": {"b_to_a_class_reduction": b_tot / a_tot, "a_to_c_reoptimisation": a_tot / c_tot,
                    "c_to_c1_jv_early_exit": c_tot / c1_tot, "c1_to_d_ged_rules": c1_tot / d_tot,
                    "a_to_c1": a_tot / c1_tot}}

    # ---- relaxations: cost along the stream
    rel = {}
    for which in ("MLB", "all5"):
        pg = {g: float(np.median([r["seconds"] for r in T[g]["relax_runs"] if r["bounds"] == which])) for g in gids}
        rel[which] = {"us_per_edge_pooled": sum(pg.values()) / E * 1e6,
                      "us_per_edge_per_graph": rng([pg[g] / edges[g] * 1e6 for g in gids]),
                      "engine_over_relax_per_graph": rng([med[(g, "dB", 10, "default")] / pg[g] for g in gids]),
                      "engine_over_relax_pooled": d_tot / sum(pg.values())}
    R["relax_cost"] = rel
    mlb_s = {g: float(np.median([r["seconds"] for r in T[g]["relax_runs"] if r["bounds"] == "MLB"])) for g in gids}

    # ---- MLB along the complete streams, nearest prototype, threshold predicates, hybrid simulation
    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    th = json.loads((ROOT / "results/algo/work/usecase/thresholds.json").read_text())
    v0 = um.initial_values(bank, "dB").astype(np.int64)
    mlb = {"per_graph": {}}
    agg = {"ratio_sum": 0.0, "ratio_n": 0, "equal": 0, "nn_same": 0, "nn_n": 0, "nn_same_max": 0,
           "max_ratio_sum": 0.0}
    pred = {reg: {"cases": 0, "crossings_exact": 0, "crossings_mlb": 0, "cases_same_crossings": 0,
                  "edges": 0, "edges_disagree": 0, "missed_exact": 0} for reg in ("final", "stage")}
    hyb = {}
    est_check = []
    lazy_tab = {}
    cps = {}
    for g in gids:
        f = work / "checkpoints" / f"g{g}.json"
        if f.exists():
            cps[g] = json.loads(f.read_text())
    for g in gids:
        n = edges[g]
        V = np.load(work / "values" / f"g{g}_dB.npy").astype(np.int64)
        Rm = np.load(work / "values" / f"g{g}_MLB.npy").astype(np.int64)
        X = np.load(work / "values" / f"g{g}_maxrelax.npy").astype(np.int64)
        pos = V > 0
        ratio = Rm[pos] / V[pos]
        agg["ratio_sum"] += float(ratio.sum())
        agg["ratio_n"] += int(ratio.size)
        agg["equal"] += int(np.sum(Rm[pos] == V[pos]))
        agg["max_ratio_sum"] += float((X[pos] / V[pos]).sum())
        nn_v = np.argmin(V, axis=1)
        nn_r = np.argmin(Rm, axis=1)
        nn_x = np.argmin(X, axis=1)
        agg["nn_same"] += int(np.sum(nn_v == nn_r))
        agg["nn_same_max"] += int(np.sum(nn_v == nn_x))
        agg["nn_n"] += n
        last = Rm[-1] / V[-1]
        mlb["per_graph"][str(g)] = {"mean": float(ratio.mean()), "p10": float(np.quantile(ratio, 0.1)),
                                    "min": float(ratio.min()), "equal_share": float(np.mean(Rm[pos] == V[pos])),
                                    "last_edge_mean": float(last.mean()), "last_edge_min": float(last.min()),
                                    "max5_mean": float((X[pos] / V[pos]).mean()),
                                    "nearest_same_share": float(np.mean(nn_v == nn_r)),
                                    "nearest_same_share_max5": float(np.mean(nn_v == nn_x))}
        Vf = np.vstack([v0[None, :], V])
        Rf = np.vstack([v0[None, :], Rm])
        edges_g, _ = bb.load_graph(g)
        C = um.certificate_cumsum(edges_g).astype(np.float64)
        lz = {}
        for r in T[g]["lazy_runs"]:
            if r["model"] == "dB" and r.get("executed"):
                lz.setdefault((r["regime"], r["q"]), []).append(r)
        fmodel = um.solve_time_model(cps[g], "dB") if g in cps else None
        for reg in ("final", "stage"):
            for qi, q in enumerate(QS):
                n_plain = n_hyb = 0
                est_plain = est_hyb = 0.0
                for j in range(M):
                    thr_ = um.threshold_of(th, reg, "dB", qi, j, n)
                    tau = thr_.array(n)
                    p_ex = Vf[:, j] > tau
                    p_r = Rf[:, j] > tau
                    ce = np.flatnonzero(p_ex[1:] != p_ex[:-1]) + 1
                    cr = np.flatnonzero(p_r[1:] != p_r[:-1]) + 1
                    pr = pred[reg]
                    pr["cases"] += 1
                    pr["crossings_exact"] += int(ce.size)
                    pr["crossings_mlb"] += int(cr.size)
                    pr["cases_same_crossings"] += int(np.array_equal(ce, cr))
                    pr["edges"] += n
                    pr["edges_disagree"] += int(np.sum(p_ex[1:] != p_r[1:]))
                    pr["missed_exact"] += int(np.setdiff1d(ce, cr).size)
                    s_plain = _lazy_sim(Vf[:, j].astype(np.float64), Rf[:, j].astype(np.float64), C, tau, False,
                                        False)
                    s_h = _lazy_sim(Vf[:, j].astype(np.float64), Rf[:, j].astype(np.float64), C, tau, False, True)
                    ref = um.lazy_schedule(Vf[:, j], C, thr_, False)
                    if not np.array_equal(s_plain, ref):
                        raise RuntimeError(f"simulator differs from usecase_monitoring on g{g} {reg} {q} {j}")
                    n_plain += s_plain.size
                    n_hyb += s_h.size
                    if fmodel is not None:
                        est_plain += float(fmodel(s_plain, j).sum()) if s_plain.size else 0.0
                        est_hyb += float(fmodel(s_h, j).sum()) if s_h.size else 0.0
                key = f"{reg}|{q}"
                runs_ = lz.get((reg, q), [])
                if runs_:
                    meas = float(np.median([r["seconds"] for r in runs_]))
                    hist = float(np.median([r["histogram_seconds"] for r in runs_]))
                    if runs_[0]["solves"] != n_plain:
                        raise RuntimeError("executed lazy run and simulation disagree")
                    if n_plain >= 100 and fmodel is not None:
                        est_check.append({"gid": g, "regime": reg, "q": q, "solves": n_plain, "measured": meas,
                                          "estimated": hist + est_plain})
                    hyb.setdefault(key, {"engine": 0.0, "lazy": 0.0, "hybrid_est": 0.0, "lazy_solves": 0,
                                         "hybrid_solves": 0, "graphs_hybrid_faster": 0, "graphs": 0})
                    h = hyb[key]
                    eng = med[(g, "dB", 10, "default")]
                    h["engine"] += eng
                    h["lazy"] += meas
                    hcost = hist + mlb_s[g] + est_hyb
                    h["hybrid_est"] += hcost
                    h["lazy_solves"] += n_plain
                    h["hybrid_solves"] += n_hyb
                    h["graphs"] += 1
                    h["graphs_hybrid_faster"] += int(hcost < eng)
    mlb["pooled"] = {"mean_ratio": agg["ratio_sum"] / agg["ratio_n"], "equal_share": agg["equal"] / agg["ratio_n"],
                     "max5_mean_ratio": agg["max_ratio_sum"] / agg["ratio_n"],
                     "nearest_same_share": agg["nn_same"] / agg["nn_n"],
                     "nearest_same_share_max5": agg["nn_same_max"] / agg["nn_n"]}
    pg = mlb["per_graph"]
    mlb["ranges"] = {k: rng([pg[str(g)][k] for g in gids]) for k in pg[str(gids[0])]}
    for reg, pr in pred.items():
        pr["edges_disagree_share"] = pr["edges_disagree"] / pr["edges"]
    mlb["predicates"] = pred
    R["mlb_streams"] = mlb
    for h in hyb.values():
        h["lazy_x_engine"] = h["lazy"] / h["engine"]
        h["hybrid_x_engine_est"] = h["hybrid_est"] / h["engine"]
    R["hybrid"] = hyb
    ec = np.asarray([x["estimated"] / x["measured"] for x in est_check])
    R["estimator_check"] = {"runs": len(est_check), "median": float(np.median(ec)) if ec.size else None,
                            "range": rng(ec)}

    # ---- lazy recomputation against the engine, re-timed in the same processes
    for model, regs in (("dB", ("final", "stage")), ("dBplus", ("final",))):
        for reg in regs:
            for q in QS:
                eng_s, lazy_s, faster, nexec, solves = 0.0, 0.0, 0, 0, 0
                for g in gids:
                    rs = [r for r in T[g]["lazy_runs"] if r["model"] == model and r["regime"] == reg and r["q"] == q]
                    ex = [r for r in rs if r.get("executed")]
                    if not ex:
                        continue
                    nexec += 1
                    ls = float(np.median([r["seconds"] for r in ex]))
                    es = med[(g, model, 10, "default")]
                    eng_s += es
                    lazy_s += ls
                    faster += int(ls < es)
                    solves += ex[0]["solves"]
                    checks.setdefault("lazy_same_values_and_schedule", True)
                    checks["lazy_same_values_and_schedule"] &= all(r["same_values_as_engine"] and
                                                                   r["same_schedule_as_simulated"] for r in ex)
                lazy_tab[f"{model}|{reg}|{q}"] = {"x_engine": lazy_s / eng_s if eng_s else None,
                                                  "graphs_executed": nexec, "graphs_lazy_faster": faster,
                                                  "solves": solves}
    R["lazy"] = lazy_tab
    lload = [r["loadavg_1min_before"] for g in gids for r in T[g]["lazy_runs"] if r.get("executed")]
    R["load_lazy_runs"] = rng(lload)

    # ---- checkpoints re-timed
    if len(cps) == len(gids):
        ck = {}
        for model in ("dB", "dBplus"):
            for name in ("grid", "every10000", "every1000", "every100"):
                cost, eng = 0.0, 0.0
                for g in gids:
                    d = cps[g]["models"][model]
                    posi = np.asarray(d["positions"])
                    per = np.asarray(d["solve_seconds"]).sum(axis=1)
                    at = {int(x): i for i, x in enumerate(posi)}
                    sets = um.checkpoint_sets(edges[g])
                    cost += float(per[[at[int(x)] for x in sets[name]]].sum() + d["histogram_seconds"])
                    eng += med[(g, model, 10, "default")]
                ck[f"{model}|{name}"] = cost / eng
        R["checkpoints"] = ck
        # break-even: evenly spaced recomputations (mean cost of a recomputation of the 10 values at the
        # every-1,000 positions) affordable with the engine's time minus the histogram time
        be = {}
        for g in gids:
            d = cps[g]["models"]["dB"]
            posi = np.asarray(d["positions"])
            per = np.asarray(d["solve_seconds"]).sum(axis=1)
            sel = (posi % 1000 == 0) | (posi == edges[g])
            count = (med[(g, "dB", 10, "default")] - d["histogram_seconds"]) / per[sel].mean()
            be[str(g)] = edges[g] / count
        R["checkpoint_break_even_every_k_edges"] = {"per_graph": be, "range": rng(list(be.values()))}
        R["load_checkpoints"] = rng([x for g in gids for x in (cps[g]["loadavg_before"][0],
                                                               cps[g]["loadavg_after"][0])])
        checks["checkpoint_same_values"] = all(cps[g]["models"][mo]["same_values"] for g in gids
                                               for mo in ("dB", "dBplus"))

    # ---- stage bound (default engine, m = 10)
    sb = {}
    for model in ("dB", "dBplus"):
        b_, ev, st, upd = 0, 0, 0, 0
        ratios = []
        for g in gids:
            r = runs[(g, model, 10, "default")][0]
            s_ = r["stage_bound"]
            b_ += s_["bound_sum"]
            upd += s_["events_times_m"]
            st += r["stats"]["stages"]
            ratios.append(s_["bound_sum"] / s_["events_times_m"])
        K = []
        for j in range(bank.m):
            a, bnd = int(bank.offsets[j]), int(bank.offsets[j + 1])
            cin = bank.cin[a:bnd].astype(np.int64)
            cout = bank.cout[a:bnd].astype(np.int64)
            one = model == "dBplus"
            K.append((int(cin.max(axis=0).sum()) + (0 if one else int(cin.sum(axis=1).max())),
                      int(cout.max(axis=0).sum()) + (0 if one else int(cout.sum(axis=1).max()))))
        sb[model] = {"bound_over_updates": b_ / upd, "bound_over_updates_per_graph": rng(ratios),
                     "stages_over_updates": st / upd, "K_in_range": rng([k[0] for k in K]),
                     "K_out_range": rng([k[1] for k in K])}
    R["stage_bound"] = sb

    # ---- certificate after every edge
    cdir = work / "certificate"
    if cdir.exists():
        cr = [json.loads(p.read_text()) for p in sorted(cdir.glob("*.json"))]
        R["certificate"] = {"tasks": len(cr), "graphs": len({c["gid"] for c in cr}),
                            "edges": sum(c["edges"] for c in cr), "checks": sum(c["checks"] for c in cr),
                            "max_violation": max(c["max_violation"] for c in cr) if cr else None,
                            "by_model": {mo: {"graphs": sum(c["model"] == mo for c in cr),
                                              "edges": sum(c["edges"] for c in cr if c["model"] == mo)}
                                         for mo in ("dB", "dBplus")}}
    # ---- every StreamSpot graph
    adir = work / "allgraphs"
    if adir.exists() and list(adir.glob("w*.json")):
        rows = [r for p in sorted(adir.glob("w*.json")) for r in json.loads(p.read_text())["rows"]]
        e_ = np.asarray([r["edges"] for r in rows], dtype=np.float64)
        s_ = np.asarray([r["seconds"] for r in rows], dtype=np.float64)
        eps = e_ / s_
        by_act = {}
        for r in rows:
            a = ["youtube", "gmail", "vgame", "drive-by-download", "download", "cnn", "java"][r["gid"] // 100]
            by_act.setdefault(a, [0.0, 0.0])
            by_act[a][0] += r["edges"]
            by_act[a][1] += r["seconds"]
        R["allgraphs"] = {"graphs": len(rows), "edges": int(e_.sum()), "seconds": float(s_.sum()),
                          "edges_per_second": float(e_.sum() / s_.sum()),
                          "per_graph_edges_per_second": {"min": float(eps.min()), "median": float(np.median(eps)),
                                                         "max": float(eps.max())},
                          "by_activity_edges_per_second": {k: v[0] / v[1] for k, v in by_act.items()},
                          "load": rng([r["loadavg_1min_before"] for r in rows]),
                          "certificate_max_violation": max(r["certificate_max_violation"] for r in rows),
                          "stages_per_update": float(sum(r["stages"] for r in rows)
                                                     / (M * sum(r["insertions"] + r["moves"] for r in rows))),
                          "saturated_per_update": float(sum(r["saturated"] for r in rows)
                                                        / (M * sum(r["insertions"] + r["moves"] for r in rows))),
                          "admissible_per_update": float(sum(r["admissible"] for r in rows)
                                                         / (M * sum(r["insertions"] + r["moves"] for r in rows))),
                          "pops_per_stage": float(sum(r["pops"] for r in rows) / sum(r["stages"] for r in rows)),
                          "reached_rows_per_stage": float(sum(r["reached_rows"] for r in rows)
                                                          / sum(r["stages"] for r in rows)),
                          "updates": int(M * sum(r["insertions"] + r["moves"] for r in rows))}
    R["checks"] = checks
    return R


def figures(work: Path, R: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e4e0", "grid.linewidth": 0.5, "axes.axisbelow": True,
                         "pdf.fonttype": 42})
    graphs = bb.setup_graphs()
    gids = [g["gid"] for g in sorted(graphs, key=lambda g: g["edges"])]
    lab = {g["gid"]: f"{g['gid']}" for g in graphs}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.5]})
    series = (("(d) engine", "default", COLORS[0], "o"), ("(c') generic, JV exit", "ged_off", COLORS[1], "s"),
              ("(c) generic, textbook", "all_off", COLORS[2], "^"))
    for name, v, col, mk in series:
        us = np.sort(np.concatenate([np.load(work / "ticks" / f"g{g}_dB_m10_{v}.npy").astype(np.float64)
                                     for g in gids]))
        y = 1.0 - np.arange(us.size) / us.size
        idx = np.unique(np.geomspace(1, us.size, 400).astype(np.int64)) - 1
        ax[0].plot(us[idx], y[idx], color=col, lw=1.5, label=name)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("time per edge (µs)")
    ax[0].set_ylabel("share of edges above")
    ax[0].legend(frameon=False, fontsize=7, loc="lower left")
    x = np.arange(len(gids))
    per = R["engine_us_per_edge_per_graph"]
    ab = R["ablation"]
    for name, v, col, mk in series:
        if v == "default":
            y = [per[str(g)]["dB|10"] for g in gids]
        else:
            y = [per[str(g)]["dB|10"] * ab[f"dB|{v}"]["per_graph"][str(g)] for g in gids]
        ax[1].plot(x, y, color=col, lw=1.5, marker=mk, ms=4, label=name)
    base = json.loads((OUT_DIR / "baselines.json").read_text())
    ya = [base["per_graph"][str(g)]["class_scratch"]["seconds_extrapolated"] / base["per_graph"][str(g)]["edges"]
          * 1e6 for g in gids]
    ax[1].plot(x, ya, color=COLORS[3], lw=1.5, marker="D", ms=4, label="(a) recomputation (extrap.)")
    ax[1].set_yscale("log")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([lab[g] for g in gids], rotation=60, fontsize=6.5)
    ax[1].set_xlabel("test graph (sorted by number of edges)")
    ax[1].set_ylabel("mean time per edge (µs)")
    ax[1].legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "revision_baselines.pdf")
    plt.close(fig)

    # lazy / engine and the hybrid estimate, per quantile (pooled over the 14 graphs)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    qs = np.arange(len(QS))
    lines = (("lazy, $d_B$, fixed", [R["lazy"][f"dB|final|{q}"]["x_engine"] for q in QS], COLORS[0], "o", "-"),
             ("lazy, $d_B$, trajectory", [R["lazy"][f"dB|stage|{q}"]["x_engine"] for q in QS], COLORS[1], "s", "-"),
             ("lazy, $d_B^+$, fixed", [R["lazy"][f"dBplus|final|{q}"]["x_engine"] for q in QS], COLORS[2], "^", "-"),
             ("lazy + MLB screen, $d_B$, fixed (est.)", [R["hybrid"][f"final|{q}"]["hybrid_x_engine_est"]
                                                          for q in QS], COLORS[0], "o", "--"),
             ("lazy + MLB screen, $d_B$, trajectory (est.)", [R["hybrid"][f"stage|{q}"]["hybrid_x_engine_est"]
                                                               for q in QS], COLORS[1], "s", "--"))
    for name, y, col, mk, ls in lines:
        ax.plot(qs, y, color=col, lw=1.5, ls=ls, marker=mk, ms=4, mfc="white" if ls == "--" else col, label=name)
    ax.axhline(1.0, color="#6f6f6a", lw=0.8)
    ax.text(len(QS) - 1, 1.05, "engine", ha="right", va="bottom", fontsize=7, color="#3d3d3a")
    ax.set_yscale("log")
    ax.set_xticks(qs)
    ax.set_xticklabels([str(q) for q in QS])
    ax.set_xlabel("quantile $q$ of the thresholds")
    ax.set_ylabel("time / engine time")
    ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "revision_lazy.pdf")
    plt.close(fig)


def fmt(x, d=2):
    return f"{x:,.{d}f}"


def write_md(R: dict) -> None:
    L: List[str] = []
    w = L.append
    w("# Revision measurements (scripts/bench_revision.py)")
    w("")
    w("Same 14 StreamSpot test graphs (1,748,015 edges) and prototype banks as results/leads_protocol/COST.md. "
      "Engine with the support-based row builder (rows built from a branch visit only the edge types present in "
      "the branch). One process per graph, 4 graphs at a time; medians of interleaved repetitions (3 for d_B, "
      "m = 10 and for m = 5, 20; 2 for d_B+, m = 10 and for the lazy runs). 1-minute load during the engine runs: "
      f"{fmt(R['load_engine_runs'][0])}-{fmt(R['load_engine_runs'][1])}.")
    w("")
    w("## Checks")
    w("")
    for k, v in R["checks"].items():
        w(f"- {k}: {v}")
    w("")
    w("## Throughput and latency (pooled over the 14 graphs; per-edge times of the first repetition)")
    w("")
    w("| bound | m | slots | edges/s | mean µs | p50 | p99 | p99.9 | max | max w/o doublings | doubling max | "
      "arrays MiB (median) | time / default |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, t in R["throughput"].items():
        mo, m, v = key.split("|")
        pe = t["per_edge"]
        w(f"| {mo} | {m} | {v} | {fmt(t['edges_per_second'], 0)} | {fmt(pe['mean'], 1)} | {fmt(pe['p50'], 1)} | "
          f"{fmt(pe['p99'], 1)} | {fmt(pe['p99.9'], 1)} | {fmt(pe['max'] / 1000, 2)} ms | "
          f"{fmt(t['max_us_without_doublings'] / 1000, 2)} ms | "
          f"{fmt((t['doubling_max_us'] or 0) / 1000, 2)} ms | {fmt(t['arrays_mib']['median'], 1)} | "
          f"{fmt(t['time_over_default']['median'], 3)} |")
    w("")
    t = R["throughput"]["dB|10|default"]
    w(f"d_B, m = 10, default: {fmt(100 * t['per_edge']['le_100us'], 1)} % of the edges <= 100 µs, "
      f"{fmt(100 * t['per_edge']['le_1ms'], 2)} % <= 1 ms; slowest 1 % of the edges: "
      f"{fmt(100 * t['per_edge']['top1pct_time_share'], 1)} % of the time; doublings by slots after: "
      f"{t['doubling_us_by_slots']}.")
    w("")
    w("## Ablation (time with the rule(s) off / default, same process; range over the 14 graphs, pooled)")
    w("")
    w("| bound | variant | min | median | max | pooled |")
    w("|---|---|---|---|---|---|")
    for key, a in R["ablation"].items():
        mo, v = key.split("|")
        w(f"| {mo} | {v} | {fmt(a['range'][0])} | {fmt(a['median'])} | {fmt(a['range'][1])} | {fmt(a['pooled'])} |")
    w("")
    w(f"Stage work summed over the 14 graphs (d_B, first repetition): {json.dumps(R['stage_work'])}")
    w("")
    w("## Baselines: the 10 values d_B(G_t, P_j) after every edge")
    w("")
    B = R["baselines"]
    w("| method | total | x engine | per graph | mean µs | p50 | p99 | max |")
    w("|---|---|---|---|---|---|---|---|")
    for k, name in (("d_engine", "(d) engine"), ("c1_generic_jv", "(c') generic + JV early exit"),
                    ("c_generic_textbook", "(c) generic, textbook stage")):
        b = B[k]
        pe = b["per_edge"]
        xg = b.get("x_engine_per_graph", [1, 1])
        w(f"| {name} | {fmt(b['total_seconds'], 1)} s | {fmt(b.get('x_engine', 1.0))} | {fmt(xg[0])}-{fmt(xg[1])} | "
          f"{fmt(pe['mean'], 1)} | {fmt(pe['p50'], 1)} | {fmt(pe['p99'], 1)} | {fmt(pe['max'], 0)} |")
    a = B["a_class_scratch"]
    w(f"| (a) class level from scratch (extrapolated) | {fmt(a['total_seconds'] / 3600, 1)} h | "
      f"{fmt(a['x_engine'], 0)} | {fmt(a['x_engine_per_graph'][0], 0)}-{fmt(a['x_engine_per_graph'][1], 0)} | "
      f"{fmt(a['per_edge']['mean'] * 1e6, 0)} | {fmt(a['per_edge']['p50'] * 1e6, 0)} | "
      f"{fmt(a['per_edge']['p99'] * 1e6, 0)} | {fmt(a['per_edge']['max'] * 1e6, 0)} |")
    w(f"| (a) POT solves only | {fmt(a['emd_only_total_seconds'] / 3600, 1)} h | {fmt(a['emd_only_x_engine'], 0)} "
      f"| | | | | |")
    b = B["b_vertex_scratch"]
    w(f"| (b) Riesen-Bunke square matrix, scipy (extrapolated) | {fmt(b['total_seconds'] / 3.15576e7, 1)} years | "
      f"{b['x_engine']:.2e} | | {fmt(b['per_edge']['mean'] * 1e6, 0)} | | | |")
    w("")
    w(f"Factors: {json.dumps({k: round(v, 2) for k, v in B['factors'].items()})}")
    w("")
    w("## Relaxations along the stream (cost)")
    w("")
    for k, r in R["relax_cost"].items():
        w(f"- {k}: {fmt(r['us_per_edge_pooled'], 3)} µs/edge pooled (per graph {fmt(r['us_per_edge_per_graph'][0], 3)}"
          f"-{fmt(r['us_per_edge_per_graph'][1], 3)}); engine / relaxation {fmt(r['engine_over_relax_pooled'], 1)} "
          f"(per graph {fmt(r['engine_over_relax_per_graph'][0], 1)}-{fmt(r['engine_over_relax_per_graph'][1], 1)})")
    w("")
    w("## MLB along the complete streams (every edge, 10 prototypes)")
    w("")
    m_ = R["mlb_streams"]
    w(f"Pooled: {json.dumps({k: round(v, 4) for k, v in m_['pooled'].items()})}")
    w("")
    w("| graph | mean MLB/2d_B | p10 | min | equal | last edge mean | last edge min | max of 5 / 2d_B | "
      "same nearest (MLB) | same nearest (max of 5) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for g, r in m_["per_graph"].items():
        w(f"| {g} | {fmt(r['mean'], 3)} | {fmt(r['p10'], 3)} | {fmt(r['min'], 3)} | {fmt(r['equal_share'], 3)} | "
          f"{fmt(r['last_edge_mean'], 3)} | {fmt(r['last_edge_min'], 3)} | {fmt(r['max5_mean'], 3)} | "
          f"{fmt(r['nearest_same_share'], 3)} | {fmt(r['nearest_same_share_max5'], 3)} |")
    w("")
    for reg, p in m_["predicates"].items():
        w(f"- thresholds {reg}: {json.dumps(p)}")
    w("")
    w("## Lazy certified recomputation, re-timed in the processes of the engine (lazy / engine, pooled)")
    w("")
    w("| bound | thresholds | " + " | ".join(f"q = {q}" for q in QS) + " |")
    w("|---|---|" + "---|" * len(QS))
    for mo, reg in (("dB", "final"), ("dB", "stage"), ("dBplus", "final")):
        cells = []
        for q in QS:
            x = R["lazy"][f"{mo}|{reg}|{q}"]
            cells.append(f"{fmt(x['x_engine'])} ({x['graphs_lazy_faster']}/{x['graphs_executed']})")
        w(f"| {mo} | {reg} | " + " | ".join(cells) + " |")
    w("")
    w("(in parentheses: graphs on which lazy is faster / graphs executed)")
    w("")
    w("## Hybrid: lazy + MLB screen (d_B; simulated, cost estimated)")
    w("")
    w("| thresholds | q | lazy solves | hybrid solves | lazy / engine (measured) | hybrid / engine (estimated) | "
      "graphs hybrid faster |")
    w("|---|---|---|---|---|---|---|")
    for key, h in R["hybrid"].items():
        reg, q = key.split("|")
        w(f"| {reg} | {q} | {h['lazy_solves']:,} | {h['hybrid_solves']:,} | {fmt(h['lazy_x_engine'])} | "
          f"{fmt(h['hybrid_x_engine_est'])} | {h['graphs_hybrid_faster']}/{h['graphs']} |")
    w("")
    w(f"Estimator check on the executed lazy runs with >= 100 solves: {json.dumps(R['estimator_check'])}")
    w("")
    if "checkpoints" in R:
        w(f"## Checkpoints re-timed (cost / engine): {json.dumps({k: round(v, 3) for k, v in R['checkpoints'].items()})}"
          f" (load {R['load_checkpoints']}); break-even of evenly spaced recomputations (d_B): one every "
          f"{fmt(R['checkpoint_break_even_every_k_edges']['range'][0], 0)}-"
          f"{fmt(R['checkpoint_break_even_every_k_edges']['range'][1], 0)} edges per graph")
        w("")
    w(f"## Stage bound (Proposition stages): {json.dumps(R['stage_bound'])}")
    w("")
    if "certificate" in R:
        w(f"## Certificate after every edge: {json.dumps(R['certificate'])}")
        w("")
    if "allgraphs" in R:
        w(f"## Every non-prototype StreamSpot graph (d_B, m = 10, default engine): {json.dumps(R['allgraphs'])}")
        w("")
    (OUT_DIR / "REVISION.md").write_text("\n".join(L) + "\n")


def report(work: Path) -> None:
    R = collect(work)
    (OUT_DIR / "revision.json").write_text(json.dumps(R, indent=1))
    figures(work, R)
    write_md(R)
    print((OUT_DIR / "REVISION.md").read_text())


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / "work" / "revision")
