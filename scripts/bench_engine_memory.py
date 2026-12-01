"""Memory of the engine with on-demand class slots and unpadded cost/flow arrays, against the engine before.

Before (``results/algo/engine_before.py``): the class slots of ``StreamGED`` were preallocated to 1024 and the cost,
flow and transposed-flow arrays C, F, F^T of every prototype were padded to W = max_j B_j + 1 columns, i.e.
12 m 1024 W bytes whatever the graph (72 MB at m = 10 on StreamSpot, results/leads_protocol/COST.md). After
(``src/isgad/engine.py``): the slots start at 16 and double when every slot is live, and the arrays hold the
B_j + 1 columns of each prototype side by side (12 A_cap sum_j (B_j + 1) bytes).

Same graphs, prototype banks and memory method as scripts/bench_leads_vs_isgad.py (the 14 graphs of COST.md, banks
of m = 5, 10, 20 prototypes in its work directory; fresh process per graph and configuration, bytes held by malloc
after the graph minus before, glibc mmap threshold 128 KiB, VmHWM increase while streaming).

Phases:

* ``speed`` (one process, one thread, nothing else of this script running): gids 93, 536, 338, m = 10, d_B and d_B+;
  the engine before (1024 slots, padded), the engine before with 16 initial slots (growth only) and the engine after,
  interleaved over ``--reps`` repetitions; whole graph timed (``add_edges`` with the values recorded at LEADS's
  stages, as in COST.md); 1-minute load average before and after every run; values at the stages compared.
* ``verify`` (``--workers`` processes): for every graph, model and m, (i) the memory of the engine after (fresh
  process) and (ii) the values of the engines before and after at every edge, the final flows, duals and row offsets
  of both, and the optimality certificate of the engine after.
* ``report``: results/algo/memory.json and results/algo/MEMORY.md (the memory before is read from the per-task files
  of the COST.md run, measured with the same method).

    PYTHONPATH=src python scripts/bench_engine_memory.py --phases speed,verify,report --workers 4
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_leads_vs_isgad import (  # noqa: E402
    MMAP_THRESHOLD, _libc, heap_in_use, load_bank, load_graph, loadavg, proc_status, reset_peak_rss, task_env)

WORK = ROOT / "results/leads_protocol/work/cost"
OUT = ROOT / "results/algo"
OLD_ENGINE = OUT / "engine_before.py"
MODELS = {"dB": False, "dBplus": True}
MS = (5, 10, 20)
SPEED_GIDS = (93, 536, 338)
NEW_CAP = 16


def old_engine():
    if "engine_before" not in sys.modules:
        spec = importlib.util.spec_from_file_location("engine_before", OLD_ENGINE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["engine_before"] = mod  # dataclasses look the module up while the class is created
        spec.loader.exec_module(mod)
    return sys.modules["engine_before"].StreamGED


def setup_graphs():
    return [p["gid"] for p in json.loads((WORK / "setup.json").read_text())["graphs"]]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ speed ---
def phase_speed(reps: int) -> dict:
    from isgad.engine import StreamGED

    Old = old_engine()
    bank = load_bank(WORK / "bank_m10.npz")
    cfgs = {"before": lambda one: Old(bank, onesided=one),
            "growth_only": lambda one: Old(bank, onesided=one, class_capacity=NEW_CAP),
            "after": lambda one: StreamGED(bank, onesided=one)}
    e0, _ = load_graph(WORK, SPEED_GIDS[0])
    for one in MODELS.values():
        for make in cfgs.values():
            make(one).add_edges(*(x[:1000] for x in e0))
    names = list(cfgs)
    res = {"gids": list(SPEED_GIDS), "m": 10, "reps": reps, "loadavg_start": loadavg(), "runs": []}
    for model, one in MODELS.items():
        for g in SPEED_GIDS:
            edges, rec = load_graph(WORK, g)
            n = int(edges[0].size)
            ref = None
            for rep in range(reps):
                order = names[rep % 3:] + names[:rep % 3]
                for name in order:
                    eng = cfgs[name](one)
                    gc.collect()
                    la0 = loadavg()[0]
                    t0 = time.perf_counter()
                    vals, _ = eng.add_edges(*edges, record_at=rec)
                    wall = time.perf_counter() - t0
                    la1 = loadavg()[0]
                    if ref is None:
                        ref = vals
                    r = {"model": model, "gid": g, "edges": n, "config": name, "rep": rep, "seconds": wall,
                         "edges_per_s": n / wall, "loadavg1_before": la0, "loadavg1_after": la1,
                         "same_values_at_stages": bool(np.array_equal(vals, ref)),
                         "certificate_max_violation": int(np.abs(eng.check()).max()),
                         "class_capacity": int(eng._e.ccap)}
                    res["runs"].append(r)
                    log(f"[speed] {model} g{g} rep {rep} {name}: {n / wall / 1e3:.1f} k edges/s "
                        f"(load {la0:.2f} -> {la1:.2f}) same={r['same_values_at_stages']}")
                    del eng
    res["loadavg_end"] = loadavg()
    return res


# ----------------------------------------------------------------------------------------------- verify ---
def task_verify(t: dict) -> dict:
    """Fresh process: memory of the engine after on one graph, then values before / after at every edge."""
    from isgad.engine import StreamGED

    g, model, m = t["gid"], t["model"], t["m"]
    one = MODELS[model]
    bank = load_bank(WORK / f"bank_m{m}.npz")
    edges, _ = load_graph(WORK, g)
    n = int(edges[0].size)
    w = StreamGED(bank, onesided=one)  # compiles the engine
    w.add_edges(*(x[:1000] for x in edges))
    del w
    gc.collect()
    libc = _libc()
    libc.malloc_trim(0)
    reset = reset_peak_rss()
    rss0 = proc_status("VmRSS")
    h0 = heap_in_use(libc)
    eng = StreamGED(bank, onesided=one)
    t0 = time.perf_counter()
    eng.add_edges(*edges)
    wall = time.perf_counter() - t0
    h1 = heap_in_use(libc)
    hwm = proc_status("VmHWM")
    e = eng._e
    live = e.active[: e.nactive]
    nnz = sum(int(np.count_nonzero(eng.blocks(j)[1][live])) for j in range(m))
    out = {"gid": g, "model": model, "m": m, "edges": n, "vertices": int(e.nv), "live_bytes": h1 - h0,
           "peak_rss_increase_bytes": hwm - rss0, "hwm_reset": reset, **eng.memory(),
           "flow_nonzeros_live_rows": nnz, "flow_entries_live_rows": int(live.size * e.Wt),
           "seconds_memory_pass": wall}
    final_new = eng.values_half()
    del eng, e, live
    gc.collect()
    # values at every edge, engine before (default: 1024 slots, padded) against engine after (default)
    Old = old_engine()
    rec = np.arange(1, n + 1, dtype=np.int64)
    new = StreamGED(bank, onesided=one)
    vn, sn = new.add_edges(*edges, record_at=rec)
    old = Old(bank, onesided=one)
    vo, so = old.add_edges(*edges, record_at=rec)
    a, b = new._e, old._e
    k = min(int(a.ccap), int(b.ccap))
    same_state = bool(a.nactive == b.nactive and np.array_equal(a.active[: a.nactive], b.active[: b.nactive])
                      and np.array_equal(a.u[:, :k], b.u[:, :k]) and np.array_equal(a.roff[:, :k], b.roff[:, :k])
                      and np.array_equal(a.v, b.v) and np.array_equal(a.FE, b.FE) and np.array_equal(a.uE, b.uE))
    live = a.active[: a.nactive]
    for j in range(m):
        nc = int(a.B[j]) + 1
        Cj, Fj, FTj = new.blocks(j)
        same_state &= bool(np.array_equal(Fj[:k], b.F[j, :k, :nc]) and np.array_equal(FTj[:, :k], b.FT[j, :nc, :k])
                           and np.array_equal(Cj[live], b.C[j, live, :nc]))
    out.update({"value_differences_every_edge": int(np.count_nonzero(vn != vo)),
                "size_differences_every_edge": int(np.count_nonzero(sn != so)),
                "values_compared": int(vn.size), "same_final_flows_duals": same_state,
                "final_equals_memory_pass": bool(np.array_equal(final_new, vn[-1])),
                "certificate_max_violation_after": int(np.abs(new.check()).max()),
                "class_capacity_before": int(b.ccap)})
    return out


def run_task(python: str, t: dict, out: Path) -> dict:
    if out.exists():
        return json.loads(out.read_text())
    tmp = out.with_suffix(".tmp")
    cmd = [python, str(Path(__file__).resolve()), "--task-json", json.dumps(t), "--task-out", str(tmp)]
    subprocess.run(cmd, check=True, env=task_env({"MALLOC_MMAP_THRESHOLD_": MMAP_THRESHOLD}), cwd=str(ROOT))
    os.replace(tmp, out)
    return json.loads(out.read_text())


def phase_verify(python: str, workers: int, work: Path) -> None:
    d = work / "verify"
    d.mkdir(parents=True, exist_ok=True)
    sizes = {p["gid"]: p["edges"] for p in json.loads((WORK / "setup.json").read_text())["graphs"]}
    tasks = [{"gid": g, "model": mo, "m": m} for g in setup_graphs() for mo in MODELS for m in MS]
    tasks.sort(key=lambda t: -sizes[t["gid"]] * t["m"])

    def one(t):
        return run_task(python, t, d / f"{t['model']}_m{t['m']}_g{t['gid']}.json")

    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, tasks)):
            log(f"[verify] {i + 1}/{len(tasks)} {r['model']} m={r['m']} g{r['gid']}: "
                f"{r['live_bytes'] / 1e6:.1f} MB, cap {r['class_capacity']}, "
                f"diffs {r['value_differences_every_edge']}, state {r['same_final_flows_duals']}")


# ----------------------------------------------------------------------------------------------- report ---
def mb(x: float) -> str:
    """MiB (2^20 bytes), the unit of the "MB" of results/leads_protocol/COST.md."""
    return f"{x / 2**20:.1f}"


def phase_report(work: Path) -> dict:
    graphs = json.loads((WORK / "setup.json").read_text())["graphs"]
    gids = [p["gid"] for p in graphs]
    act = {p["gid"]: p["activity"] for p in graphs}
    V = {}
    for f in sorted((work / "verify").glob("*.json")):
        r = json.loads(f.read_text())
        V[(r["model"], r["m"], r["gid"])] = r
    B = {}
    for f in sorted((WORK / "isgad_mem").glob("*.json")):
        r = json.loads(f.read_text())
        B[(r["model"], r["m"], r["gid"])] = r
    speed = json.loads((work / "speed.json").read_text()) if (work / "speed.json").exists() else None
    per = []
    for model in MODELS:
        for m in MS:
            for g in gids:
                a, b = V[(model, m, g)], B[(model, m, g)]
                per.append({"model": model, "m": m, "gid": g, "activity": act[g], "edges": a["edges"],
                            "vertices": a["vertices"], "live_classes": a["live_classes"],
                            "before_live_bytes": b["live_bytes"], "before_class_capacity": b["class_capacity"],
                            "before_W": b["W"], "before_cost_flow_bytes": b["cost_flow_matrices_bytes"],
                            "before_peak_rss_increase_bytes": b["peak_rss_increase_bytes"],
                            "after_live_bytes": a["live_bytes"], "after_class_capacity": a["class_capacity"],
                            "after_columns": a["columns"], "after_cost_flow_bytes": a["cost_flow_bytes"],
                            "after_arrays_bytes": a["arrays_bytes"],
                            "after_peak_rss_increase_bytes": a["peak_rss_increase_bytes"],
                            "ratio_live_bytes": b["live_bytes"] / a["live_bytes"],
                            "flow_nonzeros_live_rows": a["flow_nonzeros_live_rows"],
                            "flow_entries_live_rows": a["flow_entries_live_rows"],
                            "value_differences_every_edge": a["value_differences_every_edge"],
                            "values_compared": a["values_compared"],
                            "same_final_flows_duals": a["same_final_flows_duals"],
                            "certificate_max_violation_after": a["certificate_max_violation_after"]})
    summary = {}
    for model in MODELS:
        for m in MS:
            rows = [r for r in per if r["model"] == model and r["m"] == m]
            bl = np.array([r["before_live_bytes"] for r in rows], float)
            al = np.array([r["after_live_bytes"] for r in rows], float)
            ap = np.array([r["after_peak_rss_increase_bytes"] for r in rows], float)
            bp = np.array([r["before_peak_rss_increase_bytes"] for r in rows], float)
            summary[f"{model}_m{m}"] = {
                "before_live_bytes_median": float(np.median(bl)), "before_live_bytes_min": float(bl.min()),
                "before_live_bytes_max": float(bl.max()), "after_live_bytes_median": float(np.median(al)),
                "after_live_bytes_min": float(al.min()), "after_live_bytes_max": float(al.max()),
                "after_peak_rss_increase_median": float(np.median(ap)), "after_peak_rss_increase_max": float(ap.max()),
                "before_peak_rss_increase_median": float(np.median(bp)),
                "before_peak_rss_increase_max": float(bp.max()),
                "ratio_median": float(np.median(bl / al)), "ratio_min": float((bl / al).min()),
                "ratio_max": float((bl / al).max()),
                "after_class_capacities": sorted({r["after_class_capacity"] for r in rows}),
                "columns": rows[0]["after_columns"], "W": rows[0]["before_W"],
                "value_differences_every_edge": int(sum(r["value_differences_every_edge"] for r in rows)),
                "values_compared": int(sum(r["values_compared"] for r in rows)),
                "all_same_final_flows_duals": all(r["same_final_flows_duals"] for r in rows),
                "max_certificate_violation_after": max(r["certificate_max_violation_after"] for r in rows)}
    res = {"method": {"graphs": "the 14 StreamSpot graphs of results/leads_protocol/COST.md",
                      "banks": "results/leads_protocol/work/cost/bank_m{5,10,20}.npz (prototypes of COST.md)",
                      "memory": "fresh process per graph and configuration: malloc bytes in use after streaming the "
                                "whole graph minus before (mallinfo2 uordblks + hblkhd), MALLOC_MMAP_THRESHOLD_ = "
                                "131072; peak: VmHWM increase while streaming (reset through /proc/self/clear_refs); "
                                "before: the per-task files of the COST.md run (same method, engine before)",
                      "engine_before": "results/algo/engine_before.py (1024 preallocated class slots, cost and flow "
                                       "arrays padded to W columns per prototype)",
                      "engine_after": f"src/isgad/engine.py (class_capacity = {NEW_CAP} initial slots doubling when "
                                      "full, unpadded columns)",
                      "verification": "values (half units) of both engines after every edge, final flows, duals and "
                                      "row offsets, optimality certificate of the engine after"},
           "machine": {"cpu": _cpu(), "python": platform.python_version()},
           "summary": summary, "per_graph": per, "speed": _speed_summary(speed) if speed else None}
    leads = json.loads((ROOT / "results/leads_protocol/cost.json").read_text())["leads"]["memory"]
    res["vs_leads_m10"] = [r["after_live_bytes"] / leads[str(r["gid"])]["live_bytes"] for r in per
                           if r["model"] == "dB" and r["m"] == 10]
    (OUT / "memory.json").write_text(json.dumps(res, indent=1))
    write_markdown(res, OUT / "MEMORY.md")
    return res


def write_markdown(res: dict, path: Path) -> None:
    S, per, sp = res["summary"], res["per_graph"], res["speed"]
    lines = []
    w = lines.append
    w("# Engine memory: class slots on demand, unpadded cost/flow blocks\n")
    w("Generated by `scripts/bench_engine_memory.py` (raw numbers: `memory.json`). Machine: "
      f"{res['machine']['cpu']} (WSL2, 16 logical CPUs, shared with other jobs: the 1-minute load average is "
      "given next to every timing).\n")
    w("**Change.** `StreamGED` (`src/isgad/engine.py`) used to preallocate 1024 class slots and to pad the cost, "
      "flow and transposed-flow arrays C, F, F^T of every prototype to W = max_j B_j + 1 columns: 12 m 1024 W bytes "
      "whatever the graph. Now the slots start at `class_capacity = 16` and double when every slot is live (the "
      "live state is copied), and each prototype j has its own block of A_cap x (B_j + 1) entries: 12 A_cap "
      "sum_j (B_j + 1) bytes. Slots are handed out and recycled in the same order whatever the capacity, so the "
      "flows, duals and values do not depend on it. The engine before is kept in `results/algo/engine_before.py`.\n")
    s10 = S["dB_m10"]
    w(f"**Summary (d_B, m = 10, 14 StreamSpot graphs).** Live state per graph {mb(s10['before_live_bytes_median'])} "
      f"MiB before, {mb(s10['after_live_bytes_median'])} MiB after (median; max {mb(s10['after_live_bytes_max'])} "
      f"MiB), i.e. {s10['ratio_median']:.2f}x less (min {s10['ratio_min']:.2f}x); peak while streaming "
      f"{mb(s10['before_peak_rss_increase_median'])} MiB before, {mb(s10['after_peak_rss_increase_median'])} MiB after "
      f"(max {mb(s10['after_peak_rss_increase_max'])}); same values at every edge; same speed (after / before "
      f"{min(d['after_over_before'] for d in sp['per_graph']):.3f} to "
      f"{max(d['after_over_before'] for d in sp['per_graph']):.3f} on 3 graphs, d_B and d_B+). The memory now grows "
      f"with the number of live branch classes (at most 571 here), but stays {min(res['vs_leads_m10']):.1f} to "
      f"{max(res['vs_leads_m10']):.1f} times the live state of LEADS (M = 25 prototypes) on the same graph "
      "(COST.md).\n" if sp else "")
    tot_d = sum(S[k]["value_differences_every_edge"] for k in S)
    tot_n = sum(S[k]["values_compared"] for k in S)
    same = all(S[k]["all_same_final_flows_duals"] for k in S)
    cert = max(S[k]["max_certificate_violation_after"] for k in S)
    w("## Exactness\n")
    w(f"Engine before (1024 slots, padded) against engine after (default), the 14 graphs of "
      f"`results/leads_protocol/COST.md`, d_B and d_B+, m = 5, 10 and 20 (84 runs): **{tot_d} differing values out of "
      f"{tot_n:,}** (m values in half units after every edge); same final flows, duals and row offsets in every run: "
      f"{same}; optimality certificate of the engine after (dual feasibility, complementary slackness, balance, "
      f"value): max violation {cert}. Tests: `tests/test_engine.py::test_engine_growth_every_switch_combination` "
      "(slots grown from 1 to at least 32, all 16 combinations of the ablation switches, d_B and d_B+, same values "
      "after every edge and same state after every doubling as an engine that never grows, from-scratch optimum), "
      "`test_engine_default_capacity_and_memory` and `tests/test_onesided.py::"
      "test_onesided_growth_zero_on_subgraphs_and_exact`.\n")
    if sp:
        w("## Speed (m = 10)\n")
        w(f"One process, one thread, the three engines interleaved over {sp['reps']} repetitions (whole graph timed, "
          "`add_edges` with the values recorded at LEADS's stages as in COST.md); median edges/s, and the 1-minute "
          "load average range over the runs of the cell. *growth only*: the engine before with 16 initial slots "
          "(padded blocks), to separate the two parts of the change.\n")
        w("| model | gid | edges | before | growth only | after | after / before | load (1 min) |")
        w("|---|---|---|---|---|---|---|---|")
        for d in sp["per_graph"]:
            la = [x for c in ("before", "growth_only", "after") for p in d[c]["loadavg1"] for x in p]
            w(f"| {'d_B' if d['model'] == 'dB' else 'd_B+'} | {d['gid']} | {d['edges']:,} | "
              f"{d['before']['edges_per_s_median'] / 1e3:.1f} k | {d['growth_only']['edges_per_s_median'] / 1e3:.1f} k"
              f" | {d['after']['edges_per_s_median'] / 1e3:.1f} k | {d['after_over_before']:.3f} | "
              f"{min(la):.2f} to {max(la):.2f} |")
        r = [d["after_over_before"] for d in sp["per_graph"]]
        w(f"\nAfter / before: {min(r):.3f} to {max(r):.3f} (median {np.median(r):.3f}); same values at every stage "
          f"in every run: {all(d['same_values_at_stages'] for d in sp['per_graph'])}.\n")
    w("## Memory per graph\n")
    w("Same method as COST.md: fresh process per graph and configuration, bytes held by malloc after streaming the "
      "whole graph minus before (live state at the end of the graph), glibc mmap threshold 128 KiB; *peak*: increase "
      "of the resident set (VmHWM) while streaming; after, it is reached during the last doubling, when the old and "
      "the new version of one of C, F, F^T coexist (they are replaced one at a time). Before: the per-task files of "
      "the COST.md run (engine before, same method). MiB = 2^20 bytes (the \"MB\" of COST.md); median [min, max] over "
      "the 14 graphs.\n")
    w("| model | m | columns sum_j (B_j + 1) (padded m W) | before (MiB) | after (MiB) | before / after | "
      "peak before (MiB) | peak after (MiB) | slots after |")
    w("|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for m in MS:
            s = S[f"{model}_m{m}"]
            w(f"| {'d_B' if model == 'dB' else 'd_B+'} | {m} | {s['columns']:,} ({m * s['W']:,}) | "
              f"{mb(s['before_live_bytes_median'])} [{mb(s['before_live_bytes_min'])}, "
              f"{mb(s['before_live_bytes_max'])}] | {mb(s['after_live_bytes_median'])} "
              f"[{mb(s['after_live_bytes_min'])}, {mb(s['after_live_bytes_max'])}] | {s['ratio_median']:.2f} "
              f"[{s['ratio_min']:.2f}, {s['ratio_max']:.2f}] | {mb(s['before_peak_rss_increase_median'])} "
              f"[max {mb(s['before_peak_rss_increase_max'])}] | {mb(s['after_peak_rss_increase_median'])} "
              f"[max {mb(s['after_peak_rss_increase_max'])}] | {', '.join(map(str, s['after_class_capacities']))} |")
    w("\nPer graph, d_B, m = 10 (d_B+ has the same class slots and arrays: `memory.json`):\n")
    w("| gid | activity | edges | live classes at the end | slots after | before (MiB) | after (MiB) | after, C F F^T "
      "(MiB) | peak before (MiB) | peak after (MiB) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in per:
        if r["model"] == "dB" and r["m"] == 10:
            w(f"| {r['gid']} | {r['activity']} | {r['edges']:,} | {r['live_classes']} | {r['after_class_capacity']} | "
              f"{mb(r['before_live_bytes'])} | {mb(r['after_live_bytes'])} | {mb(r['after_cost_flow_bytes'])} | "
              f"{mb(r['before_peak_rss_increase_bytes'])} | {mb(r['after_peak_rss_increase_bytes'])} |")
    rows = [r for r in per if r["model"] == "dB" and r["m"] == 10]
    share = np.median([r["after_cost_flow_bytes"] / r["after_live_bytes"] for r in rows])
    dens = np.median([r["flow_nonzeros_live_rows"] / r["flow_entries_live_rows"] for r in rows])
    slack = np.median([r["after_class_capacity"] / r["live_classes"] for r in rows])
    w(f"\nC, F and F^T are still a median {100 * share:.1f} % of the live bytes (d_B, m = 10). The two remaining "
      f"factors: the doubling leaves a median {slack:.2f} slots per live class at the end (the graphs with 534 to "
      "571 live classes get 1024 slots), and F, F^T are dense although a median "
      f"{100 * dens:.2f} % of the entries of F on live rows are nonzero at the end of the graph; neither is changed "
      "here.\n")
    var = layout_variants()
    if var:
        w("## Implementation note: layout variants tried\n")
        r0 = list(var[0][2].values())
        w("The unpadded arrays were first indexed as one (slot, sum_j (B_j + 1)) matrix with signed indices "
          "`C[r, coff[j] + c]`: numba then keeps its negative-index check inside the O(B) loops (the index is not "
          f"provably non-negative) and the engine was {100 * (1 - max(r0)):.0f} to {100 * (1 - min(r0)):.0f} % "
          "slower (our reading of the cause, not profiled). Slicing a row view per call removes the check "
          "but costs a reference-counted array per call; one block per prototype indexed with unsigned offsets "
          "(adopted) has neither cost. A second detail concerns the transient peak of a doubling: allocating the new "
          "C, F, F^T together holds the old and the new arrays at once (3/2 of the new arrays); replacing them one "
          "after the other inside one method did not help fully, because numba releases the references a jitclass "
          "method takes only when the method returns (one doubling from 512 to 1024 slots, m = 10, resident set "
          "above the start: 42.8 MiB); each is now read, copied and replaced in its own method (34.2 MiB, as "
          "predicted, 2/3 of the new arrays, if each old array is released when replaced; peak 7/6 of the new "
          "arrays). "
          "Edges/s relative to the engine before, measured in the same process "
          "(interleaved; logs in `results/algo/layout_variants/`; medians of 2 or 3 runs; load 1 to 4.3):\n")
        w("| variant | log | d_B 93 | d_B 338 | d_B 536 | d_B+ 93 | d_B+ 338 | d_B+ 536 |")
        w("|---|---|---|---|---|---|---|---|")
        for name, log_, rel in var:
            cells = [f"{rel[k]:.3f}" if k in rel else "" for k in
                     [("dB", 93), ("dB", 338), ("dB", 536), ("dBplus", 93), ("dBplus", 338), ("dBplus", 536)]]
            w(f"| {name} | `{log_}` | " + " | ".join(cells) + " |")
        w("")
    path.write_text("\n".join(lines) + "\n")


VARIANTS = [("one matrix, signed indices", "signed_index_2d.log", "after"),
            ("one matrix, row views", "views_2d.log", "engine_views"),
            ("blocks, row views", "views_blocks.log", "engine_block"),
            ("blocks, unsigned indices (adopted)", "unsigned_blocks.log", "engine_u64")]


def layout_variants() -> list:
    import re

    d = OUT / "layout_variants"
    if not d.exists():
        return []
    pat = re.compile(r"(dBplus|dB) g(\d+) rep ?(\d+) (\w+): ([\d.]+) k")
    out = []
    for name, f, cfg in VARIANTS:
        if not (d / f).exists():
            continue
        runs = {}
        for line in (d / f).read_text().splitlines():
            mt = pat.search(line)
            if mt:
                runs.setdefault((mt.group(1), int(mt.group(2)), mt.group(4)), []).append(float(mt.group(5)))
        rel = {(mo, g): float(np.median(v) / np.median(runs[(mo, g, "before")]))
               for (mo, g, c), v in runs.items() if c == cfg and (mo, g, "before") in runs}
        out.append((name, f, rel))
    return out


def _cpu() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def _speed_summary(speed: dict) -> dict:
    out = {"loadavg_start": speed["loadavg_start"], "loadavg_end": speed["loadavg_end"], "reps": speed["reps"],
           "runs": speed["runs"], "per_graph": []}
    for model in MODELS:
        for g in speed["gids"]:
            rows = [r for r in speed["runs"] if r["model"] == model and r["gid"] == g]
            d = {"model": model, "gid": g, "edges": rows[0]["edges"]}
            for c in ("before", "growth_only", "after"):
                x = [r for r in rows if r["config"] == c]
                d[c] = {"edges_per_s_median": float(np.median([r["edges_per_s"] for r in x])),
                        "edges_per_s_all": [r["edges_per_s"] for r in x],
                        "loadavg1": [[r["loadavg1_before"], r["loadavg1_after"]] for r in x],
                        "class_capacity": x[0]["class_capacity"]}
            d["after_over_before"] = d["after"]["edges_per_s_median"] / d["before"]["edges_per_s_median"]
            d["growth_only_over_before"] = d["growth_only"]["edges_per_s_median"] / d["before"]["edges_per_s_median"]
            d["same_values_at_stages"] = all(r["same_values_at_stages"] for r in rows)
            d["certificate_max_violation"] = max(r["certificate_max_violation"] for r in rows)
            out["per_graph"].append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", default="speed,verify,report")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--work", default=str(ROOT / "results/algo/work"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--task-json", default=None)
    ap.add_argument("--task-out", default=None)
    a = ap.parse_args()
    if a.task_json:
        Path(a.task_out).write_text(json.dumps(task_verify(json.loads(a.task_json)), indent=1))
        return
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    phases = a.phases.split(",")
    if "speed" in phases:
        (work / "speed.json").write_text(json.dumps(phase_speed(a.reps), indent=1))
    if "verify" in phases:
        phase_verify(a.python, a.workers, work)
    if "report" in phases:
        phase_report(work)
        log(f"[report] {OUT / 'memory.json'}")


if __name__ == "__main__":
    main()
