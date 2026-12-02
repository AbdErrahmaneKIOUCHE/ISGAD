"""UNICORN SC-1 / SC-2: the 24 engine runs of ``scripts/gate0.py engine`` repeated with the final engine.

The runs of results/gate0/sc1.json and sc2.json ("engine") and of engine_sparse_rows_sc1.json / _sc2.json were made
on 30 November 2026 with the engine of that date (the latter patched by results/gate0/engine_sparse_rows.patch). This
script streams the same graphs against the same prototypes with ``src/isgad/engine.py`` as committed (class slots
that start at 16 and double, unpadded per-prototype blocks, label supports in the row builder), and checks that the
values at every checkpoint and every counter equal those of the earlier runs.

Same as ``gate0.py engine``: fold 0 of the UNICORN protocol; test graphs = the median benign, the median attack and
the largest benign test graph; prototypes = m in {5, 10} complete benign training graphs at evenly spaced quantiles of
the edge count (``gate0.pick_prototypes``); both cost models (d_B, one-sided d_B+); checkpoints 1k, 10k, 100k, 300k
edges and the complete graph; wall time of ``add_edges`` over the whole graph, compilation excluded (warm-up on a
throw-away engine); optimality certificate at the last edge of every run; from-scratch value (``gate0.fast_classes``,
``gate0.d_branch_chunked``: own grouping into classes, cost matrix in chunks, network simplex of POT) for the first
test graph and the first prototype of each bank.

Differences: one pool for both datasets, fewer runs at a time (``--workers``, default 4), longest runs first; the
memory is read with ``StreamGED.memory()`` (arrays at every checkpoint and at the end) and as the VmHWM increase of the
process while streaming (peak, doublings of the slot arrays included); the 1-minute load average before and after
every run; the commit and the SHA-256 of src/isgad/engine.py.

    PYTHONPATH=src python scripts/unicorn_final_engine.py run --workers 4
    PYTHONPATH=src python scripts/unicorn_final_engine.py run --workers 8 --max-edges 20000 --tag smoke   # quick test
    PYTHONPATH=src python scripts/unicorn_final_engine.py report

Outputs: results/gate0/final_engine_sc1.json, final_engine_sc2.json and FINAL_ENGINE.md (per-run files in
results/gate0/work/final_engine/, git-ignored).
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import gate0  # noqa: E402
from gate0 import CHECKPOINTS, MODELS, N_ATTACK, N_BENIGN, DATASETS, d_branch_chunked, fast_classes  # noqa: E402

OUT = ROOT / "results" / "gate0"
WORK = OUT / "work" / "final_engine"
ENGINE = ROOT / "src" / "isgad" / "engine.py"
NAMES = ("sc1", "sc2")
TITLES = {"sc1": "SC-1", "sc2": "SC-2"}
GIB = 2 ** 30

_G: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loadavg() -> List[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def proc_status(key: str) -> int:
    """Bytes of a field of /proc/self/status (VmRSS, VmHWM)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return 0


def reset_peak_rss() -> bool:
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def provenance() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    import numba

    return {"commit": git("rev-parse", "HEAD"), "engine_py_modified": bool(git("status", "--porcelain", str(ENGINE))),
            "engine_py_sha256": hashlib.sha256(ENGINE.read_bytes()).hexdigest(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "numba": numba.__version__}


# --------------------------------------------------------------------------------------------- one run ---
def run_task(task: dict) -> dict:
    """Streams one graph through the final StreamGED against one prototype bank; measures at the checkpoints."""
    from isgad.engine import StreamGED, make_bank

    name, gid, protos, model = task["name"], task["gid"], task["protos"], task["model"]
    onesided = MODELS[model]
    es = _G["es"][name]
    bank = make_bank([_G["classes"][name][p] for p in protos], es.L)
    n_full = es.num_edges(gid)
    n = min(n_full, task["max_edges"]) if task["max_edges"] else n_full
    edges = es.edges(gid, n)
    w = StreamGED(bank, onesided=onesided)  # warm-up compile on a throw-away engine
    w.add_edges(*(a[:100] for a in edges))
    del w
    gc.collect()
    load_before = loadavg()
    peak_reset = reset_peak_rss()
    rss0 = proc_status("VmRSS")
    eng = StreamGED(bank, onesided=onesided)
    marks = sorted(set([q for q in CHECKPOINTS if q < n] + list(range(task["trace_every"], n, task["trace_every"]))
                       + [n]))
    points, trace = [], []
    t_total, a = 0.0, 0
    for b in marks:
        t = time.perf_counter()
        eng.add_edges(*(x[a:b] for x in edges))
        t_total += time.perf_counter() - t
        st = {k: int(v) for k, v in eng.stats().items()}
        trace.append({"edges": b, "vertices": eng.num_vertices, "live_classes": st["live_classes"],
                      "seconds": round(t_total, 3)})
        a = b
        if b in CHECKPOINTS or b == n:
            points.append({"edges": b, "vertices": eng.num_vertices, "live_classes": st["live_classes"],
                           "seconds": t_total, "stats": st, "values_half": [int(x) for x in eng.values_half()],
                           "memory": eng.memory()})
    prev = (0, 0.0)
    for p in points:  # segments between checkpoints
        p["segment_from"] = prev[0]
        p["segment_edges_per_s"] = round((p["edges"] - prev[0]) / max(p["seconds"] - prev[1], 1e-9), 1)
        prev = (p["edges"], p["seconds"])
    hwm = proc_status("VmHWM")
    load_after = loadavg()
    mem = eng.memory()
    out = {"name": name, "gid": int(gid), "attack": gid >= N_BENIGN, "model": model, "m": len(protos),
           "prototypes": [int(p) for p in protos],
           "prototype_classes": [int(bank.offsets[j + 1] - bank.offsets[j]) for j in range(bank.m)],
           "L": int(es.L), "edges": n, "edges_of_graph": n_full, "seconds": t_total,
           "us_per_edge": 1e6 * t_total / max(n, 1), "edges_per_s": n / max(t_total, 1e-9),
           "us_per_edge_prototype": 1e6 * t_total / max(n, 1) / bank.m, "memory": mem,
           "peak_rss_increase_bytes": (hwm - rss0) if peak_reset else None, "rss_before_bytes": rss0,
           "load_before": load_before, "load_after": load_after,
           "stats": {k: int(v) for k, v in eng.stats().items()}, "points": points, "trace": trace,
           "values_half": [int(v) for v in eng.values_half()]}
    t = time.perf_counter()
    out["check_max_violation"] = int(np.abs(eng.check()).max())
    out["check_seconds"] = time.perf_counter() - t
    if task["verify"]:
        t = time.perf_counter()
        G = fast_classes(es, gid, n)
        t_cls = time.perf_counter() - t
        H = _G["classes"][name][protos[0]]
        v, tc, te = d_branch_chunked(G, H, onesided)
        out["from_scratch"] = {"prototype": int(protos[0]), "value_half": v,
                               "engine_value_half": int(eng.values_half()[0]), "equal": v == int(eng.values_half()[0]),
                               "classes": [int(G.size), int(H.size)], "classes_s": t_cls, "cost_matrix_s": tc,
                               "network_simplex_s": te}
    return out


def _task_file(work: Path, t: dict) -> Path:
    return work / f"{t['name']}_{t['gid']}_{t['model'].replace('+', 'plus')}_m{len(t['protos'])}.json"


def _run_and_save(t: dict) -> dict:
    r = run_task(t)
    _task_file(Path(t["work"]), t).write_text(json.dumps(r, indent=1, default=float))
    return r


# ---------------------------------------------------------------------------------------- run phase ---
def earlier(name: str) -> dict:
    """The earlier engine runs (unmodified engine: values and counters; sparse-row patch: times)."""
    E = json.loads((OUT / f"{name}.json").read_text())["engine"]
    S = json.loads((OUT / f"engine_sparse_rows_{name}.json").read_text())["engine"]
    return {"unmodified": E, "sparse_rows": S}


def phase_run(workers: int, max_edges: Optional[int], trace_every: int, tag: str) -> None:
    work = WORK / tag
    work.mkdir(parents=True, exist_ok=True)
    _G["es"], _G["classes"] = {}, {}
    tasks, setup = [], {}
    for name in NAMES:
        es = gate0._load(name)
        _G["es"][name] = es
        E = earlier(name)
        folds = DATASETS[name]["protocols"]["random5"]()
        test_benign = folds[0]
        train = [g for g in range(N_BENIGN) if g not in set(test_benign)]
        tb = sorted(test_benign, key=lambda g: (es.num_edges(g), g))
        ta = sorted(range(N_BENIGN, N_BENIGN + N_ATTACK), key=lambda g: (es.num_edges(g), g))
        picks = [tb[len(tb) // 2], ta[len(ta) // 2], tb[-1]]
        protos = {m: gate0.pick_prototypes(es, train, m) for m in (5, 10)}
        # the same graphs and prototypes as the earlier runs
        assert picks == E["unmodified"]["test_graphs"] == E["sparse_rows"]["test_graphs"], (name, picks)
        for m, ps in protos.items():
            assert ps == [p["gid"] for p in E["unmodified"]["prototypes"][str(m)]], (name, m, ps)
        _G["classes"][name] = {}
        for p in sorted(set(p for ps in protos.values() for p in ps)):
            _G["classes"][name][p] = fast_classes(es, p)
        log(f"{name}: test graphs {picks}, prototypes {protos}")
        setup[name] = {"test_graphs": picks, "prototypes": {str(m): ps for m, ps in protos.items()}}
        expected = {(r["gid"], r["model"], r["m"]): r["seconds"] for r in E["sparse_rows"]["runs"]}
        for m in (5, 10):
            for model in MODELS:
                for i, g in enumerate(picks):
                    tasks.append({"name": name, "gid": g, "protos": protos[m], "model": model, "verify": i == 0,
                                  "trace_every": trace_every, "max_edges": max_edges, "work": str(work),
                                  "expected_s": expected[(g, model, m)]})
    todo = [t for t in tasks if not _task_file(work, t).exists()]
    todo.sort(key=lambda t: -t["expected_s"])  # longest first (times of the earlier runs)
    log(f"{len(tasks)} runs, {len(todo)} to do, {workers} at a time")
    (work / "setup.json").write_text(json.dumps({"setup": setup, "workers": workers, "max_edges": max_edges,
                                                 "trace_every": trace_every, "provenance": provenance(),
                                                 "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=1))
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(min(workers, max(1, len(todo))), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_run_and_save, todo):
            fs = r.get("from_scratch")
            log(f"{r['name']} gid {r['gid']} {r['model']} m={r['m']}: {r['edges']:,} edges, "
                f"{r['us_per_edge']:.1f} us/edge ({r['edges_per_s']:.0f} edges/s), "
                f"{r['memory']['arrays_bytes'] / GIB:.2f} GiB, check {r['check_max_violation']}, "
                f"load {r['load_before'][0]:.1f}/{r['load_after'][0]:.1f}"
                + (f", from scratch equal {fs['equal']}" if fs else "") + f" ({time.perf_counter() - t0:.0f} s)")
    s = json.loads((work / "setup.json").read_text())
    s["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    s["wall_seconds"] = time.perf_counter() - t0
    (work / "setup.json").write_text(json.dumps(s, indent=1))


# ------------------------------------------------------------------------------------- comparisons ---
def compare(r: dict, E: dict) -> dict:
    """Values at every common checkpoint and counters against the earlier runs of the same graph, model and m."""
    old = next(x for x in E["unmodified"]["runs"] if (x["gid"], x["model"], x["m"]) == (r["gid"], r["model"], r["m"]))
    sp = next(x for x in E["sparse_rows"]["runs"] if (x["gid"], x["model"], x["m"]) == (r["gid"], r["model"], r["m"]))
    res = {}
    for label, ref in (("unmodified", old), ("sparse_rows", sp)):  # each series separately
        c = {"checkpoints": 0, "values_compared": 0, "values_differing": 0, "counters_compared": 0,
             "counters_differing": 0, "differing_counters": []}
        by_edges = {p["edges"]: p for p in ref["points"]}
        for p in r["points"]:
            q = by_edges.get(p["edges"])
            if q is None:
                continue
            c["checkpoints"] += 1
            c["values_compared"] += len(p["values_half"])
            c["values_differing"] += int(sum(a != b for a, b in zip(p["values_half"], q["values_half"])))
            for k in sorted(set(p["stats"]) & set(q["stats"])):
                c["counters_compared"] += 1
                if p["stats"][k] != q["stats"][k]:
                    c["counters_differing"] += 1
                    c["differing_counters"].append([p["edges"], k, p["stats"][k], q["stats"][k]])
        res[label] = c
    res["earlier_us_per_edge"] = sp["us_per_edge"]
    res["earlier_unpatched_us_per_edge"] = old["us_per_edge"]
    res["earlier_engine_bytes"] = sp["engine_bytes"]
    res["earlier_engine_bytes_peak"] = sp["engine_bytes_peak"]
    res["speedup_vs_earlier"] = sp["us_per_edge"] / r["us_per_edge"] if r["edges"] == sp["edges"] else None
    if "from_scratch" in r and "from_scratch" in old and r["edges"] == old["edges"]:
        res["from_scratch_same_as_earlier"] = r["from_scratch"]["value_half"] == old["from_scratch"]["value_half"]
    return res


def derived(r: dict) -> dict:
    """Columns of the table: two end-vertex updates per edge and prototype; pops per stage."""
    st = r["stats"]
    updates = 2 * r["edges"] * r["m"]
    return {"stage_share": st["stages"] / updates, "pops_per_stage": st["pops"] / max(st["stages"], 1),
            "classes": r["points"][-1]["live_classes"], "gib": r["memory"]["arrays_bytes"] / GIB,
            "cost_flow_gib": r["memory"]["cost_flow_bytes"] / GIB,
            "peak_gib": (r["peak_rss_increase_bytes"] or 0) / GIB, "slots": r["memory"]["class_capacity"]}


# ------------------------------------------------------------------------------------------- report ---
def _n(x, d=0) -> str:
    return f"{x:,.{d}f}"


def phase_report(tag: str) -> None:
    work = WORK / tag
    s = json.loads((work / "setup.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted(work.glob("sc*_*.json"))]
    order = {(n, g): i for n in NAMES for i, g in enumerate(s["setup"][n]["test_graphs"])}
    runs.sort(key=lambda r: (r["name"], r["m"], list(MODELS).index(r["model"]), order[(r["name"], r["gid"])]))
    for r in runs:
        r["derived"] = derived(r)
        r["comparison"] = compare(r, earlier(r["name"]))
    suffix = "" if tag == "full" else f"_{tag}"
    for name in NAMES:
        rs = [r for r in runs if r["name"] == name]
        (OUT / f"final_engine_{name}{suffix}.json").write_text(json.dumps(
            {"note": "scripts/unicorn_final_engine.py: the 24 UNICORN engine runs of gate0.py repeated with the final "
                     "engine (src/isgad/engine.py as committed); same graphs, prototypes and checkpoints as "
                     f"results/gate0/{name}.json and engine_sparse_rows_{name}.json.",
             "setup": s["setup"][name], "workers": s["workers"], "max_edges": s["max_edges"],
             "trace_every": s["trace_every"], "provenance": s["provenance"], "started": s.get("started"),
             "finished": s.get("finished"), "wall_seconds": s.get("wall_seconds"), "runs": rs},
            indent=1, default=float))
    L = [f"# UNICORN with the final engine{'' if tag == 'full' else f' ({tag})'}", "",
         "Generated by `scripts/unicorn_final_engine.py`. The 24 engine runs of `scripts/gate0.py engine` "
         "(results/gate0/GATE0.md; Section S6.10 of the supplementary material) repeated with the final engine "
         "(`src/isgad/engine.py` as committed): same test graphs (fold 0), prototypes, checkpoints and cost models. "
         "Time: wall time of `add_edges` over the whole graph, compilation excluded. Stages: share of the "
         "end-vertex updates (2 per edge and prototype) that ran a stage. GiB: arrays of the engine at the end "
         "(`StreamGED.memory()`); peak: VmHWM increase of the process while streaming (doublings included).", ""]
    p = s["provenance"]
    L += [f"* Commit {p['commit']}, src/isgad/engine.py modified: {p['engine_py_modified']}, SHA-256 "
          f"{p['engine_py_sha256']}.",
          f"* {p['cpu']}, {p['logical_cpus']} logical CPUs, {p['platform']}; Python {p['python']}, numpy "
          f"{p['numpy']}, numba {p['numba']}.",
          f"* {s['workers']} runs at a time (one process per run); started {s.get('started')}, finished "
          f"{s.get('finished')}" + (f", {s['wall_seconds'] / 3600:.2f} h wall." if s.get("wall_seconds") else "."),
          f"* 1-minute load average before and after every run: "
          f"{min(min(r['load_before'][0], r['load_after'][0]) for r in runs):.2f} to "
          f"{max(max(r['load_before'][0], r['load_after'][0]) for r in runs):.2f}.", ""]
    L += ["| scenario | graph | edges | classes | bound | m | µs/edge | edges/s | stages (%) | pops/stage | GiB | "
          "slots | peak GiB | earlier µs/edge | earlier GiB | speed-up | check |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        d, c = r["derived"], r["comparison"]
        L.append(f"| {TITLES[r['name']]} | {r['gid']} | {_n(r['edges'])} | {_n(d['classes'])} | {r['model']} | "
                 f"{r['m']} | {_n(r['us_per_edge'])} | {_n(r['edges_per_s'])} | {100 * d['stage_share']:.1f} | "
                 f"{d['pops_per_stage']:.1f} | {d['gib']:.2f} | {_n(d['slots'])} | {d['peak_gib']:.2f} | "
                 f"{_n(c['earlier_us_per_edge'])} | {c['earlier_engine_bytes'] / GIB:.2f} | "
                 + (f"{c['speedup_vs_earlier']:.2f}" if c["speedup_vs_earlier"] else "-")
                 + f" | {r['check_max_violation']} |")
    L += ["", "**Same results as the earlier engine.** Values and counters of the final engine at every checkpoint "
              "against each earlier series (`sc1.json` / `sc2.json`: unmodified engine of 30 November 2026; "
              "`engine_sparse_rows_sc*.json`: the same engine with `engine_sparse_rows.patch`):", ""]
    for label in ("unmodified", "sparse_rows"):
        c = [r["comparison"][label] for r in runs]
        L.append(f"* {label}: {sum(x['checkpoints'] for x in c):,} checkpoints, "
                 f"{sum(x['values_compared'] for x in c):,} values compared, "
                 f"{sum(x['values_differing'] for x in c):,} differ; "
                 f"{sum(x['counters_compared'] for x in c):,} counter readings compared, "
                 f"{sum(x['counters_differing'] for x in c):,} differ.")
    L += [f"* Largest certificate violation at the last edge: {max(r['check_max_violation'] for r in runs)}.", ""]
    L += ["**From scratch** (first test graph, first prototype of each bank):", "",
          "| scenario | graph | bound | m | classes | value (half units) | engine | equal | same as earlier | "
          "cost matrix s | network simplex s | total / (engine µs per edge and prototype) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f = r.get("from_scratch")
        if not f:
            continue
        tot = f["cost_matrix_s"] + f["network_simplex_s"]
        L.append(f"| {TITLES[r['name']]} | {r['gid']} | {r['model']} | {r['m']} | {f['classes'][0]:,} x "
                 f"{f['classes'][1]:,} | {f['value_half']:,} | {f['engine_value_half']:,} | {f['equal']} | "
                 f"{r['comparison'].get('from_scratch_same_as_earlier', '-')} | {f['cost_matrix_s']:.2f} | "
                 f"{f['network_simplex_s']:.2f} | {tot / (r['us_per_edge_prototype'] * 1e-6):,.0f} |")
    L += ["", "**Ranges** (for the text):", ""]
    for m in (5, 10):
        for model in MODELS:
            rs = [r for r in runs if r["m"] == m and r["model"] == model]
            if not rs:
                continue
            us = [r["us_per_edge"] for r in rs]
            usp = [r["us_per_edge_prototype"] for r in rs]
            sh = [100 * r["derived"]["stage_share"] for r in rs]
            pp = [r["derived"]["pops_per_stage"] for r in rs]
            g = [r["derived"]["gib"] for r in rs]
            pk = [r["derived"]["peak_gib"] for r in rs]
            sp = [r["comparison"]["speedup_vs_earlier"] for r in rs if r["comparison"]["speedup_vs_earlier"]]
            L.append(f"* {model}, m = {m}: {min(us):,.0f} to {max(us):,.0f} µs/edge ({min(usp):.1f} to {max(usp):.1f}"
                     f" per edge and prototype); stages {min(sh):.1f} to {max(sh):.1f} %; pops/stage {min(pp):.2f} to "
                     f"{max(pp):.2f}; arrays {min(g):.3f} to {max(g):.3f} GiB, peak {min(pk):.3f} to {max(pk):.3f} GiB"
                     + (f"; speed-up over the earlier engine {min(sp):.2f} to {max(sp):.2f}" if sp else ""))
    allsp = [r["comparison"]["speedup_vs_earlier"] for r in runs if r["comparison"]["speedup_vs_earlier"]]
    if allsp:
        L.append(f"* all runs: speed-up over the earlier engine {min(allsp):.2f} to {max(allsp):.2f} (median "
                 f"{float(np.median(allsp)):.2f}); total engine time {sum(r['seconds'] for r in runs) / 3600:.2f} h "
                 f"against {sum(r['comparison']['earlier_us_per_edge'] * r['edges'] for r in runs) / 3.6e9:.2f} h")
    (OUT / f"FINAL_ENGINE{suffix.upper()}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-edges", type=int, default=None, help="stream only the first edges of every graph (test)")
    ap.add_argument("--trace-every", type=int, default=50000)
    ap.add_argument("--tag", default="full", help="work subdirectory (and output suffix unless 'full')")
    a = ap.parse_args()
    if "run" in a.what:
        phase_run(a.workers, a.max_edges, a.trace_every, a.tag)
    if "report" in a.what:
        phase_report(a.tag)


if __name__ == "__main__":
    main()
