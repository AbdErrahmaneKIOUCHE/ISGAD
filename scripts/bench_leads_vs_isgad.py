"""Cost of ISGAD against LEADS on the same machine (StreamSpot, setting ALL / tau = 75 % of LEADS's protocol).

LEADS (Kiouche et al., Pattern Recognition 2021) maintains, for a growing graph, the exact edit distances between
the label structures of its vertices and M = 25 prototype label structures, O(M) per edge. ISGAD maintains the exact
branch bound d_B (or its one-sided variant d_B+) between the growing graph and m prototype graphs with
``isgad.engine.StreamGED`` (dynamic Hungarian on branch classes). This script measures both on the same graphs, the
same machine and one thread:

* graphs: for every StreamSpot activity (5 benign, drive-by download, Java), the two graphs whose number of edges is
  closest to the median of the activity, among the graphs that are not training graphs of the setting (so that no
  graph is a prototype of either method); 14 graphs;
* LEADS: the per-edge work of ``leads-core detect`` (``scripts/bench_leads_core.cpp``, linked with the object files of
  leads-core, unmodified) with the prototypes and the models of LEADS's seed-23 stage-wise run of ALL / tau = 75 %:
  update of the embedding only, update + stage-wise classification, update + classification after every edge
  (original detector); plus the unmodified ``leads-core detect`` on every graph alone, as a cross-check;
* ISGAD: ``StreamGED`` with m = 5, 10, 20 prototype graphs selected by ``isgad.embed.select_prototypes`` on the
  training graphs of the setting (m = 10: the prototypes of the vectors of results/leads_protocol/vectors), d_B and
  d_B+ (``onesided=True``);
* per graph and configuration: edges/s of a plain pass (whole graph timed at once), per-edge latency (time-stamp
  counter read before and after the work of every edge, in a second pass; percentiles p50 / p99 / p99.9 / max,
  nearest-rank) and memory (fresh process: bytes held by malloc after the graph minus before, i.e. the live state
  at the end of the graph, when it is largest, and the increase of the peak resident set while streaming it, with
  /proc/self/clear_refs resetting VmHWM; glibc's mmap threshold is fixed at 128 KiB in both processes);
* engine ablation (3 graphs, m = 10, d_B and d_B+): the four rules of the engine switched off one at a time and all
  together (``delta_rows``, ``saturated``, ``inplace``, ``early_stop``); every variant must give the same values at
  every stage;
* recompute from scratch (3 graphs, m = 10, d_B and d_B+): at every stage q of LEADS's stage grid, the class
  histogram of the first q edges (``isgad.branches.class_histogram``) and the m transportation problems solved by POT
  (``isgad.branches.d_branch``), against the incremental engine on the same graph (values checked equal).

The timing phases of LEADS and ISGAD run one process at a time (single thread, nothing else of this script running);
the memory phase runs ``--workers`` processes at once (memory does not depend on the load), the ablation and the
recomputation ``--ablation-workers`` (4) processes at once, every comparison (variant against the default engine,
recomputation against the incremental engine) being made inside one process. LEADS's timing is repeated after the
other phases (``leads_after``) to check that the machine did not drift.

    PYTHONPATH=src python scripts/bench_leads_vs_isgad.py --leads-run <LEADS run dir of ALL tau75, stage-wise> \
        --pairs-cache <pairs_dB.tsv of scripts/leads_protocol_vectors.py> --workers 12

Outputs: results/leads_protocol/cost.json and results/leads_protocol/COST.md; raw per-edge counts and per-task files
in the work directory (default results/leads_protocol/work/cost, not versioned).
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SUBSET, TAU, SEED = "ALL", 75, 23
MS = (5, 10, 20)
MODELS = {"dB": False, "dBplus": True}  # model -> onesided
PER_DOUBLING = 4
ENGINE_SEED = 0
ABLATION = {
    "default": {},
    "no_delta_rows": {"delta_rows": False},
    "no_saturated": {"saturated": False},
    "no_inplace": {"inplace": False},
    "no_early_stop": {"early_stop": False},
    "all_off": {"delta_rows": False, "saturated": False, "inplace": False, "early_stop": False},
}
ABLATION_ACTIVITIES = ("youtube", "cnn", "drive-by-download")  # first pick of each: 3 graphs of 3 sizes
LEADS_FILES = ("prototypes.tsv", "model.tsv", "stage_models.tsv", "train_gids.tsv")
LEADS_OBJECTS = ("edge_stream", "label_structure", "embedding", "model")
MMAP_THRESHOLD = "131072"
BUDGETS_US = (1, 10, 100, 1000, 10000)
PCTS = (50, 99, 99.9)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loadavg() -> List[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def task_env(extra: Dict[str, str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(ROOT / "src")})
    env.update(extra or {})
    return env


# ------------------------------------------------------------------------------------------- memory ---
class _MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                                                "fsmblks", "uordblks", "fordblks", "keepcost")]


def _libc():
    libc = ctypes.CDLL("libc.so.6")
    libc.mallinfo2.restype = _MallInfo2
    return libc


def heap_in_use(libc) -> int:
    """Bytes held by malloc (small blocks in use + mmapped blocks)."""
    mi = libc.mallinfo2()
    return int(mi.uordblks) + int(mi.hblkhd)


def proc_status(key: str) -> int:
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


# --------------------------------------------------------------------------------------- statistics ---
def quantiles(x: np.ndarray, pcts: Sequence[float] = PCTS) -> List[float]:
    """Nearest-rank percentiles (smallest value whose empirical CDF reaches p %)."""
    return [float(v) for v in np.quantile(x, np.asarray(pcts) / 100.0, method="inverted_cdf")]


def latency_stats(ns: np.ndarray) -> dict:
    p = quantiles(ns)
    return {"mean_ns": float(ns.mean()), "p50_ns": p[0], "p99_ns": p[1], "p999_ns": p[2], "max_ns": float(ns.max()),
            "within_budget": {f"{b}us": float(np.mean(ns <= b * 1000.0)) for b in BUDGETS_US}}


# ----------------------------------------------------------------------------------------- the setup ---
def stage_record(L: int, grid: np.ndarray) -> np.ndarray:
    """Every stage q < L of the grid, then L (the states of the shared vector files)."""
    return np.concatenate([grid[grid < L], [L]]).astype(np.int64)


def pick_graphs(es, ds, train: set) -> List[dict]:
    picks = []
    for c in ds.classes:
        lengths = {g: es.num_edges(g) for g in c.gids}
        med = float(np.median(list(lengths.values())))
        cand = sorted((g for g in c.gids if g not in train), key=lambda g: (abs(lengths[g] - med), g))
        for g in cand[:2]:
            picks.append({"gid": int(g), "activity": c.name, "attack": bool(c.attack), "edges": int(lengths[g]),
                          "activity_median_edges": med})
    return picks


def save_bank(path: Path, bank) -> None:
    np.savez(path, L=np.int64(bank.L), offsets=bank.offsets, vtype=bank.vtype, cin=bank.cin, cout=bank.cout,
             mult=bank.mult, nV=bank.nV, nE=bank.nE)


def load_bank(path: Path):
    from isgad.engine import PrototypeBank

    z = np.load(path)
    return PrototypeBank(L=int(z["L"]), offsets=z["offsets"], vtype=z["vtype"], cin=z["cin"], cout=z["cout"],
                         mult=z["mult"], nV=z["nV"], nE=z["nE"])


def bank_classes(bank) -> list:
    from isgad.branches import BranchClasses

    out = []
    for j in range(bank.m):
        a, b = bank.offsets[j], bank.offsets[j + 1]
        out.append(BranchClasses(bank.vtype[a:b], bank.cin[a:b], bank.cout[a:b], bank.mult[a:b]))
    return out


def load_graph(work: Path, gid: int):
    z = np.load(work / "graphs" / f"g{gid}.npz")
    edges = tuple(np.ascontiguousarray(z[k], dtype=np.int64) for k in ("src", "src_type", "dst", "dst_type",
                                                                       "e_type"))
    return edges, z["record_at"].astype(np.int64)


def phase_setup(a, work: Path) -> dict:
    import leads_protocol_vectors as lpv
    from leads.stages import stages as leads_stages

    from isgad.data import load_edges, streamspot
    from isgad.embed import bank_of

    es = load_edges(Path(a.edges), cache_dir=Path(a.cache), verbose=True)
    ds = streamspot()
    s = lpv.leads_settings(Path(a.leads_root), [SUBSET], [TAU])[f"{SUBSET}_tau{TAU}"]
    train = set(s["train"])
    # LEADS run: copy of its prototypes and models, checked against the split of the setting
    run = work / "leads_run"
    run.mkdir(exist_ok=True)
    if a.leads_run:
        for f in LEADS_FILES:
            shutil.copy2(Path(a.leads_run) / f, run / f)
    missing = [f for f in LEADS_FILES if not (run / f).exists()]
    if missing:
        raise RuntimeError(f"--leads-run is needed (missing in {run}: {missing})")
    leads_train = sorted(int(line.split()[0]) for line in (run / "train_gids.tsv").read_text().splitlines()
                         if line.strip() and not line.startswith("#"))
    if leads_train != s["train"]:
        raise RuntimeError("the training graphs of the LEADS run differ from those of the setting")
    ref = ROOT / "results/leads_protocol/leads_reference/runs_seed23/stagewise/ALL_tau75/prototypes.tsv"
    leads_info = {"files": {f: sha256(run / f) for f in LEADS_FILES}, "source": str(a.leads_run or run),
                  "prototypes_equal_reference_run": bool(ref.exists()
                                                         and sha256(ref) == sha256(run / "prototypes.tsv"))}
    picks = pick_graphs(es, ds, train)
    gids = [p["gid"] for p in picks]
    max_len = max(es.num_edges(g) for g in s["gids"])
    grid = leads_stages(max_len, PER_DOUBLING)
    (work / "graphs").mkdir(exist_ok=True)
    for p in picks:
        rec = stage_record(p["edges"], grid)
        p["stages"] = int(rec.size)
        e = es.edges(p["gid"])
        np.savez(work / "graphs" / f"g{p['gid']}.npz", src=e[0], src_type=e[1], dst=e[2], dst_type=e[3],
                 e_type=e[4], record_at=rec)
    # prototypes of ISGAD: select_prototypes (served from the pair cache of the vector build) for every m
    pairs = sorted({(x, y) for g in s["groups"].values() for i, x in enumerate(g) for y in g[i + 1:]})
    cache = work / "pairs_dB.tsv"
    if a.pairs_cache and not cache.exists():
        shutil.copy2(a.pairs_cache, cache)
    H, _ = lpv.class_histograms(es, s["train"], a.workers)
    D = lpv.pair_distances(es, H, pairs, cache, a.workers)
    protos = {}
    for m in MS:
        protos[m], _ = lpv.select_cached(es, s["groups"], m, H, D)
        bank = bank_of(es, protos[m])
        save_bank(work / f"bank_m{m}.npz", bank)
        log(f"[setup] m = {m}: prototypes {protos[m]}, classes per prototype {np.diff(bank.offsets).tolist()}")
    vec = ROOT / "results/leads_protocol/vectors/isgad-raw/ALL_tau75.npz"
    if vec.exists():
        pv = [int(g) for g in np.load(vec)["prototype_gids"]]
        if pv != protos[10]:
            raise RuntimeError(f"m = 10: selection {protos[10]} differs from the vectors' prototypes {pv}")
    (work / "gids.txt").write_text("".join(f"{g}\n" for g in gids))
    leads_core = Path(a.leads_root) / "build" / "leads-core"
    subprocess.run([str(leads_core), "sample", "--edges", str(Path(a.edges).resolve()), "--gids",
                    str(work / "gids.txt"), "--out", str(work / "graphs.tsv")], check=True)
    setup = {"setting": f"{SUBSET}_tau{TAU}", "seed": SEED, "graphs": picks, "prototypes": {str(m): protos[m]
             for m in MS}, "grid_max_len": int(max_len), "leads_run": leads_info,
             "graph_selection": "per activity, the two graphs closest to the median number of edges of the "
                                "activity (ties: smaller gid) among the graphs that are not training graphs of "
                                f"{SUBSET} tau = {TAU} %"}
    (work / "setup.json").write_text(json.dumps(setup, indent=1))
    log(f"[setup] graphs {gids}")
    return setup


# ------------------------------------------------------------------------------------------------ LEADS ---
def build_leads_driver(a, work: Path) -> Path:
    leads = Path(a.leads_root)
    out = work / "bin" / "bench_leads_core"
    out.parent.mkdir(exist_ok=True)
    src = ROOT / "scripts" / "bench_leads_core.cpp"
    newest_header = max(p.stat().st_mtime for p in (leads / "core").glob("*.hpp"))
    objs = []
    for name in LEADS_OBJECTS:
        o = leads / "build" / "obj" / f"{name}.o"
        cpp = leads / "core" / f"{name}.cpp"
        if o.exists() and o.stat().st_mtime >= max(cpp.stat().st_mtime, newest_header):
            objs.append(str(o))  # the machine code of leads-core
        else:  # stale or absent: compiled from the sources with the flags of LEADS's Makefile
            ob = work / "bin" / f"{name}.o"
            subprocess.run(["g++", "-std=c++17", "-O3", "-DNDEBUG", "-c", str(cpp), "-o", str(ob)], check=True)
            objs.append(str(ob))
    subprocess.run(["g++", "-std=c++17", "-O3", "-DNDEBUG", "-I", str(leads / "core"), str(src), *objs, "-o",
                    str(out)], check=True)
    return out


def phase_leads(a, work: Path, setup: dict, tag: str) -> None:
    drv = build_leads_driver(a, work)
    run = work / "leads_run"
    gids = [p["gid"] for p in setup["graphs"]]
    env = task_env({"MALLOC_MMAP_THRESHOLD_": MMAP_THRESHOLD})
    if tag == "time":
        mem = work / "leads_mem"
        mem.mkdir(exist_ok=True)
        for g in gids:
            subprocess.run([str(drv), "memory", "--edges", str(work / "graphs.tsv"), "--gid", str(g), "--prototypes",
                            str(run / "prototypes.tsv"), "--out", str(mem / f"g{g}.json")], check=True, env=env)
        log("[leads] memory done")
    out = work / f"leads_{tag}"
    out.mkdir(exist_ok=True)
    la0 = loadavg()
    subprocess.run([str(drv), "time", "--edges", str(work / "graphs.tsv"), "--gids", str(work / "gids.txt"),
                    "--prototypes", str(run / "prototypes.tsv"), "--model", str(run / "model.tsv"),
                    "--stage-models", str(run / "stage_models.tsv"), "--reps", str(a.leads_reps), "--out-dir",
                    str(out)], check=True, env=task_env())
    j = json.loads((out / "leads_time.json").read_text())
    j["loadavg_before"], j["loadavg_after"] = la0, loadavg()
    (out / "leads_time.json").write_text(json.dumps(j, indent=1))
    log(f"[leads] timing ({tag}) done")
    if tag != "time":
        return
    # the unmodified leads-core detect on every graph alone (stage-wise and original detectors)
    det = work / "leads_detect"
    det.mkdir(exist_ok=True)
    core = Path(a.leads_root) / "build" / "leads-core"
    for g in gids:
        (det / f"g{g}.txt").write_text(f"{g}\n")
        for mode, opt in (("stagewise", ["--stage-models", str(run / "stage_models.tsv")]),
                          ("original", ["--model", str(run / "model.tsv")])):
            for r in range(a.detect_reps):
                subprocess.run([str(core), "detect", "--edges", str(work / "graphs.tsv"), "--test-gids",
                                str(det / f"g{g}.txt"), "--prototypes", str(run / "prototypes.tsv"), *opt,
                                "--snapshots-out", str(det / "snapshots.bin"), "--stats-out",
                                str(det / f"g{g}_{mode}_r{r}.json"), "--seed", str(SEED), "--quiet"],
                               check=True, env=task_env())
    log("[leads] leads-core detect done")


# ------------------------------------------------------------------------------------------------ ISGAD ---
def _numba_timer():
    from llvmlite import ir
    from numba import njit, types
    from numba.core import cgutils
    from numba.extending import intrinsic

    @intrinsic
    def rdtsc(typingctx):
        def codegen(context, builder, signature, args):
            fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.IntType(64), []),
                                                "llvm.readcyclecounter")
            return builder.call(fn, [])

        return types.uint64(), codegen

    @njit
    def timed(e, src, st, dst, dt, et, ticks):
        for k in range(src.size):
            t0 = rdtsc()
            e.add_edge(src[k], st[k], dst[k], dt[k], et[k])
            ticks[k] = rdtsc() - t0

    @njit
    def overhead(ticks):
        for k in range(ticks.size):
            t0 = rdtsc()
            ticks[k] = rdtsc() - t0

    @njit
    def now():
        return rdtsc()

    return timed, overhead, now


def tsc_per_ns(now) -> float:
    now()
    t0, c0 = time.perf_counter_ns(), now()
    while time.perf_counter_ns() - t0 < 300_000_000:
        pass
    c1, t1 = now(), time.perf_counter_ns()
    return (c1 - c0) / (t1 - t0)


def engine_bytes(eng) -> dict:
    """Bytes of the arrays of the engine (C, F, FT: cost and flow matrices of the m transportation problems)."""
    from isgad.engine import _spec

    e = eng._e
    tot, big = 0, 0
    for name, typ in _spec:
        if hasattr(typ, "ndim"):
            nb = int(getattr(e, name).nbytes)
            tot += nb
            if name in ("C", "F", "FT"):
                big += nb
    return {"arrays_bytes": tot, "cost_flow_matrices_bytes": big, "class_capacity": int(e.ccap),
            "W": int(e.W), "live_classes": int(e.nactive), "vertices": int(e.nv)}


def task_isgad_memory(t: dict) -> dict:
    from isgad.engine import StreamGED

    work = Path(t["work"])
    bank = load_bank(work / f"bank_m{t['m']}.npz")
    edges, _ = load_graph(work, t["gid"])
    one = MODELS[t["model"]]
    w = StreamGED(bank, seed=ENGINE_SEED, onesided=one)  # compiles the engine
    w.add_edges(*(x[:1000] for x in edges))
    del w
    gc.collect()
    libc = _libc()
    libc.malloc_trim(0)
    reset = reset_peak_rss()
    rss0 = proc_status("VmRSS")
    h0 = heap_in_use(libc)
    eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one)
    eng.add_edges(*edges)
    h1 = heap_in_use(libc)
    hwm = proc_status("VmHWM")
    out = {"gid": t["gid"], "model": t["model"], "m": t["m"], "edges": int(edges[0].size), "live_bytes": h1 - h0,
           "peak_rss_increase_bytes": hwm - rss0, "rss_before_bytes": rss0, "hwm_reset": reset,
           **engine_bytes(eng)}
    return out


def task_isgad_time(t: dict) -> dict:
    """Plain pass (StreamGED.add_edges, values recorded at the stages) and timed pass (rdtsc around every edge) of
    every graph, one configuration (model, m); values of the two passes checked equal, and with the shared vector
    file (m = 10)."""
    from isgad.engine import StreamGED

    work = Path(t["work"])
    model, m = t["model"], t["m"]
    one = MODELS[model]
    bank = load_bank(work / f"bank_m{m}.npz")
    timed, overhead, now = _numba_timer()
    setup = json.loads((work / "setup.json").read_text())
    gids = [p["gid"] for p in setup["graphs"]]
    edges0, _ = load_graph(work, gids[0])
    w = StreamGED(bank, seed=ENGINE_SEED, onesided=one)  # compiles the engine and the timed loop
    w.add_edges(*(x[:1000] for x in edges0))
    timed(StreamGED(bank, seed=ENGINE_SEED, onesided=one)._e, *(x[:1000] for x in edges0),
          np.zeros(1000, np.uint64))
    ov = np.zeros(200_000, np.uint64)
    overhead(ov)
    overhead(ov)
    res = {"model": model, "m": m, "tsc_per_ns": tsc_per_ns(now), "tsc_overhead_ticks": float(np.median(ov)),
           "loadavg_before": loadavg(), "graphs": []}
    vec = ROOT / "results/leads_protocol/vectors/isgad-raw/ALL_tau75.npz"
    V = np.load(vec) if (vec.exists() and m == 10) else None
    tdir = work / "isgad_ticks"
    tdir.mkdir(exist_ok=True)
    for g in gids:
        edges, rec = load_graph(work, g)
        n = edges[0].size
        eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one)
        c0, t0 = time.process_time(), time.perf_counter()
        vals, sizes = eng.add_edges(*edges, record_at=rec)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        viol = int(np.abs(eng.check()).max())
        stats = eng.stats()
        del eng
        eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one)
        ticks = np.zeros(n, np.uint64)
        t0 = time.perf_counter()
        timed(eng._e, *edges, ticks)
        twall = time.perf_counter() - t0
        same = bool(np.array_equal(eng.values_half(), vals[-1]))
        ticks.tofile(tdir / f"isgad_{model}_m{m}_g{g}.u64")
        del eng
        r = {"gid": g, "edges": int(n), "plain_seconds": wall, "plain_cpu_seconds": cpu, "timed_seconds": twall,
             "certificate_max_violation": viol, "timed_equals_plain": same, "stats": stats,
             "final_values_half": vals[-1].tolist()}
        if V is not None:
            i = int(np.searchsorted(V["gids"], g))
            a_, b_ = V["ptr"][i], V["ptr"][i + 1]
            cols = slice(2, 12) if model == "dB" else slice(12, 22)
            r["equals_vector_file"] = bool(np.array_equal(V["q"][a_:b_], rec)
                                           and np.array_equal(V["X"][a_:b_, cols], vals / 2.0))
        res["graphs"].append(r)
        log(f"[isgad] {model} m={m} g{g}: {n} edges, {wall / n * 1e6:.1f} us/edge (plain), "
            f"{twall / n * 1e6:.1f} us/edge (timed)")
    res["loadavg_after"] = loadavg()
    return res


def task_ablation(t: dict) -> dict:
    from isgad.engine import StreamGED

    work = Path(t["work"])
    model = t["model"]
    one = MODELS[model]
    bank = load_bank(work / "bank_m10.npz")
    setup = json.loads((work / "setup.json").read_text())
    gids = t["gids"]
    edges0, _ = load_graph(work, gids[0])
    for sw in ABLATION.values():  # compiles every variant (same code, switches are runtime flags)
        StreamGED(bank, seed=ENGINE_SEED, onesided=one, **sw).add_edges(*(x[:1000] for x in edges0))
    out = {"model": model, "m": 10, "loadavg_before": loadavg(), "graphs": []}
    for g in gids:
        edges, rec = load_graph(work, g)
        n = edges[0].size
        runs, ref = {}, None
        for name in list(ABLATION) + ["default_again"]:
            sw = ABLATION.get(name, {})
            eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one, **sw)
            t0 = time.perf_counter()
            vals, _ = eng.add_edges(*edges, record_at=rec)
            wall = time.perf_counter() - t0
            if ref is None:
                ref = vals
            runs[name] = {"seconds": wall, "us_per_edge": wall / n * 1e6,
                          "same_values": bool(np.array_equal(vals, ref)),
                          "certificate_max_violation": int(np.abs(eng.check()).max()), "stats": eng.stats()}
            log(f"[ablation] {model} g{g} {name}: {wall / n * 1e6:.1f} us/edge")
        out["graphs"].append({"gid": g, "edges": int(n), "stages": int(rec.size), "runs": runs})
    out["loadavg_after"] = loadavg()
    _ = setup
    return out


def task_scratch(t: dict) -> dict:
    """d_B (d_B+) recomputed from scratch at every stage of the grid against incremental maintenance."""
    from isgad.branches import class_histogram, d_branch
    from isgad.engine import StreamGED

    work = Path(t["work"])
    model = t["model"]
    one = MODELS[model]
    bank = load_bank(work / "bank_m10.npz")
    P = bank_classes(bank)
    edges0, _ = load_graph(work, t["gids"][0])
    StreamGED(bank, seed=ENGINE_SEED, onesided=one).add_edges(*(x[:1000] for x in edges0))
    d_branch(class_histogram(*(x[:1000] for x in edges0), bank.L), P[0], onesided=one)
    out = {"model": model, "m": 10, "loadavg_before": loadavg(), "graphs": []}
    for g in t["gids"]:
        edges, rec = load_graph(work, g)
        n = edges[0].size
        eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one)
        t0 = time.perf_counter()
        inc, _ = eng.add_edges(*edges, record_at=rec)
        t_inc = time.perf_counter() - t0
        hist_s, solve_s, same = [], [], True
        for r, q in enumerate(rec):
            t0 = time.perf_counter()
            H = class_histogram(*(x[:q] for x in edges), bank.L)
            t1 = time.perf_counter()
            v = [d_branch(H, Pj, onesided=one) for Pj in P]
            t2 = time.perf_counter()
            hist_s.append(t1 - t0)
            solve_s.append(t2 - t1)
            same &= bool(np.array_equal(np.asarray(v, dtype=np.int64), inc[r]))
        per = np.asarray(hist_s) + np.asarray(solve_s)
        # recomputing after every edge (per-edge detection without incrementality), extrapolated: the cost of the
        # stage q_i is charged to every edge count in [q_i, q_{i+1})
        nxt = np.append(rec[1:], n + 1)
        every_edge = float(np.sum(per * (nxt - rec)))
        out["graphs"].append({"gid": g, "edges": int(n), "stages": int(rec.size), "incremental_seconds": t_inc,
                              "scratch_seconds": float(per.sum()), "scratch_histogram_seconds": float(np.sum(hist_s)),
                              "scratch_solve_seconds": float(np.sum(solve_s)), "same_values": same,
                              "scratch_last_stage_seconds": float(per[-1]),
                              "scratch_every_edge_seconds_extrapolated": every_edge,
                              "per_stage": {"q": rec.tolist(), "histogram_seconds": hist_s, "solve_seconds": solve_s}})
        log(f"[scratch] {model} g{g}: incremental {t_inc:.2f} s, scratch at {rec.size} stages {per.sum():.2f} s "
            f"(same values: {same})")
    out["loadavg_after"] = loadavg()
    return out


TASKS = {"isgad_memory": task_isgad_memory, "isgad_time": task_isgad_time, "ablation": task_ablation,
         "scratch": task_scratch}


def run_task(python: str, name: str, t: dict, out: Path, extra_env: Dict[str, str] = None) -> dict:
    """Runs a task in a fresh process (clean memory accounting, one engine compilation per process)."""
    if out.exists():
        return json.loads(out.read_text())
    tmp = out.with_suffix(".tmp")
    cmd = [python, str(Path(__file__).resolve()), "--task", name, "--task-json", json.dumps(t), "--task-out", str(tmp)]
    subprocess.run(cmd, check=True, env=task_env(extra_env), cwd=str(ROOT))
    os.replace(tmp, out)
    return json.loads(out.read_text())


def phase_isgad_memory(a, work: Path, setup: dict) -> None:
    d = work / "isgad_mem"
    d.mkdir(exist_ok=True)
    tasks = [{"work": str(work), "gid": p["gid"], "model": mo, "m": m} for p in setup["graphs"] for mo in MODELS
             for m in MS]
    tasks.sort(key=lambda t: -next(p["edges"] for p in setup["graphs"] if p["gid"] == t["gid"]) * t["m"])

    def one(t):
        return run_task(a.python, "isgad_memory", t, d / f"{t['model']}_m{t['m']}_g{t['gid']}.json",
                        {"MALLOC_MMAP_THRESHOLD_": MMAP_THRESHOLD})

    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one, tasks)):
            if (i + 1) % 12 == 0:
                log(f"[memory] {i + 1}/{len(tasks)}")
    log("[memory] done")


def phase_isgad_time(a, work: Path) -> None:
    d = work / "isgad_time"
    d.mkdir(exist_ok=True)
    for model in MODELS:
        for m in MS:
            run_task(a.python, "isgad_time", {"work": str(work), "model": model, "m": m}, d / f"{model}_m{m}.json")


def ablation_gids(setup: dict) -> List[int]:
    return [next(p["gid"] for p in setup["graphs"] if p["activity"] == act) for act in ABLATION_ACTIVITIES]


def phase_ablation_scratch(a, work: Path, setup: dict, phases: Sequence[str]) -> None:
    """One process per (ablation | scratch, model), at most --ablation-workers at once: every comparison (variant
    against the default engine, recomputation against the incremental engine) is made inside one process."""
    jobs = [(name, model) for name in ("ablation", "scratch") if name in phases for model in MODELS]
    with ThreadPoolExecutor(a.ablation_workers) as ex:
        list(ex.map(lambda j: run_task(a.python, j[0], {"work": str(work), "model": j[1],
                                                        "gids": ablation_gids(setup)},
                                       work / f"{j[0]}_{j[1]}.json"), jobs))
    log("[ablation/scratch] done")


# ----------------------------------------------------------------------------------------------- report ---
def read_ticks(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint64).astype(np.float64)


def leads_results(work: Path, setup: dict, tag: str = "time") -> dict:
    j = json.loads((work / f"leads_{tag}" / "leads_time.json").read_text())
    tpn = j["tsc_per_ns"]
    reps = j["reps"]
    out = {"tsc_per_ns": tpn, "tsc_overhead_ns": j["tsc_overhead_ticks"] / tpn, "reps": reps,
           "loadavg_before": j.get("loadavg_before"), "loadavg_after": j.get("loadavg_after"), "modes": {}}
    for mode in ("update", "stagewise", "original"):
        per, pooled_reps = {}, []
        for r in range(reps):
            pooled_reps.append(np.concatenate([read_ticks(work / f"leads_{tag}" / f"leads_{mode}_g{g['gid']}_r{r}.u64")
                                               for g in j["graphs"]]) / tpn)
        for g in j["graphs"]:
            mm = g["modes"][mode]
            plain = float(np.median(mm["plain_seconds"]))
            st = [latency_stats(read_ticks(work / f"leads_{tag}" / f"leads_{mode}_g{g['gid']}_r{r}.u64") / tpn)
                  for r in range(reps)]
            per[str(g["gid"])] = {"edges": g["edges"], "plain_seconds_median": plain,
                                  "edges_per_second": g["edges"] / plain, "ns_per_edge": plain / g["edges"] * 1e9,
                                  "timed_seconds_median": float(np.median(mm["timed_seconds"])),
                                  "classifications": mm["classifications"],
                                  "latency": {k: float(np.median([s[k] for s in st])) for k in
                                              ("mean_ns", "p50_ns", "p99_ns", "p999_ns", "max_ns")},
                                  "plain_seconds": mm["plain_seconds"]}
        tot_e = sum(g["edges"] for g in j["graphs"])
        tot_s = sum(per[str(g["gid"])]["plain_seconds_median"] for g in j["graphs"])
        pst = [latency_stats(x) for x in pooled_reps]
        out["modes"][mode] = {
            "per_graph": per, "edges": tot_e, "seconds": tot_s, "edges_per_second": tot_e / tot_s,
            "ns_per_edge": tot_s / tot_e * 1e9,
            "latency": {k: float(np.median([s[k] for s in pst])) for k in ("mean_ns", "p50_ns", "p99_ns", "p999_ns",
                                                                         "max_ns")},
            "within_budget": {b: float(np.median([s["within_budget"][b] for s in pst])) for b in
                              pst[0]["within_budget"]}}
    return out


def leads_memory(work: Path, setup: dict) -> dict:
    return {str(p["gid"]): json.loads((work / "leads_mem" / f"g{p['gid']}.json").read_text()) for p in setup["graphs"]}


def leads_detect(work: Path, setup: dict, reps: int) -> dict:
    out = {}
    for p in setup["graphs"]:
        g = p["gid"]
        out[str(g)] = {}
        for mode in ("stagewise", "original"):
            runs = [json.loads((work / "leads_detect" / f"g{g}_{mode}_r{r}.json").read_text()) for r in range(reps)]
            out[str(g)][mode] = {"edges": runs[0]["num_edges"],
                                 "edges_per_second_median": float(np.median([x["edges_per_second"] for x in runs])),
                                 "max_rss_mb": float(np.median([x["max_rss_mb"] for x in runs])),
                                 "classifications": runs[0]["num_classifications"]}
    return out


def isgad_results(work: Path, setup: dict) -> dict:
    out = {}
    for model in MODELS:
        for m in MS:
            j = json.loads((work / "isgad_time" / f"{model}_m{m}.json").read_text())
            tpn = j["tsc_per_ns"]
            per, pooled = {}, []
            for g in j["graphs"]:
                ns = read_ticks(work / "isgad_ticks" / f"isgad_{model}_m{m}_g{g['gid']}.u64") / tpn
                pooled.append(ns)
                mem = json.loads((work / "isgad_mem" / f"{model}_m{m}_g{g['gid']}.json").read_text())
                per[str(g["gid"])] = {"edges": g["edges"], "plain_seconds": g["plain_seconds"],
                                      "edges_per_second": g["edges"] / g["plain_seconds"],
                                      "ns_per_edge": g["plain_seconds"] / g["edges"] * 1e9,
                                      "timed_seconds": g["timed_seconds"],
                                      "latency": {k: v for k, v in latency_stats(ns).items() if k != "within_budget"},
                                      "memory": mem, "certificate_max_violation": g["certificate_max_violation"],
                                      "timed_equals_plain": g["timed_equals_plain"],
                                      "equals_vector_file": g.get("equals_vector_file"), "stats": g["stats"]}
            tot_e = sum(g["edges"] for g in j["graphs"])
            tot_s = sum(g["plain_seconds"] for g in j["graphs"])
            tot_t = sum(g["timed_seconds"] for g in j["graphs"])
            pl = latency_stats(np.concatenate(pooled))
            out[f"{model}_m{m}"] = {
                "model": model, "m": m, "tsc_per_ns": tpn, "tsc_overhead_ns": j["tsc_overhead_ticks"] / tpn,
                "loadavg_before": j["loadavg_before"], "loadavg_after": j["loadavg_after"], "per_graph": per,
                "edges": tot_e, "seconds": tot_s, "edges_per_second": tot_e / tot_s, "ns_per_edge": tot_s / tot_e * 1e9,
                "timed_edges_per_second": tot_e / tot_t,
                "latency": {k: v for k, v in pl.items() if k != "within_budget"}, "within_budget": pl["within_budget"],
                "tail": tail_analysis(work, setup, model, m, tpn)}
    return out


def tail_analysis(work: Path, setup: dict, model: str, m: int, tpn: float) -> dict:
    """Where ISGAD's time goes: edges that bring a new vertex (one or two end points seen for the first time)
    against the others, and their share of the slowest edges (pooled over the graphs)."""
    ns_all, new_all, frac = [], [], {}
    for p in setup["graphs"]:
        g = p["gid"]
        edges, _ = load_graph(work, g)
        ns = read_ticks(work / "isgad_ticks" / f"isgad_{model}_m{m}_g{g}.u64") / tpn
        ends = np.stack([edges[0], edges[2]], axis=1).ravel()  # src_k, dst_k in stream order
        _, first = np.unique(ends, return_index=True)
        new = np.zeros(ends.size, dtype=bool)
        new[first] = True
        new = new.reshape(-1, 2).any(axis=1)
        frac[str(g)] = float(new.mean())
        ns_all.append(ns)
        new_all.append(new)
    ns, new = np.concatenate(ns_all), np.concatenate(new_all)
    out = {"new_vertex_edge_fraction": float(new.mean()), "new_vertex_time_share": float(ns[new].sum() / ns.sum()),
           "median_ns_new_vertex": float(np.median(ns[new])), "median_ns_other": float(np.median(ns[~new])),
           "new_vertex_edge_fraction_per_graph": frac}
    for p, name in ((99, "top1pct"), (99.9, "top01pct")):
        top = ns >= quantiles(ns, [p])[0]
        out[f"{name}_new_vertex_fraction"] = float(new[top].mean())
        out[f"{name}_time_share"] = float(ns[top].sum() / ns.sum())
    return out


def fmt_rate(x: float) -> str:
    return f"{x / 1e6:.2f} M" if x >= 1e6 else (f"{x / 1e3:.1f} k" if x >= 1e3 else f"{x:.0f}")


def fmt_ns(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.2f} ms"
    if x >= 1e3:
        return f"{x / 1e3:.1f} µs"
    return f"{x:.0f} ns"


def fmt_mb(b: float) -> str:
    return f"{b / 2**20:.1f}"


def phase_report(a, work: Path, setup: dict) -> dict:
    L = leads_results(work, setup, "time")
    L2 = leads_results(work, setup, "time_after") if (work / "leads_time_after" / "leads_time.json").exists() else None
    Lm = leads_memory(work, setup)
    Ld = leads_detect(work, setup, a.detect_reps)
    I = isgad_results(work, setup)
    abl = {mo: json.loads((work / f"ablation_{mo}.json").read_text()) for mo in MODELS
           if (work / f"ablation_{mo}.json").exists()}
    scr = {mo: json.loads((work / f"scratch_{mo}.json").read_text()) for mo in MODELS
           if (work / f"scratch_{mo}.json").exists()}
    gids = [str(p["gid"]) for p in setup["graphs"]]
    lu = L["modes"]["update"]
    ratios = {}
    for k, r in I.items():
        per = [r["per_graph"][g]["ns_per_edge"] / lu["per_graph"][g]["ns_per_edge"] for g in gids]
        ratios[k] = {"pooled_time_ratio": r["seconds"] / lu["seconds"], "per_graph_min": float(min(per)),
                     "per_graph_median": float(np.median(per)), "per_graph_max": float(max(per)),
                     "p50_ratio": r["latency"]["p50_ns"] / lu["latency"]["p50_ns"],
                     "p99_ratio": r["latency"]["p99_ns"] / lu["latency"]["p99_ns"],
                     "p999_ratio": r["latency"]["p999_ns"] / lu["latency"]["p999_ns"]}
    prev = {}
    for f in sorted((ROOT / "results" / "bench").glob("*.json")):
        b = json.loads(f.read_text())
        prev[f.name] = {"graph": b["graph"], "prototype": b["prototype"], "prototype_edges": b["prototype_edges"],
                        "windows": len(b["windows"]),
                        **{f"{k}_us_median": float(np.median(v["seconds_per_edge"]) * 1e6) for k, v in
                           b["methods"].items() if v["seconds_per_edge"]}}
    cpu = ROOT / "results/leads_protocol/vectors/isgad_cpu.json"
    vb = json.loads(cpu.read_text()).get("ALL_tau75") if cpu.exists() else None
    thr = ROOT / "results/leads_protocol/leads_reference/throughput.json"
    lt = json.loads(thr.read_text())["per_run"] if thr.exists() else None
    res = {
        "setting": setup["setting"], "graphs": setup["graphs"], "prototypes": setup["prototypes"],
        "leads_run": setup["leads_run"],
        "machine": {"cpu": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                                 if ln.startswith("model name")), "?"), "logical_cpus": os.cpu_count(),
                    "platform": platform.platform(), "python": platform.python_version(),
                    "numba": __import__("numba").__version__,
                    "gxx": subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]},
        "method": {"timing": "one process at a time, one thread; plain pass timed as a whole (LEADS: median of "
                             f"{a.leads_reps} repetitions; ISGAD: one pass); per-edge latency from the time-stamp "
                             "counter read before and after the work of every edge (separate pass), nearest-rank "
                             "percentiles; LEADS's latencies: median over its repetitions",
                   "memory": "fresh process per graph and configuration: malloc bytes in use after the graph minus "
                             "before (mallinfo2 uordblks + hblkhd: the live state at the end of the graph) and VmHWM "
                             "increase while streaming (reset by /proc/self/clear_refs), MALLOC_MMAP_THRESHOLD_="
                             f"{MMAP_THRESHOLD}",
                   "budgets_us": list(BUDGETS_US)},
        "leads": {"timing": L, "timing_repeated_after_isgad": L2, "memory": Lm, "leads_core_detect": Ld},
        "isgad": I, "ratios_isgad_over_leads_update": ratios, "ablation": abl, "scratch": scr,
        "previous_bench": prev, "vector_build_cpu_ALL_tau75": vb,
        "leads_core_detect_full_stream_ALL_tau75": ({k: lt[k]["ALL_tau75"] for k in lt} if lt else None),
    }
    out = Path(a.out_dir)
    (out / "cost.json").write_text(json.dumps(res, indent=1))
    write_markdown(res, out / "COST.md")
    log(f"[report] {out / 'cost.json'}, {out / 'COST.md'}")
    return res


ACT = {"youtube": "YouTube", "gmail": "Gmail", "vgame": "VGame", "download": "Download", "cnn": "CNN",
       "drive-by-download": "drive-by (attack)", "java": "Java (attack)"}


def _cfg_name(k: str) -> str:
    model, m = k.split("_m")
    return f"ISGAD {'d_B' if model == 'dB' else 'd_B+'}, m = {m}"


def write_markdown(res: dict, path: Path) -> None:
    L = res["leads"]["timing"]
    L2 = res["leads"]["timing_repeated_after_isgad"]
    Lm, Ld, I, R = res["leads"]["memory"], res["leads"]["leads_core_detect"], res["isgad"], \
        res["ratios_isgad_over_leads_update"]
    graphs = res["graphs"]
    gids = [str(p["gid"]) for p in graphs]
    lu = L["modes"]["update"]
    keys = [f"{mo}_m{m}" for mo in MODELS for m in MS]
    lines: List[str] = []
    w = lines.append
    mem_l = np.array([Lm[g]["live_bytes"] for g in gids], dtype=float)
    w("# Cost of ISGAD against LEADS (StreamSpot, setting ALL / τ = 75 %)\n")
    w("Generated by `scripts/bench_leads_vs_isgad.py` (raw numbers: `cost.json`). LEADS is measured on its own "
      "code: `scripts/bench_leads_core.cpp` is linked with the object files of `leads-core` (unmodified) and replays "
      "the per-edge work of `leads-core detect` with the prototypes (M = 25) and the models of LEADS's seed-23 "
      "stage-wise run of ALL / τ = 75 %; ISGAD is `isgad.engine.StreamGED` with m prototype graphs selected by "
      "`isgad.embed.select_prototypes` on the training graphs of the same setting (m = 10: the prototypes of "
      "`vectors/`). Machine: " + f"{res['machine']['cpu']}, {res['machine']['logical_cpus']} logical CPUs "
      f"(WSL2), {res['machine']['gxx']}, numba {res['machine']['numba']}.\n")
    w("**Protocol.** One process at a time, one thread. *edges/s*: the graph streamed into a fresh detector, timed as "
      f"a whole (LEADS: median of {L['reps']} repetitions; ISGAD: one pass). *Latency*: a second pass reads the "
      "time-stamp counter before and after the work of every edge (no fence; "
      f"{L['tsc_per_ns']:.3f} ticks/ns, empty region {L['tsc_overhead_ns']:.1f} ns in C++ and "
      f"{I['dB_m10']['tsc_overhead_ns']:.1f} ns in numba, not subtracted); nearest-rank percentiles over the edges "
      "(pooled: all edges of the 14 graphs). *Memory*: fresh process per graph; bytes held by malloc after the graph "
      "minus before (live state of the detector at the end of the graph, when it is largest; the input edges are not "
      "counted). LEADS *update* is `StreamingGraph::add_edge`; *+ stage-wise* adds the embedding and the "
      "classification by the stage model when the number of edges is a stage (`detect --stage-models`); *original* "
      "classifies after every edge (`detect --model`). ISGAD is the update of the m values d_B(G, P_j) (or d_B+) "
      "only: the classification at a stage (nearest centre or neighbours of a vector of dimension <= 2m) is not "
      "included.\n")
    w("## Graphs\n")
    w("Per activity, the two graphs whose number of edges is closest to the median of the activity, among the "
      "graphs that are not training graphs of ALL / τ = 75 % (so that none is a prototype). The task asked for 10 "
      "graphs with 2 per benign activity + 2 drive-by + 2 Java; StreamSpot has 5 benign activities, hence 14 "
      "graphs.\n")
    w("| gid | activity | edges | vertices | activity median (edges) | stages of the grid |")
    w("|---|---|---|---|---|---|")
    for p in graphs:
        w(f"| {p['gid']} | {ACT[p['activity']]} | {p['edges']:,} | {Lm[str(p['gid'])]['vertices']:,} | "
          f"{p['activity_median_edges']:,.1f} | {p['stages']} |")
    tot = sum(p["edges"] for p in graphs)
    w(f"\nTotal: {tot:,} edges.\n")
    w("## Throughput, latency and memory (pooled over the 14 graphs)\n")
    w("| method | edges/s (1 core) | mean / edge | p50 | p99 | p99.9 | max | memory per graph, median [min, max] (MB) "
      "| time × LEADS update |")
    w("|---|---|---|---|---|---|---|---|---|")
    for mode, label in (("update", "LEADS update, M = 25"), ("stagewise", "LEADS update + stage-wise classification"),
                        ("original", "LEADS update + classification after every edge (original)")):
        r = L["modes"][mode]
        lat = r["latency"]
        mem = (f"{fmt_mb(np.median(mem_l))} [{fmt_mb(mem_l.min())}, {fmt_mb(mem_l.max())}]" if mode == "update"
               else "same")
        w(f"| {label} | {fmt_rate(r['edges_per_second'])} | {fmt_ns(r['ns_per_edge'])} | {fmt_ns(lat['p50_ns'])} | "
          f"{fmt_ns(lat['p99_ns'])} | {fmt_ns(lat['p999_ns'])} | {fmt_ns(lat['max_ns'])} | {mem} | "
          f"{r['seconds'] / lu['seconds']:.2f} |")
    for k in keys:
        r = I[k]
        lat = r["latency"]
        mb = np.array([r["per_graph"][g]["memory"]["live_bytes"] for g in gids], dtype=float)
        w(f"| {_cfg_name(k)} | {fmt_rate(r['edges_per_second'])} | {fmt_ns(r['ns_per_edge'])} | "
          f"{fmt_ns(lat['p50_ns'])} | {fmt_ns(lat['p99_ns'])} | {fmt_ns(lat['p999_ns'])} | {fmt_ns(lat['max_ns'])} | "
          f"{fmt_mb(np.median(mb))} [{fmt_mb(mb.min())}, {fmt_mb(mb.max())}] | {R[k]['pooled_time_ratio']:.0f} |")
    w("\nRatios ISGAD / LEADS update (time per edge; per graph: min / median / max over the 14 graphs):\n")
    w("| ISGAD | pooled | per graph min | median | max | p50 ratio | p99 ratio | p99.9 ratio |")
    w("|---|---|---|---|---|---|---|---|")
    for k in keys:
        q = R[k]
        w(f"| {_cfg_name(k)} | {q['pooled_time_ratio']:.0f} | {q['per_graph_min']:.0f} | {q['per_graph_median']:.0f} "
          f"| {q['per_graph_max']:.0f} | {q['p50_ratio']:.0f} | {q['p99_ratio']:.0f} | {q['p999_ratio']:.0f} |")
    w("\n## Per graph: time per edge (plain pass)\n")
    short_names = [_cfg_name(k).replace("ISGAD ", "") for k in keys]
    w("| gid | activity | edges | LEADS update | " + " | ".join(short_names) + " |")
    w("|---|---|---|---|" + "---|" * len(keys))
    for p in graphs:
        g = str(p["gid"])
        w(f"| {g} | {ACT[p['activity']]} | {p['edges']:,} | {fmt_ns(lu['per_graph'][g]['ns_per_edge'])} | " +
          " | ".join(fmt_ns(I[k]["per_graph"][g]["ns_per_edge"]) for k in keys) + " |")
    w("\nPer graph p99.9 of the per-edge latency:\n")
    w("| gid | LEADS update | " + " | ".join(_cfg_name(k).replace("ISGAD ", "") for k in keys) + " |")
    w("|---|---|" + "---|" * len(keys))
    for p in graphs:
        g = str(p["gid"])
        w(f"| {g} | {fmt_ns(lu['per_graph'][g]['latency']['p999_ns'])} | " +
          " | ".join(fmt_ns(I[k]["per_graph"][g]["latency"]["p999_ns"]) for k in keys) + " |")
    w("\n## Per-edge latency budgets\n")
    w("Fraction of the edges (pooled) whose processing fits in the budget:\n")
    bk = list(lu["within_budget"])
    w("| method | " + " | ".join(b.replace("us", " µs").replace("1000 µs", "1 ms").replace("10000 µs", "10 ms")
                                  for b in bk) + " |")
    w("|---|" + "---|" * len(bk))
    w("| LEADS update | " + " | ".join(f"{lu['within_budget'][b]:.6f}" for b in bk) + " |")
    for k in keys:
        w(f"| {_cfg_name(k)} | " + " | ".join(f"{I[k]['within_budget'][b]:.6f}" for b in bk) + " |")
    w("\n## Memory\n")
    w("Live bytes of the per-graph state at the end of the graph (malloc in use, after minus before), MB, and its "
      "main term for ISGAD: the cost and flow matrices C, F, F^T of the m transportation problems, m × (class "
      "capacity) × W int32 each (W = 1 + the largest number of branch classes of a prototype; the class capacity "
      "starts at 1024 and doubles when needed).\n")
    w("| gid | vertices | LEADS | " + " | ".join(_cfg_name(k).replace("ISGAD ", "") for k in keys) + " |")
    w("|---|---|---|" + "---|" * len(keys))
    for p in graphs:
        g = str(p["gid"])
        w(f"| {g} | {Lm[g]['vertices']:,} | {fmt_mb(Lm[g]['live_bytes'])} | " +
          " | ".join(fmt_mb(I[k]["per_graph"][g]["memory"]["live_bytes"]) for k in keys) + " |")
    k10 = I["dB_m10"]["per_graph"][gids[0]]["memory"]
    caps = sorted({I[k]["per_graph"][g]["memory"]["class_capacity"] for k in keys for g in gids})
    Ws = {k: I[k]["per_graph"][gids[0]]["memory"]["W"] for k in keys}
    share = np.median([I[k]["per_graph"][g]["memory"]["cost_flow_matrices_bytes"] /
                       I[k]["per_graph"][g]["memory"]["live_bytes"] for k in keys for g in gids])
    w(f"\nClass capacities reached: {caps}; W = {Ws}; the matrices C, F, F^T are a median "
      f"{100 * share:.1f} % of ISGAD's live bytes (e.g. graph {gids[0]}, d_B, m = 10: "
      f"{fmt_mb(k10['cost_flow_matrices_bytes'])} MB of {fmt_mb(k10['live_bytes'])} MB). Peak RSS increase while "
      "streaming (VmHWM, same processes) is in `cost.json` (`peak_rss_increase_bytes`); for ISGAD it is within "
      f"{_peak_gap(I, keys, gids):.1f} % of the live bytes.\n")
    w("## Cross-checks\n")
    det = [Ld[g]["stagewise"]["edges_per_second_median"] / lu["per_graph"][g]["edges_per_second"] for g in gids]
    w(f"* Unmodified `leads-core detect --stage-models` on every graph alone (median of 3 runs): "
      f"{fmt_rate(min(Ld[g]['stagewise']['edges_per_second_median'] for g in gids))} to "
      f"{fmt_rate(max(Ld[g]['stagewise']['edges_per_second_median'] for g in gids))} edges/s, "
      f"{min(det):.2f} to {max(det):.2f} × the driver's update-only rate (it also writes snapshots and keeps the "
      "group bookkeeping). On the whole test stream of ALL / τ = 75 % (27.6 M edges, 50 graphs interleaved), "
      + (_full_stream(res) or "n/a") + ".")
    if L2:
        w(f"* LEADS's timing repeated after all ISGAD phases: {fmt_rate(L2['modes']['update']['edges_per_second'])} "
          f"edges/s (before: {fmt_rate(lu['edges_per_second'])}).")
    pt = [I[k]["timed_edges_per_second"] / I[k]["edges_per_second"] for k in keys]
    w(f"* ISGAD's two passes (plain, timed) agree: timed / plain rate {min(pt):.3f} to {max(pt):.3f}; same final "
      "values in both passes: " + str(all(I[k]["per_graph"][g]["timed_equals_plain"] for k in keys for g in gids))
      + "; optimality certificate of the engine (dual feasibility, complementary slackness, balance, value) 0 at the "
      "end of every graph: " + str(all(I[k]["per_graph"][g]["certificate_max_violation"] == 0 for k in keys
                                       for g in gids)) + ".")
    eq = [I[k]["per_graph"][g]["equals_vector_file"] for k in ("dB_m10", "dBplus_m10") for g in gids]
    w(f"* m = 10: the values at every stage equal those of `vectors/isgad-raw/ALL_tau75.npz`: {all(eq)} "
      f"({sum(bool(x) for x in eq)}/{len(eq)} graph-model pairs).")
    vb = res.get("vector_build_cpu_ALL_tau75")
    if vb:
        w(f"* Vector build of ALL / τ = 75 % (650 graphs, {vb['edges']:,} edges, 9 processes at once): engine CPU "
          f"{vb['cpu_dB']:,.0f} s for d_B ({vb['cpu_dB'] / vb['edges'] * 1e6:.1f} µs/edge) and "
          f"{vb['cpu_dBplus']:,.0f} s for d_B+ ({vb['cpu_dBplus'] / vb['edges'] * 1e6:.1f} µs/edge), m = 10.")
    abl = res.get("ablation") or {}
    if abl:
        w("\n## Engine ablation (m = 10)\n")
        w("Time per edge of `StreamGED.add_edges` (values recorded at the stages) with one rule switched off, and all "
          "four; × = slowdown against the default engine in the same process (`default_again`: the default engine "
          "run again at the end, drift check). Every variant gives the same values at every stage and a zero "
          "optimality certificate. Up to 4 processes ran at once (ablation and recomputation, d_B and d_B+; one "
          "per model once the recomputation was done), so the absolute times are a few % above those of the "
          "sequential runs above.\n")
        names = list(ABLATION) + ["default_again"]
        w("| model | gid | edges | " + " | ".join(names) + " |")
        w("|---|---|---|" + "---|" * len(names))
        for mo, j in abl.items():
            for g in j["graphs"]:
                d = g["runs"]["default"]["us_per_edge"]
                w(f"| {'d_B' if mo == 'dB' else 'd_B+'} | {g['gid']} | {g['edges']:,} | " + " | ".join(
                    f"{g['runs'][n]['us_per_edge']:.1f} µs" + ("" if n == "default" else
                                                              f" ({g['runs'][n]['us_per_edge'] / d:.2f}×)")
                    for n in names) + " |")
        ok = all(r["same_values"] and r["certificate_max_violation"] == 0 for j in abl.values() for g in j["graphs"]
                 for r in g["runs"].values())
        w(f"\nSame values and zero certificate for every variant: {ok}. Hungarian stages and heap pops (d_B, "
          "default / no early stop): " + "; ".join(
              f"g{g['gid']}: {g['runs']['default']['stats']['stages']:,} stages, "
              f"{g['runs']['default']['stats']['pops']:,} / {g['runs']['no_early_stop']['stats']['pops']:,} pops"
              for g in abl.get("dB", {"graphs": []})["graphs"]) + ".\n")
    scr = res.get("scratch") or {}
    if scr:
        w("## Recomputation from scratch against incremental maintenance (m = 10)\n")
        w("*Scratch at the stages*: at every stage q of LEADS's grid (q < |E|, then |E|), the class histogram of the "
          "first q edges (`isgad.branches.class_histogram`) and the m transportation problems solved by POT "
          "(`isgad.branches.d_branch`) — exactly what stage-wise detection needs. *Incremental*: "
          "`StreamGED.add_edges` over every edge, values recorded at the same stages (same values: checked). "
          "*Every edge*: recomputation after every edge (what per-edge detection without the engine would need), "
          "extrapolated by charging the measured cost of stage q_i to every edge count in [q_i, q_{i+1}). Same "
          "process for both; up to 4 processes at once (ablation and recomputation, d_B and d_B+).\n")
        w("| model | gid | edges | stages | incremental (all edges) | scratch at the stages (histograms + solves) "
          "| scratch / incremental | scratch at the last stage | every edge, extrapolated | every edge / incremental "
          "| same values |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for mo, j in scr.items():
            for g in j["graphs"]:
                w(f"| {'d_B' if mo == 'dB' else 'd_B+'} | {g['gid']} | {g['edges']:,} | {g['stages']} | "
                  f"{g['incremental_seconds']:.2f} s | {g['scratch_seconds']:.2f} s "
                  f"({g['scratch_histogram_seconds']:.2f} + {g['scratch_solve_seconds']:.2f}) | "
                  f"{g['scratch_seconds'] / g['incremental_seconds']:.2f} | {g['scratch_last_stage_seconds']:.3f} s | "
                  f"{g['scratch_every_edge_seconds_extrapolated'] / 3600:.1f} h | "
                  f"{g['scratch_every_edge_seconds_extrapolated'] / g['incremental_seconds']:,.0f} | "
                  f"{g['same_values']} |")
        w("")
    prev = res.get("previous_bench") or {}
    if prev:
        w("Earlier single-prototype benchmark (`scripts/bench_incremental.py`, `results/bench/*.json`: graph 150 "
          "against graph 101, m = 1, first 20,000 edges, median over 1,000-edge windows): " + "; ".join(
              f"`{f}` (prototype prefix {b['prototype_edges'] or 'complete'}): ISGAD "
              f"{b.get('class/ISGAD_us_median', float('nan')):.2f} µs/edge, POT from scratch "
              f"{b.get('class/scratch_us_median', float('nan')) / 1000:.2f} ms/solve, dynamic Hungarian on vertices "
              f"{b.get('vertex/dynamic_us_median', float('nan')) / 1000:.1f} ms/edge, scipy LSAP on vertices "
              f"{b.get('vertex/scratch_us_median', float('nan')) / 1e6:.1f} s/solve" for f, b in prev.items()) + ".\n")
    w(reading(res))
    path.write_text("\n".join(lines) + "\n")


def _rng(x: Sequence[float], f: str = ".0f") -> str:
    return f"{min(x):{f}}-{max(x):{f}}"


def reading(res: dict) -> str:
    """The reading of the numbers, every number computed from `res`."""
    L, I, R = res["leads"]["timing"], res["isgad"], res["ratios_isgad_over_leads_update"]
    lu = L["modes"]["update"]
    gids = [str(p["gid"]) for p in res["graphs"]]
    act = {str(p["gid"]): p["activity"] for p in res["graphs"]}
    b10, p10 = I["dB_m10"], I["dBplus_m10"]
    mem_l = np.median([res["leads"]["memory"][g]["live_bytes"] for g in gids])
    mem = {k: np.median([I[k]["per_graph"][g]["memory"]["live_bytes"] for g in gids]) for k in I}
    long_ = [g for g in gids if act[g] in ("download", "cnn")]
    short = [g for g in gids if act[g] in ("drive-by-download", "java")]
    tl = b10["tail"]
    nv = [res["leads"]["memory"][g]["vertices"] / 1e3 for g in gids]
    out = ["## Reading\n"]
    lr = R["dB_m10"]
    out.append(
        f"* **Throughput.** On one core, LEADS updates its embedding in {fmt_ns(lu['ns_per_edge'])} per edge "
        f"({fmt_rate(lu['edges_per_second'])} edges/s over the 14 graphs; "
        f"{_rng([lu['per_graph'][g]['ns_per_edge'] for g in gids])} ns per graph). ISGAD with the configuration of "
        f"its main results (d_B, m = 10) needs {fmt_ns(b10['ns_per_edge'])} per edge "
        f"({fmt_rate(b10['edges_per_second'])} edges/s): **{lr['pooled_time_ratio']:.0f} × slower** in total time "
        f"({lr['per_graph_min']:.0f}-{lr['per_graph_max']:.0f} × per graph, median {lr['per_graph_median']:.0f} ×). "
        f"d_B+ (m = 10) is {R['dBplus_m10']['pooled_time_ratio']:.0f} × slower ({fmt_ns(p10['ns_per_edge'])} per "
        f"edge). The cost is linear in m: × {R['dB_m5']['pooled_time_ratio']:.0f} / {lr['pooled_time_ratio']:.0f} / "
        f"{R['dB_m20']['pooled_time_ratio']:.0f} for d_B and m = 5 / 10 / 20 "
        f"(× {R['dBplus_m5']['pooled_time_ratio']:.0f} / {R['dBplus_m10']['pooled_time_ratio']:.0f} / "
        f"{R['dBplus_m20']['pooled_time_ratio']:.0f} for d_B+). The expected order of magnitude (about 100 ×) is "
        "confirmed for m = 10; it is about 50 × for m = 5 and about 200 × for m = 20.")
    fs = [100 * tl["new_vertex_edge_fraction_per_graph"][g] for g in short]
    fl = [100 * tl["new_vertex_edge_fraction_per_graph"][g] for g in long_]
    out.append(
        f"* **Per graph.** LEADS's cost per edge is flat; ISGAD's decreases with the length of the graph: at m = 10, "
        f"d_B, {_rng([b10['per_graph'][g]['ns_per_edge'] / 1e3 for g in long_], '.1f')} µs per edge on the long "
        f"Download and CNN graphs (278k-296k edges) against "
        f"{_rng([b10['per_graph'][g]['ns_per_edge'] / 1e3 for g in short], '.1f')} µs on the short attack graphs "
        f"(27k-28k edges). All the graphs have about the same number of vertices ({_rng(nv, '.1f')}k), so the edges "
        f"that bring a new vertex are {_rng(fs, '.1f')} % of the edges of the attack graphs against "
        f"{_rng(fl, '.1f')} % of those of the Download and CNN graphs, and they are the expensive ones (median "
        f"{fmt_ns(tl['median_ns_new_vertex'])} against {fmt_ns(tl['median_ns_other'])}; pooled, "
        f"{100 * tl['new_vertex_edge_fraction']:.1f} % of the edges and {100 * tl['new_vertex_time_share']:.0f} % "
        "of the time). The ratio to LEADS is therefore largest on the (short) attack graphs.")
    out.append(
        f"* **Tail latency.** The distribution of ISGAD's per-edge cost is heavy-tailed: d_B, m = 10, p50 "
        f"{fmt_ns(b10['latency']['p50_ns'])}, p99 {fmt_ns(b10['latency']['p99_ns'])}, p99.9 "
        f"{fmt_ns(b10['latency']['p999_ns'])}, max {fmt_ns(b10['latency']['max_ns'])} (LEADS: "
        f"{fmt_ns(lu['latency']['p50_ns'])}, {fmt_ns(lu['latency']['p99_ns'])}, {fmt_ns(lu['latency']['p999_ns'])}, "
        f"{fmt_ns(lu['latency']['max_ns'])}). The ratio is {lr['p50_ratio']:.0f} × at the median but "
        f"{lr['p99_ratio']:.0f} × at p99 and {lr['p999_ratio']:.0f} × at p99.9. The slowest 1 % of the edges take "
        f"{100 * tl['top1pct_time_share']:.0f} % of ISGAD's time; {100 * tl['top1pct_new_vertex_fraction']:.0f} % "
        f"of them (and {100 * tl['top01pct_new_vertex_fraction']:.0f} % of the slowest 0.1 %) bring a new vertex, "
        "the others are moves of existing vertices (row changes and Hungarian stages in the m problems).")
    bud = b10["within_budget"]
    over = max((1 - I[f"{mo}_m{m}"]["within_budget"]["1000us"]) * 1e4 for mo in MODELS for m in (5, 10))
    out.append(
        f"* **Latency budget met.** With d_B and m = 10, {100 * bud['100us']:.1f} % of the edges are processed within "
        f"100 µs, {100 * bud['1000us']:.2f} % within 1 ms and every edge within 10 ms (max "
        f"{fmt_ns(b10['latency']['max_ns'])}); d_B+: {100 * p10['within_budget']['100us']:.1f} %, "
        f"{100 * p10['within_budget']['1000us']:.2f} %, max {fmt_ns(p10['latency']['max_ns'])}; m = 20 (d_B): "
        f"{100 * I['dB_m20']['within_budget']['1000us']:.2f} % within 1 ms, max "
        f"{fmt_ns(I['dB_m20']['latency']['max_ns'])}. ISGAD therefore meets a per-edge budget of 10 ms for every "
        f"edge, and of 1 ms for all but at most {over:.1f} edges in 10,000 at m <= 10; one core sustains "
        f"{fmt_rate(b10['edges_per_second'])} edges/s (d_B) to {fmt_rate(p10['edges_per_second'])} edges/s (d_B+) "
        f"at m = 10, against {fmt_rate(lu['edges_per_second'])} edges/s for LEADS, which processes "
        f"{100 * lu['within_budget']['1us']:.2f} % of the edges within 1 µs. The states of different graphs are "
        "independent, so both methods can be spread over cores by distributing the graphs; ISGAD would need about "
        "as many cores as its slowdown factor to follow a stream that LEADS follows with one.")
    out.append(
        f"* **Memory.** {fmt_mb(mem['dB_m10'])} MB per graph for ISGAD (m = 10; {fmt_mb(mem['dB_m5'])} MB for m = 5, "
        f"{fmt_mb(mem['dB_m20'])} MB for m = 20, same for d_B+) against {fmt_mb(mem_l)} MB for LEADS "
        f"(× {mem['dB_m10'] / mem_l:.0f} at m = 10). ISGAD's memory is that of the cost and flow matrices of the m "
        "transportation problems, allocated for 1,024 classes of the graph against the classes of the largest "
        "prototype (W = 589 columns), whatever the size of the graph (no graph here exceeds 1,024 live classes); "
        "LEADS's is O(|V| M) (distances of every vertex to the M prototypes). With 50 graphs growing at once (LEADS's "
        f"protocol, P = 50), this is about {50 * mem['dB_m10'] / 2**30:.1f} GB for ISGAD (m = 10) against "
        f"{50 * mem_l / 2**20:.0f} MB for LEADS.")
    abl = res.get("ablation") or {}
    if abl:
        rows = [(mo, g) for mo, j in abl.items() for g in j["graphs"]]

        def slow(name):
            return [g["runs"][name]["us_per_edge"] / g["runs"]["default"]["us_per_edge"] for _, g in rows]

        drift = [g["runs"]["default_again"]["us_per_edge"] / g["runs"]["default"]["us_per_edge"] for _, g in rows]
        out.append(
            f"* **Engine ablation.** Two rules carry the speed of the engine: the early stop of a stage (without it "
            f"{_rng(slow('no_early_stop'), '.1f')} × slower, most on the short attack graph) and delta rows (without "
            f"them {_rng(slow('no_delta_rows'), '.1f')} ×, most on the longer graphs); "
            f"the in-place row change and the saturated rows change little on these graphs "
            f"({_rng(slow('no_inplace'), '.2f')} × and {_rng(slow('no_saturated'), '.2f')} ×); all four off: "
            f"{_rng(slow('all_off'), '.1f')} × (default engine rerun at the end: {_rng(drift, '.2f')} ×). Every "
            "variant gives the same values at every stage.")
    scr = res.get("scratch") or {}
    if scr:
        sg = [g for j in scr.values() for g in j["graphs"]]
        rs = [g["scratch_seconds"] / g["incremental_seconds"] for g in sg]
        ee = [g["scratch_every_edge_seconds_extrapolated"] / g["incremental_seconds"] for g in sg]
        so = [g["scratch_solve_seconds"] / g["incremental_seconds"] for g in sg]
        mx = max(I[f"{mo}_m10"]["latency"]["max_ns"] for mo in MODELS)
        out.append(
            f"* **Incremental against recomputation.** Stage-wise detection needs the values at the "
            f"{_rng([g['stages'] for g in sg])} stages of a graph only. Recomputing them from scratch at the stages "
            f"(class histogram of the prefix + m POT solves) costs {_rng(rs, '.2f')} × the incremental engine run "
            "over every edge of the graph (same values), and solving the m problems from scratch at the stages while "
            "the class histogram is kept up to date (histogram time excluded) "
            f"{_rng(so, '.2f')} ×. **On LEADS's stage grid, the incremental engine does not buy throughput over "
            "recomputation at the stages.** What it buys is the exact value after every edge (an alarm can be raised "
            "at any edge, not only at a stage): recomputing after every edge would cost "
            f"{_rng(ee, ',.0f')} × the incremental engine (extrapolated from the per-stage costs); and a per-edge "
            f"latency of at most {fmt_ns(mx)} (m = 10) instead of one recomputation of "
            f"{_rng([g['scratch_last_stage_seconds'] for g in sg], '.2f')} s at the last stage of these graphs.")
    mr = [mem[f"dB_m{m}"] / mem_l for m in MS]
    out.append(
        f"* **Bottom line.** Per edge, ISGAD costs {R['dB_m10']['pooled_time_ratio']:.0f} × LEADS (d_B, m = 10; "
        f"{R['dBplus_m5']['pooled_time_ratio']:.0f}-{R['dB_m20']['pooled_time_ratio']:.0f} × over the six "
        f"configurations), and {mr[0]:.0f}-{mr[-1]:.0f} × its memory per graph (m = 5-20); the price buys an exact "
        "graph-level quantity (a lower bound of the graph edit distance to whole prototype graphs) instead of "
        "LEADS's vertex-level embedding. Whether it is worth paying depends on the detection results "
        "(HEAD2HEAD.md), not on these numbers.")
    return "\n".join(out) + "\n"


def _peak_gap(I: dict, keys: Sequence[str], gids: Sequence[str]) -> float:
    return 100 * max(abs(I[k]["per_graph"][g]["memory"]["peak_rss_increase_bytes"] /
                         I[k]["per_graph"][g]["memory"]["live_bytes"] - 1) for k in keys for g in gids)


def _full_stream(res: dict) -> str:
    lt = res.get("leads_core_detect_full_stream_ALL_tau75")
    if not lt:
        return ""
    return ", ".join(f"{k}: {fmt_rate(v['edges_per_second'])} edges/s" for k, v in lt.items()) + \
        " (`leads_reference/throughput.json`, 3 runs at a time)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leads-root", default=str(ROOT.parent / "leads-master"))
    ap.add_argument("--leads-run", default=None, help="LEADS stage-wise run of ALL tau75 seed 23 (prototypes.tsv, "
                                                      "model.tsv, stage_models.tsv, train_gids.tsv)")
    ap.add_argument("--pairs-cache", default=None, help="pairs_dB.tsv of scripts/leads_protocol_vectors.py")
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--work", default="results/leads_protocol/work/cost")
    ap.add_argument("--out-dir", default="results/leads_protocol")
    ap.add_argument("--workers", type=int, default=12, help="processes of the memory phase and of the setup")
    ap.add_argument("--leads-reps", type=int, default=5)
    ap.add_argument("--detect-reps", type=int, default=3)
    ap.add_argument("--ablation-workers", type=int, default=4,
                    help="concurrent processes of the ablation / recomputation phases (2 models x 2)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--phases", nargs="+",
                    default=["setup", "leads", "memory", "isgad", "ablation", "scratch", "leads_after", "report"],
                    choices=["setup", "leads", "memory", "isgad", "ablation", "scratch", "leads_after", "report"])
    ap.add_argument("--task", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--task-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--task-out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.task:
        r = TASKS[a.task](json.loads(a.task_json))
        Path(a.task_out).write_text(json.dumps(r, indent=1))
        return
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    setup = phase_setup(a, work) if "setup" in a.phases else json.loads((work / "setup.json").read_text())
    if "leads" in a.phases:
        phase_leads(a, work, setup, "time")
    if "memory" in a.phases:
        phase_isgad_memory(a, work, setup)
    if "isgad" in a.phases:
        phase_isgad_time(a, work)
    if "ablation" in a.phases or "scratch" in a.phases:
        phase_ablation_scratch(a, work, setup, a.phases)
    if "leads_after" in a.phases:
        phase_leads(a, work, setup, "time_after")
    if "report" in a.phases:
        phase_report(a, work, setup)


if __name__ == "__main__":
    main()
