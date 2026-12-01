"""Scaling of the incremental engine: per-edge time and memory against the sizes of Proposition 4.

Proposition 4 (docs/method.md Section 7): per event and prototype the engine spends O(1) on a saturated in-place
change, O(B) on a delta row, O(BL) on a row built from scratch and, when a stage runs, O(S (A + B) + R B) with S
popped columns and R reached rows, i.e. O(B (A + B)) in the worst case (A live classes of the growing graph G, B
classes of the prototype, L labels). Memory: 3 A_cap sum_j (B_j + 1) int32 for the cost and flow arrays (A_cap = the
number of class slots, < 2 x the peak of A once above 16) plus O(A_cap (m + L) + |V_G|).

Experiments (graphs of :mod:`isgad.synthetic`, presets ``hub`` and ``diverse``; StreamSpot for reference):

* ``A``: per-edge time along one long stream, timed by windows of edges (geometric grid), against the number A of
  live classes at the end of the window, up to A >= --a-max; m = 5 prototypes of B = 500 classes from the same
  preset (other seeds); plus two StreamSpot graphs (93 and 536 of COST.md) against the m = 5 bank of COST.md;
* ``B``: per-edge time of a fixed stream (the prefix of a preset stream with 500 classes) against m = 5 prototypes of
  B classes each, B = 16 .. 3,072;
* ``m``: the same stream (hub) against the first m of 40 prototypes of 500 classes, m = 1 .. 40;
* ``L``: (i) vocabulary padding: the stream and the m = 5 prototypes of ``m``, with the label dimension padded to
  L = 8 .. 1,024 (same graph, same classes, same values: only the cost of the vocabulary size); (ii) natural: the
  hub preset generated with 2 .. 64 edge labels, 30,000 edges for G and for each of the 5 prototypes (A and B
  change with L).

Every timed run is single-threaded (NUMBA_NUM_THREADS = 1), in one process, repeated --reps times with a fresh engine
(median reported); the 1-minute load average is recorded before and after every measurement. Memory: the bytes of
the engine arrays (``StreamGED.memory``) and the bytes held by malloc after streaming minus before creating the
engine (glibc mallinfo2, mmap threshold 128 KiB, so the typed dicts of vertex and class ids are included). Slopes
are least-squares fits of log(y) on log(x) with a 95 % confidence interval (t quantile); the Prop. 4 cost model is
fitted on the windows of experiment ``A`` as time = c1 x (events x sum_j (B_j + 1)) + c2 x (sum over stages of
S (A + B + 2) + R (B + 1)) (non-negative least squares).

    PYTHONPATH=src python scripts/bench_scaling.py --out results/algo --work <dir>
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isgad.branches import BranchClasses  # noqa: E402
from isgad.engine import PrototypeBank, StreamGED, make_bank  # noqa: E402
from isgad.synthetic import PRESETS, generate_stream, prefix_with_classes, stream_classes  # noqa: E402

COST = ROOT / "results/leads_protocol/work/cost"
STAT_KEYS = ("insertions", "moves", "new_classes", "in_place_relabels", "saturated", "admissible", "stages", "pops",
             "reached_rows")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loadavg() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


class _MallInfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                                                "fsmblks", "uordblks", "fordblks", "keepcost")]


_LIBC = None


def heap_in_use() -> int:
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.mallinfo2.restype = _MallInfo2
    mi = _LIBC.mallinfo2()
    return int(mi.uordblks) + int(mi.hblkhd)


# ------------------------------------------------------------------------------------------- prototypes ---
def proto_from_preset(preset: str, B: int, seed: int, max_edges: int = 4_000_000) -> BranchClasses:
    """Branch classes of the shortest prefix of a preset stream (seed) with at least B classes."""
    cfg = PRESETS[preset]
    n = 20_000
    while True:
        e = generate_stream(cfg.with_(n_edges=n), seed)
        k = prefix_with_classes(e, cfg.L, B)
        h = stream_classes(e, cfg.L, k)
        if h.size >= B or n >= max_edges:
            return h
        n *= 4


def pad_bank(protos: Sequence[BranchClasses], L: int) -> PrototypeBank:
    def pad(x):
        out = np.zeros((x.shape[0], L), dtype=np.int32)
        out[:, :x.shape[1]] = x
        return out

    return make_bank([BranchClasses(p.vtype, pad(p.cin), pad(p.cout), p.mult) for p in protos], L)


def save_protos(path: Path, protos: Sequence[BranchClasses]) -> None:
    d = {}
    for i, p in enumerate(protos):
        d.update({f"t{i}": p.vtype, f"i{i}": p.cin, f"o{i}": p.cout, f"m{i}": p.mult})
    np.savez(path, n=np.int64(len(protos)), **d)


def load_protos(path: Path) -> List[BranchClasses]:
    z = np.load(path)
    return [BranchClasses(z[f"t{i}"], z[f"i{i}"], z[f"o{i}"], z[f"m{i}"]) for i in range(int(z["n"]))]


def cached_protos(work: Path, name: str, make) -> List[BranchClasses]:
    f = work / "protos" / f"{name}.npz"
    if f.exists():
        return load_protos(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    protos = make()
    save_protos(f, protos)
    return protos


# -------------------------------------------------------------------------------------------- measuring ---
def warm(bank: PrototypeBank, edges) -> None:
    """Compiles (or loads) the engine for this process, outside every timed region."""
    for one in (False, True):
        StreamGED(bank, onesided=one).add_edges(*(x[:200] for x in edges))


def timed_stream(bank: PrototypeBank, edges, onesided: bool = False, windows: np.ndarray = None) -> dict:
    """One fresh engine over all edges: time and engine counters per window (windows = increasing edge counts
    ending with the number of edges), memory at the end."""
    n = len(edges[0])
    if windows is None:
        windows = np.array([n], dtype=np.int64)
    gc.collect()
    h0 = heap_in_use()
    eng = StreamGED(bank, onesided=onesided)
    rows = []
    prev, st_prev = 0, {k: 0 for k in STAT_KEYS}
    lo0 = loadavg()
    t_all = 0.0
    for q in windows:
        q = int(q)
        seg = tuple(x[prev:q] for x in edges)
        t = time.perf_counter()
        eng.add_edges(*seg)
        dt = time.perf_counter() - t
        t_all += dt
        st = eng.stats()
        rows.append({"q": q, "edges": q - prev, "seconds": dt, "A": int(st["live_classes"]),
                     "slots": int(eng._e.ccap), "arrays_bytes": int(eng.memory()["arrays_bytes"]),
                     "vertices": int(eng.num_vertices), **{k: int(st[k]) - st_prev[k] for k in STAT_KEYS}})
        st_prev = {k: int(st[k]) for k in STAT_KEYS}
        prev = q
    mem = eng.memory()
    heap = heap_in_use() - h0
    vals = eng.values_half().tolist()
    del eng
    gc.collect()
    return {"seconds": t_all, "us_per_edge": t_all / n * 1e6, "windows": rows, "memory": mem, "heap_bytes": heap,
            "values_half": vals, "load_before": lo0, "load_after": loadavg()}


def repeat(bank, edges, reps: int, onesided: bool = False, windows=None) -> dict:
    runs = [timed_stream(bank, edges, onesided, windows) for _ in range(reps)]
    for r in runs[1:]:
        if r["values_half"] != runs[0]["values_half"]:
            raise RuntimeError("repetitions gave different values")
    out = dict(runs[0])
    out["us_per_edge_reps"] = [r["us_per_edge"] for r in runs]
    out["us_per_edge"] = float(np.median(out["us_per_edge_reps"]))
    out["seconds"] = float(np.median([r["seconds"] for r in runs]))
    out["load"] = [min(r["load_before"] for r in runs), max(r["load_after"] for r in runs)]
    if windows is not None:
        for i, w in enumerate(out["windows"]):
            w["seconds_reps"] = [r["windows"][i]["seconds"] for r in runs]
            w["seconds"] = float(np.median(w["seconds_reps"]))
    return out


def summary(bank: PrototypeBank, edges) -> dict:
    B = np.diff(bank.offsets)
    return {"edges": int(len(edges[0])), "m": int(bank.m), "B": B.tolist(), "B_mean": float(B.mean()),
            "columns": int((B + 1).sum()), "L": int(bank.L), "prototype_vertices": bank.nV.tolist()}


def fit_loglog(x, y) -> dict:
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    lx, ly = np.log(x[ok]), np.log(y[ok])
    if lx.size < 3:
        return {"slope": float("nan"), "n": int(lx.size)}
    r = stats.linregress(lx, ly)
    t = stats.t.ppf(0.975, lx.size - 2)
    return {"slope": float(r.slope), "ci95": [float(r.slope - t * r.stderr), float(r.slope + t * r.stderr)],
            "intercept": float(r.intercept), "r2": float(r.rvalue ** 2), "n": int(lx.size),
            "x_range": [float(np.exp(lx.min())), float(np.exp(lx.max()))]}


# ------------------------------------------------------------------------------------------- experiments ---
def stream_for(preset: str, target_A: int, seed: int = 1) -> tuple:
    cfg = PRESETS[preset]
    n = 20_000
    while True:
        e = generate_stream(cfg.with_(n_edges=n), seed)
        k = prefix_with_classes(e, cfg.L, target_A)
        if k < n or n >= 20_000_000:
            return tuple(x[:k] for x in e)
        n *= 4


def exp_A(a, work: Path, B: int = 500, streamspot: bool = True) -> dict:
    out = {}
    for preset in ("hub", "diverse"):
        protos = cached_protos(work, f"{preset}_B{B}_x5", lambda: [proto_from_preset(preset, B, 1000 + s)
                                                                   for s in range(5)])
        bank = make_bank(protos, PRESETS[preset].L)
        edges = stream_for(preset, a.a_max, seed=1)
        n = len(edges[0])
        win = np.unique(np.geomspace(200, n, a.windows).astype(np.int64))
        win[-1] = n
        warm(bank, edges)
        res = {}
        for model, one in (("dB", False), ("dBplus", True)):
            log(f"[A] {preset} B = {B} {model}: {n:,} edges, {win.size} windows")
            res[model] = repeat(bank, edges, a.reps, one, win)
        out[preset] = {"setup": summary(bank, edges), "config": PRESETS[preset].as_dict(), **res}
    if not streamspot:
        return out
    # StreamSpot, two graphs of COST.md against its m = 5 bank
    from check_correctness import load_bank

    bank = load_bank(COST / "bank_m5.npz")
    for gid in (93, 536):
        z = np.load(COST / "graphs" / f"g{gid}.npz")
        edges = tuple(np.ascontiguousarray(z[k], dtype=np.int64) for k in ("src", "src_type", "dst", "dst_type",
                                                                           "e_type"))
        n = len(edges[0])
        win = np.unique(np.geomspace(200, n, a.windows).astype(np.int64))
        win[-1] = n
        warm(bank, edges)
        res = {}
        for model, one in (("dB", False), ("dBplus", True)):
            log(f"[A] StreamSpot g{gid} {model}: {n:,} edges")
            res[model] = repeat(bank, edges, a.reps, one, win)
        out[f"streamspot_g{gid}"] = {"setup": summary(bank, edges), **res}
    return out


def exp_B(a, work: Path) -> dict:
    out = {}
    Bs = [16, 32, 64, 128, 256, 512, 1024, 2048, 3072]
    for preset in ("hub", "diverse"):
        edges = stream_for(preset, 500, seed=1)
        res = []
        for B in Bs:
            protos = cached_protos(work, f"{preset}_B{B}_x5", lambda: [proto_from_preset(preset, B, 2000 + s)
                                                                      for s in range(5)])
            bank = make_bank(protos, PRESETS[preset].L)
            warm(bank, edges)
            r = {"B_target": B, **summary(bank, edges)}
            for model, one in (("dB", False), ("dBplus", True)):
                r[model] = repeat(bank, edges, a.reps, one)
                r[model].pop("windows")
            log(f"[B] {preset} B = {B} ({r['B_mean']:.0f}): {r['dB']['us_per_edge']:.1f} / "
                f"{r['dBplus']['us_per_edge']:.1f} us/edge")
            res.append(r)
        out[preset] = {"A_final": int(stream_classes(edges, PRESETS[preset].L).size), "edges": len(edges[0]),
                       "runs": res}
    return out


def exp_m(a, work: Path) -> dict:
    preset = "hub"
    edges = stream_for(preset, 500, seed=1)
    protos = cached_protos(work, f"{preset}_B500_x40", lambda: [proto_from_preset(preset, 500, 3000 + s)
                                                                for s in range(40)])
    res = []
    for m in (1, 2, 5, 10, 20, 40):
        bank = make_bank(protos[:m], PRESETS[preset].L)
        warm(bank, edges)
        r = {"m_value": m, **summary(bank, edges)}
        for model, one in (("dB", False), ("dBplus", True)):
            r[model] = repeat(bank, edges, a.reps, one)
            r[model].pop("windows")
        log(f"[m] m = {m}: {r['dB']['us_per_edge']:.1f} / {r['dBplus']['us_per_edge']:.1f} us/edge")
        res.append(r)
    return {"preset": preset, "A_final": int(stream_classes(edges, PRESETS[preset].L).size),
            "edges": len(edges[0]), "runs": res}


def exp_L(a, work: Path) -> dict:
    preset = "hub"
    cfg = PRESETS[preset]
    edges = stream_for(preset, 500, seed=1)
    protos = cached_protos(work, f"{preset}_B500_x40", lambda: [proto_from_preset(preset, 500, 3000 + s)
                                                                for s in range(40)])[:5]
    pad = []
    ref_vals = None
    for L in (8, 16, 32, 64, 128, 256, 512, 1024):
        bank = pad_bank(protos, L)
        warm(bank, edges)
        r = {"L_value": L, **summary(bank, edges)}
        for model, one in (("dB", False), ("dBplus", True)):
            r[model] = repeat(bank, edges, a.reps, one)
            r[model].pop("windows")
        if ref_vals is None:
            ref_vals = (r["dB"]["values_half"], r["dBplus"]["values_half"])
        r["same_values_as_L8"] = (r["dB"]["values_half"], r["dBplus"]["values_half"]) == ref_vals
        log(f"[L pad] L = {L}: {r['dB']['us_per_edge']:.1f} / {r['dBplus']['us_per_edge']:.1f} us/edge")
        pad.append(r)
    nat = []
    for Lb in (2, 4, 8, 16, 32, 64):
        c = cfg.with_(n_labels=Lb, n_edges=a.l_edges)
        g = generate_stream(c, 1)
        ps = [stream_classes(generate_stream(c, 4000 + s), c.L) for s in range(5)]
        bank = make_bank(ps, c.L)
        warm(bank, g)
        r = {"labels": Lb, "A_final": int(stream_classes(g, c.L).size), **summary(bank, g)}
        for model, one in (("dB", False), ("dBplus", True)):
            r[model] = repeat(bank, g, a.reps, one)
            r[model].pop("windows")
        log(f"[L nat] labels = {Lb}: A = {r['A_final']}, B = {r['B_mean']:.0f}: {r['dB']['us_per_edge']:.1f} / "
            f"{r['dBplus']['us_per_edge']:.1f} us/edge")
        nat.append(r)
    return {"preset": preset, "padding": pad, "natural": nat, "edges_padding": len(edges[0])}


def exp_scratch(a, work: Path, res: dict) -> dict:
    """From-scratch solves (isgad.branches.d_branch, POT) at the end of the streams of experiment A3000 (A = a_max,
    B = 3,000), checked against the incremental values, to put the per-edge time of the worst regime in context."""
    from isgad.branches import d_branch

    out = {}
    for preset in ("hub", "diverse"):
        protos = cached_protos(work, f"{preset}_B3000_x5", lambda: [proto_from_preset(preset, 3000, 1000 + s)
                                                                    for s in range(5)])
        H = stream_classes(stream_for(preset, a.a_max, seed=1), PRESETS[preset].L)
        vals = res["A3000"][preset]["dB"]["values_half"]
        ts, same = [], True
        for j, P in enumerate(protos):
            t = time.perf_counter()
            v = d_branch(H, P)
            ts.append(time.perf_counter() - t)
            same &= int(v) == int(vals[j])
        last = res["A3000"][preset]["dB"]["windows"][-1]
        out[preset] = {"A": int(H.size), "scratch_seconds_per_prototype": ts, "same_values": bool(same),
                       "incremental_us_per_edge_last_window": last["seconds"] / last["edges"] * 1e6,
                       "load": loadavg()}
        log(f"[scratch] {preset}: {np.sum(ts):.2f} s for 5 prototypes, same values {same}")
    return out


# ----------------------------------------------------------------------------------------------- analysis ---
def prop4_fit(windows: List[dict], cols: int, B_mean: float) -> dict:
    """time = c1 x events x columns + c2 x stage work (NNLS), on the windows."""
    from scipy.optimize import nnls

    t = np.array([w["seconds"] for w in windows])
    ev = np.array([w["insertions"] + w["moves"] for w in windows], float)
    A = np.array([w["A"] for w in windows], float)
    stage = np.array([w["pops"] for w in windows], float) * (A + B_mean + 2) + \
        np.array([w["reached_rows"] for w in windows], float) * (B_mean + 1)
    X = np.stack([ev * cols, stage], axis=1)
    coef, _ = nnls(X, t)
    pred = X @ coef
    r2 = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    lr2 = 1 - ((np.log(t) - np.log(np.maximum(pred, 1e-12))) ** 2).sum() / ((np.log(t) - np.log(t).mean()) ** 2).sum()
    return {"ns_per_event_column": float(coef[0] * 1e9), "ns_per_stage_unit": float(coef[1] * 1e9), "r2": float(r2),
            "r2_log": float(lr2), "share_stage_time": float((X[:, 1] * coef[1]).sum() / max(pred.sum(), 1e-12)),
            "windows": int(t.size)}


def analyse(res: dict) -> dict:
    an = {}
    for exp in ("A", "A3000"):
        if exp not in res:
            continue
        an[exp] = {}
        for key, r in res[exp].items():
            for model in ("dB", "dBplus"):
                ws = [w for w in r[model]["windows"] if w["edges"] >= 100]
                sel = [w for w in ws if w["A"] >= 100]
                cols, Bm = r["setup"]["columns"], r["setup"]["B_mean"]
                stage = [w["pops"] * (w["A"] + Bm + 2) + w["reached_rows"] * (Bm + 1) for w in sel]
                an[exp][f"{key}|{model}"] = {
                    "time_per_edge_vs_A": fit_loglog([w["A"] for w in sel], [w["seconds"] / w["edges"] for w in sel]),
                    "stage_work_per_edge_vs_A": fit_loglog([w["A"] for w in sel],
                                                           [s / w["edges"] for s, w in zip(stage, sel)]),
                    "stages_per_edge_vs_A": fit_loglog([w["A"] for w in sel], [w["stages"] / w["edges"] for w in sel]),
                    "work_per_stage_vs_A": fit_loglog([w["A"] for w in sel if w["stages"]],
                                                      [s / w["stages"] for s, w in zip(stage, sel) if w["stages"]]),
                    "pops_per_stage_vs_A": fit_loglog([w["A"] for w in sel if w["stages"]],
                                                      [w["pops"] / w["stages"] for w in sel if w["stages"]]),
                    "reached_per_stage_vs_A": fit_loglog([w["A"] for w in sel if w["stages"]],
                                                         [w["reached_rows"] / w["stages"] for w in sel if w["stages"]]),
                    "arrays_vs_A": fit_loglog([w["A"] for w in sel], [w["arrays_bytes"] for w in sel]),
                    "prop4_model": prop4_fit(ws, cols, Bm),
                    "A_max": int(max(w["A"] for w in ws)), "edges": r["setup"]["edges"],
                    "us_per_edge_total": r[model]["us_per_edge"],
                    "memory_arrays_MiB_end": r[model]["memory"]["arrays_bytes"] / 2 ** 20,
                    "heap_MiB_end": r[model]["heap_bytes"] / 2 ** 20, "slots_end": r[model]["memory"]["class_capacity"]}
    if "B" in res:
        an["B"] = {}
        for preset, r in res["B"].items():
            for model in ("dB", "dBplus"):
                x = [q["B_mean"] for q in r["runs"]]
                an["B"][f"{preset}|{model}"] = {
                    "time_per_edge_vs_B": fit_loglog(x, [q[model]["us_per_edge"] for q in r["runs"]]),
                    "time_per_edge_vs_B_upper_half": fit_loglog(x[len(x) // 2:], [q[model]["us_per_edge"]
                                                                                 for q in r["runs"]][len(x) // 2:]),
                    "arrays_vs_B": fit_loglog(x, [q[model]["memory"]["arrays_bytes"] for q in r["runs"]]),
                    "heap_vs_B": fit_loglog(x, [q[model]["heap_bytes"] for q in r["runs"]])}
    if "m" in res:
        r = res["m"]
        an["m"] = {model: {"time_per_edge_vs_m": fit_loglog([q["m_value"] for q in r["runs"]],
                                                            [q[model]["us_per_edge"] for q in r["runs"]]),
                           "arrays_vs_m": fit_loglog([q["m_value"] for q in r["runs"]],
                                                     [q[model]["memory"]["arrays_bytes"] for q in r["runs"]]),
                           "heap_vs_m": fit_loglog([q["m_value"] for q in r["runs"]],
                                                   [q[model]["heap_bytes"] for q in r["runs"]])}
                   for model in ("dB", "dBplus")}
    if "L" in res:
        r = res["L"]
        an["L"] = {}
        for model in ("dB", "dBplus"):
            an["L"][f"padding|{model}"] = {
                "time_per_edge_vs_L": fit_loglog([q["L_value"] for q in r["padding"]],
                                                 [q[model]["us_per_edge"] for q in r["padding"]]),
                "arrays_vs_L": fit_loglog([q["L_value"] for q in r["padding"]],
                                          [q[model]["memory"]["arrays_bytes"] for q in r["padding"]]),
                "heap_vs_L": fit_loglog([q["L_value"] for q in r["padding"]],
                                        [q[model]["heap_bytes"] for q in r["padding"]])}
            an["L"][f"natural|{model}"] = {
                "time_per_edge_vs_L": fit_loglog([q["labels"] for q in r["natural"]],
                                                 [q[model]["us_per_edge"] for q in r["natural"]]),
                "A_vs_L": fit_loglog([q["labels"] for q in r["natural"]], [q["A_final"] for q in r["natural"]]),
                "B_vs_L": fit_loglog([q["labels"] for q in r["natural"]], [q["B_mean"] for q in r["natural"]])}
    return an


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results/algo")
    ap.add_argument("--work", type=Path, default=ROOT / "results/algo/work/scaling")
    ap.add_argument("--exp", default="A,B,m,L")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--windows", type=int, default=60)
    ap.add_argument("--a-max", type=int, default=3200)
    ap.add_argument("--l-edges", type=int, default=30_000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    raw = a.work / f"raw{a.tag}.json"
    res = json.loads(raw.read_text()) if raw.exists() else {}
    if not a.analyse_only:
        cpu = subprocess.run(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"], capture_output=True,
                             text=True).stdout.strip()
        res.setdefault("meta", {}).update(
            {"cpu": cpu, "python": platform.python_version(), "numpy": np.__version__,
             "numba": __import__("numba").__version__, "reps": a.reps, "windows": a.windows, "a_max": a.a_max,
             "mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
             "command": "python scripts/bench_scaling.py " + " ".join(sys.argv[1:])})
        sys.path.insert(0, str(ROOT / "scripts"))
        for name in a.exp.split(","):
            t0 = time.perf_counter()
            res[name] = {"A": exp_A, "A3000": lambda a_, w_: exp_A(a_, w_, B=3000, streamspot=False), "B": exp_B,
                         "m": exp_m, "L": exp_L, "scratch": lambda a_, w_: exp_scratch(a_, w_, res)}[name](a, a.work)
            res.setdefault("meta", {})[f"seconds_{name}"] = time.perf_counter() - t0
            res["meta"][f"reps_{name}"] = a.reps
            raw.write_text(json.dumps(res))
            log(f"experiment {name} done in {time.perf_counter() - t0:.0f} s")
    an = analyse(res)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"scaling{a.tag}.json").write_text(json.dumps({"meta": res.get("meta"), "analysis": an,
                                                           "raw_file": str(raw)}, indent=1))
    res.setdefault("meta", {})["raw_file"] = str(raw)
    (a.out / f"SCALING{a.tag}.md").write_text(report_md(res, an))
    log("analysis written")



# ------------------------------------------------------------------------------------------------- report ---
def _s(f: dict) -> str:
    if not f or not np.isfinite(f.get("slope", np.nan)):
        return "-"
    return f"{f['slope']:.2f} [{f['ci95'][0]:.2f}, {f['ci95'][1]:.2f}]"


def _load(r: dict) -> str:
    lo = r.get("load")
    return f"{lo[0]:.1f}-{lo[1]:.1f}" if lo else "-"


def report_md(res: dict, an: dict) -> str:
    meta = res.get("meta", {})
    L = ["# Scaling of the incremental engine", ""]
    L.append(f"Generated by `scripts/bench_scaling.py` (analysis: `scaling.json`; raw windows and runs: "
             f"`{meta.get('raw_file', 'work/scaling/raw.json')}`). Machine: {meta.get('cpu', '?')} (WSL2, 16 logical "
             f"CPUs, shared with other jobs: the 1-minute load average is given with every measurement), numba "
             f"{meta.get('numba')}, one process, one thread. Every value is the median of the runs of a fresh engine "
             "(number of runs per experiment: " + ", ".join(f"{k[5:]} {v}" for k, v in meta.items()
                                                            if k.startswith("reps_")) + "). Graphs: `isgad.synthetic` presets `hub` (hub-dominated, few classes per edge, as "
             "StreamSpot) and `diverse` (Chung-Lu, about one class per vertex of degree >= 2); prototypes from the "
             "same preset with other seeds, cut at the first prefix with B classes. Slopes: least squares of log y "
             "on log x, with a 95 % confidence interval. Memory: `arrays` = bytes of the engine arrays "
             "(`StreamGED.memory`), `heap` = bytes held by malloc after the stream minus before the engine (includes "
             "the typed dicts); MiB.")
    L.append("")
    L.append("**What Proposition 4 predicts.** Per event and prototype: O(1) (saturated in-place change), O(B) (delta "
             "row, dual minimum, released unit), O(BL) (row built from scratch) and, for a stage, O(S (A + B) + R B) "
             "with S popped columns and R reached rows, at most O(B (A + B)). Hence per-edge time exponents at most 1 "
             "in A, at most 2 in B (1 when no stage runs), 1 in m, and at most 1 in L (label copies on new classes, "
             "comparisons on hash hits, rows built from scratch); memory 12 A_cap sum_j (B_j + 1) bytes for the cost "
             "and flow arrays (exponent 1 in A_cap, B and m, 0 in L) plus O(A_cap (m + L) + |V_G|).")
    L.append("")
    for exp, Bp in (("A", 500), ("A3000", 3000)):
        if exp not in an:
            continue
        L.append(f"## (a) Number A of live classes of the growing graph (B = {Bp} per prototype, m = 5)")
        L.append("")
        L.append("Windows of a geometric grid of edge counts along one stream (60 windows), A at the end of the "
                 "window; slopes over the windows with A >= 100. *work/stage* = (S (A + B + 2) + R (B + 1)) per "
                 "stage, the stage term of Prop. 4 counted from the engine counters.")
        L.append("")
        L.append("| stream | model | edges | max A | us/edge (whole stream) | slope time/edge vs A | slope stages/edge "
                 "vs A | slope work/stage vs A | slope S/stage | slope R/stage | arrays at end (MiB) | heap at end "
                 "(MiB) | load |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, v in an[exp].items():
            key, model = k.split("|")
            r = res[exp][key][model]
            L.append(f"| {key} | {'d_B' if model == 'dB' else 'd_B+'} | {v['edges']:,} | {v['A_max']:,} | "
                     f"{v['us_per_edge_total']:.1f} | {_s(v['time_per_edge_vs_A'])} | {_s(v['stages_per_edge_vs_A'])} | "
                     f"{_s(v['work_per_stage_vs_A'])} | {_s(v['pops_per_stage_vs_A'])} | "
                     f"{_s(v['reached_per_stage_vs_A'])} | {v['memory_arrays_MiB_end']:.1f} | {v['heap_MiB_end']:.1f} | "
                     f"{_load(r)} |")
        L.append("")
        L.append("**Prop. 4 cost model** fitted on the windows: time = c1 x (events x sum_j (B_j + 1)) + c2 x "
                 "sum over stages (S (A + B + 2) + R (B + 1)) (non-negative least squares, all windows of >= 100 "
                 "edges).")
        L.append("")
        L.append("| stream | model | windows | c1 (ns per event and column) | c2 (ns per stage unit) | R^2 | R^2 (log) | "
                 "share of the fitted time in stages |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, v in an[exp].items():
            key, model = k.split("|")
            f = v["prop4_model"]
            L.append(f"| {key} | {'d_B' if model == 'dB' else 'd_B+'} | {f['windows']} | "
                     f"{f['ns_per_event_column']:.2f} | {f['ns_per_stage_unit']:.2f} | {f['r2']:.3f} | "
                     f"{f['r2_log']:.3f} | {f['share_stage_time']:.2f} |")
        L.append("")
    if "scratch" in res:
        L.append("**From scratch at the end of the B = 3,000 streams** (`isgad.branches.d_branch`, POT network "
                 "simplex, one prototype at a time; values equal to the incremental ones: "
                 + ", ".join(f"{k} {v['same_values']}" for k, v in res["scratch"].items()) + "): "
                 + "; ".join(f"{k}: {np.sum(v['scratch_seconds_per_prototype']):.1f} s for the 5 prototypes at A = "
                             f"{v['A']:,}, against {v['incremental_us_per_edge_last_window'] / 1e3:.2f} ms per edge "
                             f"for the incremental engine in the last window (ratio "
                             f"{np.sum(v['scratch_seconds_per_prototype']) / (v['incremental_us_per_edge_last_window'] * 1e-6):,.0f}; "
                             f"load {v['load']:.1f})" for k, v in res["scratch"].items()) + ".")
        L.append("")
    if "B" in an:
        L.append("## (b) Number B of classes per prototype (m = 5)")
        L.append("")
        for preset, r in res["B"].items():
            L.append(f"Stream `{preset}`: {r['edges']:,} edges, {r['A_final']} classes at the end.")
            L.append("")
            L.append("| B target | B (mean of 5) | prototype vertices (mean) | d_B us/edge | d_B+ us/edge | arrays (MiB) | "
                     "heap (MiB) | load |")
            L.append("|---|---|---|---|---|---|---|---|")
            for q in r["runs"]:
                L.append(f"| {q['B_target']} | {q['B_mean']:.0f} | {np.mean(q['prototype_vertices']):,.0f} | "
                         f"{q['dB']['us_per_edge']:.1f} | {q['dBplus']['us_per_edge']:.1f} | "
                         f"{q['dB']['memory']['arrays_bytes'] / 2 ** 20:.1f} | {q['dB']['heap_bytes'] / 2 ** 20:.1f} | "
                         f"{_load(q['dB'])} |")
            L.append("")
            for model in ("dB", "dBplus"):
                v = an["B"][f"{preset}|{model}"]
                L.append(f"* {preset}, {'d_B' if model == 'dB' else 'd_B+'}: slope of time per edge vs B "
                         f"{_s(v['time_per_edge_vs_B'])} (upper half of the B range: "
                         f"{_s(v['time_per_edge_vs_B_upper_half'])}); arrays vs B {_s(v['arrays_vs_B'])}; heap vs B "
                         f"{_s(v['heap_vs_B'])}.")
            L.append("")
    if "m" in an:
        r = res["m"]
        L.append(f"## (c) Number m of prototypes (B = 500, stream `hub` of {r['edges']:,} edges, {r['A_final']} "
                 "classes)")
        L.append("")
        L.append("| m | columns sum_j (B_j + 1) | d_B us/edge | d_B+ us/edge | arrays (MiB) | heap (MiB) | load |")
        L.append("|---|---|---|---|---|---|---|")
        for q in r["runs"]:
            L.append(f"| {q['m_value']} | {q['columns']:,} | {q['dB']['us_per_edge']:.1f} | "
                     f"{q['dBplus']['us_per_edge']:.1f} | {q['dB']['memory']['arrays_bytes'] / 2 ** 20:.1f} | "
                     f"{q['dB']['heap_bytes'] / 2 ** 20:.1f} | {_load(q['dB'])} |")
        L.append("")
        for model in ("dB", "dBplus"):
            v = an["m"][model]
            L.append(f"* {'d_B' if model == 'dB' else 'd_B+'}: slope of time per edge vs m {_s(v['time_per_edge_vs_m'])}; "
                     f"arrays vs m {_s(v['arrays_vs_m'])}; heap vs m {_s(v['heap_vs_m'])}.")
        L.append("")
    if "L" in an:
        r = res["L"]
        L.append("## (d) Label alphabet size L")
        L.append("")
        L.append(f"(i) *Padded vocabulary*: the stream and the first 5 prototypes of (c) ({r['edges_padding']:,} edges), "
                 "label dimension padded with unused labels: same graph, same classes, same values (checked).")
        L.append("")
        L.append("| L | d_B us/edge | d_B+ us/edge | arrays (MiB) | heap (MiB) | same values as L = 8 | load |")
        L.append("|---|---|---|---|---|---|---|")
        for q in r["padding"]:
            L.append(f"| {q['L_value']} | {q['dB']['us_per_edge']:.1f} | {q['dBplus']['us_per_edge']:.1f} | "
                     f"{q['dB']['memory']['arrays_bytes'] / 2 ** 20:.1f} | {q['dB']['heap_bytes'] / 2 ** 20:.1f} | "
                     f"{q['same_values_as_L8']} | {_load(q['dB'])} |")
        L.append("")
        L.append("(ii) *Generated labels*: preset `hub` with 2 to 64 edge labels (3 vertex types), G and each of the 5 "
                 "prototypes of 30,000 edges; A and B change with L.")
        L.append("")
        L.append("| edge labels | A of G | B (mean) | d_B us/edge | d_B+ us/edge | arrays (MiB) | heap (MiB) | load |")
        L.append("|---|---|---|---|---|---|---|---|")
        for q in r["natural"]:
            L.append(f"| {q['labels']} | {q['A_final']:,} | {q['B_mean']:.0f} | {q['dB']['us_per_edge']:.1f} | "
                     f"{q['dBplus']['us_per_edge']:.1f} | {q['dB']['memory']['arrays_bytes'] / 2 ** 20:.1f} | "
                     f"{q['dB']['heap_bytes'] / 2 ** 20:.1f} | {_load(q['dB'])} |")
        L.append("")
        for model in ("dB", "dBplus"):
            v, w = an["L"][f"padding|{model}"], an["L"][f"natural|{model}"]
            L.append(f"* {'d_B' if model == 'dB' else 'd_B+'}: padded, slope of time per edge vs L "
                     f"{_s(v['time_per_edge_vs_L'])}, arrays vs L {_s(v['arrays_vs_L'])}, heap vs L "
                     f"{_s(v['heap_vs_L'])}; generated, time vs L {_s(w['time_per_edge_vs_L'])} (A vs L "
                     f"{_s(w['A_vs_L'])}, B vs L {_s(w['B_vs_L'])}).")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
