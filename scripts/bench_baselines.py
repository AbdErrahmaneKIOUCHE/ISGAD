"""Baselines for the per-edge output of ISGAD: exact d_B(G_t, P_j) to m = 10 prototypes after every edge t.

Same 14 StreamSpot graphs, prototypes (m = 10) and machine as results/leads_protocol/COST.md (the graphs and the
prototype bank are read from its work directory, results/leads_protocol/work/cost). Four ways to produce, after
every edge, the m values d_B(G_t, P_j):

(a) ``class_scratch``: the class histogram of G_t is kept up to date along the stream (``BranchHist`` below: an
    additive 64-bit hash of the branch, every hash hit checked against the stored branch, O(L) per event), and the m
    class-level transportation problems are solved from scratch with the network simplex of POT (``ot.emd``) on a
    cost matrix built from scratch (numba, O(A B L) per prototype). Too slow to run after every edge: it is run at
    every K-th edge (K = 1000) and at the last edge, every sampled cost is charged to the K edges it stands for
    (systematic sample), which gives the per-edge distribution and the extrapolated total; the histogram
    maintenance is timed over the whole stream. Also run at LEADS's stage grid (round(2^(i/4)), then |E|).
(b) ``vertex_scratch``: the textbook way to compute BRANCH: the (n + |V_P|) x (n + |V_P|) Riesen-Bunke matrix with
    the branch costs (``isgad.branches.bp_matrix``, expanded from the class costs, forbidden cells +inf) solved by
    scipy's ``linear_sum_assignment``, for every prototype, at a few positions of a few graphs (each solve takes tens
    of seconds to minutes); the total over a graph is extrapolated from them.
(c) ``generic``: ``StreamGED`` with the four GED-specific rules switched off (delta_rows, saturated, inplace,
    early_stop = False): every event is a unit of supply moved between two classes (a new class gets a cost row
    computed from its branch), repaired by one textbook successive-shortest-path / Hungarian stage (Dijkstra on
    reduced costs, all the rows with flow into a popped column are reached, ties broken by column index). This is
    our stand-in for generic dynamic assignment / optimal transport re-optimisation (dynamic Hungarian of
    Mills-Tettey et al. 2007; its use for branch bounds by Chang et al. 2022; dynamic OT under mass moves by Xu &
    Ding 2024) on the same class-level problem; it is not their code.
(d) ``engine``: ``StreamGED`` with its defaults (the current engine, re-measured).

(b') ``vertex_dynamic``: the Riesen-Bunke matrix maintained by the incremental assignment step and the dynamic
    Hungarian algorithm (isgad.assignment, through scripts/bench_incremental.py), one prototype, first 2,000 edges of
    two graphs (prefix only: it is slower per edge than (a)).

(c) and (d) run over every edge in the same process (default, generic, default again), with the time-stamp counter
read before and after every edge; the values after every edge are recorded (outside the timed region) and compared.
(a) and (b) are compared with the engine's values at every position where they are run. d_B+ (``onesided``) is
also streamed by the default engine (timed, values recorded) for scripts/usecase_monitoring.py. ``engine_seq``
re-times the default engine one graph after the other in one process (plain passes of d_B and d_B+, and a timed
pass that also records the edges at which the class slots double); the tables use these times for (d).

    PYTHONPATH=src python scripts/bench_baselines.py --workers 5

Outputs: results/algo/baselines.json, results/algo/BASELINES.md, paper/figures/baselines_*.pdf; per-edge values
and ticks in the work directory (default results/algo/work/baselines, not versioned).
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
from numba import int32, int64, njit, types, uint64  # noqa: E402
from numba.experimental import jitclass  # noqa: E402
from numba.typed import Dict as NDict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

COST_WORK = ROOT / "results/leads_protocol/work/cost"  # graphs and prototype banks of COST.md
OUT_DIR = ROOT / "results/algo"
FIG_DIR = ROOT / "paper/figures"
ENGINE_SEED = 0
M = 10
K_SAMPLE = 1000  # (a): every K-th edge
GENERIC = {"delta_rows": False, "saturated": False, "inplace": False, "early_stop": False}
PCTS = (50, 90, 99, 99.9)
BUDGETS_US = (10, 100, 1000, 10_000, 100_000, 1_000_000)
VERTEX_FULL = (338, 93, 536)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loadavg() -> List[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def task_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.update({"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(ROOT / "src")})
    return env


# ------------------------------------------------------------------------------------------ inputs ---
def load_bank(path: Path):
    from isgad.engine import PrototypeBank

    z = np.load(path)
    return PrototypeBank(L=int(z["L"]), offsets=z["offsets"], vtype=z["vtype"], cin=z["cin"], cout=z["cout"],
                         mult=z["mult"], nV=z["nV"], nE=z["nE"])


def bank_classes(bank) -> list:
    from isgad.branches import BranchClasses

    return [BranchClasses(bank.vtype[a:b], bank.cin[a:b], bank.cout[a:b], bank.mult[a:b])
            for a, b in zip(bank.offsets[:-1], bank.offsets[1:])]


def load_graph(gid: int):
    z = np.load(COST_WORK / "graphs" / f"g{gid}.npz")
    edges = tuple(np.ascontiguousarray(z[k], dtype=np.int64) for k in ("src", "src_type", "dst", "dst_type",
                                                                       "e_type"))
    return edges, z["record_at"].astype(np.int64)


def setup_graphs() -> List[dict]:
    return json.loads((COST_WORK / "setup.json").read_text())["graphs"]


# --------------------------------------------------------------------- branch histogram (numba) ---
_hspec = [
    ("L", int64), ("Zt", uint64[:]), ("Zi", uint64[:]), ("Zo", uint64[:]),
    ("vmap", types.DictType(int64, int64)), ("nv", int64), ("ne", int64), ("vclass", int64[:]),
    ("cmap", types.DictType(uint64, int64)), ("cap", int64), ("c_type", int64[:]), ("c_in", int32[:, :]),
    ("c_out", int32[:, :]), ("c_hash", uint64[:]), ("c_key", uint64[:]), ("c_mult", int64[:]), ("c_gen", int64[:]),
    ("free", int64[:]), ("nfree", int64), ("active", int64[:]), ("apos", int64[:]), ("nactive", int64),
    ("tin", int32[:]), ("tout", int32[:]), ("probes", int64),
]


@jitclass(_hspec)
class BranchHist:
    """Class histogram of a growing multigraph (the bookkeeping part of the engine, without any transportation
    problem): vertex -> class slot, class slot -> (type, in counts, out counts, multiplicity). A branch is found by
    an additive 64-bit hash (O(1) update per event) and every hash hit is checked against the stored branch
    (probing on a mismatch). ``c_gen[s]`` changes whenever slot s is handed out again, so that cost rows can be
    cached per (slot, generation)."""

    def __init__(self, L, Zt, Zi, Zo, cap):
        self.L = L
        self.Zt = Zt
        self.Zi = Zi
        self.Zo = Zo
        self.vmap = NDict.empty(key_type=int64, value_type=int64)
        self.nv = 0
        self.ne = 0
        self.vclass = np.empty(1024, dtype=np.int64)
        self.cmap = NDict.empty(key_type=uint64, value_type=int64)
        self.cap = 0
        self.c_type = np.empty(0, dtype=np.int64)
        self.c_in = np.empty((0, L), dtype=np.int32)
        self.c_out = np.empty((0, L), dtype=np.int32)
        self.c_hash = np.empty(0, dtype=np.uint64)
        self.c_key = np.empty(0, dtype=np.uint64)
        self.c_mult = np.empty(0, dtype=np.int64)
        self.c_gen = np.empty(0, dtype=np.int64)
        self.free = np.empty(0, dtype=np.int64)
        self.nfree = 0
        self.active = np.empty(0, dtype=np.int64)
        self.apos = np.empty(0, dtype=np.int64)
        self.nactive = 0
        self.tin = np.zeros(L, dtype=np.int32)
        self.tout = np.zeros(L, dtype=np.int32)
        self.probes = 0
        self._grow(cap)

    def _grow(self, new):
        old = self.cap
        L = self.L
        ct = np.zeros(new, dtype=np.int64)
        ci = np.zeros((new, L), dtype=np.int32)
        co = np.zeros((new, L), dtype=np.int32)
        ch = np.zeros(new, dtype=np.uint64)
        ck = np.zeros(new, dtype=np.uint64)
        cm = np.zeros(new, dtype=np.int64)
        cg = np.zeros(new, dtype=np.int64)
        ac = np.zeros(new, dtype=np.int64)
        ap = np.full(new, -1, dtype=np.int64)
        fr = np.zeros(new, dtype=np.int64)
        for s in range(old):
            ct[s] = self.c_type[s]
            ch[s] = self.c_hash[s]
            ck[s] = self.c_key[s]
            cm[s] = self.c_mult[s]
            cg[s] = self.c_gen[s]
            ap[s] = self.apos[s]
            for l in range(L):
                ci[s, l] = self.c_in[s, l]
                co[s, l] = self.c_out[s, l]
        for k in range(self.nactive):
            ac[k] = self.active[k]
        nf = 0
        for s in range(new - 1, old - 1, -1):  # slots handed out in increasing order
            fr[nf] = s
            nf += 1
        self.c_type = ct
        self.c_in = ci
        self.c_out = co
        self.c_hash = ch
        self.c_key = ck
        self.c_mult = cm
        self.c_gen = cg
        self.active = ac
        self.apos = ap
        self.free = fr
        self.nfree = nf
        self.cap = new

    def _new_slot(self):
        if self.nfree == 0:
            self._grow(2 * self.cap)
        self.nfree -= 1
        s = self.free[self.nfree]
        self.apos[s] = self.nactive
        self.active[self.nactive] = s
        self.nactive += 1
        self.c_gen[s] += 1
        return s

    def _release_slot(self, s):
        del self.cmap[self.c_key[s]]
        p = self.apos[s]
        last = self.active[self.nactive - 1]
        self.active[p] = last
        self.apos[last] = p
        self.nactive -= 1
        self.apos[s] = -1
        self.free[self.nfree] = s
        self.nfree += 1

    def _same(self, s, t):
        if self.c_type[s] != t:
            return False
        for l in range(self.L):
            if self.c_in[s, l] != self.tin[l] or self.c_out[s, l] != self.tout[l]:
                return False
        return True

    def _find(self, h, t):
        key = h
        while key in self.cmap:
            s = self.cmap[key]
            if self._same(s, t):
                return s
            self.probes += 1
            key = key * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
        return -1

    def _store(self, h, t):
        s = self._new_slot()
        key = h
        while key in self.cmap:
            key = key * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
        self.cmap[key] = s
        self.c_key[s] = key
        self.c_hash[s] = h
        self.c_type[s] = t
        for l in range(self.L):
            self.c_in[s, l] = self.tin[l]
            self.c_out[s, l] = self.tout[l]
        self.c_mult[s] = 0
        return s

    def _enter(self, h, t):
        s = self._find(h, t)
        if s < 0:
            s = self._store(h, t)
        self.c_mult[s] += 1
        return s

    def _insert(self, x, t, lab, out_side, in_side):
        for l in range(self.L):
            self.tin[l] = 0
            self.tout[l] = 0
        h = self.Zt[t]
        if out_side:
            self.tout[lab] += 1
            h += self.Zo[lab]
        if in_side:
            self.tin[lab] += 1
            h += self.Zi[lab]
        s = self._enter(h, t)
        if self.nv == self.vclass.size:
            nvc = np.empty(2 * self.nv, dtype=np.int64)
            nvc[: self.nv] = self.vclass
            self.vclass = nvc
        self.vmap[x] = self.nv
        self.vclass[self.nv] = s
        self.nv += 1

    def _move(self, i, lab, out):
        a = self.vclass[i]
        t = self.c_type[a]
        for l in range(self.L):
            self.tin[l] = self.c_in[a, l]
            self.tout[l] = self.c_out[a, l]
        if out:
            self.tout[lab] += 1
            h = self.c_hash[a] + self.Zo[lab]
        else:
            self.tin[lab] += 1
            h = self.c_hash[a] + self.Zi[lab]
        self.c_mult[a] -= 1
        if self.c_mult[a] == 0:
            self._release_slot(a)
        s = self._enter(h, t)
        self.vclass[i] = s

    def add_edge(self, x, tx, y, ty, lab):
        self.ne += 1
        if x == y:
            if x in self.vmap:
                i = self.vmap[x]
                self._move(i, lab, True)
                self._move(i, lab, False)
            else:
                self._insert(x, tx, lab, True, True)
            return
        if x in self.vmap:
            self._move(self.vmap[x], lab, True)
        else:
            self._insert(x, tx, lab, True, False)
        if y in self.vmap:
            self._move(self.vmap[y], lab, False)
        else:
            self._insert(y, ty, lab, False, True)

    def add_edges(self, src, st, dst, dt, et, a, b):
        for k in range(a, b):
            self.add_edge(src[k], st[k], dst[k], dt[k], et[k])

    def live(self):
        out = np.empty(self.nactive, dtype=np.int64)
        for k in range(self.nactive):
            out[k] = self.active[k]
        return out


def new_hist(L: int, seed: int = 0) -> BranchHist:
    rng = np.random.default_rng([seed, 11])
    Z = rng.integers(0, np.iinfo(np.int64).max, size=(3, L), dtype=np.int64).astype(np.uint64)
    Z = Z * np.uint64(2) + np.uint64(1)
    return BranchHist(L, Z[0].copy(), Z[1].copy(), Z[2].copy(), 64)


# ------------------------------------------------------------------------------- cost rows (numba) ---
class ProtoCosts:
    """Prototype j in the form used by the cost kernels: types, label counts (B, L) and degree terms (0 for the
    one-sided d_B+), insertion costs (0 for d_B+)."""

    def __init__(self, P, onesided: bool):
        self.B = P.size
        self.vtype = P.vtype.astype(np.int64)
        self.cin = np.ascontiguousarray(P.cin, dtype=np.int32)
        self.cout = np.ascontiguousarray(P.cout, dtype=np.int32)
        din = P.cin.sum(axis=1).astype(np.int64)
        dout = P.cout.sum(axis=1).astype(np.int64)
        self.ins = np.zeros(self.B, np.int64) if onesided else 2 + din + dout
        self.din = np.zeros(self.B, np.int64) if onesided else din
        self.dout = np.zeros(self.B, np.int64) if onesided else dout
        self.mult = P.mult.astype(np.float64)
        self.nV = int(P.mult.sum())


@njit(cache=True)
def cost_rows(c_type, c_in, c_out, slots, p_type, p_in, p_out, p_din, p_dout, out):
    """out[k, :B] = substitution costs (half units) of class slot slots[k] against every class of the prototype,
    out[k, B] = its deletion cost. With p_din = p_dout = 0 these are the costs of d_B+."""
    L = c_in.shape[1]
    B = p_type.size
    for k in range(slots.size):
        s = slots[k]
        di = 0
        do = 0
        for l in range(L):
            di += c_in[s, l]
            do += c_out[s, l]
        for b in range(B):
            ci = 0
            co = 0
            for l in range(L):
                x = c_in[s, l]
                y = p_in[b, l]
                ci += x if x < y else y
                x = c_out[s, l]
                y = p_out[b, l]
                co += x if x < y else y
            gi = (di if di > p_din[b] else p_din[b]) - ci
            go = (do if do > p_dout[b] else p_dout[b]) - co
            out[k, b] = 2 * (c_type[s] != p_type[b]) + gi + go
        out[k, B] = 2 + di + do


def solve_class(h: BranchHist, slots: np.ndarray, pc: ProtoCosts, rows: np.ndarray):
    """Optimal value (half units) of the class transportation problem of the live classes ``slots`` of h against
    prototype pc, whose cost rows are ``rows`` (len(slots) x (B + 1)); network simplex of POT."""
    import ot

    A = slots.size
    Mx = np.empty((A + 1, pc.B + 1), dtype=np.float64)
    Mx[:A] = rows
    Mx[A, :pc.B] = pc.ins
    Mx[A, pc.B] = 0.0
    a = np.empty(A + 1)
    a[:A] = h.c_mult[slots]
    a[A] = pc.nV
    b = np.empty(pc.B + 1)
    b[:pc.B] = pc.mult
    b[pc.B] = h.nv
    if A == 0:
        return int(round(float(np.dot(pc.mult, pc.ins))))
    F = ot.emd(a, b, Mx, numItermax=10_000_000)
    val = float((F * Mx).sum())
    out = int(round(val))
    if abs(val - out) > 1e-6:
        raise RuntimeError("non-integral transportation optimum")
    return out


class RowCache:
    """Cost rows of the live classes for one prototype, cached per (slot, generation of the slot): a class is an
    immutable branch, so its row is computed once (O(B L)) while it lives."""

    def __init__(self, pc: ProtoCosts):
        self.pc = pc
        self.rows = np.zeros((0, pc.B + 1), dtype=np.float64)
        self.gen = np.zeros(0, dtype=np.int64)
        self.computed = 0

    def get(self, h: BranchHist, slots: np.ndarray) -> np.ndarray:
        cap = int(h.cap)
        if self.rows.shape[0] < cap:
            r = np.zeros((cap, self.pc.B + 1), dtype=np.float64)
            r[: self.rows.shape[0]] = self.rows
            g = np.full(cap, -1, dtype=np.int64)
            g[: self.gen.size] = self.gen
            self.rows, self.gen = r, g
        cg = h.c_gen
        miss = slots[self.gen[slots] != cg[slots]]
        if miss.size:
            out = np.empty((miss.size, self.pc.B + 1), dtype=np.int64)
            pc = self.pc
            cost_rows(h.c_type, h.c_in, h.c_out, miss, pc.vtype, pc.cin, pc.cout, pc.din, pc.dout, out)
            self.rows[miss] = out
            self.gen[miss] = cg[miss]
            self.computed += int(miss.size)
        return self.rows[slots]


def rows_from_scratch(h: BranchHist, slots: np.ndarray, pc: ProtoCosts) -> np.ndarray:
    out = np.empty((slots.size, pc.B + 1), dtype=np.int64)
    cost_rows(h.c_type, h.c_in, h.c_out, slots, pc.vtype, pc.cin, pc.cout, pc.din, pc.dout, out)
    return out.astype(np.float64)


# ------------------------------------------------------------------------------- timers (numba) ---
def numba_timer():
    from llvmlite import ir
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
    def timed_record(e, src, st, dst, dt, et, ticks, vals):
        """Engine e over the edges; ticks[k] = time-stamp counter ticks of edge k, vals[k] = values after it (the
        copy is outside the timed region)."""
        m = vals.shape[1]
        for k in range(src.size):
            t0 = rdtsc()
            e.add_edge(src[k], st[k], dst[k], dt[k], et[k])
            ticks[k] = rdtsc() - t0
            for j in range(m):
                vals[k, j] = e.value[j]

    @njit
    def timed_record_caps(e, src, st, dst, dt, et, ticks, vals, caps):
        """timed_record, plus the number of class slots of the engine after every edge (a change is a doubling
        of the slots, whose copy of C, F and F^T is charged to that edge)."""
        m = vals.shape[1]
        for k in range(src.size):
            t0 = rdtsc()
            e.add_edge(src[k], st[k], dst[k], dt[k], et[k])
            ticks[k] = rdtsc() - t0
            for j in range(m):
                vals[k, j] = e.value[j]
            caps[k] = e.ccap

    @njit
    def timed_hist(h, src, st, dst, dt, et, ticks):
        for k in range(src.size):
            t0 = rdtsc()
            h.add_edge(src[k], st[k], dst[k], dt[k], et[k])
            ticks[k] = rdtsc() - t0

    @njit
    def overhead(ticks):
        for k in range(ticks.size):
            t0 = rdtsc()
            ticks[k] = rdtsc() - t0

    @njit
    def now():
        return rdtsc()

    return timed_record, timed_hist, overhead, now, timed_record_caps


def tsc_per_ns(now) -> float:
    now()
    t0, c0 = time.perf_counter_ns(), now()
    while time.perf_counter_ns() - t0 < 300_000_000:
        pass
    c1, t1 = now(), time.perf_counter_ns()
    return (c1 - c0) / (t1 - t0)


# ------------------------------------------------------------------------------------------- tasks ---
def stage_grid(n: int) -> np.ndarray:
    """LEADS's stage grid round(2^(i/4)) below n, then n (as results/leads_protocol/COST.md)."""
    q = np.unique(np.round(2.0 ** (np.arange(0, 4 * 40) / 4.0)).astype(np.int64))
    return np.concatenate([q[q < n], [n]]).astype(np.int64)


def sample_positions(n: int, k: int = K_SAMPLE) -> np.ndarray:
    """Systematic sample: every k-th edge, then the last one."""
    p = np.arange(k, n + 1, k, dtype=np.int64)
    return p if (p.size and p[-1] == n) else np.append(p, n).astype(np.int64)


def task_engine(t: dict) -> dict:
    """(d) default engine, (c) generic engine, (d) again, and d_B+: one timed pass each over every edge (ticks
    around every edge, values after every edge recorded outside the timed region); values compared at every edge;
    plus one plain pass of the default engine (whole graph timed at once)."""
    from isgad.engine import StreamGED

    work = Path(t["work"])
    gid = t["gid"]
    bank = load_bank(COST_WORK / "bank_m10.npz")
    edges, _ = load_graph(gid)
    n = edges[0].size
    timed_record, _, overhead, now, _ = numba_timer()
    for kw in ({}, GENERIC, {"onesided": True}):  # compiles the engine (the switches are runtime flags)
        e = StreamGED(bank, seed=ENGINE_SEED, **kw)
        e.add_edges(*(x[:500] for x in edges))
        timed_record(StreamGED(bank, seed=ENGINE_SEED, **kw)._e, *(x[:500] for x in edges),
                     np.zeros(500, np.uint64), np.zeros((500, M), np.int32))
    ov = np.zeros(200_000, np.uint64)
    overhead(ov)
    overhead(ov)
    out = {"gid": gid, "edges": int(n), "tsc_per_ns": tsc_per_ns(now), "tsc_overhead_ticks": float(np.median(ov)),
           "loadavg_before": loadavg(), "runs": {}}
    vdir = work / "values"
    tdir = work / "ticks"
    vdir.mkdir(exist_ok=True)
    tdir.mkdir(exist_ok=True)
    ref = None
    for name, kw in (("default", {}), ("generic", GENERIC), ("default_again", {}), ("dBplus", {"onesided": True})):
        eng = StreamGED(bank, seed=ENGINE_SEED, **kw)
        ticks = np.zeros(n, np.uint64)
        vals = np.zeros((n, M), np.int32)
        la = loadavg()
        c0, t0 = time.process_time(), time.perf_counter()
        timed_record(eng._e, *edges, ticks, vals)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        r = {"seconds": wall, "cpu_seconds": cpu, "us_per_edge": wall / n * 1e6, "loadavg_1min_before": la[0],
             "loadavg_1min_after": loadavg()[0], "certificate_max_violation": int(np.abs(eng.check()).max()),
             "stats": eng.stats(), "memory": eng.memory()}
        ticks.tofile(tdir / f"g{gid}_{name}.u64")
        if name == "dBplus":
            np.save(vdir / f"g{gid}_dBplus.npy", vals)
            r["monotone"] = bool(np.all(np.diff(vals, axis=0) >= 0))
        elif ref is None:
            ref = vals
            np.save(vdir / f"g{gid}_dB.npy", vals)
        else:
            r["same_values_every_edge"] = bool(np.array_equal(vals, ref))
        out["runs"][name] = r
        log(f"[engine] g{gid} {name}: {wall / n * 1e6:.2f} us/edge (load {la[0]:.2f})")
        del eng, vals
        gc.collect()
    eng = StreamGED(bank, seed=ENGINE_SEED)
    la = loadavg()
    t0 = time.perf_counter()
    v, _ = eng.add_edges(*edges)
    wall = time.perf_counter() - t0
    out["runs"]["default_plain"] = {"seconds": wall, "us_per_edge": wall / n * 1e6, "loadavg_1min_before": la[0],
                                    "loadavg_1min_after": loadavg()[0],
                                    "same_final_values": bool(np.array_equal(v[-1], ref[-1]))}
    out["loadavg_after"] = loadavg()
    return out


def task_class_scratch(t: dict) -> dict:
    """(a) class histogram maintained along the stream (timed per edge) and the m transportation problems solved from
    scratch (cost matrix built from scratch + POT) at every K-th edge, the last edge and the stage grid; values
    compared with the engine's (d_B) at every such position."""
    import ot  # noqa: F401  (imported before timing)

    work = Path(t["work"])
    gid = t["gid"]
    bank = load_bank(COST_WORK / "bank_m10.npz")
    P = bank_classes(bank)
    pcs = [ProtoCosts(Pj, False) for Pj in P]
    edges, _ = load_graph(gid)
    n = edges[0].size
    ref = np.load(work / "values" / f"g{gid}_dB.npy")
    _, timed_hist, _, now, _ = numba_timer()
    h = new_hist(bank.L)
    h.add_edges(*edges, 0, 500)
    timed_hist(new_hist(bank.L), *(x[:500] for x in edges), np.zeros(500, np.uint64))
    sl = h.live()
    for pc in pcs:
        solve_class(h, sl, pc, rows_from_scratch(h, sl, pc))
    out = {"gid": gid, "edges": int(n), "tsc_per_ns": tsc_per_ns(now), "loadavg_before": loadavg()}
    # histogram maintenance alone, every edge
    h = new_hist(bank.L)
    ticks = np.zeros(n, np.uint64)
    t0 = time.perf_counter()
    timed_hist(h, *edges, ticks)
    out["histogram_seconds"] = time.perf_counter() - t0
    ticks.tofile(work / "ticks" / f"g{gid}_histogram.u64")
    out["histogram_probes"] = int(h.probes)
    out["final_classes"] = int(h.nactive)
    samp = sample_positions(n)
    grid = stage_grid(n)
    pos = np.unique(np.concatenate([samp, grid]))
    h = new_hist(bank.L)
    prev = 0
    rec = {"q": [], "classes": [], "vertices": [], "rows_s": [], "emd_s": [], "same": []}
    for q in pos:
        h.add_edges(*edges, prev, int(q))
        prev = int(q)
        sl = h.live()
        rs, es_, same = [], [], True
        for j, pc in enumerate(pcs):
            t0 = time.perf_counter()
            rows = rows_from_scratch(h, sl, pc)
            t1 = time.perf_counter()
            v = solve_class(h, sl, pc, rows)
            t2 = time.perf_counter()
            rs.append(t1 - t0)
            es_.append(t2 - t1)
            same &= bool(v == ref[q - 1, j])
        rec["q"].append(int(q))
        rec["classes"].append(int(sl.size))
        rec["vertices"].append(int(h.nv))
        rec["rows_s"].append(rs)
        rec["emd_s"].append(es_)
        rec["same"].append(same)
    out["positions"] = rec
    out["sample_q"] = samp.tolist()
    out["grid_q"] = grid.tolist()
    out["all_same"] = bool(all(rec["same"]))
    out["loadavg_after"] = loadavg()
    log(f"[class_scratch] g{gid}: {pos.size} positions, same values: {out['all_same']}")
    return out


def task_vertex_scratch(t: dict) -> dict:
    """(b) Riesen-Bunke matrix (n + |V_P|)^2 solved by scipy's linear_sum_assignment for every prototype at the
    given positions; values compared with the engine's."""
    from scipy.optimize import linear_sum_assignment

    from isgad.branches import bp_matrix, class_histogram

    work = Path(t["work"])
    gid = t["gid"]
    bank = load_bank(COST_WORK / "bank_m10.npz")
    P = bank_classes(bank)
    edges, _ = load_graph(gid)
    ref = np.load(work / "values" / f"g{gid}_dB.npy")
    out = {"gid": gid, "edges": int(edges[0].size), "positions": []}
    for q in t["positions"]:
        H = class_histogram(*(x[:q] for x in edges), bank.L)
        for j in t.get("prototypes", range(M)):
            la = loadavg()
            t0 = time.perf_counter()
            C, nG, nP = bp_matrix(H, P[j])
            t1 = time.perf_counter()
            r, c = linear_sum_assignment(C)
            t2 = time.perf_counter()
            val = float(C[r, c].sum())
            rec = {"q": int(q), "j": int(j), "n_G": int(nG), "n_P": int(nP), "N": int(nG + nP),
                   "build_s": t1 - t0, "lsap_s": t2 - t1, "value_half": val,
                   "same": bool(abs(val - ref[q - 1, j]) < 1e-6), "loadavg_1min": la[0]}
            out["positions"].append(rec)
            log(f"[vertex_scratch] g{gid} q={q} j={j}: N={nG + nP}, build {t1 - t0:.2f} s, LSAP {t2 - t1:.1f} s, "
                f"same {rec['same']}")
            del C, r, c
            gc.collect()
    return out


def task_vertex_dynamic(t: dict) -> dict:
    """(b') vertex-level dynamic Hungarian (Toroslu-Ucoluk new row and column + Mills-Tettey row change on the
    Riesen-Bunke matrix; isgad.assignment through scripts/bench_incremental.py's VertexDynamic) on the first
    t["edges"] edges, one prototype; time per edge in windows, values compared with the engine's."""
    from bench_incremental import VertexDynamic

    work = Path(t["work"])
    gid, j, ne, win = t["gid"], t["j"], t["edges"], t["window"]
    bank = load_bank(COST_WORK / "bank_m10.npz")
    P = bank_classes(bank)
    edges, _ = load_graph(gid)
    ref = np.load(work / "values" / f"g{gid}_dB.npy")
    G = tuple(x[:ne] for x in edges)
    nmax = len(np.unique(np.concatenate([G[0], G[2]])))
    warm = VertexDynamic(P[4], bank.L, 64)  # compiles the numba stages on a small problem
    warm.run(tuple(x[:20] for x in edges), [20])
    vd = VertexDynamic(P[j], bank.L, nmax)
    res = {"gid": gid, "j": j, "edges": ne, "window": win, "loadavg_before": loadavg(), "windows": []}
    prev = 0
    for c in range(win, ne + 1, win):
        t0 = time.perf_counter()
        o = vd.run(tuple(x[prev:c] for x in G), [c - prev])
        dt = time.perf_counter() - t0
        v = float(list(o.values())[-1])
        res["windows"].append({"q": c, "seconds": dt, "us_per_edge": dt / (c - prev) * 1e6, "N": int(vd.dh.n),
                               "same": bool(abs(v - ref[c - 1, j]) < 1e-6)})
        log(f"[vertex_dynamic] g{gid} j={j} q={c}: {dt / (c - prev) * 1e3:.1f} ms/edge, N={vd.dh.n}")
        prev = c
    res["loadavg_after"] = loadavg()
    return res


def task_engine_seq(t: dict) -> dict:
    """The default engine re-timed one graph after the other in one process (no other process of this script
    running): plain pass d_B and d_B+ (whole graph timed at once), then a timed pass d_B (ticks around every edge,
    values compared with the stored ones)."""
    from isgad.engine import StreamGED

    work = Path(t["work"])
    bank = load_bank(COST_WORK / "bank_m10.npz")
    _, _, _, now, timed_caps = numba_timer()
    graphs = setup_graphs()
    e0, _ = load_graph(graphs[0]["gid"])
    for kw in ({}, {"onesided": True}):
        StreamGED(bank, seed=ENGINE_SEED, **kw).add_edges(*(x[:500] for x in e0))
    timed_caps(StreamGED(bank, seed=ENGINE_SEED)._e, *(x[:500] for x in e0), np.zeros(500, np.uint64),
               np.zeros((500, M), np.int32), np.zeros(500, np.int64))
    out = {"tsc_per_ns": tsc_per_ns(now), "loadavg_before": loadavg(), "graphs": []}
    for g in graphs:
        gid = g["gid"]
        edges, _ = load_graph(gid)
        n = edges[0].size
        r = {"gid": gid, "edges": int(n)}
        for name, kw in (("dB", {}), ("dBplus", {"onesided": True})):
            eng = StreamGED(bank, seed=ENGINE_SEED, **kw)
            la = loadavg()
            t0 = time.perf_counter()
            v, _ = eng.add_edges(*edges)
            wall = time.perf_counter() - t0
            ref = np.load(work / "values" / f"g{gid}_{name}.npy")
            r[name] = {"seconds": wall, "us_per_edge": wall / n * 1e6, "loadavg_1min_before": la[0],
                       "loadavg_1min_after": loadavg()[0], "same_final_values": bool(np.array_equal(v[-1], ref[-1]))}
        eng = StreamGED(bank, seed=ENGINE_SEED)
        ticks = np.zeros(n, np.uint64)
        vals = np.zeros((n, M), np.int32)
        caps = np.zeros(n, np.int64)
        la = loadavg()
        t0 = time.perf_counter()
        timed_caps(eng._e, *edges, ticks, vals, caps)
        wall = time.perf_counter() - t0
        ticks.tofile(work / "ticks" / f"g{gid}_seq.u64")
        grow = np.flatnonzero(np.diff(np.concatenate([[16], caps])) != 0)  # 16 slots before the first edge
        r["slot_doublings"] = {"edges": grow.tolist(), "slots_after": caps[grow].tolist()}
        r["dB_timed"] = {"seconds": wall, "loadavg_1min_before": la[0], "loadavg_1min_after": loadavg()[0],
                         "same_values_every_edge": bool(np.array_equal(vals, np.load(work / "values"
                                                                                     / f"g{gid}_dB.npy")))}
        out["graphs"].append(r)
        log(f"[engine_seq] g{gid}: d_B {r['dB']['us_per_edge']:.2f} us/edge, d_B+ {r['dBplus']['us_per_edge']:.2f} "
            f"us/edge (load {la[0]:.2f})")
    out["loadavg_after"] = loadavg()
    return out


TASKS = {"engine": task_engine, "engine_seq": task_engine_seq, "class_scratch": task_class_scratch,
         "vertex_scratch": task_vertex_scratch,
         "vertex_dynamic": task_vertex_dynamic}


def run_task(python: str, name: str, t: dict, out: Path) -> dict:
    """Runs a task in a fresh process (one compilation per process); skipped if its output exists."""
    if out.exists():
        return json.loads(out.read_text())
    tmp = out.with_suffix(".tmp")
    logf = out.with_suffix(".log")
    cmd = [python, str(Path(__file__).resolve()), "--task", name, "--task-json", json.dumps(t), "--task-out",
           str(tmp)]
    with open(logf, "w") as fh:
        subprocess.run(cmd, check=True, env=task_env(), cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    os.replace(tmp, out)
    return json.loads(out.read_text())


# ------------------------------------------------------------------------------------------ report ---
def wquantile(x: np.ndarray, w: np.ndarray, p: float) -> float:
    """Weighted nearest-rank quantile: the smallest x whose cumulative weight reaches p of the total."""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, p * cw[-1], side="left"), x.size - 1)])


def dist_stats(x: np.ndarray, w: np.ndarray = None) -> dict:
    """Per-edge cost distribution (seconds): mean and nearest-rank percentiles (weighted if w is given)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    out = {"mean": float(np.sum(x * w) / np.sum(w)), "max": float(x.max()), "min": float(x.min())}
    for p in PCTS:
        out[f"p{p:g}"] = wquantile(x, w, p / 100.0)
    return out


def read_ticks(path: Path, tpn: float) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint64).astype(np.float64) / tpn * 1e-9  # seconds


def fmt_t(sec: float) -> str:
    """Human-readable duration."""
    if sec is None or not np.isfinite(sec):
        return "n/a"
    if sec < 1e-6:
        return f"{sec * 1e9:.0f} ns"
    if sec < 1e-3:
        return f"{sec * 1e6:.1f} µs"
    if sec < 1.0:
        return f"{sec * 1e3:.1f} ms"
    if sec < 3600:
        return f"{sec:.1f} s"
    if sec < 3600 * 72:
        return f"{sec / 3600:.1f} h"
    if sec < 86400 * 365:
        return f"{sec / 86400:.1f} days"
    return f"{sec / 86400 / 365:.1f} years"


def fmt_x(r: float) -> str:
    if r is None or not np.isfinite(r):
        return "n/a"
    if r < 10:
        return f"{r:.2f}"
    if r < 1000:
        return f"{r:.0f}"
    if r >= 1e6:
        e = int(np.floor(np.log10(r)))
        return f"{r / 10 ** e:.1f}e{e}"
    return f"{r:,.0f}"


def collect(work: Path) -> dict:
    graphs = setup_graphs()
    seq = json.loads((work / "engine_seq.json").read_text()) if (work / "engine_seq.json").exists() else None
    per, pooled_x = {}, {k: [] for k in ("engine", "engine_concurrent", "generic", "class_scratch",
                                          "class_scratch_emd", "vertex_scratch", "histogram")}
    pooled_w = {k: [] for k in pooled_x}
    checks = {"engine_generic_same_every_edge": True, "engine_certificates_zero": True,
              "class_scratch_same_at_every_position": True, "vertex_scratch_same": True, "dBplus_monotone": True,
              "histogram_hash_mismatches": 0, "engine_seq_same_every_edge": None}
    loads = []
    for g in graphs:
        gid = g["gid"]
        e = json.loads((work / "engine" / f"g{gid}.json").read_text())
        cs = json.loads((work / "class_scratch" / f"g{gid}.json").read_text())
        vf = work / "vertex_scratch" / f"g{gid}.json"
        vs = json.loads(vf.read_text()) if vf.exists() else None
        n = e["edges"]
        tpn = e["tsc_per_ns"]
        r = {"gid": gid, "activity": g["activity"], "edges": n, "final_classes": cs["final_classes"]}
        runs = e["runs"]
        checks["engine_generic_same_every_edge"] &= bool(runs["generic"]["same_values_every_edge"]
                                                         and runs["default_again"]["same_values_every_edge"])
        checks["engine_certificates_zero"] &= all(runs[k]["certificate_max_violation"] == 0
                                                  for k in ("default", "generic", "default_again", "dBplus"))
        checks["dBplus_monotone"] &= bool(runs["dBplus"]["monotone"])
        loads += [runs[k]["loadavg_1min_before"] for k in ("default", "generic", "default_again")]
        # (d) and (c): same process, interleaved
        tk_d = read_ticks(work / "ticks" / f"g{gid}_default.u64", tpn)
        tk_c = read_ticks(work / "ticks" / f"g{gid}_generic.u64", tpn)
        r["engine_concurrent"] = {"seconds": runs["default"]["seconds"], "us_per_edge": runs["default"]["us_per_edge"],
                                  "again_us_per_edge": runs["default_again"]["us_per_edge"],
                                  "plain_us_per_edge": runs["default_plain"]["us_per_edge"],
                                  "dBplus_us_per_edge": runs["dBplus"]["us_per_edge"], **dist_stats(tk_d)}
        r["generic"] = {"seconds": runs["generic"]["seconds"], "us_per_edge": runs["generic"]["us_per_edge"],
                        "x_engine_same_process": runs["generic"]["seconds"] / runs["default"]["seconds"],
                        "x_engine_again": runs["generic"]["seconds"] / runs["default_again"]["seconds"],
                        "stats_default": runs["default"]["stats"], "stats_generic": runs["generic"]["stats"],
                        **dist_stats(tk_c)}
        pooled_x["engine_concurrent"].append(tk_d)
        pooled_x["generic"].append(tk_c)
        if seq is not None:
            sg = next(x for x in seq["graphs"] if x["gid"] == gid)
            tk = read_ticks(work / "ticks" / f"g{gid}_seq.u64", seq["tsc_per_ns"])
            r["engine"] = {"seconds": sg["dB"]["seconds"], "us_per_edge": sg["dB"]["us_per_edge"],
                           "dBplus_seconds": sg["dBplus"]["seconds"], "dBplus_us_per_edge": sg["dBplus"]["us_per_edge"],
                           "timed_seconds": sg["dB_timed"]["seconds"], "loadavg_1min": sg["dB"]["loadavg_1min_before"],
                           **dist_stats(tk)}
            dbl = np.asarray(sg["slot_doublings"]["edges"], dtype=np.int64)
            keep = np.ones(n, dtype=bool)
            keep[dbl] = False
            r["engine"]["slot_doublings"] = {"edges": dbl.tolist(), "slots_after": sg["slot_doublings"]["slots_after"],
                                             "seconds": tk[dbl].tolist(),
                                             "max_without_doublings": float(tk[keep].max()),
                                             "p999_without_doublings": dist_stats(tk[keep])["p99.9"]}
            checks["engine_seq_same_every_edge"] = bool((checks["engine_seq_same_every_edge"] in (None, True))
                                                        and sg["dB_timed"]["same_values_every_edge"]
                                                        and sg["dB"]["same_final_values"]
                                                        and sg["dBplus"]["same_final_values"])
            pooled_x["engine"].append(tk)
        else:
            r["engine"] = dict(r["engine_concurrent"])
            pooled_x["engine"].append(tk_d)
        pooled_w["engine"].append(np.ones(n))
        pooled_w["engine_concurrent"].append(np.ones(n))
        pooled_w["generic"].append(np.ones(n))
        r["generic"]["x_engine"] = r["generic"]["seconds"] / r["engine"]["seconds"]
        # (a): systematic sample, every K-th edge and the last one
        P = cs["positions"]
        q = np.asarray(P["q"])
        tot = np.asarray(P["rows_s"]).sum(axis=1) + np.asarray(P["emd_s"]).sum(axis=1)
        emd = np.asarray(P["emd_s"]).sum(axis=1)
        one = np.asarray(P["rows_s"]) + np.asarray(P["emd_s"])  # one prototype, from scratch
        r["class_scratch_one_prototype_seconds"] = {"max": float(one.max()), "median": float(np.median(one))}
        checks["class_scratch_same_at_every_position"] &= bool(cs["all_same"])
        checks["histogram_hash_mismatches"] += int(cs["histogram_probes"])
        hist_ticks = read_ticks(work / "ticks" / f"g{gid}_histogram.u64", cs["tsc_per_ns"])
        hist_per_edge = cs["histogram_seconds"] / n
        samp = np.asarray(cs["sample_q"])
        at = {int(x): i for i, x in enumerate(q)}
        si = np.array([at[int(x)] for x in samp])
        w = np.diff(np.concatenate([[0], samp])).astype(np.float64)
        cost_a = tot[si] + hist_per_edge
        cost_e = emd[si]
        r["class_scratch"] = {"positions": int(samp.size), "seconds_extrapolated": float(np.sum(w * cost_a)),
                              "emd_only_seconds_extrapolated": float(np.sum(w * cost_e)),
                              "rows_share": float(np.sum(w * (tot[si] - emd[si])) / np.sum(w * tot[si])),
                              "histogram_us_per_edge": hist_per_edge * 1e6,
                              "last_edge_seconds": float(tot[at[n]]), **dist_stats(cost_a, w)}
        r["class_scratch"]["x_engine"] = r["class_scratch"]["seconds_extrapolated"] / r["engine"]["seconds"]
        # break-even: number of evenly spaced recomputations (10 solves each, histogram kept up to date) that cost
        # as much as the engine over every edge
        mean_solve = float(np.sum(w * tot[si]) / np.sum(w))
        be = (r["engine"]["seconds"] - cs["histogram_seconds"]) / mean_solve
        r["class_scratch"]["break_even_checkpoints"] = be
        r["class_scratch"]["break_even_every_k_edges"] = n / be if be > 0 else None
        r["class_scratch"]["emd_only_x_engine"] = (r["class_scratch"]["emd_only_seconds_extrapolated"]
                                                   / r["engine"]["seconds"])
        pooled_x["class_scratch"].append(cost_a)
        pooled_w["class_scratch"].append(w)
        pooled_x["class_scratch_emd"].append(cost_e)
        pooled_w["class_scratch_emd"].append(w)
        pooled_x["histogram"].append(hist_ticks)
        pooled_w["histogram"].append(np.ones(n))
        # stage grid: scratch at the stages (histogram kept up to date) against the engine over every edge
        grid = np.asarray(cs["grid_q"])
        gi = np.array([at[int(x)] for x in grid])
        r["stage_grid"] = {"stages": int(grid.size), "scratch_seconds": float(tot[gi].sum() + cs["histogram_seconds"]),
                           "emd_seconds": float(emd[gi].sum()), "histogram_seconds": cs["histogram_seconds"]}
        r["stage_grid"]["x_engine"] = r["stage_grid"]["scratch_seconds"] / r["engine"]["seconds"]
        # (b): Riesen-Bunke + scipy LSAP at a few positions, every prototype
        if vs is not None and vs["positions"]:
            rows = vs["positions"]
            checks["vertex_scratch_same"] &= all(x["same"] for x in rows)
            byq = {}
            for x in rows:
                byq.setdefault(x["q"], []).append(x)
            complete = {qq: xs for qq, xs in byq.items() if len(xs) == M}
            if complete:
                pos_cost = {qq: float(sum(x["build_s"] + x["lsap_s"] for x in xs)) for qq, xs in complete.items()}
                c = np.asarray(list(pos_cost.values()))
                r["vertex_scratch"] = {"positions": sorted(int(k) for k in complete),
                                       "seconds_per_position": {str(k): v for k, v in sorted(pos_cost.items())},
                                       "N_range": [min(x["N"] for xs in complete.values() for x in xs),
                                                   max(x["N"] for xs in complete.values() for x in xs)],
                                       "lsap_seconds_range": [min(x["lsap_s"] for xs in complete.values() for x in xs),
                                                              max(x["lsap_s"] for xs in complete.values() for x in xs)],
                                       "build_share": float(sum(x["build_s"] for xs in complete.values() for x in xs)
                                                            / c.sum()),
                                       "seconds_extrapolated": float(n * c.mean()), "mean": float(c.mean())}
                r["vertex_scratch"]["x_engine"] = r["vertex_scratch"]["seconds_extrapolated"] / r["engine"]["seconds"]
                pooled_x["vertex_scratch"].append(c)
                pooled_w["vertex_scratch"].append(np.full(c.size, n / c.size))
        per[str(gid)] = r
    pooled = {}
    for k in pooled_x:
        if not pooled_x[k]:
            continue
        x = np.concatenate(pooled_x[k])
        w = np.concatenate(pooled_w[k])
        pooled[k] = dist_stats(x, w)
        pooled[k]["total_seconds"] = float(np.sum(x * w))
    tot_e = sum(r["edges"] for r in per.values())
    eng_tot = sum(r["engine"]["seconds"] for r in per.values())
    pooled["engine"]["total_seconds"] = eng_tot
    pooled["generic"]["total_seconds"] = sum(r["generic"]["seconds"] for r in per.values())
    vs_graphs = [r for r in per.values() if "vertex_scratch" in r]
    for k, sel in (("generic", per.values()), ("class_scratch", per.values()), ("class_scratch_emd", per.values()),
                   ("vertex_scratch", vs_graphs)):
        if k not in pooled:
            continue
        if k == "vertex_scratch":
            tot = sum(r["vertex_scratch"]["seconds_extrapolated"] for r in sel)
            pooled[k]["total_seconds"] = tot
            pooled[k]["x_engine"] = tot / sum(r["engine"]["seconds"] for r in sel)
            pooled[k]["graphs"] = len(sel)
        else:
            pooled[k]["x_engine"] = pooled[k]["total_seconds"] / eng_tot
    pooled["engine_concurrent"]["total_seconds"] = sum(r["engine_concurrent"]["seconds"] for r in per.values())
    vd = []
    for f in sorted((work / "vertex_dynamic").glob("g*_j*.json")) if (work / "vertex_dynamic").exists() else []:
        vd.append(json.loads(f.read_text()))
    cost_md = None
    cf = ROOT / "results/leads_protocol/cost.json"
    if cf.exists() and seq is not None:
        c10 = json.loads(cf.read_text())["isgad"]["dB_m10"]
        rat = [per[str(g["gid"])]["engine"]["seconds"] / c10["per_graph"][str(g["gid"])]["plain_seconds"]
               for g in graphs]
        cost_md = {"seq_over_cost_md": [min(rat), max(rat)], "cost_md_loadavg_before": c10["loadavg_before"],
                   "cost_md_latency_ns": c10["latency"], "cost_md_seconds": c10["seconds"]}
    return {"per_graph": per, "pooled": pooled, "edges": tot_e, "checks": checks, "vertex_dynamic": vd,
            "cost_md_engine_before": cost_md,
            "engine_seq": seq is not None, "loadavg_1min_engine_phase": [min(loads), max(loads)],
            "loadavg_1min_seq": ([min(x["dB"]["loadavg_1min_before"] for x in seq["graphs"]),
                                  max(x["dB"]["loadavg_1min_before"] for x in seq["graphs"])] if seq else None)}


def report(work: Path) -> None:
    import platform as _pf

    R = collect(work)
    per, pooled = R["per_graph"], R["pooled"]
    graphs = setup_graphs()
    cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.startswith("model name")), _pf.processor())
    import numba
    import ot
    import scipy

    R["machine"] = {"cpu": cpu, "logical_cpus": os.cpu_count(), "python": _pf.python_version(),
                    "numba": numba.__version__, "pot": ot.__version__, "scipy": scipy.__version__,
                    "numpy": np.__version__}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "baselines.json").write_text(json.dumps(R, indent=1))
    figures(R)
    L = []
    w = L.append
    m = R["machine"]
    vpos = [v for r in per.values() if "vertex_scratch" in r
            for v in r["vertex_scratch"]["seconds_per_position"].values()]
    vmin, vmax = (min(vpos), max(vpos)) if vpos else (float("nan"), float("nan"))
    w("# Baselines for the per-edge output: exact d_B to m = 10 prototypes after every edge")
    w("")
    w("Generated by `scripts/bench_baselines.py` (raw numbers: `baselines.json`; per-task files, per-edge values and "
      "ticks in `results/algo/work/baselines`, not versioned). Same 14 StreamSpot graphs (1,748,015 edges), same "
      "m = 10 prototype graphs (classes per prototype 305-588, 6,726-9,129 vertices) and same machine as "
      "`results/leads_protocol/COST.md`: " + f"{m['cpu']}, {m['logical_cpus']} logical CPUs (WSL2), Python "
      f"{m['python']}, numba {m['numba']}, POT {m['pot']}, scipy {m['scipy']}, numpy {m['numpy']}. Every process "
      "runs one thread (NUMBA/OMP/MKL/OPENBLAS_NUM_THREADS=1).")
    w("")
    w("**The four methods** produce the same output: the m values d_B(G_t, P_j) after every edge t.")
    w("")
    w("* **(d) engine**: `StreamGED` with its defaults (current engine, after the memory change of "
      "`results/algo/MEMORY.md`).")
    w("* **(c) generic dynamic SSP**: `StreamGED` with the four GED-specific rules off (`delta_rows`, `saturated`, "
      "`inplace`, `early_stop` = False). Every event moves one unit of supply between two classes of the same "
      "class-level transportation problem; a new class gets a cost row computed from its branch (O(BL)); one "
      "textbook successive-shortest-path / Hungarian stage (Dijkstra on reduced costs; every row with flow into a "
      "popped column is reached; ties by column index) repairs the optimum. This is our stand-in for generic dynamic "
      "assignment / OT re-optimisation: the dynamic Hungarian algorithm of Mills-Tettey, Stentz and Dias (2007) "
      "re-solves after a changed row with such stages; Chang et al. (TKDE 2022) use it to update branch-match lower "
      "bounds between sibling A* nodes; Xu and Ding (AAAI 2024) maintain an exact OT under mass moves and point "
      "insertions with a different data structure (network-simplex based skip orthogonal list). It is our "
      "implementation of the principle on our class-level problem, not their code; it isolates what the "
      "GED-specific rules add on top of the classical re-optimisation step, and it already contains the class "
      "reduction and the immutable cost rows. Two choices that are not switchable stay on in (c), so it is a "
      "slightly favourable stand-in: the unit released by a moving vertex is taken, when possible, on a column "
      "that is admissible for its new class, and a unit whose target arc is admissible is placed without a stage "
      "(a textbook stage would find it at distance 0 but may scan other columns first).")
    w("* **(a) class-level from scratch**: the class histogram of G_t is kept up to date along the stream (numba, an "
      "additive 64-bit hash with every hit checked against the stored branch; "
      f"{fmt_t(pooled['histogram']['mean'])} per edge on average), and after the edge the m transportation "
      "problems are solved from scratch: cost matrix built from scratch (numba, O(A B L)) and the network simplex "
      "of POT (`ot.emd`). Too slow to run after every edge: it is run at every 1,000th edge and at the last edge "
      f"of every graph ({sum(r['class_scratch']['positions'] for r in per.values()):,} positions); each measured "
      "cost stands for the 1,000 edges before it (systematic sample), which gives the per-edge distribution and "
      "the extrapolated total. *emd only* charges the POT solves alone (cost matrices and histogram free), a lower "
      "bound of any from-scratch method built on POT.")
    w("* **(b) vertex-level from scratch**: the textbook computation of BRANCH: the (n + |V_P|) x (n + |V_P|) "
      "Riesen-Bunke matrix with the branch costs (`isgad.branches.bp_matrix`, built by expanding the class costs, "
      "forbidden cells +inf) solved by scipy's `linear_sum_assignment`, for each of the m prototypes. One position "
      f"(all 10 prototypes) takes {vmin / 60:.0f}-{vmax / 60:.0f} minutes, so it is run at the middle edge of every "
      "graph and, for graphs "
      f"{', '.join(str(x) for x in VERTEX_FULL)} (drive-by, YouTube, CNN), also at edge 1,000 and at the last "
      "edge; the total over a graph is the number of edges times the mean measured cost per edge of the graph.")
    w("")
    eng_src = ("re-timed one graph after the other in one process (`engine_seq`), 1-min load average "
               f"{R['loadavg_1min_seq'][0]:.2f}-{R['loadavg_1min_seq'][1]:.2f}" if R["engine_seq"] else
               "timed in the engine phase")
    cm = R.get("cost_md_engine_before")
    if cm:
        eng_src += (f" (six CPU-bound jobs of other users were running): {cm['seq_over_cost_md'][0]:.2f}-"
                    f"{cm['seq_over_cost_md'][1]:.2f} x the per-graph times of COST.md (engine before the memory "
                    f"change, sequential, 1-min load {cm['cost_md_loadavg_before'][0]:.2f}; mean "
                    f"{fmt_t(cm['cost_md_latency_ns']['mean_ns'] * 1e-9)}, p50 "
                    f"{fmt_t(cm['cost_md_latency_ns']['p50_ns'] * 1e-9)}, p99 "
                    f"{fmt_t(cm['cost_md_latency_ns']['p99_ns'] * 1e-9)} per edge there), whereas MEMORY.md found "
                    "the current engine as fast as the one before at load 1 or less: the difference is the load of "
                    "the machine. All the baselines were measured under a similar or higher load, so the ratios "
                    "below are taken against the re-timed engine; against COST.md's times they would be 10-20 % "
                    "larger")
    w("**Protocol.** (c) and (d) run over every edge in one process per graph: default, generic, default again "
      "(drift check), then d_B+ (for `scripts/usecase_monitoring.py`); the time-stamp counter is read before and "
      "after every edge (no fence, about 6 ns, not subtracted); the m values after every edge are copied outside "
      "the timed region and compared. Five such processes ran at once (1-min load average "
      f"{R['loadavg_1min_engine_phase'][0]:.2f}-{R['loadavg_1min_engine_phase'][1]:.2f}, other jobs on the "
      "machine included), so absolute times in that phase are a few % above sequential ones; the ratios (c)/(d) "
      "are taken inside one process. The figures of (d) in the tables are " + eng_src + ". (a) ran three "
      "processes at once and (b) three more at the same time (six in all).")
    w("")
    w("## Pooled over the 14 graphs")
    w("")
    w("Time per edge to produce the 10 values after the edge (distribution over all edges; for (a) and (b) over "
      "the sampled positions, each weighted by the number of edges it stands for), total time for the 14 graphs "
      "(1,748,015 edges) and ratio to the engine.")
    w("")
    w("| method | mean / edge | p50 | p90 | p99 | p99.9 | max | total, 14 graphs | × engine | measured on |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    rows = [("(d) engine (default)", "engine", "every edge"),
            ("(c) generic dynamic SSP (rules off)", "generic", "every edge"),
            ("(a) class-level from scratch (POT)", "class_scratch", "every 1,000th edge, extrapolated"),
            ("(a) emd only", "class_scratch_emd", "every 1,000th edge, extrapolated"),
            ("(b) vertex-level from scratch (scipy LSAP)", "vertex_scratch", None)]
    for name, k, where in rows:
        if k not in pooled:
            continue
        s_ = pooled[k]
        if k == "vertex_scratch":
            npos = sum(len(r["vertex_scratch"]["positions"]) for r in per.values() if "vertex_scratch" in r)
            where = f"{npos} positions x 10 prototypes, extrapolated"
            tot_note = f"{fmt_t(s_['total_seconds'])} ({s_['graphs']} graphs)" if s_["graphs"] < 14 else \
                fmt_t(s_["total_seconds"])
        else:
            tot_note = fmt_t(s_["total_seconds"])
        x = 1.0 if k == "engine" else s_.get("x_engine")
        w(f"| {name} | {fmt_t(s_['mean'])} | {fmt_t(s_['p50'])} | {fmt_t(s_['p90'])} | {fmt_t(s_['p99'])} | "
          f"{fmt_t(s_['p99.9'])} | {fmt_t(s_['max'])} | {tot_note} | {fmt_x(x)} | {where} |")
    w("")
    npa = sum(r["class_scratch"]["positions"] for r in per.values())
    w(f"For (a) and (b), the percentiles are those of the sampled positions ({npa:,} "
      f"positions for (a), {len(vpos)} for (b)); the per-edge cost of a from-scratch method depends on the size "
      "of the histogram, not on the kind of edge, so the sample tracks it closely; for the engine the tail "
      "comes from individual edges (Hungarian stages and slot doublings).")
    w("")
    if R["engine_seq"]:
        dd = [(r["engine"]["slot_doublings"], r) for r in per.values()]
        by_slots = {}
        for d_, r in dd:
            for e_, sl_, t_ in zip(d_["edges"], d_["slots_after"], d_["seconds"]):
                by_slots.setdefault(sl_, []).append(t_)
        mx = max(d_["max_without_doublings"] for d_, _ in dd)
        w("**Slot doublings.** The engine's largest per-edge times are the doublings of its class slots (16, 32, ..., "
          "1,024 slots; `results/algo/MEMORY.md`): the edge that needs a new slot when every slot is live pays the "
          "copy of C, F and F^T. Per doubling (to that many slots), time of that edge over the 14 graphs: " +
          "; ".join(f"{k}: {fmt_t(min(v))}-{fmt_t(max(v))}" for k, v in sorted(by_slots.items())) +
          f". Without these 5-6 edges per graph, the largest per-edge time is {fmt_t(mx)}. The preallocated engine "
          "of COST.md (1,024 slots) had no such edge (max 5.08 ms there); a latency-bound deployment can preallocate "
          "(`class_capacity`) or spread the copy over several edges.")
        w("")
    w("## Per graph")
    w("")
    w("Time per edge (mean over the graph: total / edges) and ratio to the engine on the same graph. (c)/(d) in "
      "the same process: the generic engine against the default engine run just before it.")
    w("")
    w("| gid | activity | edges | classes (end) | (d) engine | (c) generic | × (d) same process | (a) class scratch "
      "| × (d) | (a) emd only | × (d) | (b) vertex scratch | × (d) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in graphs:
        r = per[str(g["gid"])]
        n = r["edges"]
        vs_ = r.get("vertex_scratch")
        w(f"| {r['gid']} | {r['activity']} | {n:,} | {r['final_classes']} | {fmt_t(r['engine']['seconds'] / n)} | "
          f"{fmt_t(r['generic']['seconds'] / n)} | {fmt_x(r['generic']['x_engine_same_process'])} | "
          f"{fmt_t(r['class_scratch']['seconds_extrapolated'] / n)} | {fmt_x(r['class_scratch']['x_engine'])} | "
          f"{fmt_t(r['class_scratch']['emd_only_seconds_extrapolated'] / n)} | "
          f"{fmt_x(r['class_scratch']['emd_only_x_engine'])} | "
          f"{fmt_t(vs_['mean']) if vs_ else 'n/a'} | {fmt_x(vs_['x_engine']) if vs_ else 'n/a'} |")
    w("")
    w("Total time per graph (extrapolated for (a) and (b)):")
    w("")
    w("| gid | (d) engine | (c) generic | (a) class scratch | (b) vertex scratch | (a) at the last edge (10 solves) |")
    w("|---|---|---|---|---|---|")
    for g in graphs:
        r = per[str(g["gid"])]
        vs_ = r.get("vertex_scratch")
        w(f"| {r['gid']} | {fmt_t(r['engine']['seconds'])} | {fmt_t(r['generic']['seconds'])} | "
          f"{fmt_t(r['class_scratch']['seconds_extrapolated'])} | "
          f"{fmt_t(vs_['seconds_extrapolated']) if vs_ else 'n/a'} | "
          f"{fmt_t(r['class_scratch']['last_edge_seconds'])} |")
    w("")
    w("## (b) vertex level: the measured positions")
    w("")
    w("| gid | edge q | Riesen-Bunke size N = n + abs(V_P) (range over the 10 prototypes) | "
      "build + LSAP, 10 prototypes | "
      "LSAP per prototype (range) |")
    w("|---|---|---|---|---|")
    for g in graphs:
        vf = work / "vertex_scratch" / f"g{g['gid']}.json"
        if not vf.exists():
            continue
        rows_ = json.loads(vf.read_text())["positions"]
        byq = {}
        for x in rows_:
            byq.setdefault(x["q"], []).append(x)
        for qq, xs in sorted(byq.items()):
            tag = "" if len(xs) == M else f" (only {len(xs)} prototypes)"
            w(f"| {g['gid']} | {qq:,} | {min(x['N'] for x in xs):,}-{max(x['N'] for x in xs):,} | "
              f"{fmt_t(sum(x['build_s'] + x['lsap_s'] for x in xs))}{tag} | "
              f"{fmt_t(min(x['lsap_s'] for x in xs))}-{fmt_t(max(x['lsap_s'] for x in xs))} |")
    w("")
    if R["vertex_dynamic"]:
        w("## (b') vertex level, dynamic Hungarian (prefix only)")
        w("")
        w("The Riesen-Bunke matrix maintained by the incremental assignment step (new vertex = new row and new "
          "column, Toroslu and Üçoluk 2007) and the dynamic Hungarian algorithm (changed row, Mills-Tettey et al. "
          "2007) of `isgad.assignment` (numba stages, driven by `scripts/bench_incremental.py`'s `VertexDynamic`), "
          "one prototype, first edges of two graphs; values checked against the engine after every window.")
        w("")
        w("| gid | prototype (vertices) | edges | per edge, first window | per edge, last window | "
          "matrix size N at the end "
          "| same values | engine, per edge and per prototype (same prefix) |")
        w("|---|---|---|---|---|---|---|---|")
        bank = load_bank(COST_WORK / "bank_m10.npz")
        for d in R["vertex_dynamic"]:
            ws = d["windows"]
            tk = read_ticks(work / "ticks" / f"g{d['gid']}_seq.u64", json.loads((work / "engine_seq.json")
                                                                               .read_text())["tsc_per_ns"]) \
                if R["engine_seq"] else read_ticks(work / "ticks" / f"g{d['gid']}_default.u64",
                                                   json.loads((work / "engine" / f"g{d['gid']}.json").read_text())[
                                                       "tsc_per_ns"])
            eng_pp = float(tk[: d["edges"]].mean()) / M
            w(f"| {d['gid']} | {d['j']} ({int(bank.nV[d['j']]):,}) | {d['edges']:,} | "
              f"{fmt_t(ws[0]['us_per_edge'] * 1e-6)} | {fmt_t(ws[-1]['us_per_edge'] * 1e-6)} | {ws[-1]['N']:,} | "
              f"{all(x['same'] for x in ws)} | {fmt_t(eng_pp)} |")
        w("")
    w("## Recomputation at LEADS's stage grid (all 14 graphs)")
    w("")
    w("Stage-wise detection only needs the values at the 55-69 stages round(2^(i/4)) (then the last edge). With "
      "the histogram kept up to date along the stream (numba) and the m problems solved from scratch at the stages "
      "(cost matrices from scratch + POT), against the engine over every edge. COST.md measured this on 3 graphs "
      "with the histogram rebuilt from the prefix at every stage (0.91-1.81 x).")
    w("")
    w("*Break-even*: the number of evenly spaced recomputations of the 10 values (mean cost of one recomputation "
      "over the graph, histogram kept up to date) that costs as much as the engine over every edge, and the "
      "corresponding spacing in edges.")
    w("")
    w("| gid | edges | stages | scratch at the stages (histogram + solves) | of which POT | engine, every edge | "
      "scratch / engine | break-even: recomputations | break-even: one every ... edges |")
    w("|---|---|---|---|---|---|---|---|---|")
    for g in graphs:
        r = per[str(g["gid"])]
        s_ = r["stage_grid"]
        cs_ = r["class_scratch"]
        w(f"| {r['gid']} | {r['edges']:,} | {s_['stages']} | {fmt_t(s_['scratch_seconds'])} | "
          f"{fmt_t(s_['emd_seconds'])} | {fmt_t(r['engine']['seconds'])} | {s_['x_engine']:.2f} | "
          f"{cs_['break_even_checkpoints']:.0f} | {cs_['break_even_every_k_edges']:,.0f} |")
    w("")
    w("## Reading")
    w("")
    for line in readings(R):
        w(line)
    w("")
    c = R["checks"]
    w("## Checks")
    w("")
    w(f"* (c) and (d) (and (d) run again) give the same 10 values after every one of the 1,748,015 edges: "
      f"{c['engine_generic_same_every_edge']}; optimality certificate of every engine 0 at the end of every graph: "
      f"{c['engine_certificates_zero']}; d_B+ non-decreasing after every edge (Proposition 5(iii)): "
      f"{c['dBplus_monotone']}.")
    w(f"* (a) equals the engine at every one of its positions (10 values each): "
      f"{c['class_scratch_same_at_every_position']}; hash hits of the histogram that were not the stored branch: "
      f"{c['histogram_hash_mismatches']}.")
    w(f"* (b) equals the engine at every measured position and prototype: {c['vertex_scratch_same']}.")
    if c["engine_seq_same_every_edge"] is not None:
        w(f"* Sequential re-timing of (d): same values after every edge as the engine phase: "
          f"{c['engine_seq_same_every_edge']}.")
    w("")
    (OUT_DIR / "BASELINES.md").write_text("\n".join(L) + "\n")
    log("[report] results/algo/BASELINES.md written")


# categorical slots of the reference palette (fixed order), text inks
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


def mpl_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                         "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.4, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    return plt


def readings(R: dict) -> List[str]:
    """The reading of the tables, with the numbers taken from R."""
    per, pooled = R["per_graph"], R["pooled"]
    rs = list(per.values())

    def rng(key, sub):
        x = [r[key][sub] for r in rs if key in r]
        return min(x), max(x)

    out = []
    gx = rng("generic", "x_engine_same_process")
    ax_ = rng("class_scratch", "x_engine")
    ae = rng("class_scratch", "emd_only_x_engine")
    e, g, a = pooled["engine"], pooled["generic"], pooled["class_scratch"]
    out.append(f"* **Ranking.** Producing the 10 exact values after every edge costs {fmt_t(e['mean'])} per edge with "
               f"the engine (d), {fmt_t(g['mean'])} with the generic dynamic SSP (c), {fmt_t(a['mean'])} with "
               "class-level recomputation from scratch (a)"
               + (f" and {fmt_t(pooled['vertex_scratch']['mean'])} with the textbook vertex-level computation (b)"
                  if "vertex_scratch" in pooled else "") + ". Over the 14 graphs: (c) "
               f"{fmt_x(g['x_engine'])} x the engine ({gx[0]:.1f}-{gx[1]:.1f} x per graph, same process), (a) "
               f"{fmt_x(a['x_engine'])} x ({ax_[0]:,.0f}-{ax_[1]:,.0f} x per graph; the POT solves alone "
               f"{fmt_x(pooled['class_scratch_emd']['x_engine'])} x, {ae[0]:,.0f}-{ae[1]:,.0f} x)"
               + (f", (b) {fmt_x(pooled['vertex_scratch']['x_engine'])} x" if "vertex_scratch" in pooled else "")
               + ".")
    if "vertex_scratch" in pooled:
        out.append(f"* **Where the gain comes from.** Three factors multiply: the class reduction (from (b) to (a), "
                   f"{fmt_x(pooled['vertex_scratch']['mean'] / a['mean'])} x per edge: problems of a few hundred "
                   "classes instead of Riesen-Bunke matrices of 7,000-18,000 rows, both solved from scratch), "
                   f"re-optimisation instead of recomputation on the class problem (from (a) to (c), "
                   f"{fmt_x(a['mean'] / g['mean'])} x) and the GED-specific rules (from (c) to (d), "
                   f"{fmt_x(g['mean'] / e['mean'])} x). The last factor is the contribution specific to this work; "
                   "the first two are classical (Lemma 2 and successive shortest paths).")
    first = sorted(rs, key=lambda r: r["edges"])
    out.append(f"* **Per graph.** The gain over (a) grows with the length of the graph: "
               f"{first[0]['class_scratch']['x_engine']:,.0f} x on the shortest graph ({first[0]['gid']}, "
               f"{first[0]['edges']:,} edges) and {first[-1]['class_scratch']['x_engine']:,.0f} x on the longest "
               f"({first[-1]['gid']}, {first[-1]['edges']:,} edges), because the cost of a solve from scratch grows "
               "with the number of live classes (a few hundred at the end of every graph) while the engine's cost per "
               "edge falls on long graphs (fewer edges bring a new vertex). The gain over (c) is flatter "
               f"({gx[0]:.1f}-{gx[1]:.1f} x).")
    if e["max"] < a["min"]:
        tail = "every edge of the engine costs less than the cheapest sampled recomputation"
    elif e["p99.9"] < a["min"] and e["max"] < a["p50"]:
        tail = ("99.9 % of the edges of the engine cost less than the cheapest sampled recomputation, and its "
                "slowest edge less than the median one")
    else:
        tail = "the engine's tail overlaps the cost of a recomputation"
    out.append(f"* **Tail.** The engine's p99.9 per edge is {fmt_t(e['p99.9'])} and its maximum {fmt_t(e['max'])}; "
               f"the cheapest sampled recomputation from scratch (a) costs {fmt_t(a['min'])} (at the first 1,000 "
               f"edges) and the median one {fmt_t(a['p50'])}: {tail}.")
    sg = [r["stage_grid"]["x_engine"] for r in rs]
    be = [r["class_scratch"]["break_even_every_k_edges"] for r in rs]
    out.append(f"* **Where the engine does not pay.** If the values are only needed at LEADS's 55-69 stages, "
               f"recomputing at the stages (histogram kept up to date, numba cost rows, POT) costs "
               f"{min(sg):.2f}-{max(sg):.2f} x the engine run over every edge: recomputation is cheaper. (COST.md "
               "found 0.91-1.81 x with the histogram rebuilt from the prefix at every stage; keeping the histogram "
               "up to date removes that part.) The engine pays off as soon as the values are needed more often than "
               f"one evenly spaced recomputation every {min(be):,.0f}-{max(be):,.0f} edges (break-even per graph), "
               "and in particular after every edge, which is what exact per-edge monitoring needs "
               "(USECASE.md).")
    if R["vertex_dynamic"]:
        vd = R["vertex_dynamic"]
        lo = min(x["windows"][-1]["us_per_edge"] for x in vd) * 1e-6
        hi = max(x["windows"][-1]["us_per_edge"] for x in vd) * 1e-6
        mx = max(r["class_scratch_one_prototype_seconds"]["max"] for r in rs)
        md = float(np.median([r["class_scratch_one_prototype_seconds"]["median"] for r in rs]))
        nlo = min(x["windows"][-1]["N"] for x in vd)
        nhi = max(x["windows"][-1]["N"] for x in vd)
        out.append(f"* **Vertex-level dynamic Hungarian (b').** Maintaining the Riesen-Bunke matrix incrementally "
                   f"(one prototype) costs {fmt_t(lo)}-{fmt_t(hi)} per edge in the last window of the first "
                   f"{vd[0]['edges']:,} edges (matrices of {nlo:,}-{nhi:,} rows, which grow with the graph), more "
                   "than one class-level solve from scratch of one prototype at any sampled position of any graph "
                   f"(a: at most {fmt_t(mx)}, median {fmt_t(md)}). Incrementality at the vertex level does not make "
                   "up for the class reduction; it was therefore not run further.")
    return out


def figures(R: dict) -> None:
    """paper/figures/baselines_per_edge.pdf (distribution of the time per edge) and baselines_per_graph.pdf (mean
    time per edge of every method on every graph)."""
    plt = mpl_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    work = OUT_DIR / "work" / "baselines"
    graphs = setup_graphs()
    per = R["per_graph"]
    # pooled per-edge samples
    xs = {k: [] for k in ("engine", "generic", "class_scratch", "vertex_scratch")}
    ws = {k: [] for k in xs}
    seq = json.loads((work / "engine_seq.json").read_text()) if R["engine_seq"] else None
    for g in graphs:
        gid = g["gid"]
        e = json.loads((work / "engine" / f"g{gid}.json").read_text())
        n = e["edges"]
        tk = (read_ticks(work / "ticks" / f"g{gid}_seq.u64", seq["tsc_per_ns"]) if seq else
              read_ticks(work / "ticks" / f"g{gid}_default.u64", e["tsc_per_ns"]))
        xs["engine"].append(tk)
        ws["engine"].append(np.ones(n))
        xs["generic"].append(read_ticks(work / "ticks" / f"g{gid}_generic.u64", e["tsc_per_ns"]))
        ws["generic"].append(np.ones(n))
        cs = json.loads((work / "class_scratch" / f"g{gid}.json").read_text())
        P = cs["positions"]
        tot = np.asarray(P["rows_s"]).sum(axis=1) + np.asarray(P["emd_s"]).sum(axis=1)
        at = {int(x): i for i, x in enumerate(P["q"])}
        samp = np.asarray(cs["sample_q"])
        xs["class_scratch"].append(tot[[at[int(x)] for x in samp]] + cs["histogram_seconds"] / n)
        ws["class_scratch"].append(np.diff(np.concatenate([[0], samp])).astype(float))
        vs_ = per[str(gid)].get("vertex_scratch")
        if vs_:
            c = np.asarray(list(vs_["seconds_per_position"].values()))
            xs["vertex_scratch"].append(c)
            ws["vertex_scratch"].append(np.full(c.size, n / c.size))
    labels = {"engine": "(d) engine", "generic": "(c) generic dynamic SSP", "class_scratch": "(a) class level, POT",
              "vertex_scratch": "(b) vertex level, LSAP"}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, k in enumerate(("engine", "generic", "class_scratch", "vertex_scratch")):
        if not xs[k]:
            continue
        x = np.concatenate(xs[k])
        wt = np.concatenate(ws[k])
        o = np.argsort(x)
        cw = np.cumsum(wt[o]) / wt.sum()
        ax.step(np.concatenate([[x[o][0]], x[o]]), np.concatenate([[0.0], cw]), where="post", color=SERIES[i],
                label=labels[k], lw=1.4)
    ax.set_xscale("log")
    hi = max(np.concatenate(xs["vertex_scratch"]).max() * 2 if xs["vertex_scratch"] else 0, 2e3)
    ax.set_xlim(1e-6, hi)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1, 1e2])
    ax.set_xticklabels(["1 µs", "100 µs", "10 ms", "1 s", "100 s"])
    ax.set_xlabel("time per edge (10 prototypes)")
    ax.set_ylabel("fraction of edges")
    ax.grid(True, axis="both", which="major")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "baselines_per_edge.pdf")
    plt.close(fig)
    # per graph: mean time per edge
    order = sorted(graphs, key=lambda g: per[str(g["gid"])]["edges"])
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    xpos = np.arange(len(order))
    marks = {"engine": "o", "generic": "s", "class_scratch": "D", "vertex_scratch": "^"}
    for i, k in enumerate(("engine", "generic", "class_scratch", "vertex_scratch")):
        y = []
        for g in order:
            r = per[str(g["gid"])]
            n = r["edges"]
            if k == "engine":
                y.append(r["engine"]["seconds"] / n)
            elif k == "generic":
                y.append(r["generic"]["seconds"] / n)
            elif k == "class_scratch":
                y.append(r["class_scratch"]["seconds_extrapolated"] / n)
            else:
                y.append(r["vertex_scratch"]["mean"] if "vertex_scratch" in r else np.nan)
        ax.plot(xpos, y, marks[k], color=SERIES[i], ms=5, label=labels[k], mec="white", mew=0.6)
    ax.set_yscale("log")
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
    ax.set_yticklabels(["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s", "1000 s"])
    ax.set_xticks(xpos)
    short = {"youtube": "YT", "gmail": "GM", "vgame": "VG", "drive-by-download": "DbD", "download": "DL",
             "cnn": "CNN", "java": "Java"}
    ax.set_xticklabels([f"{g['gid']}\n{short.get(g['activity'], g['activity'])}\n{g['edges'] // 1000}k"
                        for g in order])
    ax.set_ylabel("mean time per edge")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.16), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "baselines_per_graph.pdf")
    plt.close(fig)


# -------------------------------------------------------------------------------------------- main ---
def vertex_plan(graphs: List[dict]) -> List[dict]:
    """(b): every graph at its middle edge; three graphs (drive-by 338, YouTube 93, CNN 536: short, medium, long)
    also at edge 1000 and at their last edge."""
    plan = []
    for g in graphs:
        n = g["edges"]
        pos = [1000, n // 2, n] if g["gid"] in VERTEX_FULL else [n // 2]
        plan.append({"gid": g["gid"], "positions": pos})
    return sorted(plan, key=lambda p: -len(p["positions"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default=str(OUT_DIR / "work" / "baselines"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--scratch-workers", type=int, default=3)
    ap.add_argument("--vertex-workers", type=int, default=3)
    ap.add_argument("--phases", default="engine,class_scratch,vertex_scratch,vertex_dynamic,engine_seq,report")
    ap.add_argument("--vertex-dynamic-edges", type=int, default=2000)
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
    graphs = setup_graphs()
    order = sorted(graphs, key=lambda g: -g["edges"])
    phases = a.phases.split(",")
    if "engine" in phases:
        d = work / "engine"
        d.mkdir(exist_ok=True)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda g: run_task(a.python, "engine", {"work": str(work), "gid": g["gid"]},
                                           d / f"g{g['gid']}.json"), order))
        log("[engine] done")
    def class_phase():
        d = work / "class_scratch"
        d.mkdir(exist_ok=True)
        with ThreadPoolExecutor(a.scratch_workers) as ex:
            list(ex.map(lambda g: run_task(a.python, "class_scratch", {"work": str(work), "gid": g["gid"]},
                                           d / f"g{g['gid']}.json"), order))
        log("[class_scratch] done")

    def vertex_phase():
        d = work / "vertex_scratch"
        d.mkdir(exist_ok=True)
        with ThreadPoolExecutor(a.vertex_workers) as ex:
            list(ex.map(lambda p: run_task(a.python, "vertex_scratch", {"work": str(work), **p},
                                           d / f"g{p['gid']}.json"), vertex_plan(graphs)))
        log("[vertex_scratch] done")

    # (a) and (b) run side by side (scratch_workers + vertex_workers processes)
    with ThreadPoolExecutor(2) as ex:
        futs = [ex.submit(f) for name, f in (("class_scratch", class_phase), ("vertex_scratch", vertex_phase))
                if name in phases]
        for f in futs:
            f.result()
    if "vertex_dynamic" in phases:
        d = work / "vertex_dynamic"
        d.mkdir(exist_ok=True)
        jobs = [{"work": str(work), "gid": gid, "j": j, "edges": a.vertex_dynamic_edges, "window": 250}
                for gid in (338, 93) for j in (4, 1)]
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda t: run_task(a.python, "vertex_dynamic", t, d / f"g{t['gid']}_j{t['j']}.json"),
                        jobs))
        log("[vertex_dynamic] done")
    if "engine_seq" in phases:
        run_task(a.python, "engine_seq", {"work": str(work)}, work / "engine_seq.json")
        log("[engine_seq] done")
    if "report" in phases:
        report(work)


if __name__ == "__main__":
    main()
