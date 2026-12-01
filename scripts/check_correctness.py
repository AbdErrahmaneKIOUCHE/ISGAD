"""Correctness at scale of the incremental engine and of the streaming relaxations.

Checks, for d_B and d_B+ and for every combination of the four ablation switches of ``isgad.engine.StreamGED``
(``delta_rows``, ``saturated``, ``inplace``, ``early_stop``: 16 combinations):

* **StreamSpot** (``--part streamspot``): 50 graphs of the 7 activities (7 per activity, drawn at random among the
  graphs that are not prototypes of the banks of results/leads_protocol/work/cost, plus one more drawn among the
  rest), streamed edge by edge against the m = 5 prototype graphs of that bank (``bank_m5.npz``, the prototypes of
  the cost measurements of COST.md). For every combination the values after *every* edge must equal those of the
  default engine; at the *sampled* edges (every edge of the first ``--head`` edges, ``--sample`` edge counts drawn
  uniformly at random among the others, and the last edge) they must equal the from-scratch optimum: the branch
  histogram of the prefix, built independently of the engine (per-vertex label counts and exact row grouping, no
  hashing), and the class transportation problem solved by the network simplex of POT (``ot.emd``) on a cost
  matrix built here (checked against ``isgad.branches.cost_matrix`` at the first and last sample). The optimality
  certificate of every engine (``StreamGED.check``: dual feasibility, complementary slackness, balance, value) is
  checked at ``--checkpoints`` evenly spaced edges and at the end, and the final branch histogram of the default
  engine is compared with the reference histogram.
* **Synthetic** (``--part synthetic``): 200 graphs of :mod:`isgad.synthetic` with random parameters (vertex types,
  edge labels, activity tails, share of sink vertices, label skew, size) and m = 3 prototypes each (random
  parameters on the same vocabulary; with probability 1/2 one of them is the whole graph G itself, so that d_B+ is
  0 along the stream and d_B reaches 0 at the end). Every edge is checked against the from-scratch optimum
  (``isgad.branches.d_branch`` on ``class_histogram`` of the prefix) for every combination, the certificate after
  every ``--cert-every``-th edge and at the end, and the vertex-level Riesen-Bunke LSAP (scipy) every
  ``--lsap-every``-th edge for the default engine. The initial number of class slots is drawn from {1, 2, 16} per
  graph (growth exercised).
* **Relaxations**: SIZE, LMF, CPT, DLB and MLB maintained along the stream in O(1) per edge and prototype
  (``isgad.bounds._run_stream``, the pass of ``prefix_relaxations``) against (i) ``isgad.bounds.relaxations`` on the
  reference histogram and (ii) a direct transcription here of the formulas of docs/method.md Section 5, at the
  sampled edges (StreamSpot) or after every edge (synthetic).

Outputs: results/algo/correctness.json and results/algo/CORRECTNESS.md; per-task files under --work (resumable).

    PYTHONPATH=src python scripts/check_correctness.py --part all --workers 5
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isgad.branches import BranchClasses, bp_matrix, class_histogram, cost_matrix, d_branch  # noqa: E402
from isgad.engine import PrototypeBank, StreamGED, make_bank  # noqa: E402

NAMES = ("delta_rows", "saturated", "inplace", "early_stop")
COMBOS = list(itertools.product([True, False], repeat=4))  # first = default (all rules on)
MODELS = (("dB", False), ("dBplus", True))
BOUNDS = ("SIZE", "LMF", "CPT", "DLB", "MLB")
BANK = ROOT / "results/leads_protocol/work/cost"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loadavg() -> List[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def combo_name(c) -> str:
    off = [n for n, on in zip(NAMES, c) if not on]
    return "default" if not off else "no_" + "+".join(off)


def load_bank(path: Path) -> PrototypeBank:
    z = np.load(path)
    return PrototypeBank(L=int(z["L"]), offsets=z["offsets"], vtype=z["vtype"], cin=z["cin"], cout=z["cout"],
                         mult=z["mult"], nV=z["nV"], nE=z["nE"])


def bank_protos(bank: PrototypeBank) -> List[BranchClasses]:
    return [BranchClasses(bank.vtype[a:b].copy(), bank.cin[a:b].copy(), bank.cout[a:b].copy(), bank.mult[a:b].copy())
            for a, b in zip(bank.offsets[:-1], bank.offsets[1:])]


# ----------------------------------------------------------------------------------------- reference side ---
class RefHistogram:
    """Branch histogram of a growing graph, independent of the engine: per-vertex label counts (dense arrays) updated
    by segments of edges, classes obtained by exact grouping of the rows (type, in counts, out counts)."""

    def __init__(self, edges, L: int):
        src, st, dst, dt, lab = (np.asarray(x, dtype=np.int64) for x in edges)
        ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
        inv = inv.ravel()
        self.si, self.di, self.st, self.dt, self.lab = inv[:src.size], inv[src.size:], st, dt, lab
        n = ids.size
        self.L = L
        self.vt = np.zeros(n, dtype=np.int64)
        self.cin = np.zeros((n, L), dtype=np.int64)
        self.cout = np.zeros((n, L), dtype=np.int64)
        self.seen = np.zeros(n, dtype=bool)
        self.pos = 0

    def advance(self, q: int) -> None:
        sl = slice(self.pos, int(q))
        np.add.at(self.cout, (self.si[sl], self.lab[sl]), 1)
        np.add.at(self.cin, (self.di[sl], self.lab[sl]), 1)
        self.vt[self.si[sl]] = self.st[sl]
        self.vt[self.di[sl]] = self.dt[sl]
        self.seen[self.si[sl]] = True
        self.seen[self.di[sl]] = True
        self.pos = int(q)

    def classes(self) -> BranchClasses:
        L = self.L
        rows = np.flatnonzero(self.seen)
        key = np.ascontiguousarray(np.concatenate([self.vt[rows, None], self.cin[rows], self.cout[rows]], axis=1))
        if key.shape[0] == 0:
            return BranchClasses(np.zeros(0, np.int64), np.zeros((0, L), np.int32), np.zeros((0, L), np.int32),
                                 np.zeros(0, np.int64))
        uniq, mult = np.unique(key, axis=0, return_counts=True)
        return BranchClasses(uniq[:, 0].astype(np.int64), uniq[:, 1:L + 1].astype(np.int32),
                             uniq[:, L + 1:].astype(np.int32), mult.astype(np.int64))


class RefSolver:
    """From-scratch class transportation problems of d_B and d_B+ against fixed prototypes: costs built here
    (label by label on the nonzero entries), solved by POT's network simplex."""

    def __init__(self, protos: List[BranchClasses]):
        import ot

        self.ot = ot
        self.P = protos
        self.Pin = [p.cin.astype(np.int64) for p in protos]
        self.Pout = [p.cout.astype(np.int64) for p in protos]

    @staticmethod
    def _common(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], Y.shape[0]), dtype=np.int64)
        for lab in np.flatnonzero(X.any(axis=0) & Y.any(axis=0)):
            ra, cb = np.flatnonzero(X[:, lab]), np.flatnonzero(Y[:, lab])
            out[np.ix_(ra, cb)] += np.minimum.outer(X[ra, lab], Y[cb, lab])
        return out

    def costs(self, G: BranchClasses, j: int) -> Tuple[np.ndarray, np.ndarray]:
        P = self.P[j]
        A, B = G.size, P.size
        gi, go = G.cin.astype(np.int64), G.cout.astype(np.int64)
        pi, po = self.Pin[j], self.Pout[j]
        sgi, sgo, spi, spo = gi.sum(1), go.sum(1), pi.sum(1), po.sum(1)
        ci, co = self._common(gi, pi), self._common(go, po)
        typ = 2 * (G.vtype[:, None] != P.vtype[None, :])
        M = np.zeros((A + 1, B + 1), dtype=np.int64)
        Mp = np.zeros((A + 1, B + 1), dtype=np.int64)
        M[:A, :B] = typ + np.maximum(sgi[:, None], spi[None, :]) - ci + np.maximum(sgo[:, None], spo[None, :]) - co
        Mp[:A, :B] = typ + sgi[:, None] - ci + sgo[:, None] - co
        M[:A, B] = Mp[:A, B] = 2 + sgi + sgo
        M[A, :B] = 2 + spi + spo
        return M, Mp

    def solve(self, G: BranchClasses, M: np.ndarray, j: int) -> int:
        P = self.P[j]
        a = np.concatenate([G.mult, [P.num_vertices]]).astype(np.float64)
        b = np.concatenate([P.mult, [G.num_vertices]]).astype(np.float64)
        if a.sum() == 0:
            return 0
        F = self.ot.emd(a, b, M.astype(np.float64), numItermax=50_000_000)
        val = float((F * M).sum())
        out = int(round(val))
        if abs(val - out) > 1e-6 or abs(F.sum(1) - a).max() > 1e-6 or abs(F.sum(0) - b).max() > 1e-6:
            raise RuntimeError("POT did not return a feasible integral optimum")
        return out

    def values(self, G: BranchClasses, check_costs: bool = False) -> Tuple[np.ndarray, np.ndarray, int]:
        m = len(self.P)
        v, vp = np.zeros(m, dtype=np.int64), np.zeros(m, dtype=np.int64)
        bad = 0
        for j in range(m):
            M, Mp = self.costs(G, j)
            if check_costs:
                bad += int(not np.array_equal(M, cost_matrix(G, self.P[j])))
                bad += int(not np.array_equal(Mp, cost_matrix(G, self.P[j], onesided=True)))
            v[j] = self.solve(G, M, j)
            vp[j] = self.solve(G, Mp, j)
        return v, vp, bad


def _w1(xg: np.ndarray, wg: np.ndarray, eps_g: int, xh: np.ndarray, wh: np.ndarray, eps_h: int) -> int:
    """W1 between two integer measures of equal mass on the integers (point masses wg at xg plus eps_g at 0, and the
    same for h): sum over k of |F_g(k) - F_h(k)|."""
    top = int(max(xg.max(initial=0), xh.max(initial=0)))
    cg = np.bincount(xg, weights=wg, minlength=top + 1).astype(np.int64)
    ch = np.bincount(xh, weights=wh, minlength=top + 1).astype(np.int64)
    cg[0] += eps_g
    ch[0] += eps_h
    F = np.cumsum(cg - ch)
    if F[-1] != 0:
        raise RuntimeError("W1 between measures of different masses")
    return int(np.abs(F).sum())


def direct_relaxations(G: BranchClasses, P: BranchClasses, T: int) -> Dict[str, int]:
    """SIZE, LMF, CPT, DLB, MLB (half units) transcribed from docs/method.md Section 5 (no code shared with
    isgad.bounds)."""
    L = G.cin.shape[1]
    gm, pm = G.mult.astype(np.int64), P.mult.astype(np.int64)
    gi, go, pi, po = (x.astype(np.int64) for x in (G.cin, G.cout, P.cin, P.cout))
    nVg, nVp = int(gm.sum()), int(pm.sum())
    Eg, Ep = (gm[:, None] * go).sum(0), (pm[:, None] * po).sum(0)  # edge-type histograms
    nEg, nEp = int(Eg.sum()), int(Ep.sum())
    ng = np.bincount(G.vtype, weights=gm, minlength=T).astype(np.int64)
    npp = np.bincount(P.vtype, weights=pm, minlength=T).astype(np.int64)
    dV, dE = abs(nVg - nVp), abs(nEg - nEp)

    def gamma(x, y):
        return max(int(x.sum()), int(y.sum())) - int(np.minimum(x, y).sum())

    size = 2 * dV + 2 * dE
    lmf = 2 * gamma(ng, npp) + 2 * gamma(Eg, Ep)
    # CPT: 1/2 sum_beta |mu_G - mu_H| + 1/2 sum_t |n_t^G - n_t^H| + |dV|, classes matched by their full key
    count: Dict[bytes, int] = {}
    for t, a, b, k in zip(G.vtype, gi, go, gm):
        key = np.concatenate([[t], a, b]).tobytes()
        count[key] = count.get(key, 0) + int(k)
    for t, a, b, k in zip(P.vtype, pi, po, pm):
        key = np.concatenate([[t], a, b]).tobytes()
        count[key] = count.get(key, 0) - int(k)
    s_cls = sum(abs(v) for v in count.values())
    s_typ = int(np.abs(ng - npp).sum())
    if (s_cls + s_typ) % 2:
        raise RuntimeError("CPT is not an integer in half units")
    cpt = (s_cls + s_typ) // 2 + dV
    typ = s_typ + abs(nVp - nVg)  # epsilon coordinate: |V_P| on the G side, |V_G| on the P side
    w_in = _w1(gi.sum(1), gm, nVp, pi.sum(1), pm, nVg)
    w_out = _w1(go.sum(1), gm, nVp, po.sum(1), pm, nVg)
    dlb = typ + w_in + w_out
    lab = sum(_w1(gi[:, x], gm, nVp, pi[:, x], pm, nVg) + _w1(go[:, x], gm, nVp, po[:, x], pm, nVg)
              for x in range(L))
    if (lab + w_in + w_out) % 2:
        raise RuntimeError("MLB is not an integer in half units")
    mlb = typ + (lab + w_in + w_out) // 2
    return {"SIZE": size, "LMF": lmf, "CPT": cpt, "DLB": dlb, "MLB": mlb}


def stream_relaxations(edges, record: np.ndarray, bank: PrototypeBank, T: int) -> np.ndarray:
    """(R, 5, m) values of the O(1)-per-edge pass of isgad.bounds at the record points."""
    from isgad.bounds import _bank_arrays, _run_stream

    vals, _ = _run_stream(edges, np.asarray(record, dtype=np.int64), bank.L, _bank_arrays(bank, T), BOUNDS)
    return vals


# -------------------------------------------------------------------------------------------- engine side ---
def run_engine(bank, edges, onesided: bool, combo, cap: int, checkpoints: np.ndarray, every_edge_check=None):
    """Streams all edges; returns (values after every edge (n, m), certificate violations at the checkpoints (max),
    number of certificates, seconds, stats, final histogram)."""
    sw = dict(zip(NAMES, combo))
    eng = StreamGED(bank, class_capacity=cap, onesided=onesided, **sw)
    n = len(edges[0])
    out = np.zeros((n, bank.m), dtype=np.int64)
    worst, ncert, prev = 0, 0, 0
    t0 = time.perf_counter()
    for q in checkpoints:
        q = int(q)
        if q > prev:
            seg = tuple(x[prev:q] for x in edges)
            vals, _ = eng.add_edges(*seg, record_at=np.arange(1, q - prev + 1))
            out[prev:q] = vals
            prev = q
        worst = max(worst, int(np.abs(eng.check()).max()))
        ncert += 1
    secs = time.perf_counter() - t0
    return out, worst, ncert, secs, eng.stats(), eng.classes()


def same_histogram(a: BranchClasses, b: BranchClasses) -> bool:
    def norm(h):
        key = np.concatenate([h.vtype[:, None].astype(np.int64), h.cin.astype(np.int64), h.cout.astype(np.int64),
                              h.mult[:, None].astype(np.int64)], axis=1)
        return key[np.lexsort(key.T[::-1])] if key.size else key
    return a.size == b.size and np.array_equal(norm(a), norm(b))


def check_graph(edges, bank: PrototypeBank, protos: List[BranchClasses], samples: np.ndarray,
                checkpoints: np.ndarray, cap: int, lsap_every: int = 0, cross_every: int = 0) -> dict:
    """Every check of one graph (both models, 16 combinations, relaxations); `samples` are the edge counts where the
    from-scratch reference is computed (sorted, >= 1)."""
    n = len(edges[0])
    L = bank.L
    T = int(max(L, edges[1].max(initial=0) + 1, edges[3].max(initial=0) + 1, bank.vtype.max(initial=0) + 1))
    res = {"edges": int(n), "m": int(bank.m), "samples": int(samples.size), "class_capacity": int(cap),
           "prototype_classes": np.diff(bank.offsets).tolist()}
    # reference at the samples
    t0 = time.perf_counter()
    ref = RefHistogram(edges, L)
    solver = RefSolver(protos)
    R = samples.size
    ref_v = np.zeros((R, bank.m), dtype=np.int64)
    ref_vp = np.zeros((R, bank.m), dtype=np.int64)
    rel_def = np.zeros((R, len(BOUNDS), bank.m), dtype=np.int64)
    rel_dir = np.zeros((R, len(BOUNDS), bank.m), dtype=np.int64)
    cost_bad, lsap_checked, lsap_bad, A_max, cross_checked, cross_bad = 0, 0, 0, 0, 0, 0
    from isgad.bounds import relaxations

    from scipy.optimize import linear_sum_assignment

    H = None
    for r, q in enumerate(samples):
        ref.advance(int(q))
        H = ref.classes()
        A_max = max(A_max, H.size)
        edge_case = r == 0 or r == R - 1 or (cross_every and r % cross_every == 0)
        ref_v[r], ref_vp[r], bad = solver.values(H, check_costs=edge_case)
        cost_bad += bad
        if edge_case:  # the reference solver against isgad.branches.d_branch (cost_matrix + POT)
            for j, P in enumerate(protos):
                cross_checked += 2
                cross_bad += int(d_branch(H, P) != ref_v[r, j]) + int(d_branch(H, P, onesided=True) != ref_vp[r, j])
        for j, P in enumerate(protos):
            d = relaxations(H, P)
            e = direct_relaxations(H, P, T)
            rel_def[r, :, j] = [d[b] for b in BOUNDS]
            rel_dir[r, :, j] = [e[b] for b in BOUNDS]
        if lsap_every and (r % lsap_every == 0 or r == R - 1):
            for j, P in enumerate(protos):
                for one, refv in ((False, ref_v), (True, ref_vp)):
                    C, _, _ = bp_matrix(H, P, onesided=one)
                    a, b = linear_sum_assignment(C)
                    lsap_checked += 1
                    lsap_bad += int(round(C[a, b].sum())) != refv[r, j]
    res["reference_seconds"] = time.perf_counter() - t0
    res["live_classes_max_at_samples"] = int(A_max)
    res["cost_matrix_mismatches"] = int(cost_bad)
    res["dbranch_checked"], res["dbranch_mismatches"] = int(cross_checked), int(cross_bad)
    res["lsap_checked"], res["lsap_mismatches"] = int(lsap_checked), int(lsap_bad)
    # relaxations along the stream
    t0 = time.perf_counter()
    rel_str = stream_relaxations(edges, samples, bank, T)
    res["relax"] = {"states": int(R * bank.m), "seconds": time.perf_counter() - t0,
                    "stream_vs_definition": {b: int((rel_str[:, i] != rel_def[:, i]).sum()) for i, b in
                                             enumerate(BOUNDS)},
                    "definition_vs_direct": {b: int((rel_def[:, i] != rel_dir[:, i]).sum()) for i, b in
                                             enumerate(BOUNDS)},
                    "above_2dB": {b: int((rel_def[:, i] > ref_v).sum()) for i, b in enumerate(BOUNDS)}}
    # d_B+ <= d_B
    res["dBplus_above_dB"] = int((ref_vp > ref_v).sum())
    # engines
    res["models"] = {}
    idx = samples - 1
    for model, one in MODELS:
        refm = ref_vp if one else ref_v
        base = None
        runs = {}
        for c in COMBOS:
            vals, worst, ncert, secs, st, hist = run_engine(bank, edges, one, c, cap, checkpoints)
            if base is None:
                base = vals
                hist_ok = same_histogram(hist, H)
            runs[combo_name(c)] = {
                "every_edge_states": int(vals.size),
                "every_edge_mismatches_vs_default": int((vals != base).sum()),
                "sampled_states": int(R * bank.m),
                "sampled_mismatches_vs_scratch": int((vals[idx] != refm).sum()),
                "certificates": int(ncert), "certificate_max_violation": int(worst), "seconds": secs,
                "stages": int(st["stages"]), "saturated": int(st["saturated"]),
                "in_place_relabels": int(st["in_place_relabels"])}
        res["models"][model] = {"runs": runs, "final_histogram_equal_reference": bool(hist_ok),
                                "value_zero_states_sampled": int((refm == 0).sum())}
    return res


# --------------------------------------------------------------------------------------------- StreamSpot ---
def pick_streamspot(seed: int = 0) -> List[dict]:
    from isgad.data import load_edges, streamspot

    setup = json.loads((BANK / "setup.json").read_text())
    exclude = {int(g) for v in setup["prototypes"].values() for g in v}
    ds = streamspot()
    rng = np.random.default_rng(seed)
    picks, rest = [], []
    for c in ds.classes:
        cand = [g for g in c.gids if g not in exclude]
        ch = sorted(int(g) for g in rng.choice(cand, size=7, replace=False))
        picks += [(g, c.name) for g in ch]
        rest += [(g, c.name) for g in cand if g not in ch]
    extra = rest[int(rng.integers(len(rest)))]
    picks.append(extra)
    return [{"gid": g, "activity": a} for g, a in picks]


def extract_streamspot(work: Path, picks: List[dict]) -> None:
    from isgad.data import load_edges

    d = work / "graphs"
    d.mkdir(parents=True, exist_ok=True)
    if all((d / f"g{p['gid']}.npz").exists() for p in picks):
        return
    es = load_edges(ROOT / "data/streamspot-dataset-001.tsv", cache_dir=ROOT / "data/cache")
    for p in picks:
        e = es.edges(p["gid"])
        np.savez(d / f"g{p['gid']}.npz", src=e[0], src_type=e[1], dst=e[2], dst_type=e[3], e_type=e[4])


def task_streamspot(t: dict) -> dict:
    work = Path(t["work"])
    z = np.load(work / "graphs" / f"g{t['gid']}.npz")
    edges = tuple(np.ascontiguousarray(z[k], dtype=np.int64) for k in ("src", "src_type", "dst", "dst_type",
                                                                       "e_type"))
    bank = load_bank(BANK / "bank_m5.npz")
    protos = bank_protos(bank)
    n = edges[0].size
    rng = np.random.default_rng([t["seed"], t["gid"]])
    head = np.arange(1, min(n, t["head"]) + 1)
    rest = np.arange(t["head"] + 1, n + 1)
    samp = np.sort(rng.choice(rest, size=min(t["sample"], rest.size), replace=False)) if rest.size else rest
    samples = np.unique(np.concatenate([head, samp, [n]])).astype(np.int64)
    checkpoints = np.unique(np.linspace(0, n, t["checkpoints"] + 1).astype(np.int64)[1:])
    t0 = time.perf_counter()
    res = check_graph(edges, bank, protos, samples, checkpoints, cap=16)
    res.update(gid=t["gid"], activity=t["activity"], seconds=time.perf_counter() - t0, loadavg=loadavg(),
               sample_rule=f"every edge of the first {t['head']}, {t['sample']} random edge counts among the rest, "
                           f"and the last edge")
    return res


# ---------------------------------------------------------------------------------------------- synthetic ---
def synthetic_instance(i: int, seed: int):
    from isgad.synthetic import SyntheticConfig, generate_stream

    rng = np.random.default_rng([seed, i])
    T = int(rng.choice([1, 2, 4, 8]))
    Lb = int(rng.choice([1, 2, 4, 8, 16]))

    def cfg(n_edges):
        alpha = [None, 3.0, 2.1, 1.6][int(rng.integers(4))]
        return SyntheticConfig(n_vertices=int(np.exp(rng.uniform(np.log(5), np.log(2000)))), n_edges=int(n_edges),
                               n_types=T, n_labels=Lb, alpha_out=alpha, alpha_in=[None, 3.0, 2.1, 1.6][
                                   int(rng.integers(4))], label_skew=float(rng.choice([0.0, 1.0, 2.0])),
                               sink_fraction=float(rng.choice([0.0, 0.5, 0.9])), max_activity=1e6)

    E = int(np.exp(rng.uniform(np.log(100), np.log(2500))))
    gcfg = cfg(E)
    G = generate_stream(gcfg, int(rng.integers(1 << 31)))
    L = gcfg.L
    protos, pcfgs = [], []
    self_proto = bool(rng.random() < 0.5)
    for j in range(3):
        if j == 0 and self_proto:
            protos.append(class_histogram(*G, L))
            pcfgs.append("G itself")
            continue
        pc = cfg(int(np.exp(rng.uniform(np.log(5), np.log(1500)))))
        protos.append(class_histogram(*generate_stream(pc, int(rng.integers(1 << 31))), L))
        pcfgs.append(pc.as_dict())
    cap = int(rng.choice([1, 2, 16]))
    return G, protos, L, gcfg, pcfgs, cap, self_proto


def task_synthetic(t: dict) -> dict:
    G, protos, L, gcfg, pcfgs, cap, self_proto = synthetic_instance(t["index"], t["seed"])
    bank = make_bank(protos, L)
    n = len(G[0])
    samples = np.arange(1, n + 1, dtype=np.int64)
    checkpoints = np.unique(np.concatenate([np.arange(t["cert_every"], n + 1, t["cert_every"]), [n]]))
    t0 = time.perf_counter()
    res = check_graph(G, bank, protos, samples, checkpoints, cap=cap, lsap_every=t["lsap_every"],
                      cross_every=t["lsap_every"])
    res.update(index=t["index"], config=gcfg.as_dict(), prototypes=pcfgs, self_prototype=self_proto,
               seconds=time.perf_counter() - t0, loadavg=loadavg(), sample_rule="every edge")
    return res


# ------------------------------------------------------------------------------------------------- driver ---
def run_task(t: dict) -> Tuple[str, dict]:
    out = Path(t["out"])
    if out.exists():
        return t["name"], json.loads(out.read_text())
    fn = task_streamspot if t["kind"] == "streamspot" else task_synthetic
    res = fn(t)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    return t["name"], res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["streamspot", "synthetic", "all", "report"], default="all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--work", type=Path, default=ROOT / "results/algo/work/correctness")
    ap.add_argument("--out", type=Path, default=ROOT / "results/algo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head", type=int, default=1000)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--checkpoints", type=int, default=20)
    ap.add_argument("--n-synthetic", type=int, default=200)
    ap.add_argument("--cert-every", type=int, default=10)
    ap.add_argument("--lsap-every", type=int, default=10)
    ap.add_argument("--only", type=str, default="", help="comma-separated task names (debug)")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / "tasks").mkdir(exist_ok=True)
    tasks = []
    if a.part in ("streamspot", "all", "report"):
        picks = pick_streamspot(a.seed)
        (a.work / "picks.json").write_text(json.dumps(picks))
        if a.part != "report":
            extract_streamspot(a.work, picks)
        sizes = {}
        for p in picks:
            f = a.work / "graphs" / f"g{p['gid']}.npz"
            sizes[p["gid"]] = int(np.load(f)["src"].size) if f.exists() else 0
        for p in picks:
            tasks.append(dict(kind="streamspot", name=f"ss_g{p['gid']}", gid=p["gid"], activity=p["activity"],
                              work=str(a.work), seed=a.seed, head=a.head, sample=a.sample,
                              checkpoints=a.checkpoints, cost=sizes[p["gid"]],
                              out=str(a.work / "tasks" / f"ss_g{p['gid']}.json")))
    if a.part in ("synthetic", "all", "report"):
        for i in range(a.n_synthetic):
            tasks.append(dict(kind="synthetic", name=f"syn_{i:03d}", index=i, seed=a.seed, cert_every=a.cert_every,
                              lsap_every=a.lsap_every, cost=0, out=str(a.work / "tasks" / f"syn_{i:03d}.json")))
    if a.only:
        keep = set(a.only.split(","))
        tasks = [t for t in tasks if t["name"] in keep]
    tasks.sort(key=lambda t: -t["cost"])
    results = {}
    if a.part != "report":
        (a.work / "command.txt").write_text("python scripts/check_correctness.py " + " ".join(sys.argv[1:]))
        log(f"{len(tasks)} tasks, {a.workers} workers, load {loadavg()}")
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(a.workers) as pool:  # workers keep the compiled engine
            for k, (name, res) in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1)):
                results[name] = res
                log(f"{k + 1}/{len(tasks)} {name}: {res.get('seconds', 0):.0f} s, edges {res['edges']}")
        log(f"done in {time.perf_counter() - t0:.0f} s")
    for t in tasks:
        f = Path(t["out"])
        if f.exists():
            results[t["name"]] = json.loads(f.read_text())
    if a.part in ("all", "report") or not a.only:
        report(results, a)


# ------------------------------------------------------------------------------------------------- report ---
def aggregate(rs: List[dict]) -> dict:
    agg = {"graphs": len(rs), "edges": int(sum(r["edges"] for r in rs)),
           "sampled_edges": int(sum(r["samples"] for r in rs)),
           "max_live_classes_at_samples": int(max((r["live_classes_max_at_samples"] for r in rs), default=0)),
           "cost_matrix_mismatches": int(sum(r["cost_matrix_mismatches"] for r in rs)),
           "dbranch_checked": int(sum(r["dbranch_checked"] for r in rs)),
           "dbranch_mismatches": int(sum(r["dbranch_mismatches"] for r in rs)),
           "lsap_checked": int(sum(r["lsap_checked"] for r in rs)),
           "lsap_mismatches": int(sum(r["lsap_mismatches"] for r in rs)),
           "dBplus_above_dB": int(sum(r["dBplus_above_dB"] for r in rs))}
    for model, _ in MODELS:
        per = {}
        for c in COMBOS:
            nm = combo_name(c)
            runs = [r["models"][model]["runs"][nm] for r in rs]
            per[nm] = {k: int(sum(x[k] for x in runs)) for k in
                       ("every_edge_states", "every_edge_mismatches_vs_default", "sampled_states",
                        "sampled_mismatches_vs_scratch", "certificates")}
            per[nm]["certificate_max_violation"] = int(max(x["certificate_max_violation"] for x in runs))
            per[nm]["seconds"] = float(sum(x["seconds"] for x in runs))
            for k in ("stages", "saturated", "in_place_relabels"):
                per[nm][k] = int(sum(x[k] for x in runs))
        agg[model] = {"combos": per,
                      "final_histogram_equal_reference": int(sum(r["models"][model][
                          "final_histogram_equal_reference"] for r in rs)),
                      "value_zero_states_sampled": int(sum(r["models"][model]["value_zero_states_sampled"]
                                                           for r in rs))}
    rel = {"states": int(sum(r["relax"]["states"] for r in rs))}
    for key in ("stream_vs_definition", "definition_vs_direct", "above_2dB"):
        rel[key] = {b: int(sum(r["relax"][key][b] for r in rs)) for b in BOUNDS}
    agg["relax"] = rel
    return agg


def report(results: Dict[str, dict], a) -> None:
    ss = [r for k, r in sorted(results.items()) if k.startswith("ss_")]
    syn = [r for k, r in sorted(results.items()) if k.startswith("syn_")]
    cmd = a.work / "command.txt"
    run_cmd = cmd.read_text() if cmd.exists() else "python scripts/check_correctness.py --part all --workers 5"
    out = {"meta": {"command": run_cmd, "report_command": "python scripts/check_correctness.py " + " ".join(sys.argv[1:]),
                    "python": platform.python_version(), "numpy": np.__version__, "head": a.head,
                    "sample": a.sample, "checkpoints": a.checkpoints, "cert_every": a.cert_every,
                    "lsap_every": a.lsap_every, "combos": [combo_name(c) for c in COMBOS]},
           "streamspot": aggregate(ss) if ss else None, "synthetic": aggregate(syn) if syn else None,
           "streamspot_graphs": [{k: r[k] for k in ("gid", "activity", "edges", "samples", "seconds",
                                                    "live_classes_max_at_samples")} for r in ss],
           "synthetic_graphs": [{"index": r["index"], "edges": r["edges"], "config": r["config"],
                                 "class_capacity": r["class_capacity"], "self_prototype": r["self_prototype"],
                                 "prototype_classes": r["prototype_classes"],
                                 "live_classes_max": r["live_classes_max_at_samples"]} for r in syn]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "correctness.json").write_text(json.dumps(out, indent=1))
    (a.out / "CORRECTNESS.md").write_text(markdown(out, ss, syn))
    log(f"wrote {a.out / 'CORRECTNESS.md'}")


def markdown(out: dict, ss: List[dict], syn: List[dict]) -> str:
    from collections import Counter

    L = ["# Correctness of the incremental engine at scale", ""]
    L.append("Generated by `scripts/check_correctness.py` (raw numbers: `correctness.json`). Every count below is "
             "a number of (state, prototype) values in half units; a *state* is the graph after a given number of "
             "edges. *Default* has the four rules on; the other 15 combinations switch off the named rules "
             "(`StreamGED(delta_rows, saturated, inplace, early_stop)`).")
    L.append("")
    for part, rs in (("streamspot", ss), ("synthetic", syn)):
        agg = out[part]
        if not agg:
            continue
        if part == "streamspot":
            acts = Counter(r["activity"] for r in rs)
            L.append(f"## StreamSpot: {agg['graphs']} graphs, {agg['edges']:,} edges, m = 5 prototypes")
            L.append("")
            L.append("Graphs per activity: " + ", ".join(f"{k} {v}" for k, v in acts.items()) + ". Prototypes: the "
                     "m = 5 bank of results/leads_protocol/work/cost (graphs 559, 469, 183, 219, 46; 305 to 570 "
                     "classes). Values after every edge are compared across the 16 combinations; the from-scratch "
                     f"optimum is computed at {agg['sampled_edges']:,} sampled edge counts (every edge of the first "
                     f"{out['meta']['head']:,}, {out['meta']['sample']:,} uniformly random edge counts among the "
                     "others, and the last edge; i.e. "
                     f"{100 * agg['sampled_edges'] / agg['edges']:.2f} % of the edges). Largest number of live "
                     f"classes at a sample: {agg['max_live_classes_at_samples']:,}.")
        else:
            caps = Counter(r["class_capacity"] for r in rs)
            L.append(f"## Synthetic: {agg['graphs']} graphs, {agg['edges']:,} edges, m = 3 prototypes each")
            L.append("")
            L.append("Generator `isgad.synthetic` with random parameters per graph (1, 2, 4 or 8 vertex types; 1, 2, "
                     "4, 8 or 16 edge labels; uniform or Pareto activities of exponent 3, 2.1 or 1.6; 0, 50 % or "
                     "90 % sink vertices; label skew 0, 1 or 2; 5 to 2,000 vertices in the pool; 100 to 2,500 "
                     "edges). The from-scratch optimum is computed after every edge. "
                     f"{sum(r['self_prototype'] for r in rs)} graphs have G itself as one prototype. Initial class "
                     "slots: " + ", ".join(f"{k}: {v} graphs" for k, v in sorted(caps.items())) + ". Largest number "
                     f"of live classes: {agg['max_live_classes_at_samples']:,}.")
        L.append("")
        L.append("| model | combination | values compared with the default engine (every edge) | mismatches | "
                 "values compared with the from-scratch optimum | mismatches | certificates | max violation |")
        L.append("|---|---|---|---|---|---|---|---|")
        tot = Counter()
        for model, _ in MODELS:
            for nm, x in agg[model]["combos"].items():
                lab = "d_B" if model == "dB" else "d_B+"
                L.append(f"| {lab} | {nm} | {x['every_edge_states']:,} | {x['every_edge_mismatches_vs_default']} | "
                         f"{x['sampled_states']:,} | {x['sampled_mismatches_vs_scratch']} | "
                         f"{x['certificates']:,} | {x['certificate_max_violation']} |")
                for k in ("every_edge_states", "every_edge_mismatches_vs_default", "sampled_states",
                          "sampled_mismatches_vs_scratch", "certificates"):
                    tot[k] += x[k]
                tot["viol"] = max(tot["viol"], x["certificate_max_violation"])
        L.append(f"| **total** | 32 runs per graph | {tot['every_edge_states']:,} | "
                 f"{tot['every_edge_mismatches_vs_default']} | {tot['sampled_states']:,} | "
                 f"{tot['sampled_mismatches_vs_scratch']} | {tot['certificates']:,} | {tot['viol']} |")
        L.append("")
        L.append(f"Final branch histogram of the default engine equal to the reference histogram: "
                 f"{agg['dB']['final_histogram_equal_reference']} / {agg['graphs']} graphs (d_B), "
                 f"{agg['dBplus']['final_histogram_equal_reference']} / {agg['graphs']} (d_B+). Cost matrices built "
                 f"by the reference against `isgad.branches.cost_matrix`: {agg['cost_matrix_mismatches']} "
                 f"mismatches; reference values against `isgad.branches.d_branch`: {agg['dbranch_checked']:,} values, "
                 f"{agg['dbranch_mismatches']} mismatches. d_B+ > d_B at a sampled state: {agg['dBplus_above_dB']}. Sampled values equal to 0: "
                 f"{agg['dB']['value_zero_states_sampled']:,} (d_B), {agg['dBplus']['value_zero_states_sampled']:,} "
                 f"(d_B+).")
        use = {m: agg[m]["combos"]["default"] for m, _ in MODELS}
        L.append("Rules used by the default engine (summed over the graphs; stages and saturated changes per event and "
                 "prototype, in-place row changes per event): "
                 + "; ".join(f"{'d_B' if m == 'dB' else 'd_B+'}: {u['stages']:,} stages, {u['saturated']:,} saturated "
                             f"O(1) changes, {u['in_place_relabels']:,} in-place row changes" for m, u in use.items())
                 + f". CPU time of the 32 engine runs: {sum(agg[m]['combos'][c]['seconds'] for m, _ in MODELS for c in agg[m]['combos']) / 3600:.2f} h; "
                 f"of the whole check: {sum(r['seconds'] for r in rs) / 3600:.2f} h.")
        if agg["lsap_checked"]:
            L.append(f"Vertex-level Riesen-Bunke LSAP (scipy) against the class-level optimum: "
                     f"{agg['lsap_checked']:,} values, {agg['lsap_mismatches']} mismatches.")
        L.append("")
        r = agg["relax"]
        L.append(f"**Relaxations** ({r['states']:,} (state, prototype) pairs): O(1)-per-edge streaming values "
                 "(`isgad.bounds`) against their definition (`isgad.bounds.relaxations` on the reference "
                 "histogram) and against a direct transcription of the formulas of docs/method.md Section 5.")
        L.append("")
        L.append("| | " + " | ".join(BOUNDS) + " |")
        L.append("|---|" + "---|" * len(BOUNDS))
        L.append("| streaming != definition | " + " | ".join(str(r["stream_vs_definition"][b]) for b in BOUNDS) + " |")
        L.append("| definition != direct formula | " + " | ".join(str(r["definition_vs_direct"][b]) for b in BOUNDS)
                 + " |")
        L.append("| bound > 2 d_B | " + " | ".join(str(r["above_2dB"][b]) for b in BOUNDS) + " |")
        L.append("")
    L.append("## Caveats")
    L.append("")
    L.append("* StreamSpot: the from-scratch optimum is only computed at the sampled edge counts (a full "
             "recomputation costs 0.1 to 0.3 s per state with 5 prototypes); between samples, the 16 combinations "
             "are only compared with each other. The combination with every rule off runs the textbook Hungarian "
             "stage on rows rebuilt from the branch, so this comparison checks the GED-specific rules against the "
             "generic re-optimisation at every edge, not against an independent solver.")
    L.append("* The certificate (dual feasibility, complementary slackness, flow balance, value) is checked at the "
             "listed checkpoints only (it costs O(A B) per prototype).")
    L.append("* One hash seed (0) of the class interning; a hash collision would only split a class (method.md "
             "Section 6) and none would change a value.")
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
