"""Cost of maintaining d_B(G_t, P) along the edge stream of G: four exact methods.

* vertex/scratch : Hungarian algorithm from scratch on the (n + m) x (n + m) Riesen-Bunke matrix (scipy LSAP);
* vertex/dynamic : the same matrix maintained with the incremental assignment step of Toroslu & Ucoluk (new
                   vertex = new row + new epsilon column) and the dynamic Hungarian of Mills-Tettey et al. (an
                   edge changes the rows of its two end vertices), isgad.assignment;
* class/scratch  : transportation problem on branch classes solved from scratch (POT network simplex);
* class/ISGAD    : isgad.engine.StreamGED (incremental, on branch classes).

All four give the same value at every checkpoint (checked). Vertex-level methods are only run up to
--max-vertex-n rows. Output: a JSON file with the time per edge of every method in every window of the stream.

    python scripts/bench_incremental.py --graph 150 --prototype 101 --prototype-edges 3000 --out results/bench.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.assignment import DynamicHungarian  # noqa: E402
from isgad.branches import class_histogram, cost_matrix, d_branch, vertex_branches  # noqa: E402
from isgad.data import load_edges  # noqa: E402
from isgad.engine import StreamGED, make_bank  # noqa: E402


def vertex_costs(P_bc, L):
    """Per prototype vertex: type, in counts, out counts (expanded from the classes)."""
    rep = np.repeat(np.arange(P_bc.size), P_bc.mult)
    return P_bc.vtype[rep], P_bc.cin[rep], P_bc.cout[rep]


def row_costs(t, cin, cout, Pt, Pin, Pout):
    """Half-unit substitution costs of one branch against every prototype vertex, and its deletion cost."""
    gi = np.maximum(cin.sum(), Pin.sum(axis=1)) - np.minimum(cin[None, :], Pin).sum(axis=1)
    go = np.maximum(cout.sum(), Pout.sum(axis=1)) - np.minimum(cout[None, :], Pout).sum(axis=1)
    return 2 * (Pt != t) + gi + go, 2 + cin.sum() + cout.sum()


class VertexDynamic:
    """Riesen-Bunke matrix of (G_t, P) maintained by the incremental / dynamic Hungarian (vertex level)."""

    def __init__(self, P_bc, L, n_max):
        self.Pt, self.Pin, self.Pout = vertex_costs(P_bc, L)
        self.vt = np.zeros(n_max, dtype=np.int64)
        self.vin = np.zeros((n_max, L), dtype=np.int64)
        self.vout = np.zeros((n_max, L), dtype=np.int64)
        self.eps_col = np.zeros(n_max, dtype=np.int64)
        self.rowidx = {}
        m = self.Pt.size
        ins = 2 + self.Pin.sum(axis=1) + self.Pout.sum(axis=1)
        C = np.full((m, m), np.inf)
        C[np.arange(m), np.arange(m)] = ins  # epsilon row j -> prototype vertex j (insertion)
        # G empty: every prototype vertex is inserted; optimal duals u = 0, v = insertion costs
        self.dh = DynamicHungarian.from_solution(C, np.arange(m), np.zeros(m), ins.astype(float), capacity=2 * m)
        self.m = m
        self.rows = []  # matrix rows / columns of the G vertices
        self.vertex = {}
        self.L = L

    def _row(self, i, n_total):
        t, cin, cout = self.vt[i], self.vin[i], self.vout[i]
        sub, dele = row_costs(t, cin, cout, self.Pt, self.Pin, self.Pout)
        row = np.full(n_total, np.inf)
        row[: self.m] = sub
        row[self.eps_col[i]] = dele
        return row

    def run(self, edges, checkpoints):
        s, st, d, dt, et = edges
        out = {}
        cps = set(int(c) for c in checkpoints)
        for k in range(s.size):
            for x, t, side in ((s[k], st[k], 1), (d[k], dt[k], 0)):
                if x not in self.vertex:
                    i = len(self.vertex)
                    self.vertex[x] = i
                    self.vt[i] = t
                    (self.vout if side else self.vin)[i, et[k]] += 1
                    n = self.dh.n
                    # new row = vertex i (index n), new column = its epsilon column (index n)
                    self.eps_col[i] = n
                    sub, dele = row_costs(t, self.vin[i], self.vout[i], self.Pt, self.Pin, self.Pout)
                    row = np.full(n + 1, np.inf)
                    row[: self.m] = sub
                    row[n] = dele
                    col = np.full(n, np.inf)
                    col[: self.m] = 0.0  # epsilon rows of P -> epsilon column of G: free
                    self.dh.add(row, col)
                    self.rowidx[i] = n
                else:
                    i = self.vertex[x]
                    (self.vout if side else self.vin)[i, et[k]] += 1
                    self.dh.set_row(self.rowidx[i], self._row(i, self.dh.n))
            if k + 1 in cps:
                out[k + 1] = self.dh.value
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--graph", type=int, default=150)
    ap.add_argument("--prototype", type=int, default=101)
    ap.add_argument("--prototype-edges", type=int, default=0,
                    help="prototype = prefix of this many edges (0: the complete graph)")
    ap.add_argument("--max-edges", type=int, default=20000)
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--max-vertex-n", type=int, default=6000)
    ap.add_argument("--scratch-samples", type=int, default=3, help="from-scratch solves timed per window")
    ap.add_argument("--out", default="results/bench_incremental.json")
    a = ap.parse_args()
    es = load_edges(Path(a.edges), cache_dir=Path(a.cache), verbose=True)
    L = es.L
    P = class_histogram(*es.edges(a.prototype, a.prototype_edges or None), L)
    G = es.edges(a.graph, a.max_edges)
    E = G[0].size
    cps = np.arange(a.window, E + 1, a.window)
    res = {"graph": a.graph, "prototype": a.prototype, "prototype_edges": a.prototype_edges,
           "prototype_vertices": P.num_vertices, "prototype_classes": P.size, "windows": cps.tolist(), "methods": {}}
    # class/ISGAD
    eng = StreamGED(make_bank([P], L))
    eng.add_edges(*es.edges(a.prototype, 100))  # compile
    eng = StreamGED(make_bank([P], L))
    times, vals = [], []
    prev = 0
    for c in cps:
        t = time.perf_counter()
        v, _ = eng.add_edges(*(x[prev:c] for x in G))
        times.append((time.perf_counter() - t) / (c - prev))
        vals.append(int(v[-1, 0]))
        prev = c
    res["methods"]["class/ISGAD"] = {"seconds_per_edge": times, "values_half": vals}
    # class/scratch (POT), a few solves per window
    t_s, v_s, A = [], [], []
    for c in cps:
        H = class_histogram(*(x[:c] for x in G), L)
        A.append(H.size)
        t = time.perf_counter()
        v = d_branch(H, P)
        t_s.append(time.perf_counter() - t)
        v_s.append(int(v))
    res["methods"]["class/scratch"] = {"seconds_per_edge": t_s, "values_half": v_s, "classes": A}
    assert v_s == vals, "ISGAD differs from POT"
    # vertex/scratch (scipy LSAP on the BP matrix) while small enough
    from scipy.optimize import linear_sum_assignment

    from isgad.branches import bp_matrix

    t_v, v_v, N = [], [], []
    for c in cps:
        H = class_histogram(*(x[:c] for x in G), L)
        n = H.num_vertices + P.num_vertices
        if n > a.max_vertex_n:
            break
        C, _, _ = bp_matrix(H, P, inf=1e12)
        t = time.perf_counter()
        r, cc = linear_sum_assignment(C)
        t_v.append(time.perf_counter() - t)
        v_v.append(int(round(C[r, cc].sum())))
        N.append(n)
    res["methods"]["vertex/scratch"] = {"seconds_per_edge": t_v, "values_half": v_v, "N": N}
    assert v_v == vals[: len(v_v)], "scipy differs"
    # vertex/dynamic (Toroslu-Ucoluk + Mills-Tettey) while small enough
    vd = VertexDynamic(P, L, len(np.unique(np.concatenate([G[0], G[2]]))))
    k_stop = cps[len(N) - 1] if N else 0
    t = time.perf_counter()
    times_d, vals_d = [], []
    prev = 0
    for c in cps:
        if c > k_stop:
            break
        t = time.perf_counter()
        out = vd.run(tuple(x[prev:c] for x in G), [c - prev])
        times_d.append((time.perf_counter() - t) / (c - prev))
        vals_d.append(int(round(list(out.values())[-1])))
        prev = c
    res["methods"]["vertex/dynamic"] = {"seconds_per_edge": times_d, "values_half": vals_d}
    assert vals_d == vals[: len(vals_d)], "dynamic Hungarian differs"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    for name, r in res["methods"].items():
        s = r["seconds_per_edge"]
        print(f"{name:15s} windows {len(s):3d}  first {s[0]*1e6 if s else float('nan'):10.1f} us  "
              f"last {s[-1]*1e6 if s else float('nan'):10.1f} us (per edge / per solve for scratch)")


if __name__ == "__main__":
    main()
