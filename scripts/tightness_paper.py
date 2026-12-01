"""Tightness of d_B and d_B+ for the paper: one compact table, plus the Riesen-Bunke BP upper bound.

Part 1 reuses results/tightness/tightness.json (scripts/bench_tightness.py: exact GED and SED by MILP, d_B, d_B+,
the upper bound induced by the d_B assignment, the relaxations) and regenerates the same 2,250 pairs from the same
seeds (each regenerated pair is checked against the stored sizes and d_B) to add the upper bound of the bipartite
heuristic of Riesen & Bunke (BP, Image Vis. Comput. 2009): the vertex-level assignment problem whose substitution
cost is the vertex cost plus the optimal assignment cost of the incident edges, charged in full,

    c_BP(u, v) = [t_u != t_v] + Gamma(I_u, I_v) + Gamma(O_u, O_v),   c_BP(u, eps) = 1 + |I_u| + |O_u|

(and symmetrically for insertions; the branch cost of d_B charges the edge terms by half), solved by scipy's LSAP; BP
is the cost of the edit path induced by its optimal vertex map (``isgad.exact.induced_cost``), and BP* the smallest
such cost over that map and the optimal maps found after --restarts random renumberings of the vertices.

Part 2 (no exact GED: the MILP is out of reach) brackets GED on larger StreamSpot fragments (stream windows: the
longest run of consecutive edges with at most N vertices from a random offset in the first half of the graph; and
connected induced subgraphs of N = 25 to 400 vertices; plus prefixes of 400 vertices) between d_B and the best of the
BP and BRANCH upper bounds, and reports the relative gap (UB - d_B) / UB.

    PYTHONPATH=src python scripts/tightness_paper.py --workers 4
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from isgad.exact import SmallGraph, branch_bounds, induced_cost  # noqa: E402

FAMS = ("random", "perturbed", "contained", "ss-prefix", "ss-same", "ss-diff")


def bp_matrix_rb(G: SmallGraph, H: SmallGraph) -> np.ndarray:
    """Riesen-Bunke BP cost matrix (edit operations; inf = forbidden), unit costs, directed labelled edges: in-edges
    are matched to in-edges and out-edges to out-edges."""
    n1, n2 = G.n, H.n
    t1, i1, o1 = G.branches()
    t2, i2, o2 = H.branches()

    def gamma(X, Y):
        return np.maximum(X.sum(1)[:, None], Y.sum(1)[None, :]) - np.minimum(X[:, None, :], Y[None, :, :]).sum(2)

    C = np.full((n1 + n2, n1 + n2), np.inf)
    if n1 and n2:
        C[:n1, :n2] = (t1[:, None] != t2[None, :]) + gamma(i1, i2) + gamma(o1, o2)
    C[np.arange(n1), n2 + np.arange(n1)] = 1 + i1.sum(1) + o1.sum(1)
    C[n1 + np.arange(n2), np.arange(n2)] = 1 + i2.sum(1) + o2.sum(1)
    C[n1:, n2:] = 0
    return C


def bp_upper(G: SmallGraph, H: SmallGraph, restarts: int = 0, seed: int = 0):
    """(BP, BP*) in half units: induced cost of the BP assignment, and the best over random renumberings."""
    from scipy.optimize import linear_sum_assignment

    def solve(g, h):
        if g.n + h.n == 0:
            return 0.0, np.zeros(0, dtype=np.int64)
        C = bp_matrix_rb(g, h)
        r, c = linear_sum_assignment(C)
        img = c[:g.n]
        return float(C[r, c].sum()), np.where(img < h.n, img, -1).astype(np.int64)

    val, mp_ = solve(G, H)
    ub = induced_cost(G, H, mp_)
    best = ub
    rng = np.random.default_rng(seed)
    for _ in range(restarts if G.n and H.n else 0):
        pg, ph = rng.permutation(G.n), rng.permutation(H.n)
        v2, m2 = solve(G.permuted(pg), H.permuted(ph))
        if abs(v2 - val) > 1e-9:
            raise RuntimeError("BP assignment value changed under renumbering")
        cand = -np.ones(G.n, dtype=np.int64)
        cand[pg] = np.where(m2 >= 0, ph[np.maximum(m2, 0)], -1)
        best = min(best, induced_cost(G, H, cand))
    return int(ub), int(best)


def _eval_small(args):
    i, G, H, restarts = args
    dB, ub, _ = branch_bounds(G, H)
    bp, bpb = bp_upper(G, H, restarts, seed=i)
    return i, int(dB), int(bp), int(bpb)


def part1(a) -> dict:
    import bench_tightness as bt

    stored = json.loads((ROOT / "results/tightness/tightness.json").read_text())
    meta = stored["meta"]
    rng = np.random.default_rng(meta["seed"])
    tasks = bt.synthetic_pairs(rng, meta["per_config"])
    tasks += bt.streamspot_pairs(np.random.default_rng(meta["seed"] + 1), ROOT / "data/streamspot-dataset-001.tsv",
                                 ROOT / "data/cache", meta["graphs_per_activity"], meta["per_activity"])
    recs = stored["pairs"]
    if len(tasks) != len(recs):
        raise RuntimeError(f"regenerated {len(tasks)} pairs, stored {len(recs)}")
    for t, r in zip(tasks, recs):
        if (t["family"], t["G"].n, t["G"].num_edges, t["H"].n, t["H"].num_edges) != \
                (r["family"], r["nG"], r["eG"], r["nH"], r["eH"]):
            raise RuntimeError("regenerated pair differs from the stored one")
    jobs = [(i, t["G"], t["H"], a.restarts) for i, t in enumerate(tasks)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        out = sorted(pool.imap_unordered(_eval_small, jobs, chunksize=8))
    bad = sum(int(dB != round(2 * r["dB"])) for (_, dB, _, _), r in zip(out, recs))
    if bad:
        raise RuntimeError(f"{bad} regenerated pairs have a different d_B")
    viol = 0
    for (_, dB, bp, bpb), r in zip(out, recs):
        r["bp"], r["bp_best"] = bp / 2, bpb / 2
        if r["ged_optimal"] and not (bpb / 2 >= r["ged"] - 1e-9 and bp >= bpb):
            viol += 1
    rows = {}
    for f in FAMS:
        rs = [r for r in recs if r["family"] == f and r["ged_optimal"] and r["sed_optimal"]]
        g = np.array([r["ged"] for r in rs])
        s = np.array([r["sed"] for r in rs])
        pos, spos = g > 0, s > 0

        def mean_ratio(num, den, m):
            return float(np.mean(num[m] / den[m])) if m.any() else float("nan")

        dB = np.array([r["dB"] for r in rs])
        dBp = np.array([r["dB_plus"] for r in rs])
        ubb = np.array([r["ub_best"] for r in rs])
        bp = np.array([r["bp"] for r in rs])
        bpb = np.array([r["bp_best"] for r in rs])
        mlb = np.array([r["relax"]["MLB"] for r in rs])
        best_ub = np.minimum(ubb, bpb)
        rows[f] = {
            "pairs": len(rs), "mean_V": float(np.mean([(r["nG"] + r["nH"]) / 2 for r in rs])),
            "mean_ged": float(g.mean()), "dB_over_ged": mean_ratio(dB, g, pos), "dB_tight": float(np.mean(dB == g)),
            "mlb_over_dB": mean_ratio(mlb, dB, dB > 0),
            "dBplus_over_sed": mean_ratio(dBp, s, spos), "dBplus_tight": float(np.mean(dBp == s)),
            "sed_zero": int((~spos).sum()), "dBplus_zero_when_sed_zero": int(((dBp == 0) & ~spos).sum()),
            "branch_ub_best_over_ged": mean_ratio(ubb, g, pos), "bp_over_ged": mean_ratio(bp, g, pos),
            "bp_best_over_ged": mean_ratio(bpb, g, pos), "bp_tight": float(np.mean(bp == g)),
            "bp_best_tight": float(np.mean(bpb == g)),
            "gap_bp_over_ged": mean_ratio(bp - dB, g, pos), "gap_best_ub_over_ged": mean_ratio(best_ub - dB, g, pos),
            "certified_best_ub": float(np.mean(best_ub == dB)),
            "bp_better_than_branch_ub": float(np.mean(bpb < ubb)), "bp_worse_than_branch_ub": float(np.mean(bpb > ubb))}
    return {"rows": rows, "bp_violations": viol, "pairs": len(recs), "restarts": a.restarts}


# ------------------------------------------------------------------------------------------------ part 2 ---
def _eval_large(args):
    task, restarts = args
    G, H = task["G"], task["H"]
    t0 = time.perf_counter()
    dB, ub, _ = branch_bounds(G, H)
    ubb = branch_bounds(G, H, restarts=restarts)[1]
    bp, bpb = bp_upper(G, H, restarts)
    dBp, ubp, _ = branch_bounds(G, H, onesided=True)
    best = min(ubb, bpb)
    return {"family": task["family"], "size": task["size"], "same": task["same"], "nG": G.n, "nH": H.n,
            "eG": G.num_edges, "eH": H.num_edges, "dB": dB / 2, "branch_ub": ub / 2, "branch_ub_best": ubb / 2,
            "bp": bp / 2, "bp_best": bpb / 2, "best_ub": best / 2, "dB_plus": dBp / 2, "ub_plus": ubp / 2,
            "seconds": time.perf_counter() - t0}


def part2(a) -> dict:
    import bench_tightness as bt
    from isgad.data import STREAMSPOT, load_edges

    es = load_edges(ROOT / "data/streamspot-dataset-001.tsv", cache_dir=ROOT / "data/cache")
    L = es.L
    rng = np.random.default_rng(a.seed + 2)
    acts = [(name, [g for g in range(lo, lo + 100) if g in es.index]) for name, lo, _ in STREAMSPOT]
    picked = {name: [int(g) for g in rng.choice(gids, size=4, replace=False)] for name, gids in acts}
    edges = {g: tuple(np.array(x) for x in es.edges(g)) for gs in picked.values() for g in gs}
    del es
    nbs = {g: bt._Neighbours(e) for g, e in edges.items()}
    names = list(picked)
    tasks = []
    for size in a.sizes:
        for k in range(a.pairs_per_size):
            same = k % 2 == 0
            ai = int(rng.integers(len(names)))
            if same:
                g, h = rng.choice(picked[names[ai]], size=2, replace=False)
            else:
                bi = int(rng.choice([i for i in range(len(names)) if i != ai]))
                g, h = rng.choice(picked[names[ai]]), rng.choice(picked[names[bi]])
            g, h = int(g), int(h)
            sg, sh = int(rng.integers(len(edges[g][0]) // 2)), int(rng.integers(len(edges[h][0]) // 2))
            tasks.append(dict(family="window", size=size, same=same,
                              G=bt._prefix(tuple(x[sg:] for x in edges[g]), size, L),
                              H=bt._prefix(tuple(x[sh:] for x in edges[h]), size, L)))
            if size == max(a.sizes):
                tasks.append(dict(family="prefix", size=size, same=same, G=bt._prefix(edges[g], size, L),
                                  H=bt._prefix(edges[h], size, L)))
            tasks.append(dict(family="induced", size=size, same=same, G=bt._induced(rng, edges[g], nbs[g], size, L),
                              H=bt._induced(rng, edges[h], nbs[h], size, L)))
    with mp.get_context("fork").Pool(a.workers) as pool:
        recs = list(pool.imap(_eval_large, [(t, a.restarts_large) for t in tasks], chunksize=1))
    rows = {}
    for fam in ("window", "induced", "prefix"):
        for size in a.sizes:
            rs = [r for r in recs if r["family"] == fam and r["size"] == size]
            if not rs:
                continue
            dB = np.array([r["dB"] for r in rs])
            best = np.array([r["best_ub"] for r in rs])
            bp = np.array([r["bp_best"] for r in rs])
            br = np.array([r["branch_ub_best"] for r in rs])
            m = best > 0
            rows[f"{fam}|{size}"] = {
                "pairs": len(rs), "mean_V": float(np.mean([(r["nG"] + r["nH"]) / 2 for r in rs])),
                "mean_E": float(np.mean([(r["eG"] + r["eH"]) / 2 for r in rs])), "mean_dB": float(dB.mean()),
                "gap_best_over_ub": float(np.mean((best[m] - dB[m]) / best[m])) if m.any() else 0.0,
                "gap_bp_over_bp": float(np.mean((bp[bp > 0] - dB[bp > 0]) / bp[bp > 0])) if (bp > 0).any() else 0.0,
                "dB_over_best_ub": float(np.mean(dB[m] / best[m])) if m.any() else 1.0,
                "certified": float(np.mean(best == dB)), "bp_best_below_branch": float(np.mean(bp < br)),
                "bp_best_above_branch": float(np.mean(bp > br)), "seconds_max": float(max(r["seconds"] for r in rs))}
    return {"rows": rows, "pairs": recs, "sizes": a.sizes, "restarts": a.restarts_large,
            "graphs": {k: v for k, v in picked.items()}}


def markdown(res: dict) -> str:
    p1, p2 = res["part1"], res.get("part2")
    L = ["# Tightness of d_B and d_B+ (compact tables for the paper)", ""]
    L.append("Generated by `scripts/tightness_paper.py` (raw numbers: `tightness_paper.json`). Part 1 reuses the "
             "2,250 pairs of results/tightness (exact GED and SED by MILP, scripts/bench_tightness.py; the pairs are "
             "regenerated from the same seeds and checked against the stored sizes and d_B: all equal) and adds the "
             "upper bound of the Riesen-Bunke bipartite heuristic BP (substitution cost = vertex cost + optimal "
             "assignment of the incident in- and out-edges, charged in full; edit path induced by the scipy LSAP "
             f"solution; BP*: best over that solution and {p1['restarts']} random vertex renumberings). UB_B* is the "
             "same for the assignment of d_B (BRANCH upper bound, from results/tightness). Ratios are means of "
             "per-pair ratios over the pairs with GED > 0 (SED > 0 for d_B+); *tight* = share of all pairs where "
             "the bound equals the exact value. Distances in edit operations.")
    L.append("")
    L.append("| family | pairs | mean V | mean GED | d_B / GED | d_B tight | MLB / d_B | d_B+ / SED | d_B+ tight | "
             "UB_B* / GED | BP / GED | BP* / GED | BP* tight | (min(UB_B*, BP*) - d_B) / GED | certified |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, r in p1["rows"].items():
        L.append(f"| {f} | {r['pairs']} | {r['mean_V']:.1f} | {r['mean_ged']:.2f} | {r['dB_over_ged']:.3f} | "
                 f"{r['dB_tight']:.2f} | {r['mlb_over_dB']:.3f} | {r['dBplus_over_sed']:.3f} | "
                 f"{r['dBplus_tight']:.2f} | {r['branch_ub_best_over_ged']:.3f} | {r['bp_over_ged']:.3f} | "
                 f"{r['bp_best_over_ged']:.3f} | {r['bp_best_tight']:.2f} | {r['gap_best_ub_over_ged']:.3f} | "
                 f"{r['certified_best_ub']:.2f} |")
    L.append("")
    L.append("*certified*: share of the pairs where d_B equals the better of the two upper bounds, so that the "
             "interval alone gives GED. d_B+ is 0 on every pair with SED = 0 ("
             + ", ".join(f"{f}: {r['dBplus_zero_when_sed_zero']}/{r['sed_zero']}" for f, r in p1["rows"].items())
             + "), as it must (Prop. 5). BP below the exact GED or BP* above BP: "
             f"{p1['bp_violations']} pairs. Share of the pairs where BP* is strictly better (worse) than UB_B*: "
             + ", ".join(f"{f} {r['bp_better_than_branch_ub']:.2f} ({r['bp_worse_than_branch_ub']:.2f})"
                         for f, r in p1["rows"].items()) + ".")
    L.append("")
    if p2:
        L.append("## Larger StreamSpot fragments (no exact GED)")
        L.append("")
        L.append(f"Stream windows (longest run of consecutive edges with at most N vertices, from a random offset in "
                 f"the first half of the graph), connected induced subgraphs (N vertices, edge multiplicities kept) "
                 f"and prefixes (first edges, at most N vertices) of 4 StreamSpot graphs per activity, "
                 f"{p2['rows'][next(iter(p2['rows']))]['pairs']} pairs per row (half of the same activity). GED lies "
                 "in [d_B, UB] with UB = min(UB_B*, BP*) "
                 f"({p2['restarts']} renumberings each); the relative gap (UB - d_B) / UB bounds the relative error of "
                 "d_B as an estimate of GED.")
        L.append("")
        L.append("| fragments | N | pairs | mean V | mean E | mean d_B | d_B / UB | (UB - d_B) / UB | (BP* - d_B) / BP* | "
                 "d_B = UB | BP* < UB_B* | BP* > UB_B* |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, r in p2["rows"].items():
            fam, size = k.split("|")
            L.append(f"| {fam} | {size} | {r['pairs']} | {r['mean_V']:.1f} | {r['mean_E']:.0f} | {r['mean_dB']:.1f} | "
                     f"{r['dB_over_best_ub']:.3f} | {r['gap_best_over_ub']:.3f} | {r['gap_bp_over_bp']:.3f} | "
                     f"{r['certified']:.2f} | {r['bp_best_below_branch']:.2f} | {r['bp_best_above_branch']:.2f} |")
        L.append("")
        zero = [q for q in p2["pairs"] if q["family"] == "prefix" and q["best_ub"] == 0]
        npre = sum(q["family"] == "prefix" for q in p2["pairs"])
        if npre:
            L.append(f"Prefixes: in {len(zero)} of the {npre} prefix pairs the upper bound is 0, i.e. the two prefixes "
                     "(first edges of two graphs, same or different activities) are isomorphic; prefixes say nothing "
                     "about tightness here, hence the stream windows.")
            L.append("")
    L.append("## Caveats")
    L.append("")
    L.append("* Exact GED and SED are only available for graphs of at most 14 vertices (results/tightness/TIGHTNESS.md "
             "lists the families and their shapes: the StreamSpot fragments of that size are mostly stars).")
    L.append("* On the larger fragments only an interval is known; a small gap certifies that d_B is close to GED, a "
             "large gap does not say which of the two bounds is loose.")
    L.append("* BP is one fixed variant (unit costs, in- and out-edges matched separately); other BP variants and "
             "improved upper bounds (e.g. local search, IPFP) would give smaller upper bounds.")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results/algo")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=32)
    ap.add_argument("--restarts-large", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    ap.add_argument("--pairs-per-size", type=int, default=20)
    ap.add_argument("--skip-part2", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.report_only:
        res = json.loads((a.out / "tightness_paper.json").read_text())
        (a.out / "TIGHTNESS_PAPER.md").write_text(markdown(res))
        return
    t0 = time.perf_counter()
    res = {"part1": part1(a)}
    print(f"[tightness_paper] part 1 done in {time.perf_counter() - t0:.0f} s", flush=True)
    if not a.skip_part2:
        res["part2"] = part2(a)
        print(f"[tightness_paper] part 2 done in {time.perf_counter() - t0:.0f} s", flush=True)
    res["meta"] = {"command": "python scripts/tightness_paper.py " + " ".join(sys.argv[1:]),
                   "seconds": time.perf_counter() - t0, "units": "edit operations"}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tightness_paper.json").write_text(json.dumps(res, indent=1))
    (a.out / "TIGHTNESS_PAPER.md").write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
