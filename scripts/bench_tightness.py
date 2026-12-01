"""Tightness of the branch bounds against the exact graph edit distance on small typed directed multigraphs.

For every pair (G, H) of small graphs (at most 10 vertices, plus the isolated vertices that the random edits of the
perturbed and contained families can insert: up to 18 and 14 vertices; the output gives the largest graph of every
family):

* GED(G, H) and SED(G, H) (edits of G only, G into a non-induced subgraph of H), exact, by the MILP of
  :mod:`isgad.exact` (HiGHS, relative gap 0, time limit per solve);
* d_B(G, H) (class-level, :func:`isgad.branches.d_branch`, checked against the vertex-level LSAP of isgad.exact) and
  the upper bound UB = cost of the edit path induced by the optimal d_B vertex assignment returned by scipy's LSAP;
  UB* = smallest such cost over that assignment and the optimal assignments found after --restarts random vertex
  renumberings (the optimal assignment is rarely unique);
* d_B+(G, H) (one-sided, ``onesided=True``) and UB+ (UB+*) = SED cost of the map of its optimal assignment(s);
* the relaxations SIZE, LMF, CPT, DLB, MLB of d_B (:func:`isgad.bounds.relaxations`; SIZE and LMF only if that module
  is not available).

Families of pairs:

* random    : two independent random multigraphs, 4-10 vertices each, density 1, 2 or 4 edges per vertex, 1, 2 or 4
              vertex types and edge labels (self-loops and parallel edges allowed);
* perturbed : G random as above, H = G after k random unit edits (1 <= k <= 8) and a vertex shuffle (GED <= k); an
              edit can insert an isolated vertex, so H can have more than 10 vertices;
* contained : H random (6-10 vertices), G = random subgraph of H after k random edits (0 <= k <= 4; SED <= k), which
              can also insert isolated vertices;
* ss-prefix : StreamSpot graph prefixes with 4-10 vertices (two graphs of the same or of different activities);
* ss-same / ss-diff : random connected induced subgraphs (6-10 vertices) of two StreamSpot graphs of the same /
              of different activities (edge multiplicities are kept).

Distances in the output are in edit operations. Ratios are means of per-pair ratios over the pairs with an exact,
positive GED (SED).

    python scripts/bench_tightness.py --out results/tightness --workers 4
"""

from __future__ import annotations

import argparse
import inspect
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.branches import d_branch  # noqa: E402
from isgad.exact import (SmallGraph, branch_bounds, ged_milp, perturb, random_graph, random_subgraph,  # noqa: E402
                         sed_milp)

try:
    from isgad.bounds import relaxations  # noqa: E402
except ImportError:  # pragma: no cover - module written separately
    relaxations = None

HAS_ONESIDED = "onesided" in inspect.signature(d_branch).parameters
LABELS = ((1, 1), (2, 2), (4, 4))  # (vertex types, edge labels)
FAMILIES = {
    "random": "two independent random multigraphs (4-10 vertices, density 1, 2 or 4 edges per vertex, 1, 2 or 4 "
              "vertex types and edge labels, self-loops and parallel edges)",
    "perturbed": "a random multigraph as above and a copy after k random unit edits, 1 <= k <= 8, vertices "
                 "shuffled (GED <= k; an edit can insert an isolated vertex, so the copy can have more than 10 "
                 "vertices)",
    "contained": "a random multigraph H (6-10 vertices) and a random subgraph of H after k random unit edits, "
                 "0 <= k <= 4 (SED <= k; the edits can insert isolated vertices)",
    "ss-prefix": "longest prefixes with at most 4-10 vertices of two StreamSpot graphs (same activity for half of "
                 "the pairs)",
    "ss-same": "random connected induced subgraphs (6-10 vertices, edge multiplicities kept) of two StreamSpot "
               "graphs of the same activity",
    "ss-diff": "the same for two StreamSpot graphs of different activities",
}
DENSITIES = (1, 2, 4)  # edges per vertex


def _fallback_relaxations(G: SmallGraph, H: SmallGraph) -> Dict[str, int]:
    """SIZE and LMF (half units) when isgad.bounds is not available."""
    def gamma(x, y):
        return max(x.sum(), y.sum()) - np.minimum(x, y).sum()

    T = int(max(G.vtype.max(initial=0), H.vtype.max(initial=0))) + 1
    vg, vh = np.bincount(G.vtype, minlength=T), np.bincount(H.vtype, minlength=T)
    eg, eh = G.adj.sum(axis=(0, 1)), H.adj.sum(axis=(0, 1))
    return {"SIZE": 2 * (abs(G.n - H.n) + abs(G.num_edges - H.num_edges)),
            "LMF": 2 * int(gamma(vg, vh) + gamma(eg, eh))}


# ------------------------------------------------------------------------------------------------ pairs ---
def synthetic_pairs(rng: np.random.Generator, per_config: int) -> List[dict]:
    tasks = []
    for nt, L in LABELS:
        for dens in DENSITIES:
            for _ in range(per_config):
                nG, nH = int(rng.integers(4, 11)), int(rng.integers(4, 11))
                G = random_graph(rng, nG, dens * nG, nt, L)
                H = random_graph(rng, nH, dens * nH, nt, L)
                tasks.append(dict(family="random", meta=dict(types=nt, labels=L, density=dens), G=G, H=H))
            for _ in range(per_config):
                nG, k = int(rng.integers(4, 11)), int(rng.integers(1, 9))
                G = random_graph(rng, nG, dens * nG, nt, L)
                tasks.append(dict(family="perturbed", meta=dict(types=nt, labels=L, density=dens, edits=k), G=G,
                                  H=perturb(rng, G, k, nt)))
            for _ in range(per_config):
                nH, k = int(rng.integers(6, 11)), int(rng.integers(0, 5))
                H = random_graph(rng, nH, dens * nH, nt, L)
                G = perturb(rng, random_subgraph(rng, H, int(rng.integers(3, nH + 1)), 0.7), k, nt)
                tasks.append(dict(family="contained", meta=dict(types=nt, labels=L, density=dens, edits=k), G=G,
                                  H=H))
    return tasks


def _prefix(edges, nv: int, L: int) -> SmallGraph:
    """Longest prefix with at most nv vertices."""
    s, st, d, dt, et = edges
    seq = np.stack([s, d], axis=1).ravel()
    _, first = np.unique(seq, return_index=True)
    first = np.sort(first)
    n = s.size if first.size <= nv else int(first[nv] // 2)
    return SmallGraph.from_edges(s[:n], st[:n], d[:n], dt[:n], et[:n], L)


class _Neighbours:
    """Undirected simple neighbourhoods of the vertices of a graph given by its edge list (computed once)."""

    def __init__(self, edges):
        s, d = edges[0], edges[2]
        self.ids, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
        self.si, self.di = inv[:s.size], inv[s.size:]
        a, b = np.minimum(self.si, self.di), np.maximum(self.si, self.di)
        pair = np.unique(np.stack([a, b], axis=1)[a != b], axis=0)
        und = np.concatenate([pair, pair[:, ::-1]])
        self.und = und[np.lexsort((und[:, 1], und[:, 0]))]
        self.start = np.searchsorted(self.und[:, 0], np.arange(self.ids.size + 1))

    def __call__(self, v: int) -> List[int]:
        return self.und[self.start[v]:self.start[v + 1], 1].tolist()


def _induced(rng: np.random.Generator, edges, nb: _Neighbours, k: int, L: int, tries: int = 50) -> SmallGraph:
    """Random connected induced subgraph with k vertices (grown from a random vertex by adding a uniformly random
    neighbour of the current set, edge directions ignored); all edges between the chosen vertices are kept."""
    s, st, d, dt, et = edges
    best = None
    for _ in range(tries):
        chosen = [int(rng.integers(nb.ids.size))]
        inset = {chosen[0]}
        frontier = set(nb(chosen[0]))
        while len(chosen) < k and frontier:
            v = int(rng.choice(sorted(frontier)))
            chosen.append(v)
            inset.add(v)
            frontier.discard(v)
            frontier.update(w for w in nb(v) if w not in inset)
        if best is None or len(chosen) > len(best):
            best = chosen
        if len(chosen) == k:
            break
    mask = np.zeros(nb.ids.size, dtype=bool)
    mask[best] = True
    keep = mask[nb.si] & mask[nb.di]
    return SmallGraph.from_edges(s[keep], st[keep], d[keep], dt[keep], et[keep], L)


def streamspot_pairs(rng: np.random.Generator, data: Path, cache: Path, graphs_per_activity: int,
                     per_activity: int) -> List[dict]:
    from isgad.data import STREAMSPOT, load_edges

    es = load_edges(data, cache_dir=cache, verbose=True)
    L = es.L
    acts = [(name, [g for g in range(lo, lo + 100) if g in es.index]) for name, lo, _ in STREAMSPOT]
    acts = [(name, gids) for name, gids in acts if gids]
    picked = {name: [int(g) for g in rng.choice(gids, size=min(graphs_per_activity, len(gids)), replace=False)]
              for name, gids in acts}
    edges = {g: tuple(np.array(x) for x in es.edges(g)) for gs in picked.values() for g in gs}
    del es
    nbs = {g: _Neighbours(e) for g, e in edges.items()}
    names = [name for name, _ in acts]
    tasks = []

    def two(same: bool, a: int):
        if same:
            g, h = rng.choice(picked[names[a]], size=2, replace=False)
            return names[a], names[a], int(g), int(h)
        b = int(rng.choice([i for i in range(len(names)) if i != a]))
        return names[a], names[b], int(rng.choice(picked[names[a]])), int(rng.choice(picked[names[b]]))

    for a in range(len(names)):
        for i in range(per_activity):
            ag, ah, g, h = two(i % 2 == 0, a)
            G = _prefix(edges[g], int(rng.integers(4, 11)), L)
            H = _prefix(edges[h], int(rng.integers(4, 11)), L)
            tasks.append(dict(family="ss-prefix", meta=dict(gid_G=g, gid_H=h, act_G=ag, act_H=ah), G=G, H=H))
        for fam, same in (("ss-same", True), ("ss-diff", False)):
            for _ in range(per_activity):
                ag, ah, g, h = two(same, a)
                G = _induced(rng, edges[g], nbs[g], int(rng.integers(6, 11)), L)
                H = _induced(rng, edges[h], nbs[h], int(rng.integers(6, 11)), L)
                tasks.append(dict(family=fam, meta=dict(gid_G=g, gid_H=h, act_G=ag, act_H=ah), G=G, H=H))
    return tasks


# ------------------------------------------------------------------------------------------- evaluation ---
def shape(G: SmallGraph) -> str:
    """'star', 'tree' or 'other': shape of the underlying simple undirected graph (self-loops ignored)."""
    U = (G.adj.sum(axis=2) + G.adj.sum(axis=2).T) > 0
    np.fill_diagonal(U, False)
    n, m = G.n, int(U.sum()) // 2
    if n == 0 or m != n - 1:
        return "other"
    seen, stack = {0}, [0]
    while stack:
        for w in np.flatnonzero(U[stack.pop()]).tolist():
            if w not in seen:
                seen.add(w)
                stack.append(w)
    if len(seen) < n:
        return "other"
    return "star" if U.sum(axis=1).max(initial=0) == n - 1 else "tree"


def evaluate(args) -> dict:
    task, time_limit, restarts = args
    G, H = task["G"], task["H"]
    rec = dict(family=task["family"], **task["meta"], nG=G.n, eG=G.num_edges, nH=H.n, eH=H.num_edges,
               pG=int((G.adj.sum(axis=2) > 0).sum()), pH=int((H.adj.sum(axis=2) > 0).sum()), shapeG=shape(G),
               shapeH=shape(H))
    violations = []
    gc, hc = G.classes(), H.classes()
    t = time.perf_counter()
    dB = d_branch(gc, hc)
    t_dB = time.perf_counter() - t
    lower, ub, _ = branch_bounds(G, H)
    if lower != dB:
        violations.append(f"class-level d_B {dB} != vertex-level {lower}")
    ub_best = branch_bounds(G, H, restarts=restarts)[1]
    lower_p, ub_p, _ = branch_bounds(G, H, onesided=True)
    ub_p_best = branch_bounds(G, H, onesided=True, restarts=restarts)[1]
    dBp = lower_p
    if HAS_ONESIDED:
        dBp = d_branch(gc, hc, onesided=True)
        if dBp != lower_p:
            violations.append(f"class-level d_B+ {dBp} != vertex-level {lower_p}")
    rel = relaxations(gc, hc) if relaxations is not None else _fallback_relaxations(G, H)
    ged = ged_milp(G, H, time_limit=time_limit)
    sed = sed_milp(G, H, time_limit=time_limit)
    for k, v in rel.items():
        if v > dB:
            violations.append(f"{k} {v} > d_B {dB}")
    if dB > ged.value or ged.lower > ub_best or (ged.optimal and not dB <= ged.value <= ub_best <= ub):
        violations.append(f"d_B {dB} / GED [{ged.lower}, {ged.value}] / UB {ub}")
    if dBp > sed.value or sed.lower > ub_p_best or (sed.optimal and not dBp <= sed.value <= ub_p_best <= ub_p):
        violations.append(f"d_B+ {dBp} / SED [{sed.lower}, {sed.value}] / UB+ {ub_p}")
    if dBp > dB:
        violations.append(f"d_B+ {dBp} > d_B {dB}")
    h = 0.5  # half units -> edit operations
    rec.update(ged=ged.value * h, ged_lower=ged.lower * h, ged_optimal=bool(ged.optimal),
               ged_seconds=round(ged.seconds, 4), sed=sed.value * h, sed_lower=sed.lower * h,
               sed_optimal=bool(sed.optimal), sed_seconds=round(sed.seconds, 4), dB=dB * h, ub=ub * h,
               ub_best=ub_best * h, dB_plus=dBp * h, ub_plus=ub_p * h, ub_plus_best=ub_p_best * h,
               dB_seconds=round(t_dB, 5),
               relax={k: float(v) * h for k, v in rel.items()}, violations=violations)
    return rec


# -------------------------------------------------------------------------------------------- summaries ---
def _ratio(num: np.ndarray, den: np.ndarray) -> Dict[str, float]:
    m = den > 0
    r = num[m] / den[m]
    if not r.size:
        return {"n": 0}
    return {"n": int(m.sum()), "mean": float(r.mean()), "median": float(np.median(r)), "min": float(r.min()),
            "max": float(r.max())}


def summarize(recs: List[dict]) -> dict:
    out = {"pairs": len(recs), "ged_unsolved": sum(not r["ged_optimal"] for r in recs),
           "sed_unsolved": sum(not r["sed_optimal"] for r in recs),
           "violations": sum(len(r["violations"]) for r in recs)}
    g = [r for r in recs if r["ged_optimal"]]
    if g:
        ged = np.array([r["ged"] for r in g])
        dB = np.array([r["dB"] for r in g])
        ub = np.array([r["ub"] for r in g])
        ubb = np.array([r["ub_best"] for r in g])
        out.update(
            ged_solved=len(g), ged_zero=int((ged == 0).sum()),
            mean_nV=float(np.mean([(r["nG"] + r["nH"]) / 2 for r in g])),
            mean_nE=float(np.mean([(r["eG"] + r["eH"]) / 2 for r in g])),
            mean_pairs=float(np.mean([(r["pG"] + r["pH"]) / 2 for r in g])),
            stars=float(np.mean([r[k] == "star" for r in g for k in ("shapeG", "shapeH")])),
            trees=float(np.mean([r[k] in ("star", "tree") for r in g for k in ("shapeG", "shapeH")])),
            mean_ged=float(ged.mean()), mean_dB=float(dB.mean()), mean_ub=float(ub.mean()),
            dB_over_ged=_ratio(dB, ged), ub_over_ged=_ratio(ub, ged),
            dB_tight=float(np.mean(dB == ged)), ub_tight=float(np.mean(ub == ged)),
            certified=float(np.mean(dB == ub)), gap_over_ged=_ratio(ub - dB, ged),
            ubbest_over_ged=_ratio(ubb, ged), ubbest_tight=float(np.mean(ubb == ged)),
            certified_best=float(np.mean(dB == ubb)), gapbest_over_ged=_ratio(ubb - dB, ged),
            relax_over_ged={k: _ratio(np.array([r["relax"][k] for r in g]), ged) for k in g[0]["relax"]},
            relax_over_dB={k: _ratio(np.array([r["relax"][k] for r in g]), dB) for k in g[0]["relax"]},
            relax_tight={k: float(np.mean(np.array([r["relax"][k] for r in g]) == ged)) for k in g[0]["relax"]},
            ged_seconds={"median": float(np.median([r["ged_seconds"] for r in recs])),
                         "max": float(np.max([r["ged_seconds"] for r in recs]))})
    s = [r for r in recs if r["sed_optimal"]]
    if s:
        sed = np.array([r["sed"] for r in s])
        dBp = np.array([r["dB_plus"] for r in s])
        ubp = np.array([r["ub_plus"] for r in s])
        ubpb = np.array([r["ub_plus_best"] for r in s])
        dB_s = np.array([r["dB"] for r in s])
        out.update(sed_solved=len(s), sed_zero=int((sed == 0).sum()), mean_sed=float(sed.mean()),
                   mean_dB_plus=float(dBp.mean()), dBplus_over_sed=_ratio(dBp, sed), ubplus_over_sed=_ratio(ubp, sed),
                   dBplus_tight=float(np.mean(dBp == sed)), ubplus_tight=float(np.mean(ubp == sed)),
                   certified_plus=float(np.mean(dBp == ubp)), dBplus_over_dB=_ratio(dBp, dB_s),
                   ubplusbest_over_sed=_ratio(ubpb, sed), ubplusbest_tight=float(np.mean(ubpb == sed)),
                   certified_plus_best=float(np.mean(dBp == ubpb)),
                   sed_seconds={"median": float(np.median([r["sed_seconds"] for r in recs])),
                                "max": float(np.max([r["sed_seconds"] for r in recs]))})
    return out


def _f(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _m(d: dict, key: str = "mean") -> str:
    return _f(d.get(key)) if d and d.get("n") else "-"


def markdown(result: dict) -> str:
    S = result["summary"]
    fams = [f for f in ("random", "perturbed", "contained", "ss-prefix", "ss-same", "ss-diff") if f in S]
    meta = result["meta"]
    nmax = {f: max(max(r["nG"], r["nH"]) for r in result["pairs"] if r["family"] == f) for f in fams}
    over = {f: sum(max(r["nG"], r["nH"]) > 10 for r in result["pairs"] if r["family"] == f) for f in fams}
    big = [f for f in fams if nmax[f] > 10]
    L = []
    L.append("# Tightness of the branch bounds against exact GED and SED\n")
    size_note = ("graphs have at most 10 vertices" if not big else
                 "graphs have at most 10 vertices, except in the " + " and ".join(big) + " famil"
                 + ("ies" if len(big) > 1 else "y") + ", whose random edits can insert isolated vertices ("
                 + "; ".join(f"{f}: up to {nmax[f]} vertices, {over[f]} of {S[f]['pairs']} pairs with a graph "
                             f"above 10" for f in big) + ")")
    L.append(f"Produced by `scripts/bench_tightness.py` ({meta['command']}); raw data per pair in `tightness.json`. "
             f"Exact GED / SED by the MILP of `isgad.exact` (HiGHS via scipy {meta['scipy']}, relative gap 0, time "
             f"limit {meta['time_limit']} s per solve), validated against exhaustive enumeration of the vertex maps "
             f"on graphs of up to 6 vertices (`tests/test_exact.py`). Unit edit costs (vertex and edge insertion, "
             f"deletion and relabelling); {size_note}.\n")
    L.append("Columns: d_B = branch lower bound; UB = cost of the edit path induced by the optimal d_B vertex "
             "assignment returned by scipy's LSAP; UB* = smallest such cost over that assignment and the optimal "
             f"assignments returned after {meta['restarts']} random renumberings of the vertices (the optimal "
             "assignment is rarely unique, and UB depends on which one is returned); certified = share of pairs with "
             "d_B = UB* (the interval alone gives GED); tight = share of pairs where the value equals GED. Ratios "
             "are means (min) of per-pair ratios over the pairs with GED > 0; the number of pairs with GED = 0 is "
             "given (there d_B = 0 too).\n")
    L.append("Families: " + "; ".join(f"**{k}**: {v}" for k, v in FAMILIES.items() if k in S) + ".\n")
    L.append("## Graphs\n")
    L.append("Mean numbers of vertices, edges and adjacent (ordered) vertex pairs per graph, largest number of "
             "vertices of a graph, and share of the graphs whose underlying simple undirected graph is a star / a "
             "tree (stars included).\n")
    L.append("| family | pairs | mean V | max V | mean E | mean adjacent pairs | stars | trees |")
    L.append("|---|---|---|---|---|---|---|---|")
    for f in fams:
        s = S[f]
        if "ged_solved" in s:
            L.append(f"| {f} | {s['pairs']} | {s['mean_nV']:.1f} | {nmax[f]} | {s['mean_nE']:.1f} | "
                     f"{s['mean_pairs']:.1f} | {s['stars']:.2f} | {s['trees']:.2f} |")
    L.append("\n## d_B against GED\n")
    L.append("| family | pairs | solved | GED = 0 | mean GED | d_B / GED | min | d_B tight | UB / GED | UB tight | "
             "UB* / GED | UB* tight | certified | (UB* - d_B) / GED |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in fams:
        s = S[f]
        if "ged_solved" not in s:
            continue
        L.append(f"| {f} | {s['pairs']} | {s['ged_solved']} | {s['ged_zero']} | {s['mean_ged']:.2f} | "
                 f"{_m(s['dB_over_ged'])} | "
                 f"{_m(s['dB_over_ged'], 'min')} | {s['dB_tight']:.2f} | {_m(s['ub_over_ged'])} | "
                 f"{s['ub_tight']:.2f} | {_m(s['ubbest_over_ged'])} | {s['ubbest_tight']:.2f} | "
                 f"{s['certified_best']:.2f} | {_m(s['gapbest_over_ged'])} |")
    rel_keys = list(S[fams[0]].get("relax_over_ged", {}).keys()) if fams else []
    if rel_keys:
        L.append("\n## Relaxations of d_B against GED\n")
        L.append("Mean ratio bound / GED (pairs with GED > 0); in brackets, mean ratio bound / d_B.\n")
        L.append("| family | " + " | ".join(rel_keys) + " | d_B |")
        L.append("|---|" + "---|" * (len(rel_keys) + 1))
        for f in fams:
            s = S[f]
            if "ged_solved" not in s:
                continue
            cells = [f"{_m(s['relax_over_ged'][k])} ({_m(s['relax_over_dB'][k])})" for k in rel_keys]
            L.append(f"| {f} | " + " | ".join(cells) + f" | {_m(s['dB_over_ged'])} |")
        L.append("\nShare of the pairs where the bound equals GED (all exactly solved pairs).\n")
        L.append("| family | " + " | ".join(rel_keys) + " | d_B |")
        L.append("|---|" + "---|" * (len(rel_keys) + 1))
        for f in fams:
            s = S[f]
            if "ged_solved" not in s:
                continue
            L.append(f"| {f} | " + " | ".join(f"{s['relax_tight'][k]:.2f}" for k in rel_keys)
                     + f" | {s['dB_tight']:.2f} |")
    L.append("\n## d_B+ against SED (G into a subgraph of H, edits on G only)\n")
    L.append("| family | solved | SED = 0 | mean SED | d_B+ / SED | min | d_B+ tight | UB+ / SED | UB+ tight | "
             "UB+* / SED | UB+* tight | certified | d_B+ / d_B |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in fams:
        s = S[f]
        if "sed_solved" not in s:
            continue
        L.append(f"| {f} | {s['sed_solved']} | {s['sed_zero']} | {s['mean_sed']:.2f} | "
                 f"{_m(s['dBplus_over_sed'])} | {_m(s['dBplus_over_sed'], 'min')} | {s['dBplus_tight']:.2f} | "
                 f"{_m(s['ubplus_over_sed'])} | {s['ubplus_tight']:.2f} | {_m(s['ubplusbest_over_sed'])} | "
                 f"{s['ubplusbest_tight']:.2f} | {s['certified_plus_best']:.2f} | {_m(s['dBplus_over_dB'])} |")
    if "by_size" in result:
        L.append("\n## Synthetic families by size, number of labels and density\n")
        L.append("Size = number of vertices of the larger graph of the pair (every pair is in one size group; "
                 "graphs above 10 vertices come from inserted isolated vertices); density = edges per vertex.\n")
        L.append("| family | group | pairs | mean GED | d_B / GED | d_B tight | UB* / GED | UB* tight | d_B+ / SED | "
                 "d_B+ tight |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for key, s in result["by_size"].items():
            f, grp = key.split("|")
            if "ged_solved" not in s:
                continue
            L.append(f"| {f} | {grp} | {s['ged_solved']} | {s['mean_ged']:.2f} | {_m(s['dB_over_ged'])} | "
                     f"{s['dB_tight']:.2f} | {_m(s['ubbest_over_ged'])} | {s['ubbest_tight']:.2f} | "
                     f"{_m(s.get('dBplus_over_sed', {}))} | {s.get('dBplus_tight', float('nan')):.2f} |")
    L.append("\n## Solver\n")
    L.append("| family | GED not solved | SED not solved | GED time median / max (s) | SED time median / max (s) | "
             "bound violations |")
    L.append("|---|---|---|---|---|---|")
    for f in fams:
        s = S[f]
        gs, ss = s.get("ged_seconds", {}), s.get("sed_seconds", {})
        L.append(f"| {f} | {s['ged_unsolved']} | {s['sed_unsolved']} | {_f(gs.get('median'), 3)} / "
                 f"{_f(gs.get('max'), 2)} | {_f(ss.get('median'), 3)} / {_f(ss.get('max'), 2)} | "
                 f"{s['violations']} |")
    L.append("")
    rel_src = "isgad.bounds" if meta["bounds_module"] else "the fallback of the script (SIZE, LMF)"
    dplus_src = "isgad.branches (onesided=True), checked against " if meta["onesided_module"] else ""
    L.append(f"Bound violations count every pair where a lower bound exceeded the exact value (or the class-level and "
             f"vertex-level solvers disagreed); total: {result['violations']}. Relaxations from {rel_src}; d_B+ from "
             f"{dplus_src}the vertex-level LSAP of isgad.exact. Total time {meta['seconds']:.0f} s with "
             f"{meta['workers']} worker(s).")
    L.append("\n## Caveats\n")
    L.append(f"* Every graph has at most {max(nmax.values())} vertices (at most 10 before the random edits): exact "
             "GED is out of reach on complete StreamSpot graphs (thousands of vertices), and nothing here measures "
             "the tightness of d_B at that scale.")
    L.append("* The synthetic families are uniform random multigraphs, not models of provenance graphs.")
    ss = [f for f in ("ss-same", "ss-diff") if f in S and "stars" in S[f]]
    if ss:
        L.append("* The small connected fragments of StreamSpot graphs sampled here are mostly stars (one centre "
                 "vertex and its neighbours; " + ", ".join(f"{f}: {S[f]['stars']:.0%} of the graphs" for f in ss)
                 + "): every edge is incident to the centre. The tightness on these fragments says little about "
                 "larger fragments with longer paths.")
    if "ss-prefix" in S and "relax_tight" in S["ss-prefix"]:
        L.append(f"* SIZE (the size difference alone) equals GED on "
                 f"{S['ss-prefix']['relax_tight'].get('SIZE', float('nan')):.0%} of the ss-prefix pairs.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("results/tightness"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-config", type=int, default=20, help="pairs per family and synthetic configuration")
    ap.add_argument("--per-activity", type=int, default=12, help="StreamSpot pairs per family and activity")
    ap.add_argument("--graphs-per-activity", type=int, default=6)
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per MILP solve")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=32, help="random renumberings for UB*")
    ap.add_argument("--data", type=Path, default=Path("data/streamspot-dataset-001.tsv"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--no-streamspot", action="store_true")
    args = ap.parse_args()

    import scipy

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    tasks = synthetic_pairs(rng, args.per_config)
    if not args.no_streamspot and args.data.exists():
        tasks += streamspot_pairs(np.random.default_rng(args.seed + 1), args.data, args.cache,
                                  args.graphs_per_activity, args.per_activity)
    print(f"[tightness] {len(tasks)} pairs", flush=True)
    jobs = [(t, args.time_limit, args.restarts) for t in tasks]
    recs = []
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap(evaluate, jobs, chunksize=1)):
                recs.append(r)
                if (i + 1) % 50 == 0:
                    print(f"[tightness] {i + 1}/{len(jobs)} pairs, {time.perf_counter() - t0:.0f} s", flush=True)
    else:
        recs = [evaluate(j) for j in jobs]
    fams = sorted({r["family"] for r in recs}, key=[r["family"] for r in recs].index)
    summary = {f: summarize([r for r in recs if r["family"] == f]) for f in fams}
    by_size = {}
    for f in ("random", "perturbed", "contained"):
        rs = [r for r in recs if r["family"] == f]
        grouped = 0
        for lo, hi, name in ((4, 5, "4-5 vertices"), (6, 7, "6-7 vertices"), (8, 10, "8-10 vertices"),
                             (11, None, "> 10 vertices")):
            sel = [r for r in rs if lo <= max(r["nG"], r["nH"]) and (hi is None or max(r["nG"], r["nH"]) <= hi)]
            grouped += len(sel)
            if sel:
                by_size[f"{f}|{name}"] = summarize(sel)
        if grouped != len(rs):
            raise RuntimeError(f"{f}: the size groups hold {grouped} of {len(rs)} pairs")
        for nt, L in LABELS:
            sel = [r for r in rs if r["types"] == nt and r["labels"] == L]
            if sel:
                by_size[f"{f}|{nt} types, {L} labels"] = summarize(sel)
        for dens in DENSITIES:
            sel = [r for r in rs if r["density"] == dens]
            if sel:
                by_size[f"{f}|density {dens}"] = summarize(sel)
    violations = sum(len(r["violations"]) for r in recs)
    meta = dict(command="python scripts/bench_tightness.py " + " ".join(sys.argv[1:]), seed=args.seed,
                per_config=args.per_config, per_activity=args.per_activity,
                graphs_per_activity=args.graphs_per_activity, time_limit=args.time_limit, workers=args.workers,
                restarts=args.restarts,
                scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
                bounds_module=relaxations is not None, onesided_module=HAS_ONESIDED,
                seconds=time.perf_counter() - t0, units="edit operations")
    result = dict(meta=meta, summary=summary, by_size=by_size, violations=violations, pairs=recs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tightness.json").write_text(json.dumps(result, indent=1))
    (args.out / "TIGHTNESS.md").write_text(markdown(result))
    print(markdown(result))
    if violations:
        print(f"[tightness] WARNING: {violations} bound violations", flush=True)


if __name__ == "__main__":
    main()
