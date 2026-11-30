"""Prototype selection and incremental GED embeddings of graphs along their edge streams.

The embedding of a graph G after n of its edges is

    x(G_n) = (d_B(G_n, P_1), ..., d_B(G_n, P_m))   (in edit operations)

and its normalised form divides every coordinate by |V_G| + |E_G| + |V_P| + |E_P| (the cost of deleting G and
inserting P_j), which lies in [0, 1]. ``trajectories`` streams every graph through :class:`isgad.engine.StreamGED`
and records the embedding after the requested numbers of edges, in parallel over graphs (the embedding of a graph
only depends on its own edges, so any interleaving of the stream can be replayed afterwards).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .branches import BranchClasses, class_histogram, d_branch
from .data import EdgeStream
from .engine import PrototypeBank, StreamGED, make_bank

__all__ = ["Trajectory", "trajectories", "graph_classes", "pairwise_dB", "select_prototypes", "normalize"]


@dataclass
class Trajectory:
    gid: int
    record_at: np.ndarray  # (R,) numbers of edges
    values: np.ndarray  # (R, m) d_B in half units
    sizes: np.ndarray  # (R, 2): |V|, |E|
    seconds: float  # processing time of the edges (engine only)
    stats: dict


def normalize(values_half: np.ndarray, sizes: np.ndarray, bank: PrototypeBank) -> np.ndarray:
    """d_B / (|V_G| + |E_G| + |V_P| + |E_P|)."""
    den = (sizes[:, 0] + sizes[:, 1])[:, None] + (bank.nV + bank.nE)[None, :]
    return values_half / (2.0 * np.maximum(den, 1))


def size_bound(sizes: np.ndarray, bank: PrototypeBank) -> np.ndarray:
    """|ΔV| + |ΔE| <= d_B (the part of the distance explained by the sizes alone), in edit operations."""
    return np.abs(sizes[:, :1] - bank.nV[None, :]) + np.abs(sizes[:, 1:2] - bank.nE[None, :])


# --------------------------------------------------------------------------------------------- workers ---
_G: dict = {}


def _init(es: EdgeStream, bank: PrototypeBank, seed: int) -> None:
    _G["es"] = es
    _G["bank"] = bank
    _G["seed"] = seed
    eng = StreamGED(bank, seed=seed)  # compiles the engine once per process
    k = min(1000, es.num_edges(int(es.gids[0])))
    eng.add_edges(*es.edges(int(es.gids[0]), k))


def _work(task):
    gid, record_at = task
    es, bank = _G["es"], _G["bank"]
    eng = StreamGED(bank, seed=_G["seed"])
    n = int(record_at.max()) if record_at.size else 0
    edges = es.edges(gid, n)
    t = time.perf_counter()
    vals, sizes = eng.add_edges(*edges, record_at=record_at)
    dt = time.perf_counter() - t
    return Trajectory(gid, record_at, vals, sizes, dt, eng.stats())


def trajectories(es: EdgeStream, bank: PrototypeBank, record: Dict[int, np.ndarray], workers: Optional[int] = None,
                 seed: int = 0) -> Dict[int, Trajectory]:
    """Embeddings of every graph of `record` after record[gid] edges (sorted, without duplicates)."""
    tasks = [(int(g), np.unique(np.asarray(r, dtype=np.int64))) for g, r in record.items()]
    # longest graphs first for load balancing
    tasks.sort(key=lambda t: -(int(t[1].max()) if t[1].size else 0))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out: Dict[int, Trajectory] = {}
    if workers == 1:
        _init(es, bank, seed)
        for t in tasks:
            tr = _work(t)
            out[tr.gid] = tr
        return out
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init, initargs=(es, bank, seed)) as pool:
        for tr in pool.imap_unordered(_work, tasks, chunksize=1):
            out[tr.gid] = tr
    return out


# ---------------------------------------------------------------------------------------- prototypes ---
def graph_classes(es: EdgeStream, gid: int, n: Optional[int] = None) -> BranchClasses:
    return class_histogram(*es.edges(gid, n), es.L)


def _pair(args):
    a, b = args
    return d_branch(_G["H"][a], _G["H"][b])


def pairwise_dB(hists: Sequence[BranchClasses], pairs: Sequence[tuple], workers: Optional[int] = None) -> np.ndarray:
    """d_B (half units) of the given index pairs, solved from scratch (POT), in parallel."""
    _G["H"] = list(hists)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(pairs) < 8:
        return np.array([_pair(p) for p in pairs], dtype=np.int64)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        return np.array(pool.map(_pair, pairs, chunksize=4), dtype=np.int64)


def select_prototypes(es: EdgeStream, groups: Dict[str, List[int]], m: int, workers: Optional[int] = None,
                      verbose: bool = False) -> List[int]:
    """Class-wise spanning prototype selection (SPS-C, Riesen & Bunke 2009, as in LEADS) on complete graphs.

    `groups` maps every benign activity to its training graphs. Every activity gets round-robin a share of the m
    prototypes: its median graph first (minimum sum of normalised d_B to the other graphs of the activity), then
    repeatedly the graph whose normalised distance to the nearest selected prototype of the activity is largest."""
    t = time.perf_counter()
    names = sorted(groups)
    quota = {n: m // len(names) + (1 if i < m % len(names) else 0) for i, n in enumerate(names)}
    chosen: List[int] = []
    for name in names:
        gids = list(groups[name])
        q = min(quota[name], len(gids))
        if q == 0:
            continue
        H = [graph_classes(es, g) for g in gids]
        size = np.array([h.num_vertices + h.num_edges for h in H], dtype=np.float64)
        n = len(gids)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        d = pairwise_dB(H, pairs, workers)
        D = np.zeros((n, n))
        for (i, j), v in zip(pairs, d):
            D[i, j] = D[j, i] = v / (2.0 * (size[i] + size[j]))
        sel = [int(np.argmin(D.sum(axis=1)))]
        while len(sel) < q:
            far = D[:, sel].min(axis=1)
            far[sel] = -1
            sel.append(int(np.argmax(far)))
        chosen += [gids[i] for i in sel]
    if verbose:
        print(f"[prototypes] {len(chosen)} prototypes ({quota}) in {time.perf_counter() - t:.1f} s", flush=True)
    return chosen


def bank_of(es: EdgeStream, gids: Sequence[int]) -> PrototypeBank:
    return make_bank([graph_classes(es, g) for g in gids], es.L)
