"""Descriptive statistics of the StreamSpot file quoted in the paper (paper/sections/experiments.tex, theory.tex).

Writes results/algo/streamspot_stats.json: number of graphs, edges, vertices, vertex and edge types, and per graph the
number of vertices, edges and branch classes (isgad.branches.class_histogram), with min / median / mean / max, and the
number of vertices that appear with more than one vertex type within their graph (type conflicts).

    PYTHONPATH=src python scripts/streamspot_stats.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from isgad.branches import class_histogram
from isgad.data import load_edges

ROOT = Path(__file__).resolve().parents[1]


def summary(x: np.ndarray) -> dict:
    return {"min": int(x.min()), "median": float(np.median(x)), "mean": float(x.mean()), "max": int(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=Path, default=ROOT / "data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    ap.add_argument("--out", type=Path, default=ROOT / "results/algo/streamspot_stats.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    es = load_edges(a.edges, a.cache, verbose=True)
    vt = np.union1d(np.unique(es.src_type), np.unique(es.dst_type))
    et = np.unique(es.e_type)
    rows = []
    conflicts = 0
    for g in es.gids:
        src, st, dst, dt, e = es.edges(int(g))
        bc = class_histogram(src, st, dst, dt, e, es.L)
        rows.append((int(g), int(np.union1d(src, dst).size), int(src.size), int(bc.mult.size)))
        pairs = np.unique(np.stack([np.concatenate([src, dst]), np.concatenate([st, dt]).astype(np.int64)]), axis=1)
        ids, counts = np.unique(pairs[0], return_counts=True)
        conflicts += int((counts > 1).sum())
    r = np.array(rows, dtype=np.int64)
    out = {
        "source": str(a.edges.name),
        "graphs": int(es.gids.size),
        "edges": int(es.src.size),
        "vertices": int(r[:, 1].sum()),
        "vertex_types": int(vt.size),
        "edge_types": int(et.size),
        "vertices_with_type_conflicts": conflicts,
        "per_graph": {"vertices": summary(r[:, 1]), "edges": summary(r[:, 2]), "branch_classes": summary(r[:, 3])},
        "rows_gid_vertices_edges_classes": r.tolist(),
        "seconds": time.perf_counter() - t0,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows_gid_vertices_edges_classes"}, indent=1))


if __name__ == "__main__":
    main()
